// Structured, diagonal, page-wise, and test/gallery matrices.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/linalg.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/coercions.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>

namespace numkit::linalg {

namespace {

template <typename T>
inline keel::MutMatRef<T> mutMatView(T *ptr, keel::usize r, keel::usize c) noexcept
{
    return keel::MutMatRef<T>(keel::MutArrayRef<T>(ptr, r * c), r, c);
}

inline keel::usize parseNonNegIntSize(const Value &nVal, const char *fn)
{
    if (!nVal.isScalar() || nVal.isComplex())
        throw Error(keel::format("{}: N must be a non-negative integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badN", fn));
    const keel::f64 nd = nVal.toScalar();
    if (!keel::is_finite(nd) || nd < 0.0 || nd != keel::floor(nd))
        throw Error(keel::format("{}: N must be a non-negative integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badN", fn));
    return keel::as<keel::usize>(nd);
}

inline Value trilTriuImpl(const Value &x, keel::i32 k, bool isLower, const char *fn, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
        || t == ValueType::FUNC_HANDLE || t == ValueType::OBJECT)
        throw Error(keel::format("{}: inputs must be numeric, char, or logical", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badType", fn));

    const auto &dd = x.dims();
    if (dd.ndim() > Dims::kMaxRank)
        throw Error(keel::format("{}: rank exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
    if (x.isSparse())
        return isLower ? numkit::sparseTril(x, k, mr) : numkit::sparseTriu(x, k, mr);

    const keel::usize R = dd.rows(), C = dd.cols();
    return Value::transformByElemWidthToDims(x, dd, mr, [&](auto src, auto dst) {
        using Elem = typename decltype(src)::ValueType;
        const keel::usize pageElems = R * C;
        forEachOuterPage(dd, [&](keel::usize pp, const keel::usize *) {
            const Elem *sp = src.data() + pp * pageElems;
            Elem *dp = dst.data() + pp * pageElems;
            if (isLower)
                keel::linalg::tril_bytes_2d(sp, dp, R, C, keel::as<keel::i64>(k), sizeof(Elem));
            else
                keel::linalg::triu_bytes_2d(sp, dp, R, C, keel::as<keel::i64>(k), sizeof(Elem));
        });
    });
}

inline Value pageTransposeAny(const Value &x, bool conjugate, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
        || t == ValueType::FUNC_HANDLE || t == ValueType::OBJECT || t == ValueType::EMPTY)
        throw Error("pagetranspose: unsupported input type",
                    0, 0, "pagetranspose", "", "numkit:pagetranspose:badType");

    const auto &d = x.dims();
    const keel::usize m = d.rows(), n = d.cols();
    const keel::usize p = (d.ndim() <= 2) ? 1u : d.trailingProduct(2);
    const Dims outDims = (d.ndim() <= 2) ? Dims(n, m) : d.replaceLeading2(n, m);

    if (t == ValueType::COMPLEX) {
        auto out = Value::forDimsUninit(outDims, ValueType::COMPLEX, mr);
        if (m > 0u && n > 0u && p > 0u)
            keel::linalg::blas::transpose_pages_complex_3d<keel::c64>(
                x.complexData(), out.complexDataMut(), m, n, p, conjugate);
        return out;
    }
    if (t == ValueType::COMPLEX_SINGLE) {
        auto out = Value::forDimsUninit(outDims, ValueType::COMPLEX_SINGLE, mr);
        if (m > 0u && n > 0u && p > 0u)
            keel::linalg::blas::transpose_pages_complex_3d<keel::c32>(
                x.complexSingleData(), out.complexSingleDataMut(), m, n, p, conjugate);
        return out;
    }

    return Value::transformByElemWidthToDims(x, outDims, mr, [&](auto src, auto dst) {
        using Elem = typename decltype(src)::ValueType;
        keel::linalg::blas::transpose_pages_bytes_3d(
            src.data(), dst.data(), m, n, p, sizeof(Elem));
    });
}

template <typename T>
inline keel::linalg::MatrixTranspose toPageBlasTrans(TranspOp tr) noexcept
{
    if (tr == TranspOp::None)
        return keel::linalg::MatrixTranspose::NoTrans;
    if constexpr (keel::IsSame<T, keel::c64> || keel::IsSame<T, keel::c32>) {
        return (tr == TranspOp::CTranspose) ? keel::linalg::MatrixTranspose::ConjTrans
                                            : keel::linalg::MatrixTranspose::Trans;
    } else {
        return keel::linalg::MatrixTranspose::Trans;
    }
}

template <typename T> constexpr ValueType pagemtimesElemType();
template <> constexpr ValueType pagemtimesElemType<keel::f64>() { return ValueType::DOUBLE; }
template <> constexpr ValueType pagemtimesElemType<keel::f32>() { return ValueType::SINGLE; }
template <> constexpr ValueType pagemtimesElemType<keel::c64>() { return ValueType::COMPLEX; }
template <> constexpr ValueType pagemtimesElemType<keel::c32>() { return ValueType::COMPLEX_SINGLE; }

template <typename T>
Value pagemtimesImpl(const Value &x, TranspOp tx, const Value &y, TranspOp ty, keel::Allocator *mr)
{
    const auto &xd = x.dims();
    const auto &yd = y.dims();
    const keel::i32 xnd = xd.ndim();
    const keel::i32 ynd = yd.ndim();
    if (xnd < 2 || ynd < 2)
        throw Error("pagemtimes: each input must have at least 2 dimensions",
                    0, 0, "pagemtimes", "", "numkit:pagemtimes:rank");

    const keel::usize xRowDim = xd.dim(0), xColDim = xd.dim(1);
    const keel::usize yRowDim = yd.dim(0), yColDim = yd.dim(1);

    const keel::usize M  = (tx == TranspOp::None) ? xRowDim : xColDim;
    const keel::usize Kx = (tx == TranspOp::None) ? xColDim : xRowDim;
    const keel::usize Ky = (ty == TranspOp::None) ? yRowDim : yColDim;
    const keel::usize N  = (ty == TranspOp::None) ? yColDim : yRowDim;
    if (Kx != Ky)
        throw Error("pagemtimes: inner matrix dimensions must agree",
                    0, 0, "pagemtimes", "", "numkit:pagemtimes:innerdim");
    const keel::usize K = Kx;

    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    const keel::i32 xb = keel::max(0, xnd - 2);
    const keel::i32 yb = keel::max(0, ynd - 2);
    const keel::i32 outBatchNd = keel::max(xb, yb);
    keel::usize xBatch[kMaxNd], yBatch[kMaxNd], outBatch[kMaxNd], outDimArr[kMaxNd], idxBuf[kMaxNd];
    outDimArr[0] = M;
    outDimArr[1] = N;

    keel::usize batchN = 1u;
    keel::MutArrayRef<keel::usize> idxRef(idxBuf, keel::as<keel::usize>(outBatchNd));
    keel::iota(idxRef, keel::usize{0});
    keel::for_each(idxRef, [&](keel::usize i) {
        const keel::i32 ii = keel::as<keel::i32>(i);
        xBatch[i] = (ii < xb) ? xd.dim(2 + ii) : 1u;
        yBatch[i] = (ii < yb) ? yd.dim(2 + ii) : 1u;
        if (xBatch[i] != yBatch[i] && xBatch[i] != 1u && yBatch[i] != 1u)
            throw Error("pagemtimes: batch dimensions must broadcast "
                        "(each axis must match or be 1)",
                        0, 0, "pagemtimes", "", "numkit:pagemtimes:dimagree");
        outBatch[i] = keel::max(xBatch[i], yBatch[i]);
        batchN *= outBatch[i];
        outDimArr[2u + i] = outBatch[i];
    });

    const Dims outDimsObj(outDimArr, 2 + outBatchNd);
    if (M == 0u || N == 0u || K == 0u || batchN == 0u)
        return Value::forDims(outDimsObj, pagemtimesElemType<T>(), mr);

    auto z = Value::forDimsUninit(outDimsObj, pagemtimesElemType<T>(), mr);
    T *zData = z.dataMut<T>();

    keel::ArenaTemp viewScratch = keel::get_scratch(mr);
    auto getTypedPtr = [&](const Value &v) -> const T * {
        if constexpr (keel::IsSame<T, keel::c64>) return v.viewComplex(viewScratch).data();
        else if constexpr (keel::IsSame<T, keel::c32>) return v.viewComplexSingle(viewScratch).data();
        else if constexpr (keel::IsSame<T, keel::f32>) return v.viewSingle(viewScratch).data();
        else return v.viewDouble(viewScratch).data();
    };
    const T *xp = getTypedPtr(x);
    const T *yp = getTypedPtr(y);
    const keel::usize lda = keel::max<keel::usize>(xRowDim, 1u);
    const keel::usize ldb = keel::max<keel::usize>(yRowDim, 1u);
    const keel::usize nb = keel::as<keel::usize>(outBatchNd);
    keel::linalg::blas::gemm_batched_nd<T>(
        toPageBlasTrans<T>(tx), toPageBlasTrans<T>(ty),
        M, N, K,
        xp, lda, keel::ArrayRef<keel::usize>(xBatch, nb),
        yp, ldb, keel::ArrayRef<keel::usize>(yBatch, nb),
        zData, M, keel::ArrayRef<keel::usize>(outBatch, nb));
    return z;
}

} // namespace

// ── tril / triu ──────────────────────────────────────────────────────────────

Value tril(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    return trilTriuImpl(x, k, /*isLower=*/true, "tril", mr);
}

Value tril(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::i32 kVal = (!k.isUnset() && !k.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(k, 2, "k", "tril"), 2, "k", "tril")
        : 0;
    return numkit::narrowComplex(tril(x, kVal, mr), mr);
}

Value triu(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    return trilTriuImpl(x, k, /*isLower=*/false, "triu", mr);
}

Value triu(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::i32 kVal = (!k.isUnset() && !k.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(k, 2, "k", "triu"), 2, "k", "triu")
        : 0;
    return numkit::narrowComplex(triu(x, kVal, mr), mr);
}

// ── diag / blkdiag ───────────────────────────────────────────────────────────

Value diag(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRING ||
        t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::OBJECT)
        throw Error("diag: inputs must be numeric, char, or logical",
                    0, 0, "diag", "", "numkit:diag:badType");
    if (x.isSparse())
        return numkit::sparseDiag(x, k, mr);

    const keel::usize ak = keel::as<keel::usize>(k < 0 ? -keel::as<keel::i64>(k) : keel::as<keel::i64>(k));
    if (x.dims().isVector()) {
        const keel::usize n = x.numel();
        const keel::usize m = n + ak;
        return Value::transformByElemWidthToDims(x, Dims(m, m), mr, [&](auto src, auto dst) {
            using Elem = typename decltype(src)::ValueType;
            keel::linalg::diag_from_vec<Elem>(
                src, k, keel::MutMatRef<Elem>(dst, m, m));
        });
    }
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    const keel::usize len = keel::linalg::diag_length(R, C, k);
    return Value::transformByElemWidthToDims(x, Dims(len, 1u), mr, [&](auto src, auto dst) {
        using Elem = typename decltype(src)::ValueType;
        keel::linalg::diag_extract<Elem>(
            keel::MatRef<Elem>(src, R, C), k, dst);
    });
}

Value diag(const Value &x, const Value &k, keel::Allocator *mr)
{
    keel::i32 kVal = 0;
    if (!k.isUnset()) {
        const keel::i64 kv = argcheck::expectedInteger(
            argcheck::expectedReal(k, 2, "k", "diag"), 2, "k", "diag");
        kVal = keel::as<keel::i32>(kv);
    }
    return numkit::narrowComplex(diag(x, kVal, mr), mr);
}

Value blkdiag(keel::ArrayRef<Value> matrices, keel::Allocator *mr)
{
    if (matrices.empty())
        return Value();

    keel::usize totalRows = 0u, totalCols = 0u;
    ValueType t = ValueType::DOUBLE;
    bool typeSet = false;
    keel::for_each(matrices, [&](const Value &v) {
        if (v.dims().is3D() || v.dims().ndim() > 2)
            throw Error("blkdiag: 3D inputs are not supported",
                        0, 0, "blkdiag", "", "numkit:blkdiag:3D");
        totalRows += v.dims().rows();
        totalCols += v.dims().cols();
        if (v.numel() == 0u) return;
        const ValueType vt = v.type();
        if (vt == ValueType::CELL || vt == ValueType::STRING ||
            vt == ValueType::STRUCT || vt == ValueType::FUNC_HANDLE)
            throw Error("blkdiag: inputs must be numeric, char, or logical",
                        0, 0, "blkdiag", "", "numkit:blkdiag:badType");
        if (!typeSet) { t = vt; typeSet = true; }
        else if (vt != t)
            throw Error("blkdiag: mixed input types are not supported",
                        0, 0, "blkdiag", "", "numkit:blkdiag:mixedType");
    });

    Value out = Value::matrix(totalRows, totalCols, t, mr);
    if (totalRows == 0u || totalCols == 0u)
        return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize rowOff = 0u, colOff = 0u;
    keel::for_each(matrices, [&](const Value &v) {
        const keel::usize R = v.dims().rows(), C = v.dims().cols();
        if (v.numel() > 0u) {
            auto rowIdx = scratch.alloc_slice<keel::usize>(R);
            auto colIdx = scratch.alloc_slice<keel::usize>(C);
            keel::iota(rowIdx, rowOff);
            keel::iota(colIdx, colOff);
            out.indexSet2D(rowIdx.data(), R, colIdx.data(), C, v);
        }
        rowOff += R;
        colOff += C;
    });
    return out;
}

// ── pagetranspose / pagectranspose / pagemtimes ──────────────────────────────

Value pagetranspose(const Value &x, keel::Allocator *mr)
{
    return pageTransposeAny(x, /*conjugate=*/false, mr);
}

Value pagectranspose(const Value &x, keel::Allocator *mr)
{
    return pageTransposeAny(x, /*conjugate=*/true, mr);
}

Value pagemtimes(const Value &a, const Value &b, keel::Allocator *mr)
{
    return pagemtimes(a, TranspOp::None, b, TranspOp::None, mr);
}

Value pagemtimes(const Value &x, TranspOp tx, const Value &y, TranspOp ty, keel::Allocator *mr)
{
    if (!isFloatType(x.type()) || !isFloatType(y.type()))
        throw Error("pagemtimes: inputs must be 'single', 'double', or complex",
                    0, 0, "pagemtimes", "", "numkit:pagemtimes:type");
    if (x.isComplex() || y.isComplex()) {
        const bool outSingle = (x.type() == ValueType::COMPLEX_SINGLE || x.type() == ValueType::SINGLE ||
                                y.type() == ValueType::COMPLEX_SINGLE || y.type() == ValueType::SINGLE);
        return outSingle ? pagemtimesImpl<keel::c32>(x, tx, y, ty, mr)
                         : pagemtimesImpl<keel::c64>(x, tx, y, ty, mr);
    }
    if (x.type() == ValueType::SINGLE || y.type() == ValueType::SINGLE)
        return pagemtimesImpl<keel::f32>(x, tx, y, ty, mr);
    return pagemtimesImpl<keel::f64>(x, tx, y, ty, mr);
}

Value pagemtimes(const Value &x, const Value &a1, const Value &a2, const Value &a3, keel::Allocator *mr)
{
    if (a2.isUnset() && a3.isUnset())
        return pagemtimes(x, a1, mr);
    if (!a2.isUnset() && !a3.isUnset()) {
        auto parseFlag = [](const Value &v) -> TranspOp {
            if (!v.isText())
                throw Error("pagemtimes: transpose flag must be a string",
                            0, 0, "pagemtimes", "", "numkit:pagemtimes:flagType");
            const keel::String s = v.toString();
            if (s == "none")       return TranspOp::None;
            if (s == "transpose")  return TranspOp::Transpose;
            if (s == "ctranspose") return TranspOp::CTranspose;
            throw Error(keel::format("pagemtimes: invalid transpose flag '{}' "
                                     "(expected 'none', 'transpose', or 'ctranspose')", s),
                        0, 0, "pagemtimes", "", "numkit:pagemtimes:invalidFlag");
        };
        return pagemtimes(x, parseFlag(a1), a2, parseFlag(a3), mr);
    }
    throw Error("pagemtimes: expected 2 or 4 arguments",
                0, 0, "pagemtimes", "", "numkit:pagemtimes:nargin");
}

// ── Test & Gallery Matrices ──────────────────────────────────────────────────

Value magic(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::magic_square(mutMatView<keel::f64>(m.doubleDataMut(), n, n), mr);
    return m;
}

Value magic(const Value &n, keel::Allocator *mr)
{
    return magic(parseNonNegIntSize(n, "magic"), mr);
}

Value hilb(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::hilbert(mutMatView<keel::f64>(m.doubleDataMut(), n, n));
    return m;
}

Value hilb(const Value &n, keel::Allocator *mr)
{
    return hilb(parseNonNegIntSize(n, "hilb"), mr);
}

Value invhilb(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::inv_hilbert(mutMatView<keel::f64>(m.doubleDataMut(), n, n));
    return m;
}

Value invhilb(const Value &n, keel::Allocator *mr)
{
    return invhilb(parseNonNegIntSize(n, "invhilb"), mr);
}

Value pascal(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::pascal_symmetric(mutMatView<keel::f64>(m.doubleDataMut(), n, n));
    return m;
}

Value pascal(const Value &n, keel::Allocator *mr)
{
    return pascal(parseNonNegIntSize(n, "pascal"), mr);
}

Value wilkinson(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::wilkinson(mutMatView<keel::f64>(m.doubleDataMut(), n, n));
    return m;
}

Value wilkinson(const Value &n, keel::Allocator *mr)
{
    return wilkinson(parseNonNegIntSize(n, "wilkinson"), mr);
}

Value hadamard(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    const keel::Error err = keel::linalg::hadamard(
        mutMatView<keel::f64>(m.doubleDataMut(), n, n));
    if (!err.is_ok())
        throw Error("hadamard: n, n/12, or n/20 must be a power of 2",
                    0, 0, "hadamard", "", "numkit:hadamard:badN");
    return m;
}

Value hadamard(const Value &n, keel::Allocator *mr)
{
    return hadamard(parseNonNegIntSize(n, "hadamard"), mr);
}

Value rosser(keel::Allocator *mr)
{
    auto m = Value::matrixUninit(8u, 8u, ValueType::DOUBLE, mr);
    keel::linalg::rosser(mutMatView<keel::f64>(m.doubleDataMut(), 8u, 8u));
    return m;
}

Value toeplitz(const Value &cV, const Value &rV, keel::Allocator *mr)
{
    const bool single1 = rV.isEmpty();
    const bool anyCplx  = cV.isComplex() || (!single1 && rV.isComplex());
    const bool anySingle =
        (cV.type() == ValueType::SINGLE || cV.type() == ValueType::COMPLEX_SINGLE ||
         (!single1 && (rV.type() == ValueType::SINGLE || rV.type() == ValueType::COMPLEX_SINGLE)));

    const keel::usize m = cV.numel();
    const keel::usize n = single1 ? m : rV.numel();
    if (m == 0u || n == 0u)
        throw Error("toeplitz: inputs must be non-empty",
                    0, 0, "toeplitz", "", "numkit:toeplitz:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        auto c = cV.viewComplex(scratch);
        keel::ArrayRef<keel::c64> r{};
        if (!single1) r = rV.viewComplex(scratch);
        auto out = Value::matrixUninit(m, n, ValueType::COMPLEX, mr);
        keel::linalg::toeplitz_complex(
            c, r, single1, mutMatView<keel::c64>(out.complexDataMut(), m, n));
        return anySingle ? numkit::narrowDoubleToSingle(out, mr) : out;
    }

    const keel::ArrayRef<keel::f64> c = cV.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> r = single1 ? keel::ArrayRef<keel::f64>{} : rV.viewDouble(scratch);
    if (anySingle) {
        auto out = Value::matrixUninit(m, n, ValueType::SINGLE, mr);
        keel::linalg::toeplitz_f64_to_f32(
            c, r, mutMatView<keel::f32>(out.singleDataMut(), m, n));
        return out;
    }
    auto out = Value::matrixUninit(m, n, ValueType::DOUBLE, mr);
    keel::linalg::toeplitz(c, r, mutMatView<keel::f64>(out.doubleDataMut(), m, n));
    return out;
}

Value hankel(const Value &cV, const Value &rV, keel::Allocator *mr)
{
    const bool single1 = rV.isEmpty();
    const bool anyCplx  = cV.isComplex() || (!single1 && rV.isComplex());
    const bool anySingle =
        (cV.type() == ValueType::SINGLE || cV.type() == ValueType::COMPLEX_SINGLE ||
         (!single1 && (rV.type() == ValueType::SINGLE || rV.type() == ValueType::COMPLEX_SINGLE)));

    const keel::usize m = cV.numel();
    const keel::usize n = single1 ? m : rV.numel();
    if (m == 0u || n == 0u)
        throw Error("hankel: inputs must be non-empty",
                    0, 0, "hankel", "", "numkit:hankel:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        auto c = cV.viewComplex(scratch);
        keel::ArrayRef<keel::c64> r = single1 ? keel::ArrayRef<keel::c64>{} : rV.viewComplex(scratch);
        auto out = Value::matrixUninit(m, n, ValueType::COMPLEX, mr);
        keel::linalg::hankel_complex(
            c, r, mutMatView<keel::c64>(out.complexDataMut(), m, n));
        return anySingle ? numkit::narrowDoubleToSingle(out, mr) : out;
    }

    const keel::ArrayRef<keel::f64> c = cV.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> r = single1 ? keel::ArrayRef<keel::f64>{} : rV.viewDouble(scratch);
    if (anySingle) {
        auto out = Value::matrixUninit(m, n, ValueType::SINGLE, mr);
        keel::linalg::hankel_f64_to_f32(
            c, r, mutMatView<keel::f32>(out.singleDataMut(), m, n));
        return out;
    }
    auto out = Value::matrixUninit(m, n, ValueType::DOUBLE, mr);
    keel::linalg::hankel(c, r, mutMatView<keel::f64>(out.doubleDataMut(), m, n));
    return out;
}

Value vander(const Value &v, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> vv = v.viewDouble(scratch);
    const keel::usize n = vv.size();
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::vandermonde(vv, mutMatView<keel::f64>(m.doubleDataMut(), n, n));
    return m;
}

Value compan(const Value &p, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> pv = p.viewDouble(scratch);
    const keel::usize pn = pv.size();
    if (pn < 2u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    const keel::usize n = pn - 1u;
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    const keel::Error err = keel::linalg::companion(
        pv, mutMatView<keel::f64>(m.doubleDataMut(), n, n));
    if (!err.is_ok())
        throw Error("compan: leading coefficient must be non-zero",
                    0, 0, "compan", "", "numkit:compan:zeroLead");
    return m;
}

} // namespace numkit::linalg
