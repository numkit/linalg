// Page-wise linalg ops on 3-D arrays.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#if defined(NUMKIT_WITH_THREADS)
#include <keel/thread_pool.h>
#endif
#include <keel/tuple.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/transform.hpp>

namespace numkit::linalg {

namespace {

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
                x.data<keel::c64>(), out.dataMut<keel::c64>(), m, n, p, conjugate);
        return out;
    }
    if (t == ValueType::COMPLEX_SINGLE) {
        auto out = Value::forDimsUninit(outDims, ValueType::COMPLEX_SINGLE, mr);
        if (m > 0u && n > 0u && p > 0u)
            keel::linalg::blas::transpose_pages_complex_3d<keel::c32>(
                x.data<keel::c32>(), out.dataMut<keel::c32>(), m, n, p, conjugate);
        return out;
    }

    return transformByElemWidthToDims(x, outDims, mr, [&](auto src, auto dst) {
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

inline TranspOp parsePageTranspFlag(const Value &v, keel::StringRef who)
{
    if (!v.isText())
        throw Error(keel::format("{}: transpose flag must be a string", who),
                    0, 0, who, "", keel::format("numkit:{}:flagType", who));
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s == "none")       return TranspOp::None;
    if (s == "transpose")  return TranspOp::Transpose;
    if (s == "ctranspose") return TranspOp::CTranspose;
    throw Error(keel::format("{}: invalid transpose flag '{}' "
                             "(expected 'none', 'transpose', or 'ctranspose')", who, s),
                0, 0, who, "", keel::format("numkit:{}:invalidFlag", who));
}

inline Dims computeBroadcastBatchDims(const Dims &xd, const Dims &yd,
                                      keel::usize M, keel::usize N, keel::StringRef who,
                                      keel::usize *xBatch, keel::usize *yBatch,
                                      keel::usize *outBatch, keel::i32 &outBatchNd,
                                      keel::usize &batchN)
{
    const keel::i32 xb = keel::max(0, xd.ndim() - 2);
    const keel::i32 yb = keel::max(0, yd.ndim() - 2);
    outBatchNd = keel::max(xb, yb);
    keel::usize outDimArr[Dims::kMaxRank];
    outDimArr[0] = M;
    outDimArr[1] = N;
    batchN = 1u;
    keel::usize idxBuf[Dims::kMaxRank];
    keel::MutArrayRef<keel::usize> idxRef(idxBuf, keel::as<keel::usize>(outBatchNd));
    keel::iota(idxRef, keel::usize{0});
    keel::for_each(idxRef, [&](keel::usize i) {
        const keel::i32 ii = keel::as<keel::i32>(i);
        xBatch[i] = (ii < xb) ? xd.dim(2 + ii) : 1u;
        yBatch[i] = (ii < yb) ? yd.dim(2 + ii) : 1u;
        if (xBatch[i] != yBatch[i] && xBatch[i] != 1u && yBatch[i] != 1u) {
            throw Error(keel::format("{}: batch dimensions must broadcast "
                                     "(each axis must match or be 1)", who),
                        0, 0, who, "", keel::format("numkit:{}:dimagree", who));
        }
        outBatch[i] = keel::max(xBatch[i], yBatch[i]);
        batchN *= outBatch[i];
        outDimArr[2 + i] = outBatch[i];
    });
    return Dims(outDimArr, 2 + outBatchNd);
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

    keel::usize xBatch[Dims::kMaxRank], yBatch[Dims::kMaxRank], outBatch[Dims::kMaxRank];
    keel::i32 outBatchNd = 0;
    keel::usize batchN = 1u;
    const Dims outDimsObj = computeBroadcastBatchDims(
        xd, yd, M, N, "pagemtimes", xBatch, yBatch, outBatch, outBatchNd, batchN);
    if (M == 0u || N == 0u || K == 0u || batchN == 0u)
        return Value::forDims(outDimsObj, pagemtimesElemType<T>(), mr);

    auto z = Value::forDimsUninit(outDimsObj, pagemtimesElemType<T>(), mr);
    T *zData = z.template dataMut<T>();

    keel::ArenaTemp viewScratch = keel::get_scratch(mr);
    auto getTypedPtr = [&](const Value &v) -> const T * {
        if constexpr (keel::IsSame<T, keel::c64>) return coerce::viewComplex(v, viewScratch).data();
        else if constexpr (keel::IsSame<T, keel::c32>) return coerce::viewComplexSingle(v, viewScratch).data();
        else if constexpr (keel::IsSame<T, keel::f32>) return coerce::viewSingle(v, viewScratch).data();
        else return coerce::viewDouble(v, viewScratch).data();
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

keel::Tuple<keel::usize, keel::usize, keel::usize>
pageShape(const Value &A, keel::StringRef who)
{
    const keel::i32 nd = A.dims().ndim();
    if (nd < 2 || nd > 3)
        throw Error(keel::format("{}: input must be 2-D or 3-D", who),
                    0, 0, who, "", keel::format("numkit:{}:badDim", who));
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize p = (nd == 2) ? 1 : keel::as<keel::usize>(A.dims().dim(2));
    return {m, n, p};
}

Value makePageOutput(keel::usize m, keel::usize n, keel::usize pages, bool input_was_3d,
                     ValueType vt, keel::Allocator *mr)
{
    if (!input_was_3d)
        return Value::matrix(m, n, vt, mr);
    return Value::matrix3d(m, n, pages, vt, mr);
}

void checkPagePair(const Value &A, const Value &B, keel::StringRef who, keel::usize &pages)
{
    const keel::i32 nda = A.dims().ndim();
    const keel::i32 ndb = B.dims().ndim();
    if (nda < 2 || nda > 3 || ndb < 2 || ndb > 3)
        throw Error(keel::format("{}: inputs must be 2-D or 3-D", who),
                    0, 0, who, "", keel::format("numkit:{}:badDim", who));
    const keel::usize pa = (nda == 2) ? 1 : keel::as<keel::usize>(A.dims().dim(2));
    const keel::usize pb = (ndb == 2) ? 1 : keel::as<keel::usize>(B.dims().dim(2));
    if (pa == pb)      pages = pa;
    else if (pa == 1)  pages = pb;
    else if (pb == 1)  pages = pa;
    else
        throw Error(keel::format("{}: page counts of A and B must match (or broadcast)", who),
                    0, 0, who, "", keel::format("numkit:{}:pageMismatch", who));
}

} // anonymous namespace

Value pageinv(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pageinv", "A", 1);
    if (a.dims().ndim() < 2)
        throw Error("pageinv: input must have at least 2 dimensions",
                    0, 0, "pageinv", "", "numkit:pageinv:badDim");
    const keel::usize m = a.dims().rows();
    const keel::usize n = a.dims().cols();
    if (m != n)
        throw Error("pageinv: each page must be square",
                    0, 0, "pageinv", "", "numkit:pageinv:notSquare");
    if (a.dims().ndim() == 2)
        return inv(a, mr);
    const keel::usize pages = a.dims().trailingProduct(2);
    const bool wantSingle = detail::isSingleFloat(a);
    const bool wantCx = a.isComplex();
    const ValueType outT = wantCx ? ValueType::COMPLEX : ValueType::DOUBLE;
    if (m == 0u || pages == 0u)
        return numkit::coerce::narrowDoubleToSingleIf(Value::forDims(a.dims(), outT, mr), wantSingle, mr);
    auto out = Value::forDimsUninit(a.dims(), outT, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (wantCx) {
        keel::Array<keel::c64> bId(n * n, keel::c64(0.0, 0.0), scratch.allocator());
        keel::Array<keel::usize> jIdx(n, scratch.allocator());
        keel::iota(jIdx, keel::usize{0});
        keel::for_each(jIdx, [&](keel::usize j) { bId[j * n + j] = keel::c64(1.0, 0.0); });
        const keel::Error err = keel::linalg::batch_mldivide(
            coerce::viewComplex(a, scratch), n, n, pages,
            keel::ArrayRef<keel::c64>(bId.data(), bId.size()), n, 1u,
            keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), out.numel()),
            scratch.allocator());
        if (!err.is_ok())
            throw Error("pageinv: page is singular",
                        0, 0, "pageinv", "", "numkit:pageinv:singular");
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    const keel::ArrayRef<keel::f64> aRef = coerce::viewDouble(a, scratch);
    const keel::MutArrayRef<keel::f64> outRef(out.dataMut<keel::f64>(), out.numel());

#if defined(NUMKIT_WITH_THREADS)
    if (pages >= 2u && pages * m * n * n >= 8192u) {
        keel::Atomic<keel::u8> singularFlag(0u);
        keel::parallel_for(pages, keel::usize{1},
            [&](keel::usize p0, keel::usize p1) {
                if (singularFlag.load(keel::MemoryOrder::Relaxed) != 0u) return;
                keel::ArenaTemp wScratch = keel::get_scratch();
                if (!keel::linalg::batch_inv(aRef, n, p0, p1, outRef, wScratch.allocator()))
                    singularFlag.store(1u, keel::MemoryOrder::Relaxed);
            });
        if (singularFlag.load(keel::MemoryOrder::Relaxed) != 0u)
            throw Error("pageinv: page is singular",
                        0, 0, "pageinv", "", "numkit:pageinv:singular");
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
#endif

    if (!keel::linalg::batch_inv(aRef, n, 0u, pages, outRef, scratch.allocator()))
        throw Error("pageinv: page is singular",
                    0, 0, "pageinv", "", "numkit:pageinv:singular");
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

void pageeig(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pageeig", "A", 1);
    auto [m, n, pages] = pageShape(a, "pageeig");
    if (m != n)
        throw Error("pageeig: each page must be square",
                    0, 0, "pageeig", "", "numkit:pageeig:notSquare");

    const bool wantSingle = detail::isSingleFloat(a);
    if (outs.size() <= 1u) {
        if (a.dims().ndim() == 2) {
            Value res;
            try { res = detail::eig_values(a, mr); }
            catch (const Error &) { res = detail::eig_general_values(a, mr); }
            if (!outs.empty()) outs[0] = keel::move(res);
            return;
        }
        auto out = Value::matrix3d(n, 1, pages, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::Error err = keel::linalg::batch_eig_values(
            coerce::viewDouble(a, scratch), n, pages,
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
            scratch.allocator());
        if (!err.is_ok()) {
            if (err.code == keel::ErrorCode::NotSupported)
                throw Error("pageeig: page has complex eigenvalues (deferred)",
                            0, 0, "pageeig", "", "numkit:pageeig:complex");
            throw Error("pageeig: QR iteration failed to converge",
                        0, 0, "pageeig", "", "numkit:pageeig:qrNoConverge");
        }
        if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
        return;
    }

    if (a.dims().ndim() == 2) {
        keel::Tuple<Value, Value> vd;
        try { vd = detail::eig_symmetric(a, mr); }
        catch (const Error &) { vd = detail::eig_general_VD(a, mr); }
        outs[0] = keel::move(keel::get<0>(vd));
        outs[1] = keel::move(keel::get<1>(vd));
        return;
    }

    auto V = Value::matrix3d(n, n, pages, ValueType::DOUBLE, mr);
    auto D = Value::matrix3d(n, n, pages, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Error err = keel::linalg::batch_eig_vd(
        coerce::viewDouble(a, scratch), n, pages,
        keel::MutArrayRef<keel::f64>(V.dataMut<keel::f64>(), V.numel()),
        keel::MutArrayRef<keel::f64>(D.dataMut<keel::f64>(), D.numel()),
        scratch.allocator());
    if (!err.is_ok()) {
        if (err.code == keel::ErrorCode::NotSupported)
            throw Error("pageeig: page has complex eigenvalues (deferred)",
                        0, 0, "pageeig", "", "numkit:pageeig:complex");
        throw Error("pageeig: QR iteration failed to converge",
                    0, 0, "pageeig", "", "numkit:pageeig:qrNoConverge");
    }
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(V, wantSingle, mr);
    outs[1] = numkit::coerce::narrowDoubleToSingleIf(D, wantSingle, mr);
}

void pagesvd(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pagesvd", "A", 1);
    auto [m, n, pages] = pageShape(a, "pagesvd");
    const keel::usize k = keel::min(m, n);
    const bool wantSingle = detail::isSingleFloat(a);

    if (outs.size() <= 1u) {
        if (a.dims().ndim() == 2) {
            if (!outs.empty()) outs[0] = detail::svd_values(a, mr);
            return;
        }
        auto out = Value::matrix3d(k, 1, pages, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(keel::linalg::batch_svd_values(
            coerce::viewDouble(a, scratch), m, n, pages,
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
            scratch.allocator()));
        if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
        return;
    }

    if (a.dims().ndim() == 2) {
        auto [U, S, V] = detail::svd_decompose(a, mr);
        outs[0] = keel::move(U);
        outs[1] = keel::move(S);
        if (outs.size() >= 3u) outs[2] = keel::move(V);
        return;
    }

    auto U = Value::matrix3d(m, m, pages, ValueType::DOUBLE, mr);
    auto S = Value::matrix3d(m, n, pages, ValueType::DOUBLE, mr);
    auto V = Value::matrix3d(n, n, pages, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(keel::linalg::batch_svd_full(
        coerce::viewDouble(a, scratch), m, n, pages,
        keel::MutArrayRef<keel::f64>(U.dataMut<keel::f64>(), U.numel()),
        keel::MutArrayRef<keel::f64>(S.dataMut<keel::f64>(), S.numel()),
        keel::MutArrayRef<keel::f64>(V.dataMut<keel::f64>(), V.numel()),
        scratch.allocator()));
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(U, wantSingle, mr);
    outs[1] = numkit::coerce::narrowDoubleToSingleIf(S, wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(V, wantSingle, mr);
}

Value pagepinv(const Value &a, const Value &tol, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pagepinv", "A", 1);
    auto [m, n, pages] = pageShape(a, "pagepinv");
    const keel::f64 tolVal = tol.isUnset() ? -1.0 : tol.toScalar();

    const bool wantSingle = detail::isSingleFloat(a);
    if (a.dims().ndim() == 2)
        return detail::pinv_impl(a, tolVal, mr);

    auto out = Value::matrix3d(n, m, pages, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(keel::linalg::batch_pinv(
        coerce::viewDouble(a, scratch), m, n, pages, tolVal, wantSingle,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
        scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value pagenorm(const Value &a, const Value &p_val, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pagenorm", "A", 1);
    auto [m, n, pages] = pageShape(a, "pagenorm");

    keel::f64 p = 2.0;
    bool isFro = false;
    if (!p_val.isUnset()) {
        if (p_val.isText()) {
            const keel::String s = p_val.toString();
            if      (s.equals_ignore_ascii_case("fro")) isFro = true;
            else if (s.equals_ignore_ascii_case("inf")) p = keel::Limits<keel::f64>::infinity();
            else throw Error("pagenorm: string p must be 'fro' or 'inf'",
                             0, 0, "pagenorm", "", "numkit:pagenorm:badStringP");
        } else {
            p = p_val.toScalar();
        }
    }

    const bool wantSingle = detail::isSingleFloat(a);
    if (a.dims().ndim() == 2) {
        if (isFro) return detail::norm_fro(a, mr);
        if (keel::is_inf(p) && p > 0.0) return detail::norm_inf(a, mr);
        return detail::norm_value(a, p, mr);
    }

    auto out = Value::matrix3d(1, 1, pages, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Error err = a.isComplex()
        ? keel::linalg::batch_pagenorm(
            coerce::viewComplex(a, scratch), m, n, pages, p, isFro,
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
            scratch.allocator())
        : keel::linalg::batch_pagenorm(
            coerce::viewDouble(a, scratch), m, n, pages, p, isFro,
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
            scratch.allocator());
    if (!err.is_ok()) {
        throw Error("norm: matrix p-norms only support 1, 2, inf, 'fro'",
                    0, 0, "pagenorm", "", "numkit:pagenorm:badP");
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value pagemldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pagemldivide", "A", 1);
    argcheck::requireFloat(b, "pagemldivide", "B", 2);
    const keel::usize mA = a.dims().rows(), nA = a.dims().cols();
    const keel::usize mB = b.dims().rows(), nB = b.dims().cols();
    if (mA != mB)
        throw Error("pagemldivide: row counts of A and B must match",
                    0, 0, "pagemldivide", "", "numkit:pagemldivide:badRows");
    if (a.dims().ndim() == 2 && b.dims().ndim() == 2)
        return linsolve(a, b, Value(), mr);

    keel::usize aBatch[Dims::kMaxRank], bBatch[Dims::kMaxRank], outBatch[Dims::kMaxRank];
    keel::i32 outBatchNd = 0;
    keel::usize batchN = 1u;
    const Dims outDims = computeBroadcastBatchDims(
        a.dims(), b.dims(), nA, nB, "pagemldivide", aBatch, bBatch, outBatch, outBatchNd, batchN);

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    const bool anyCx = a.isComplex() || b.isComplex();
    const ValueType outT = anyCx ? ValueType::COMPLEX : ValueType::DOUBLE;
    if (batchN == 0u || nA == 0u || nB == 0u)
        return numkit::coerce::narrowDoubleToSingleIf(Value::forDims(outDims, outT, mr), wantSingle, mr);

    auto out = Value::forDimsUninit(outDims, outT, mr);
    const keel::usize pa = (a.dims().ndim() <= 2) ? 1u : a.dims().trailingProduct(2);
    const keel::usize pb = (b.dims().ndim() <= 2) ? 1u : b.dims().trailingProduct(2);
    const bool directBatch = (pa == batchN && pb == batchN) || (pa == 1u && pb == batchN) || (pb == 1u && pa == batchN);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto solveTyped = [&]<typename Elem>(keel::ArrayRef<Elem> aView, keel::ArrayRef<Elem> bView, Elem *outPtr) {
        if (directBatch) {
            const keel::Error err = keel::linalg::batch_mldivide(
                aView, mA, nA, pa, bView, nB, pb,
                keel::MutArrayRef<Elem>(outPtr, out.numel()), scratch.allocator());
            if (!err.is_ok())
                throw Error("pagemldivide: A is singular or rank-deficient",
                            0, 0, "pagemldivide", "", "numkit:pagemldivide:singular");
            return;
        }
        const keel::usize stepA = mA * nA, stepB = mB * nB, stepOut = nA * nB;
        keel::Array<keel::usize> pageIdx(batchN, scratch.allocator());
        keel::iota(pageIdx, keel::usize{0});
        keel::usize kBuf[Dims::kMaxRank];
        keel::MutArrayRef<keel::usize> kRef(kBuf, keel::as<keel::usize>(outBatchNd));
        keel::iota(kRef, keel::usize{0});
        keel::for_each(pageIdx, [&](keel::usize p) {
            keel::usize rem = p, paIdx = 0u, pbIdx = 0u, strA = 1u, strB = 1u;
            keel::for_each(kRef, [&](keel::usize k) {
                const keel::usize coord = rem % outBatch[k];
                rem /= outBatch[k];
                if (aBatch[k] > 1u) paIdx += coord * strA;
                if (bBatch[k] > 1u) pbIdx += coord * strB;
                strA *= aBatch[k];
                strB *= bBatch[k];
            });
            const keel::Error err = keel::linalg::batch_mldivide(
                keel::ArrayRef<Elem>(aView.data() + paIdx * stepA, stepA), mA, nA, 1u,
                keel::ArrayRef<Elem>(bView.data() + pbIdx * stepB, stepB), nB, 1u,
                keel::MutArrayRef<Elem>(outPtr + p * stepOut, stepOut), scratch.allocator());
            if (!err.is_ok())
                throw Error("pagemldivide: A is singular or rank-deficient",
                            0, 0, "pagemldivide", "", "numkit:pagemldivide:singular");
        });
    };

    if (anyCx) solveTyped(coerce::viewComplex(a, scratch), coerce::viewComplex(b, scratch), out.dataMut<keel::c64>());
    else       solveTyped(coerce::viewDouble(a, scratch),  coerce::viewDouble(b, scratch),  out.dataMut<keel::f64>());
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value pagemldivide(const Value &a, const Value &transOrB, const Value &maybeB, keel::Allocator *mr)
{
    if (maybeB.isUnset())
        return pagemldivide(a, transOrB, mr);
    const TranspOp tx = parsePageTranspFlag(transOrB, "pagemldivide");
    if (tx == TranspOp::Transpose)
        return pagemldivide(pagetranspose(a, mr), maybeB, mr);
    if (tx == TranspOp::CTranspose)
        return pagemldivide(pagectranspose(a, mr), maybeB, mr);
    return pagemldivide(a, maybeB, mr);
}

Value pagemrdivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pagemrdivide", "A", 1);
    argcheck::requireFloat(b, "pagemrdivide", "B", 2);
    keel::usize pages = 0;
    checkPagePair(a, b, "pagemrdivide", pages);
    const keel::usize mA = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize nA = keel::as<keel::usize>(a.dims().dim(1));
    const keel::usize mB = keel::as<keel::usize>(b.dims().dim(0));
    const keel::usize nB = keel::as<keel::usize>(b.dims().dim(1));
    if (nA != nB)
        throw Error("pagemrdivide: column counts of A and B must match",
                    0, 0, "pagemrdivide", "", "numkit:pagemrdivide:badCols");

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    const bool any3d = a.dims().ndim() == 3 || b.dims().ndim() == 3;
    const bool anyCx = a.isComplex() || b.isComplex();
    const ValueType outT = anyCx ? ValueType::COMPLEX : ValueType::DOUBLE;
    auto out = makePageOutput(mA, mB, pages, any3d, outT, mr);
    const keel::usize pa = (a.dims().ndim() == 2) ? 1 : keel::as<keel::usize>(a.dims().dim(2));
    const keel::usize pb = (b.dims().ndim() == 2) ? 1 : keel::as<keel::usize>(b.dims().dim(2));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Error err = anyCx
        ? keel::linalg::batch_mrdivide(
            coerce::viewComplex(a, scratch), mA, nA, pa,
            coerce::viewComplex(b, scratch), mB, pb,
            keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), out.numel()),
            scratch.allocator())
        : keel::linalg::batch_mrdivide(
            coerce::viewDouble(a, scratch), mA, nA, pa,
            coerce::viewDouble(b, scratch), mB, pb,
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
            scratch.allocator());
    if (!err.is_ok()) {
        throw Error("pagemrdivide: B is singular or rank-deficient",
                    0, 0, "pagemrdivide", "", "numkit:pagemrdivide:singular");
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value pagelsqminnorm(const Value &a, const Value &b, const Value &tol, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pagelsqminnorm", "A", 1);
    argcheck::requireFloat(b, "pagelsqminnorm", "B", 2);
    keel::usize pages = 0;
    checkPagePair(a, b, "pagelsqminnorm", pages);
    const keel::usize mA = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize nA = keel::as<keel::usize>(a.dims().dim(1));
    const keel::usize mB = keel::as<keel::usize>(b.dims().dim(0));
    const keel::usize nB = keel::as<keel::usize>(b.dims().dim(1));
    const bool have_tol = !tol.isUnset();
    const keel::f64 tol_user = have_tol ? tol.toScalar() : 0.0;
    if (mA != mB)
        throw Error("pagelsqminnorm: row counts of A and B must match",
                    0, 0, "pagelsqminnorm", "", "numkit:pagelsqminnorm:badRows");
    if (a.dims().ndim() == 2 && b.dims().ndim() == 2)
        return detail::lsqminnorm_impl(a, b, have_tol, tol_user, mr);

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    auto out = Value::matrix3d(nA, nB, pages, ValueType::DOUBLE, mr);
    const keel::usize pa = (a.dims().ndim() == 2) ? 1 : keel::as<keel::usize>(a.dims().dim(2));
    const keel::usize pb = (b.dims().ndim() == 2) ? 1 : keel::as<keel::usize>(b.dims().dim(2));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(keel::linalg::batch_lsqminnorm(
        coerce::viewDouble(a, scratch), mA, nA, pa,
        coerce::viewDouble(b, scratch), nB, pb,
        have_tol, tol_user, wantSingle,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
        scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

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
    if (!a2.isUnset() && !a3.isUnset())
        return pagemtimes(x, parsePageTranspFlag(a1, "pagemtimes"), a2, parsePageTranspFlag(a3, "pagemtimes"), mr);
    throw Error("pagemtimes: expected 2 or 4 arguments",
                0, 0, "pagemtimes", "", "numkit:pagemtimes:nargin");
}

} // namespace numkit::linalg
