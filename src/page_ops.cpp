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

keel::Tuple<keel::usize, keel::usize, keel::usize>
pageShape(const Value &A, const char *who)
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

void checkPagePair(const Value &A, const Value &B, const char *who, keel::usize &pages)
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
    auto [m, n, pages] = pageShape(a, "pageinv");
    if (m != n)
        throw Error("pageinv: each page must be square",
                    0, 0, "pageinv", "", "numkit:pageinv:notSquare");
    const bool wantSingle = detail::isSingleFloat(a);
    if (a.dims().ndim() == 2)
        return inv(a, mr);
    auto out = makePageOutput(m, n, pages, true, ValueType::DOUBLE, mr);
    if (m == 0) return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> aRef = a.viewDouble(scratch);
    const keel::MutArrayRef<keel::f64> outRef(out.doubleDataMut(), out.numel());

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
        return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
#endif

    if (!keel::linalg::batch_inv(aRef, n, 0u, pages, outRef, scratch.allocator()))
        throw Error("pageinv: page is singular",
                    0, 0, "pageinv", "", "numkit:pageinv:singular");
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
            a.viewDouble(scratch), n, pages,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
            scratch.allocator());
        if (!err.is_ok()) {
            if (err.code == keel::ErrorCode::NotSupported)
                throw Error("pageeig: page has complex eigenvalues (deferred)",
                            0, 0, "pageeig", "", "numkit:pageeig:complex");
            throw Error("pageeig: QR iteration failed to converge",
                        0, 0, "pageeig", "", "numkit:pageeig:qrNoConverge");
        }
        if (!outs.empty()) outs[0] = numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
        a.viewDouble(scratch), n, pages,
        keel::MutArrayRef<keel::f64>(V.doubleDataMut(), V.numel()),
        keel::MutArrayRef<keel::f64>(D.doubleDataMut(), D.numel()),
        scratch.allocator());
    if (!err.is_ok()) {
        if (err.code == keel::ErrorCode::NotSupported)
            throw Error("pageeig: page has complex eigenvalues (deferred)",
                        0, 0, "pageeig", "", "numkit:pageeig:complex");
        throw Error("pageeig: QR iteration failed to converge",
                    0, 0, "pageeig", "", "numkit:pageeig:qrNoConverge");
    }
    outs[0] = numkit::narrowDoubleToSingleIf(V, wantSingle, mr);
    outs[1] = numkit::narrowDoubleToSingleIf(D, wantSingle, mr);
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
            a.viewDouble(scratch), m, n, pages,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
            scratch.allocator()));
        if (!outs.empty()) outs[0] = numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
        a.viewDouble(scratch), m, n, pages,
        keel::MutArrayRef<keel::f64>(U.doubleDataMut(), U.numel()),
        keel::MutArrayRef<keel::f64>(S.doubleDataMut(), S.numel()),
        keel::MutArrayRef<keel::f64>(V.doubleDataMut(), V.numel()),
        scratch.allocator()));
    outs[0] = numkit::narrowDoubleToSingleIf(U, wantSingle, mr);
    outs[1] = numkit::narrowDoubleToSingleIf(S, wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::narrowDoubleToSingleIf(V, wantSingle, mr);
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
        a.viewDouble(scratch), m, n, pages, tolVal, wantSingle,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
        scratch.allocator()));
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
            a.viewComplex(scratch), m, n, pages, p, isFro,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
            scratch.allocator())
        : keel::linalg::batch_pagenorm(
            a.viewDouble(scratch), m, n, pages, p, isFro,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
            scratch.allocator());
    if (!err.is_ok()) {
        throw Error("norm: matrix p-norms only support 1, 2, inf, 'fro'",
                    0, 0, "pagenorm", "", "numkit:pagenorm:badP");
    }
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value pagemldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pagemldivide", "A", 1);
    argcheck::requireFloat(b, "pagemldivide", "B", 2);
    keel::usize pages = 0;
    checkPagePair(a, b, "pagemldivide", pages);
    const keel::usize mA = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize nA = keel::as<keel::usize>(a.dims().dim(1));
    const keel::usize mB = keel::as<keel::usize>(b.dims().dim(0));
    const keel::usize nB = keel::as<keel::usize>(b.dims().dim(1));
    if (mA != mB)
        throw Error("pagemldivide: row counts of A and B must match",
                    0, 0, "pagemldivide", "", "numkit:pagemldivide:badRows");
    if (a.dims().ndim() == 2 && b.dims().ndim() == 2)
        return linsolve(a, b, Value(), mr);

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    const bool anyCx = a.isComplex() || b.isComplex();
    const ValueType outT = anyCx ? ValueType::COMPLEX : ValueType::DOUBLE;
    auto out = Value::matrix3d(nA, nB, pages, outT, mr);
    const keel::usize pa = (a.dims().ndim() == 2) ? 1 : keel::as<keel::usize>(a.dims().dim(2));
    const keel::usize pb = (b.dims().ndim() == 2) ? 1 : keel::as<keel::usize>(b.dims().dim(2));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Error err = anyCx
        ? keel::linalg::batch_mldivide(
            a.viewComplex(scratch), mA, nA, pa,
            b.viewComplex(scratch), nB, pb,
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), out.numel()),
            scratch.allocator())
        : keel::linalg::batch_mldivide(
            a.viewDouble(scratch), mA, nA, pa,
            b.viewDouble(scratch), nB, pb,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
            scratch.allocator());
    if (!err.is_ok()) {
        throw Error("pagemldivide: A is singular or rank-deficient",
                    0, 0, "pagemldivide", "", "numkit:pagemldivide:singular");
    }
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
            a.viewComplex(scratch), mA, nA, pa,
            b.viewComplex(scratch), mB, pb,
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), out.numel()),
            scratch.allocator())
        : keel::linalg::batch_mrdivide(
            a.viewDouble(scratch), mA, nA, pa,
            b.viewDouble(scratch), mB, pb,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
            scratch.allocator());
    if (!err.is_ok()) {
        throw Error("pagemrdivide: B is singular or rank-deficient",
                    0, 0, "pagemrdivide", "", "numkit:pagemrdivide:singular");
    }
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
        a.viewDouble(scratch), mA, nA, pa,
        b.viewDouble(scratch), nB, pb,
        have_tol, tol_user, wantSingle,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
        scratch.allocator()));
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
    if (!a2.isUnset() && !a3.isUnset()) {
        auto parseFlag = [](const Value &v) -> TranspOp {
            if (!v.isText())
                throw Error("pagemtimes: transpose flag must be a string",
                            0, 0, "pagemtimes", "", "numkit:pagemtimes:flagType");
            keel::String s = v.toString();
            s.to_ascii_lower_in_place();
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

} // namespace numkit::linalg
