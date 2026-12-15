// Matrix decompositions and factor updates:
// chol, lu, qr, svd, cholupdate, qrupdate, qrinsert, qrdelete.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/thread_pool.h>
#include <keel/tuple.h>
#include <numkit/linalg.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/tensor_ops.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace {

template <typename T>
Value buildDiagRect(const typename keel::linalg::ScalarTraits<T>::RealType *sigma,
                    keel::usize k, keel::usize rows, keel::usize cols,
                    keel::Allocator *mr)
{
    using R = typename keel::linalg::ScalarTraits<T>::RealType;
    Value S = createMatrixTyped<R>(rows, cols, mr);
    R *sd = S.dataMut<R>();
    for (keel::usize i = 0u; i < k; ++i) {
        sd[i + i * rows] = sigma[i];
    }
    return S;
}

template <typename T>
keel::Tuple<Value, Value, Value>
lu_decompose_impl(const Value &A, keel::i32 permMode, keel::Allocator *mr)
{
    // permMode: 0 = matrix P (m x m), 1 = vector p (1 x m double), 2 = apply P^T to L (no P allocated)
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize k = keel::min(m, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<T> LU(m * n, scratch.allocator());
    keel::Array<keel::i32> piv(keel::max<keel::usize>(k, 1u), scratch.allocator());
    const T *src = A.data<T>();
    keel::copy(src, src + m * n, LU.begin());
    const keel::MutMatRef<T> luRef({LU.data(), m * n}, m, n);
    const keel::MutArrayRef<keel::i32> pivRef(piv.data(), piv.size());
    if (m >= n) {
        if (!keel::linalg::lu_factor(luRef, pivRef).is_ok()) {
            keel::copy(src, src + m * n, LU.begin());
            keel::discard(keel::linalg::lu_factor_general(luRef, pivRef));
        }
    } else {
        keel::discard(keel::linalg::lu_factor_general(luRef, pivRef));
    }

    Value Lout = createMatrixTyped<T>(m, k, mr);
    Value Uout = createMatrixTyped<T>(k, n, mr);
    T *Lptr = Lout.dataMut<T>();
    T *Uptr = Uout.dataMut<T>();

    for (keel::usize j = 0u; j < n; ++j) {
        const keel::usize iMax = keel::min(j + 1u, k);
        keel::copy_n(LU.data() + j * m, iMax, Uptr + j * k);
    }

    keel::Array<keel::usize> perm(m, scratch.allocator());
    for (keel::usize i = 0u; i < m; ++i) perm[i] = i;
    for (keel::usize j = 0u; j < k; ++j) {
        const keel::usize pj = keel::as<keel::usize>(piv[j]);
        if (pj < m) keel::swap(perm[j], perm[pj]);
    }

    if (permMode == 2) {
        // Apply P^T directly onto L in O(m * k), bypassing O(m^2) P allocation and O(m^3) GEMM.
        for (keel::usize j = 0u; j < k; ++j) {
            T *dstCol = Lptr + j * m;
            const T *srcCol = LU.data() + j * m;
            dstCol[perm[j]] = T(1);
            for (keel::usize i = j + 1u; i < m; ++i) {
                dstCol[perm[i]] = srcCol[i];
            }
        }
        return keel::make_tuple(numkit::coerce::narrowComplex(Lout, mr),
                                numkit::coerce::narrowComplex(Uout, mr),
                                Value());
    }

    for (keel::usize j = 0u; j < k; ++j) {
        T *dstCol = Lptr + j * m;
        dstCol[j] = T(1);
        if (j + 1u < m) {
            keel::copy_n(LU.data() + j * m + j + 1u, m - j - 1u, dstCol + j + 1u);
        }
    }

    if (permMode == 1) {
        Value pVec = Value::matrixUninit(1u, m, ValueType::DOUBLE, mr);
        keel::f64 *pd = pVec.dataMut<keel::f64>();
        for (keel::usize i = 0u; i < m; ++i) {
            pd[i] = keel::as<keel::f64>(perm[i] + 1u);
        }
        return keel::make_tuple(numkit::coerce::narrowComplex(Lout, mr),
                                numkit::coerce::narrowComplex(Uout, mr),
                                keel::move(pVec));
    }

    using PReal = typename keel::linalg::ScalarTraits<T>::RealType;
    Value Pout = createMatrixTyped<PReal>(m, m, mr);
    PReal *Pptr = Pout.dataMut<PReal>();
    for (keel::usize i = 0u; i < m; ++i) {
        Pptr[i + perm[i] * m] = PReal(1);
    }
    return keel::make_tuple(numkit::coerce::narrowComplex(Lout, mr),
                            numkit::coerce::narrowComplex(Uout, mr),
                            keel::move(Pout));
}

template <typename T>
Value lu_combined_impl(const Value &A, keel::Allocator *mr)
{
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize k = keel::min(m, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> piv(keel::max<keel::usize>(k, 1u), scratch.allocator());
    Value out = createMatrixUninitTyped<T>(m, n, mr);
    T *LU = out.dataMut<T>();
    const T *src = A.data<T>();
    keel::copy(src, src + m * n, LU);
    const keel::MutMatRef<T> luRef({LU, m * n}, m, n);
    const keel::MutArrayRef<keel::i32> pivRef(piv.data(), piv.size());
    if (m >= n) {
        if (!keel::linalg::lu_factor(luRef, pivRef).is_ok()) {
            keel::copy(src, src + m * n, LU);
            keel::discard(keel::linalg::lu_factor_general(luRef, pivRef));
        }
    } else {
        keel::discard(keel::linalg::lu_factor_general(luRef, pivRef));
    }
    return numkit::coerce::narrowComplex(out, mr);
}

template <typename T>
keel::Tuple<Value, Value> qr_decompose_typed(const Value &A, keel::usize m, keel::usize n,
                                             keel::Allocator *mr)
{
    auto Q = createMatrixTyped<T>(m, m, mr);
    auto R = createMatrixTyped<T>(m, n, mr);
    keel::discard(keel::linalg::qr_householder(
        keel::MatRef<T>({A.data<T>(), m * n}, m, n),
        keel::MutMatRef<T>({Q.dataMut<T>(), m * m}, m, m),
        keel::MutMatRef<T>({R.dataMut<T>(), m * n}, m, n),
        mr));
    return keel::make_tuple(numkit::coerce::narrowComplex(Q, mr), numkit::coerce::narrowComplex(R, mr));
}

template <typename T>
Value qr_R_only_typed(const Value &A, keel::usize m, keel::usize n, keel::Allocator *mr)
{
    auto R = createMatrixTyped<T>(m, n, mr);
    keel::discard(keel::linalg::qr_householder(
        keel::MatRef<T>({A.data<T>(), m * n}, m, n),
        keel::MutMatRef<T>{},
        keel::MutMatRef<T>({R.dataMut<T>(), m * n}, m, n),
        mr));
    return numkit::coerce::narrowComplex(R, mr);
}

template <typename T>
keel::Tuple<Value, Value> qr_pivoted_typed(const Value &A, keel::usize m, keel::usize n,
                                           keel::Array<keel::usize> &perm, keel::Allocator *mr)
{
    auto Q = createMatrixTyped<T>(m, m, mr);
    auto R = createMatrixTyped<T>(m, n, mr);
    keel::discard(keel::linalg::qr_pivoted(
        keel::MatRef<T>({A.data<T>(), m * n}, m, n),
        keel::MutMatRef<T>({Q.dataMut<T>(), m * m}, m, m),
        keel::MutMatRef<T>({R.dataMut<T>(), m * n}, m, n),
        keel::MutArrayRef<keel::usize>(perm.data(), n),
        mr));
    return keel::make_tuple(numkit::coerce::narrowComplex(Q, mr), numkit::coerce::narrowComplex(R, mr));
}

template <typename T>
keel::Tuple<Value, Value, Value>
svd_decompose_typed(const Value &A, keel::usize m, keel::usize n, keel::linalg::SvdJob job,
                    keel::Allocator *mr)
{
    using R = typename keel::linalg::ScalarTraits<T>::RealType;
    const keel::usize k = keel::min(m, n);
    const keel::usize uc = (job == keel::linalg::SvdJob::Thin) ? k : m;
    const keel::usize vc = (job == keel::linalg::SvdJob::Thin) ? k : n;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto aWork = scratch.alloc_slice<T>(m * n);
    keel::copy_n(A.data<T>(), m * n, aWork.data());
    keel::Array<R> sigma(k, R(0), scratch.allocator());

    Value Uout = createMatrixUninitTyped<T>(m, uc, mr);
    Value Vout = createMatrixUninitTyped<T>(n, vc, mr);
    keel::discard(keel::linalg::lapack::svd<T>(
        job, m, n, aWork.data(), m, sigma.data(),
        Uout.dataMut<T>(), m, Vout.dataMut<T>(), n, scratch.allocator()));

    Value Sout = (job == keel::linalg::SvdJob::Thin)
        ? buildDiagRect<T>(sigma.data(), k, k, k, mr)
        : buildDiagRect<T>(sigma.data(), k, m, n, mr);
    return keel::make_tuple(numkit::coerce::narrowComplex(Uout, mr),
                            keel::move(Sout),
                            numkit::coerce::narrowComplex(Vout, mr));
}

template <typename T>
Value svd_values_typed(const Value &A, keel::usize m, keel::usize n, keel::Allocator *mr)
{
    using R = typename keel::linalg::ScalarTraits<T>::RealType;
    const keel::usize k = keel::min(m, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto aWork = scratch.alloc_slice<T>(m * n);
    keel::copy_n(A.data<T>(), m * n, aWork.data());

    Value sout = createMatrixUninitTyped<R>(k, 1u, mr);
    keel::discard(keel::linalg::lapack::svd<T>(
        keel::linalg::SvdJob::None, m, n, aWork.data(), m,
        sout.dataMut<R>(), nullptr, m, nullptr, n, scratch.allocator()));
    return sout;
}

template <typename T>
void chol_typed(const Value &a, keel::usize n, bool lower, keel::MutArrayRef<Value> outs,
                keel::Allocator *mr)
{
    const T *src = a.data<T>();
    Value R = createMatrixUninitTyped<T>(n, n, mr);
    T *dst = R.dataMut<T>();

    if constexpr (keel::IsSame<T, keel::c32> || keel::IsSame<T, keel::c64>) {
        using RealT = typename keel::linalg::ScalarTraits<T>::RealType;
        const RealT imagTol = keel::IsSame<T, keel::c32> ? RealT(1e-5) : RealT(1e-11);
        for (keel::usize col = 0u; col < n; ++col) {
            if (keel::abs(src[col + col * n].imag()) > imagTol) {
                if (outs.size() < 2u)
                    throw Error("chol: matrix is not positive-definite",
                                0, 0, "chol", "", "numkit:chol:notPosDef");
                const keel::usize k = col;
                Value sub = (k > 0u) ? createMatrixTyped<T>(k, k, mr) : createMatrixTyped<T>(0u, 0u, mr);
                for (keel::usize c = 0u; c < k; ++c) {
                    if (lower) {
                        keel::copy_n(src + c + c * n, k - c, sub.dataMut<T>() + c + c * k);
                    } else {
                        keel::copy_n(src + c * n, c + 1u, sub.dataMut<T>() + c * k);
                    }
                }
                outs[0] = numkit::coerce::narrowComplex(sub, mr);
                outs[1] = Value::scalar(keel::as<keel::f64>(col + 1u), mr);
                return;
            }
        }
    }

    auto fillCol = [&](keel::usize col) noexcept {
        if (lower) {
            if (col > 0u) keel::mem_set(dst + col * n, 0, col * sizeof(T));
            keel::mem_copy(dst + col + col * n, src + col + col * n, (n - col) * sizeof(T));
        } else {
            keel::mem_copy(dst + col * n, src + col * n, (col + 1u) * sizeof(T));
            if (col + 1u < n) keel::mem_set(dst + col + 1u + col * n, 0, (n - col - 1u) * sizeof(T));
        }
    };
    if (n >= 192u) {
        keel::Atomic<keel::usize> nextCol{0u};
        keel::parallel_team(0u, [&](keel::u32, keel::u32, keel::TeamBarrier &) noexcept {
            for (;;) {
                const keel::usize cb = nextCol.fetch_add(16u, keel::MemoryOrder::Relaxed);
                if (cb >= n) break;
                const keel::usize ce = keel::min(cb + 16u, n);
                for (keel::usize col = cb; col < ce; ++col) fillCol(col);
            }
        });
    } else {
        for (keel::usize col = 0u; col < n; ++col) fillCol(col);
    }

    const keel::linalg::MatrixUplo uplo =
        lower ? keel::linalg::MatrixUplo::Lower : keel::linalg::MatrixUplo::Upper;
    const keel::usize fail = keel::linalg::lapack::cholesky_factor<T>(uplo, n, dst, n);
    if (fail != 0u) {
        if (outs.size() < 2u)
            throw Error("chol: matrix is not positive-definite",
                        0, 0, "chol", "", "numkit:chol:notPosDef");
        const keel::usize k = fail - 1u;
        Value sub = (k > 0u) ? sliceBlock(R, k, k, mr) : createMatrixTyped<T>(0u, 0u, mr);
        outs[0] = numkit::coerce::narrowComplex(sub, mr);
        outs[1] = Value::scalar(keel::as<keel::f64>(fail), mr);
        return;
    }
    if (!outs.empty()) outs[0] = numkit::coerce::narrowComplex(R, mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
}

} // anonymous namespace

namespace detail {

keel::Tuple<Value, Value, Value>
lu_decompose_mode(const Value &A, keel::i32 permMode, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "lu", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("lu: input must be a 2D matrix",
                    0, 0, "lu", "", "numkit:lu:notMatrix");

    const ValueType t = A.type();
    if (t == ValueType::COMPLEX_SINGLE) return lu_decompose_impl<keel::c32>(A, permMode, mr);
    if (t == ValueType::SINGLE)         return lu_decompose_impl<keel::f32>(A, permMode, mr);
    if (t == ValueType::COMPLEX)        return lu_decompose_impl<keel::c64>(A, permMode, mr);
    if (t == ValueType::DOUBLE)         return lu_decompose_impl<keel::f64>(A, permMode, mr);

    const Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    return Aw.isComplex()
        ? lu_decompose_impl<keel::c64>(Aw, permMode, mr)
        : lu_decompose_impl<keel::f64>(Aw, permMode, mr);
}

keel::Tuple<Value, Value, Value>
lu_decompose(const Value &A, keel::Allocator *mr)
{
    return lu_decompose_mode(A, 0, mr);
}

Value lu_combined(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "lu", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("lu: input must be a 2D matrix",
                    0, 0, "lu", "", "numkit:lu:notMatrix");

    const ValueType t = A.type();
    if (t == ValueType::COMPLEX_SINGLE) return lu_combined_impl<keel::c32>(A, mr);
    if (t == ValueType::SINGLE)         return lu_combined_impl<keel::f32>(A, mr);
    if (t == ValueType::COMPLEX)        return lu_combined_impl<keel::c64>(A, mr);
    if (t == ValueType::DOUBLE)         return lu_combined_impl<keel::f64>(A, mr);

    const Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    return Aw.isComplex() ? lu_combined_impl<keel::c64>(Aw, mr) : lu_combined_impl<keel::f64>(Aw, mr);
}

keel::Tuple<Value, Value>
qr_decompose(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "qr", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("qr: input must be a 2D matrix",
                    0, 0, "qr", "", "numkit:qr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0) {
        auto vt = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
        return keel::make_tuple(createEye(m, vt, mr), Value::matrix(m, 0, vt, mr));
    }
    const ValueType t = A.type();
    if (t == ValueType::COMPLEX_SINGLE) return qr_decompose_typed<keel::c32>(A, m, n, mr);
    if (t == ValueType::SINGLE)         return qr_decompose_typed<keel::f32>(A, m, n, mr);
    if (t == ValueType::COMPLEX)        return qr_decompose_typed<keel::c64>(A, m, n, mr);
    if (t == ValueType::DOUBLE)         return qr_decompose_typed<keel::f64>(A, m, n, mr);

    const Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    return Aw.isComplex()
        ? qr_decompose_typed<keel::c64>(Aw, m, n, mr)
        : qr_decompose_typed<keel::f64>(Aw, m, n, mr);
}

Value qr_R_only(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "qr", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("qr: input must be a 2D matrix",
                    0, 0, "qr", "", "numkit:qr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0)
        return Value::matrix(m, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    const ValueType t = A.type();
    if (t == ValueType::COMPLEX_SINGLE) return qr_R_only_typed<keel::c32>(A, m, n, mr);
    if (t == ValueType::SINGLE)         return qr_R_only_typed<keel::f32>(A, m, n, mr);
    if (t == ValueType::COMPLEX)        return qr_R_only_typed<keel::c64>(A, m, n, mr);
    if (t == ValueType::DOUBLE)         return qr_R_only_typed<keel::f64>(A, m, n, mr);

    const Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    return Aw.isComplex()
        ? qr_R_only_typed<keel::c64>(Aw, m, n, mr)
        : qr_R_only_typed<keel::f64>(Aw, m, n, mr);
}

keel::Tuple<Value, Value>
qr_pivoted(const Value &A, keel::Array<keel::usize> &perm,
           keel::Allocator *mr)
{
    argcheck::requireFloat(A, "qr", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("qr: input must be a 2D matrix",
                    0, 0, "qr", "", "numkit:qr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);
    perm.assign(n, 0);
    if (n == 0) {
        auto vt = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
        return keel::make_tuple(createEye(m, vt, mr), Value::matrix(m, 0, vt, mr));
    }
    const ValueType t = A.type();
    if (t == ValueType::COMPLEX_SINGLE) return qr_pivoted_typed<keel::c32>(A, m, n, perm, mr);
    if (t == ValueType::SINGLE)         return qr_pivoted_typed<keel::f32>(A, m, n, perm, mr);
    if (t == ValueType::COMPLEX)        return qr_pivoted_typed<keel::c64>(A, m, n, perm, mr);
    if (t == ValueType::DOUBLE)         return qr_pivoted_typed<keel::f64>(A, m, n, perm, mr);

    const Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    return Aw.isComplex()
        ? qr_pivoted_typed<keel::c64>(Aw, m, n, perm, mr)
        : qr_pivoted_typed<keel::f64>(Aw, m, n, perm, mr);
}

keel::Tuple<Value, Value, Value>
svd_decompose_job(const Value &A, keel::linalg::SvdJob job, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "svd", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("svd: input must be a 2D matrix",
                    0, 0, "svd", "", "numkit:svd:notMatrix");
    const keel::usize m_in = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n_in = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);

    if (m_in == 0 || n_in == 0) {
        const ValueType vt = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
        const keel::usize k = keel::min(m_in, n_in);
        const keel::usize uc = (job == keel::linalg::SvdJob::Thin) ? k : m_in;
        const keel::usize vc = (job == keel::linalg::SvdJob::Thin) ? k : n_in;
        return keel::make_tuple(
            Value::matrix(m_in, uc, vt, mr),
            Value::matrix(uc, vc, vt, mr),
            Value::matrix(n_in, vc, vt, mr));
    }

    const ValueType t = A.type();
    if (t == ValueType::COMPLEX_SINGLE) return svd_decompose_typed<keel::c32>(A, m_in, n_in, job, mr);
    if (t == ValueType::SINGLE)         return svd_decompose_typed<keel::f32>(A, m_in, n_in, job, mr);
    if (t == ValueType::COMPLEX)        return svd_decompose_typed<keel::c64>(A, m_in, n_in, job, mr);
    if (t == ValueType::DOUBLE)         return svd_decompose_typed<keel::f64>(A, m_in, n_in, job, mr);

    const Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    return Aw.isComplex()
        ? svd_decompose_typed<keel::c64>(Aw, m_in, n_in, job, mr)
        : svd_decompose_typed<keel::f64>(Aw, m_in, n_in, job, mr);
}

keel::Tuple<Value, Value, Value>
svd_decompose(const Value &A, keel::Allocator *mr)
{
    return svd_decompose_job(A, keel::linalg::SvdJob::All, mr);
}

Value svd_values(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "svd", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("svd: input must be a 2D matrix",
                    0, 0, "svd", "", "numkit:svd:notMatrix");
    const keel::usize m_in = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n_in = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);
    if (m_in == 0 || n_in == 0)
        return Value::matrix(0u, 1u, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    const ValueType t = A.type();
    if (t == ValueType::COMPLEX_SINGLE) return svd_values_typed<keel::c32>(A, m_in, n_in, mr);
    if (t == ValueType::SINGLE)         return svd_values_typed<keel::f32>(A, m_in, n_in, mr);
    if (t == ValueType::COMPLEX)        return svd_values_typed<keel::c64>(A, m_in, n_in, mr);
    if (t == ValueType::DOUBLE)         return svd_values_typed<keel::f64>(A, m_in, n_in, mr);

    const Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    return Aw.isComplex()
        ? svd_values_typed<keel::c64>(Aw, m_in, n_in, mr)
        : svd_values_typed<keel::f64>(Aw, m_in, n_in, mr);
}

} // namespace detail

// ── Cholesky ─────────────────────────────────────────────────────────────────

void chol(const Value &a, const Value &opt1, const Value &opt2,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "chol", "A", 1);

    bool lower = false;
    bool vectorP = false;
    auto parseOpt = [&](const Value &o) {
        if (o.isUnset()) return;
        if (!o.isText())
            throw Error("chol: option must be 'lower', 'upper', 'vector', or 'matrix'",
                        0, 0, "chol", "", "numkit:chol:BadOpt");
        keel::String s = o.toString();
        s.to_ascii_lower_in_place();
        if      (s == "lower")  lower = true;
        else if (s == "upper")  lower = false;
        else if (s == "vector") vectorP = true;
        else if (s == "matrix") vectorP = false;
        else
            throw Error(keel::format("chol: unknown option '{}'", o.toString()),
                        0, 0, "chol", "", "numkit:chol:BadOpt");
    };
    parseOpt(opt1);
    parseOpt(opt2);

    if (a.dims().ndim() != 2)
        throw Error("chol: input must be a 2D matrix",
                    0, 0, "chol", "", "numkit:chol:notMatrix");
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    if (m != n)
        throw Error("chol: matrix must be square",
                    0, 0, "chol", "", "numkit:chol:notSquare");

    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, a.type(), mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(vectorP ? 1u : 0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    if (a.isSparse()) {
        keel::usize failPos = 0u;
        Value R, P;
        if (outs.size() >= 3u) {
            numkit::sparseCholOrd(a, lower, vectorP, failPos, R, P, mr);
            if (failPos != 0u) {
                outs[0] = keel::move(R);
                outs[1] = Value::scalar(keel::as<keel::f64>(failPos), mr);
                outs[2] = keel::move(P);
                return;
            }
            outs[0] = keel::move(R);
            outs[1] = Value::scalar(0.0, mr);
            outs[2] = keel::move(P);
            return;
        }
        R = numkit::sparseChol(a, lower, failPos, mr);
        if (failPos != 0u) {
            if (outs.size() < 2u)
                throw Error("chol: matrix is not positive-definite", 0, 0, "chol", "", "numkit:chol:notPosDef");
            outs[0] = R;
            outs[1] = Value::scalar(keel::as<keel::f64>(failPos), mr);
            return;
        }
        if (!outs.empty()) outs[0] = keel::move(R);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        return;
    }

    argcheck::checkNargout(outs.size(), 2u, "chol");

    const ValueType t = a.type();
    if (t == ValueType::COMPLEX_SINGLE) { chol_typed<keel::c32>(a, n, lower, outs, mr); return; }
    if (t == ValueType::SINGLE)         { chol_typed<keel::f32>(a, n, lower, outs, mr); return; }
    if (t == ValueType::COMPLEX)        { chol_typed<keel::c64>(a, n, lower, outs, mr); return; }
    if (t == ValueType::DOUBLE)         { chol_typed<keel::f64>(a, n, lower, outs, mr); return; }

    const Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    if (Aw.isComplex()) chol_typed<keel::c64>(Aw, n, lower, outs, mr);
    else                chol_typed<keel::f64>(Aw, n, lower, outs, mr);
}

// ── LU ───────────────────────────────────────────────────────────────────────

void lu(const Value &a, const Value &opt,
        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool vectorP = false;
    if (!opt.isUnset()) {
        if (!opt.isText())
            throw Error("lu: second argument must be the flag 'vector'",
                        0, 0, "lu", "", "numkit:lu:badArg");
        keel::String s = opt.toString();
        s.to_ascii_lower_in_place();
        if      (s == "vector") vectorP = true;
        else if (s == "matrix") vectorP = false;
        else
            throw Error(keel::format("lu: unknown option '{}'", s),
                        0, 0, "lu", "", "numkit:lu:badOption");
    }

    if (a.isSparse()) {
        if (outs.size() >= 2u) {
            Value pOut, qOut, dOut;
            numkit::sparseLu(a, outs.size(), outs[0], outs[1], pOut, qOut, vectorP, mr,
                             outs.size() >= 5u ? &dOut : nullptr);
            if (outs.size() >= 3u) outs[2] = keel::move(pOut);
            if (outs.size() >= 4u) outs[3] = keel::move(qOut);
            if (outs.size() >= 5u) outs[4] = keel::move(dOut);
        } else if (!outs.empty()) {
            outs[0] = detail::lu_combined(toFull(a, mr), mr);
        }
        return;
    }

    argcheck::checkNargout(outs.size(), 3u, "lu");
    if (outs.size() >= 2u) {
        const keel::i32 permMode = (outs.size() == 2u) ? 2 : (vectorP ? 1 : 0);
        auto [L, U, P] = detail::lu_decompose_mode(a, permMode, mr);
        outs[0] = keel::move(L);
        outs[1] = keel::move(U);
        if (outs.size() >= 3u)
            outs[2] = keel::move(P);
    } else if (!outs.empty()) {
        outs[0] = detail::lu_combined(a, mr);
    }
}

// ── QR ───────────────────────────────────────────────────────────────────────

void qr(const Value &a, const Value &opt1, const Value &opt2,
        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool econ = false;
    bool vectorP = false;
    bool hasExplicitPerm = false;
    auto parseOpt = [&](const Value &o) {
        if (o.isUnset()) return;
        if (o.isText()) {
            keel::String s = o.toString();
            s.to_ascii_lower_in_place();
            if      (s == "econ")   econ = true;
            else if (s == "vector") { vectorP = true; hasExplicitPerm = true; }
            else if (s == "matrix") { vectorP = false; hasExplicitPerm = true; }
            else throw Error(keel::format("qr: unknown option '{}'", s),
                             0, 0, "qr", "", "numkit:qr:option");
        } else if (o.numel() == 1 && o.toScalar() == 0.0) {
            econ = true;
        } else {
            throw Error("qr: invalid option argument",
                        0, 0, "qr", "", "numkit:qr:option");
        }
    };
    parseOpt(opt1);
    parseOpt(opt2);

    if (a.isSparse()) {
        Value qOut, rOut, eOut;
        numkit::sparseQr(a, outs.size(), qOut, rOut, eOut, vectorP, econ, mr);
        if (outs.size() >= 3u) {
            outs[0] = keel::move(qOut);
            outs[1] = keel::move(rOut);
            outs[2] = keel::move(eOut);
        } else if (outs.size() >= 2u) {
            outs[0] = keel::move(qOut);
            outs[1] = keel::move(rOut);
        } else if (!outs.empty()) {
            outs[0] = keel::move(qOut);
        }
        return;
    }

    const keel::usize m = a.dims().rows(), n = a.dims().cols();
    if (outs.size() >= 3u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> perm(scratch.allocator());
        auto [Q, R] = detail::qr_pivoted(a, perm, mr);
        if (econ) {
            const keel::usize k = keel::min(m, n);
            Q = sliceCols(Q, 0u, k, mr);
            R = sliceBlock(R, k, n, mr);
            if (!hasExplicitPerm) vectorP = true;
        }
        outs[0] = keel::move(Q);
        outs[1] = keel::move(R);
        outs[2] = fromPerm0(perm.as_ref(), !vectorP, detail::isSingleFloat(a), mr);
        return;
    }

    if (a.isSparse()) {
        if (outs.size() >= 2u) {
            Value pOut, qOut;
            numkit::sparseLu(a, outs.size(), outs[0], outs[1], pOut, qOut, vectorP, mr);
            if (outs.size() >= 3u) outs[2] = keel::move(pOut);
            if (outs.size() >= 4u) outs[3] = keel::move(qOut);
        } else if (!outs.empty()) {
            outs[0] = detail::lu_combined(toFull(a, mr), mr);
        }
        return;
    }

    if (outs.size() >= 2u) {
        auto [Q, R] = detail::qr_decompose(a, mr);
        if (econ) {
            const keel::usize k = keel::min(m, n);
            Q = sliceCols(Q, 0u, k, mr);
            R = sliceBlock(R, k, n, mr);
        }
        outs[0] = keel::move(Q);
        outs[1] = keel::move(R);
        return;
    }

    if (!outs.empty()) {
        Value R = detail::qr_R_only(a, mr);
        if (econ) R = sliceBlock(R, keel::min(m, n), n, mr);
        outs[0] = keel::move(R);
    }
}

// ── SVD ──────────────────────────────────────────────────────────────────────

void svd(const Value &a, const Value &opt1, const Value &opt2,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool econ = false;
    bool vectorS = false;
    auto parseOpt = [&](const Value &opt) {
        if (opt.isUnset()) return;
        if (opt.isText()) {
            keel::String s = opt.toString();
            s.to_ascii_lower_in_place();
            if      (s == "econ")   econ = true;
            else if (s == "vector") vectorS = true;
            else if (s == "matrix") vectorS = false;
            else throw Error(keel::format("svd: unknown option '{}'", s),
                             0, 0, "svd", "", "numkit:svd:badOption");
        } else if (opt.isScalar() && opt.toScalar() == 0.0) {
            econ = true;
        } else {
            throw Error("svd: invalid option argument",
                        0, 0, "svd", "", "numkit:svd:badArg");
        }
    };
    parseOpt(opt1);
    parseOpt(opt2);

    if (outs.size() >= 2u) {
        const keel::linalg::SvdJob job = econ ? keel::linalg::SvdJob::Thin : keel::linalg::SvdJob::All;
        auto [U, S, V] = detail::svd_decompose_job(a, job, mr);
        if (vectorS) {
            const ValueType sType = detail::isSingleFloat(a) ? ValueType::SINGLE : ValueType::DOUBLE;
            S = (S.dims().rows() == 0u || S.dims().cols() == 0u)
                ? Value::matrix(0u, 1u, sType, mr)
                : diag(S, Value(), mr);
        }
        outs[0] = keel::move(U);
        outs[1] = keel::move(S);
        if (outs.size() >= 3u) outs[2] = keel::move(V);
    } else if (!outs.empty()) {
        if (a.numel() == 0u) {
            const ValueType sType = detail::isSingleFloat(a) ? ValueType::SINGLE : ValueType::DOUBLE;
            outs[0] = Value::matrix(0u, 1u, sType, mr);
        } else {
            outs[0] = detail::svd_values(a, mr);
        }
    }
}

} // namespace numkit::linalg
