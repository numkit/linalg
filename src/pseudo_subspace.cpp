// toolboxes/linalg/src/pseudo_subspace.cpp
//
// pinv / orth / null / subspace â€” implementations and engine adapters.
// All four are SVD-based; migrated alongside the SVD kernel.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <numkit/linalg/pseudo_subspace.hpp>
#include "linalg_detail.hpp"

#include <numkit/linalg/decompositions.hpp>   // svd_decompose / svd_values
// Compute-only TU: Value substrate + Error, no engine. The pinv/orth/null/
// subspace builtins (CallContext wrappers) live in pseudo_subspace_reg.cpp.
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>


namespace numkit::linalg {

namespace {

// Default tolerance for rank-cutoff: max(m,n) * eps(sigma_max).
keel::f64 defaultRankTol(keel::usize m, keel::usize n, keel::f64 sigma_max, bool isSingle = false)
{
    const keel::f64 eps = isSingle
        ? keel::as<keel::f64>(keel::Limits<keel::f32>::kEpsilon)
        : keel::Limits<keel::f64>::kEpsilon;
    return keel::as<keel::f64>(keel::max(m, n)) * sigma_max * eps;
}

} // anonymous namespace

Value pinv(const Value &A, keel::f64 tol, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "pinv");
    detail::require2DMatrix(A, "pinv", "A", "pagepinv");
    const bool wantSingle = (A.type() == ValueType::SINGLE);
    const Value Aw = detail::widenSingleToDouble(A, mr);
    auto [U, S, V] = svd_decompose(Aw, mr);
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> sigma(k, 0.0, scratch.allocator());
    const keel::usize Srows = keel::as<keel::usize>(S.dims().dim(0));
    keel::f64 sigma_max = 0.0;
    for (keel::usize i = 0; i < k; ++i) {
        sigma[i] = S.isComplex() ? keel::abs(S.complexData()[i + i * Srows])
                                 : S.doubleData()[i + i * Srows];
        sigma_max = keel::max(sigma_max, sigma[i]);
    }
    const keel::f64 cutoff = (tol < 0.0) ? defaultRankTol(m, n, sigma_max, wantSingle) : tol;

    if (Aw.isComplex() || U.isComplex() || V.isComplex()) {
        auto out = Value::complexMatrix(n, m, mr);
        (void)keel::linalg::pinv_from_svd(
            U.viewMatComplex(scratch), sigma.as_ref(), V.viewMatComplex(scratch),
            cutoff, {{out.complexDataMut(), n * m}, n, m}, scratch.allocator());
        return detail::narrowDoubleToSingleIf(detail::narrow_if_real(out, mr), wantSingle, mr);
    }

    auto out = Value::matrix(n, m, ValueType::DOUBLE, mr);
    (void)keel::linalg::pinv_from_svd(
        {{U.doubleData(), m * m}, m, m}, sigma.as_ref(),
        {{V.doubleData(), n * n}, n, n}, cutoff,
        {{out.doubleDataMut(), n * m}, n, m}, scratch.allocator());
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value orth(const Value &A, keel::f64 tol, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "orth");
    detail::require2DMatrix(A, "orth", "A", "pagesvd");
    const bool wantSingle = (A.type() == ValueType::SINGLE);
    const Value Aw = detail::widenSingleToDouble(A, mr);
    auto [U, S, V] = svd_decompose(Aw, mr);
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);

    const keel::f64 *S_data = S.doubleData();
    const keel::usize Srows = keel::as<keel::usize>(S.dims().dim(0));
    const keel::f64 sigma_max = (k > 0) ? S_data[0] : 0.0;
    const keel::f64 cutoff = (tol < 0.0) ? defaultRankTol(m, n, sigma_max, wantSingle) : tol;

    keel::i32 r = 0;
    for (keel::usize i = 0; i < k; ++i)
        if (S_data[i + i * Srows] > cutoff) ++r;

    auto out = Value::matrix(m, keel::as<keel::usize>(r), ValueType::DOUBLE, mr);
    if (r == 0) return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
    keel::f64 *Q = out.doubleDataMut();
    const keel::f64 *Udata = U.doubleData();
    const keel::usize Urows = keel::as<keel::usize>(U.dims().dim(0));
    for (keel::usize j = 0; j < keel::as<keel::usize>(r); ++j)
        for (keel::usize i = 0; i < m; ++i)
            Q[i + j * m] = Udata[i + j * Urows];
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value null_basis(const Value &A, keel::f64 tol, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "null");
    detail::require2DMatrix(A, "null");
    const bool wantSingle = (A.type() == ValueType::SINGLE);
    const Value Aw = detail::widenSingleToDouble(A, mr);
    auto [U, S, V] = svd_decompose(Aw, mr);
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);

    const keel::f64 *S_data = S.doubleData();
    const keel::usize Srows = keel::as<keel::usize>(S.dims().dim(0));
    const keel::f64 sigma_max = (k > 0) ? S_data[0] : 0.0;
    const keel::f64 cutoff = (tol < 0.0) ? defaultRankTol(m, n, sigma_max, wantSingle) : tol;

    keel::i32 r = 0;
    for (keel::usize i = 0; i < k; ++i)
        if (S_data[i + i * Srows] > cutoff) ++r;

    const keel::usize null_dim = n - keel::as<keel::usize>(r);
    auto out = Value::matrix(n, null_dim, ValueType::DOUBLE, mr);
    if (null_dim == 0) return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
    keel::f64 *N = out.doubleDataMut();
    const keel::f64 *Vdata = V.doubleData();
    const keel::usize Vrows = keel::as<keel::usize>(V.dims().dim(0));
    for (keel::usize j = 0; j < null_dim; ++j) {
        const keel::usize src = keel::as<keel::usize>(r) + j;
        for (keel::usize i = 0; i < n; ++i)
            N[i + j * n] = Vdata[i + src * Vrows];
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value subspace(const Value &A, const Value &B, keel::Allocator *mr)
{
    detail::requireDoubleInput(A, "subspace", "A", 1);
    detail::requireDoubleInput(B, "subspace", "B", 2);
    if (A.dims().ndim() != 2 || B.dims().ndim() != 2)
        throw Error("subspace: inputs must be 2D matrices",
                    0, 0, "subspace", "", "numkit:subspace:notMatrix");
    const keel::usize mA = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize mB = keel::as<keel::usize>(B.dims().dim(0));
    if (mA != mB)
        throw Error("subspace: inputs must have the same number of rows",
                    0, 0, "subspace", "", "numkit:subspace:dimMismatch");

    const bool wantSingle = (A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE);
    auto Qa = detail::widenSingleToDouble(orth(A, -1.0, mr), mr);
    auto Qb = detail::widenSingleToDouble(orth(B, -1.0, mr), mr);
    const keel::usize na = keel::as<keel::usize>(Qa.dims().dim(1));
    const keel::usize nb = keel::as<keel::usize>(Qb.dims().dim(1));
    if (na == 0 || nb == 0) return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);

    // M = Qa' * Qb (na x nb) via BLAS GEMM.
    auto Mout = Value::matrix(na, nb, ValueType::DOUBLE, mr);
    if (mA > 0) {
        keel::linalg::blas::gemm(
            keel::linalg::MatrixTranspose::Trans,
            keel::linalg::MatrixTranspose::NoTrans,
            na, nb, mA, 1.0,
            Qa.doubleData(), mA,
            Qb.doubleData(), mB,
            0.0, Mout.doubleDataMut(), na);
    }

    // SVD of M -- singular values are cosines of principal angles.
    auto s = svd_values(Mout, mr);
    const keel::usize k = s.numel();
    if (k == 0) return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
    const keel::f64 *sd = s.doubleData();
    keel::f64 smin = sd[0];
    for (keel::usize i = 1; i < k; ++i)
        if (sd[i] < smin) smin = sd[i];
    if (smin > 1.0) smin = 1.0;
    if (smin < 0.0) smin = 0.0;
    return detail::narrowDoubleToSingleIf(Value::scalar(keel::acos(smin), mr), wantSingle, mr);
}

// â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
// Engine adapters â€” registered in LinalgLibrary::install
// â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

} // namespace numkit::linalg
