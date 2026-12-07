// SVD-based pseudoinverse and subspace queries: pinv, orth, null, subspace.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::linalg {

namespace {

keel::f64 defaultRankTol(keel::usize m, keel::usize n, keel::f64 sigma_max, bool isSingle = false)
{
    const keel::f64 u = isSingle
        ? keel::as<keel::f64>(keel::ulp(keel::as<keel::f32>(sigma_max)))
        : keel::ulp(sigma_max);
    return keel::as<keel::f64>(keel::max(m, n)) * u;
}

} // anonymous namespace

namespace detail {

Value pinv_impl(const Value &a, keel::f64 tol, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pinv", "A", 1);
    detail::require2DMatrix(a, "pinv", "A", "pagepinv");
    const bool wantSingle = (a.type() == ValueType::SINGLE);
    const Value Aw = detail::widenSingleToDouble(a, mr);
    auto [U, S, V] = detail::svd_decompose(Aw, mr);
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> sigma(k, 0.0, scratch.allocator());
    const keel::f64 sigma_max = S.isComplex()
        ? keel::linalg::extract_sv_diag(S.viewMatComplex(scratch), sigma.as_mut_ref())
        : keel::linalg::extract_sv_diag(S.viewMatDouble(scratch), sigma.as_mut_ref());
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

} // namespace detail

Value pinv(const Value &a, const Value &tol, keel::Allocator *mr)
{
    const keel::f64 tolVal = tol.isUnset() ? -1.0 : tol.toScalar();
    return detail::pinv_impl(a, tolVal, mr);
}

Value orth(const Value &a, const Value &tol, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "orth", "A", 1);
    detail::require2DMatrix(a, "orth", "A", "pagesvd");
    const keel::f64 tolVal = tol.isUnset() ? -1.0 : tol.toScalar();
    const bool wantSingle = (a.type() == ValueType::SINGLE);
    const Value Aw = detail::widenSingleToDouble(a, mr);
    auto [U, S, V] = detail::svd_decompose(Aw, mr);
    (void)V;
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);

    const keel::f64 sigma_max = (k > 0) ? S.doubleData()[0] : 0.0;
    const keel::f64 cutoff = (tolVal < 0.0) ? defaultRankTol(m, n, sigma_max, wantSingle) : tolVal;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize r = keel::linalg::count_sv_above(S.viewMatDouble(scratch), cutoff);
    return detail::narrowDoubleToSingleIf(U.sliceCols(0u, r, mr), wantSingle, mr);
}

Value null(const Value &a, const Value &tol, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "null", "A", 1);
    detail::require2DMatrix(a, "null");
    const keel::f64 tolVal = tol.isUnset() ? -1.0 : tol.toScalar();
    const bool wantSingle = (a.type() == ValueType::SINGLE);
    const Value Aw = detail::widenSingleToDouble(a, mr);
    auto [U, S, V] = detail::svd_decompose(Aw, mr);
    (void)U;
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);

    const keel::f64 sigma_max = (k > 0) ? S.doubleData()[0] : 0.0;
    const keel::f64 cutoff = (tolVal < 0.0) ? defaultRankTol(m, n, sigma_max, wantSingle) : tolVal;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize r = keel::linalg::count_sv_above(S.viewMatDouble(scratch), cutoff);
    return detail::narrowDoubleToSingleIf(V.sliceCols(r, n - r, mr), wantSingle, mr);
}

Value subspace(const Value &a, const Value &b, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "subspace", "A", 1);
    argcheck::requireFloat(b, "subspace", "B", 2);
    if (a.dims().ndim() != 2 || b.dims().ndim() != 2)
        throw Error("subspace: inputs must be 2D matrices",
                    0, 0, "subspace", "", "numkit:subspace:notMatrix");
    const keel::usize mA = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize mB = keel::as<keel::usize>(b.dims().dim(0));
    if (mA != mB)
        throw Error("subspace: inputs must have the same number of rows",
                    0, 0, "subspace", "", "numkit:subspace:dimMismatch");

    const bool wantSingle = (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE);
    auto Qa = detail::widenSingleToDouble(orth(a, Value(), mr), mr);
    auto Qb = detail::widenSingleToDouble(orth(b, Value(), mr), mr);
    const keel::usize na = keel::as<keel::usize>(Qa.dims().dim(1));
    const keel::usize nb = keel::as<keel::usize>(Qb.dims().dim(1));
    if (na == 0 || nb == 0) return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);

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

    auto s = detail::svd_values(Mout, mr);
    const keel::usize k = s.numel();
    if (k == 0) return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
    const keel::f64 smin = keel::linalg::clamped_min_sv(keel::ArrayRef<keel::f64>(s.doubleData(), k));
    return detail::narrowDoubleToSingleIf(Value::scalar(keel::acos(smin), mr), wantSingle, mr);
}

} // namespace numkit::linalg
