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
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace detail {

Value pinv_impl(const Value &a, keel::f64 tol, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "pinv", "A", 1);
    argcheck::require2DMatrix(a, "pinv", "A", 1, "notMatrix", "pagepinv");
    const bool wantSingle = detail::isSingleFloat(a);
    const Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    auto [U, S, V] = detail::svd_decompose(Aw, mr);
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> sigma(k, 0.0, scratch.allocator());
    const keel::f64 sigma_max = S.isComplex()
        ? keel::linalg::extract_sv_diag(coerce::viewMatComplex(S, scratch), sigma.as_mut_ref())
        : keel::linalg::extract_sv_diag(coerce::viewMatDouble(S, scratch), sigma.as_mut_ref());
    const keel::f64 cutoff = (tol < 0.0) ? detail::defaultRankTol(m, n, sigma_max, wantSingle) : tol;

    if (Aw.isComplex() || U.isComplex() || V.isComplex()) {
        auto out = createComplexMatrix(n, m, mr);
        keel::discard(keel::linalg::pinv_from_svd(
            coerce::viewMatComplex(U, scratch), sigma.as_ref(), coerce::viewMatComplex(V, scratch),
            cutoff, {{out.dataMut<keel::c64>(), n * m}, n, m}, scratch.allocator()));
        return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(out, mr), wantSingle, mr);
    }

    auto out = Value::matrix(n, m, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::pinv_from_svd(
        {{U.data<keel::f64>(), m * m}, m, m}, sigma.as_ref(),
        {{V.data<keel::f64>(), n * n}, n, n}, cutoff,
        {{out.dataMut<keel::f64>(), n * m}, n, m}, scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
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
    argcheck::require2DMatrix(a, "orth", "A", 1, "notMatrix", "pagesvd");
    const keel::f64 tolVal = tol.isUnset() ? -1.0 : tol.toScalar();
    const bool wantSingle = detail::isSingleFloat(a);
    const Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    auto [U, S, V] = detail::svd_decompose(Aw, mr);
    keel::unused(V);
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);

    const keel::f64 sigma_max = (k > 0) ? S.data<keel::f64>()[0] : 0.0;
    const keel::f64 cutoff = (tolVal < 0.0) ? detail::defaultRankTol(m, n, sigma_max, wantSingle) : tolVal;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize r = keel::linalg::count_sv_above(coerce::viewMatDouble(S, scratch), cutoff);
    return numkit::coerce::narrowDoubleToSingleIf(sliceCols(U, 0u, r, mr), wantSingle, mr);
}

Value null(const Value &a, const Value &tol, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "null", "A", 1);
    argcheck::require2DMatrix(a, "null", "A", 1, "notMatrix");
    if (tol.isText()) {
        keel::String s = tol.toString();
        s.to_ascii_lower_in_place();
        if (s != "r" && s != "rational")
            throw Error("null: second argument must be a scalar tolerance or 'r'/'rational'",
                        0, 0, "null", "", "numkit:null:badOption");
        const bool wantSingle = detail::isSingleFloat(a);
        const Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
        const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
        Value outs2[2];
        rref(Aw, Value(), keel::MutArrayRef<Value>(outs2, 2u), mr);
        const Value &R = outs2[0];
        const Value &jb = outs2[1];
        const keel::usize r = jb.numel();
        const keel::usize nFree = (n >= r) ? (n - r) : 0u;
        if (nFree == 0u)
            return Value::matrix(n, 0u, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> pivCols(r, scratch.allocator());
        if (r > 0u) {
            keel::transform(coerce::viewDouble(jb, scratch),
                            [](keel::f64 v) noexcept { return keel::as<keel::usize>(v) - 1u; },
                            pivCols.as_mut_ref());
        }
        if (R.isComplex()) {
            Value Z = createComplexMatrix(n, nFree, mr);
            keel::discard(keel::linalg::null_rational_from_rref(
                coerce::viewMatComplex(R, scratch), pivCols.as_ref(),
                keel::MutMatRef<keel::c64>({Z.dataMut<keel::c64>(), n * nFree}, n, nFree),
                scratch.allocator()));
            return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Z, mr), wantSingle, mr);
        }
        Value Z = Value::matrix(n, nFree, ValueType::DOUBLE, mr);
        keel::discard(keel::linalg::null_rational_from_rref(
            coerce::viewMatDouble(R, scratch), pivCols.as_ref(),
            keel::MutMatRef<keel::f64>({Z.dataMut<keel::f64>(), n * nFree}, n, nFree),
            scratch.allocator()));
        return numkit::coerce::narrowDoubleToSingleIf(Z, wantSingle, mr);
    }
    const keel::f64 tolVal = tol.isUnset() ? -1.0 : tol.toScalar();
    const bool wantSingle = detail::isSingleFloat(a);
    const Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    auto [U, S, V] = detail::svd_decompose(Aw, mr);
    keel::unused(U);
    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize k = keel::min(m, n);

    const keel::f64 sigma_max = (k > 0) ? S.data<keel::f64>()[0] : 0.0;
    const keel::f64 cutoff = (tolVal < 0.0) ? detail::defaultRankTol(m, n, sigma_max, wantSingle) : tolVal;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize r = keel::linalg::count_sv_above(coerce::viewMatDouble(S, scratch), cutoff);
    return numkit::coerce::narrowDoubleToSingleIf(sliceCols(V, r, n - r, mr), wantSingle, mr);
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

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    const Value Qa = numkit::coerce::widenSingleToDouble(orth(a, Value(), mr), mr);
    const Value Qb = numkit::coerce::widenSingleToDouble(orth(b, Value(), mr), mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Result<keel::f64> angle = (Qa.isComplex() || Qb.isComplex())
        ? keel::linalg::subspace_angle(
              coerce::viewMatComplex(Qa, scratch), coerce::viewMatComplex(Qb, scratch), scratch.allocator())
        : keel::linalg::subspace_angle(
              coerce::viewMatDouble(Qa, scratch), coerce::viewMatDouble(Qb, scratch), scratch.allocator());
    if (!angle.is_ok())
        throw Error("subspace: failed to compute subspace angle",
                    0, 0, "subspace", "", "numkit:subspace:failed");
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(angle.value(), mr), wantSingle, mr);
}

} // namespace numkit::linalg
