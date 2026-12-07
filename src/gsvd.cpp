// gsvd -- Generalized Singular Value Decomposition via keel::linalg::gsvd_*.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::linalg {

namespace {

Value gsvd_values(const Value &A, const Value &B, keel::Allocator *mr)
{
    Value Ac = (A.type() == ValueType::LOGICAL) ? detail::coerceToDoubleMatrix(A, mr) : A;
    Value Bc = (B.type() == ValueType::LOGICAL) ? detail::coerceToDoubleMatrix(B, mr) : B;
    argcheck::requireFloat(Ac, "gsvd", "A", 1);
    argcheck::requireFloat(Bc, "gsvd", "B", 2);
    if (Ac.dims().ndim() != 2 || Bc.dims().ndim() != 2)
        throw Error("gsvd: A and B must be 2D matrices", 0, 0, "gsvd", "", "numkit:gsvd:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Ac.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Ac.dims().dim(1));
    const keel::usize p = keel::as<keel::usize>(Bc.dims().dim(0));
    if (keel::as<keel::usize>(Bc.dims().dim(1)) != n)
        throw Error("gsvd: A and B must have the same number of columns", 0, 0, "gsvd", "", "numkit:gsvd:badDims");

    const bool wantSingle = Ac.type() == ValueType::SINGLE || Bc.type() == ValueType::SINGLE;
    if (m == 0 || n == 0 || p == 0)
        return Value::matrix(0, 1, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Ac = detail::widenSingleToDouble(Ac, mr);
    Bc = detail::widenSingleToDouble(Bc, mr);

    const keel::usize num_vals = keel::min(m, n);
    Value sigmas = Value::matrix(num_vals, 1, ValueType::DOUBLE, mr);

    if (Ac.isComplex() || Bc.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)keel::linalg::gsvd_values(
            Ac.viewMatComplex(scratch),
            Bc.viewMatComplex(scratch),
            keel::MutArrayRef<keel::f64>(sigmas.doubleDataMut(), num_vals),
            mr);
    } else {
        (void)keel::linalg::gsvd_values(
            keel::MatRef<keel::f64>({Ac.doubleData(), m * n}, m, n),
            keel::MatRef<keel::f64>({Bc.doubleData(), p * n}, p, n),
            keel::MutArrayRef<keel::f64>(sigmas.doubleDataMut(), num_vals),
            mr);
    }

    return detail::narrowDoubleToSingleIf(sigmas, wantSingle, mr);
}

void gsvd_full_impl(const Value &A, const Value &B, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value Ac = (A.type() == ValueType::LOGICAL) ? detail::coerceToDoubleMatrix(A, mr) : A;
    Value Bc = (B.type() == ValueType::LOGICAL) ? detail::coerceToDoubleMatrix(B, mr) : B;
    argcheck::requireFloat(Ac, "gsvd", "A", 1);
    argcheck::requireFloat(Bc, "gsvd", "B", 2);
    if (Ac.dims().ndim() != 2 || Bc.dims().ndim() != 2)
        throw Error("gsvd: A and B must be 2D matrices", 0, 0, "gsvd", "", "numkit:gsvd:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Ac.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Ac.dims().dim(1));
    const keel::usize p = keel::as<keel::usize>(Bc.dims().dim(0));
    if (keel::as<keel::usize>(Bc.dims().dim(1)) != n)
        throw Error("gsvd: A and B must have the same number of columns", 0, 0, "gsvd", "", "numkit:gsvd:badDims");

    const bool wantSingle = Ac.type() == ValueType::SINGLE || Bc.type() == ValueType::SINGLE;
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    auto emit = [&](Value U, Value V, Value X, Value C, Value S) {
        if (!outs.empty()) outs[0] = keel::move(U);
        if (outs.size() >= 2u) outs[1] = keel::move(V);
        if (outs.size() >= 3u) outs[2] = keel::move(X);
        if (outs.size() >= 4u) outs[3] = keel::move(C);
        if (outs.size() >= 5u) outs[4] = keel::move(S);
    };
    if (m == 0 || n == 0 || p == 0) {
        emit(Value::matrix(m, m, rtype, mr),
             Value::matrix(p, p, rtype, mr),
             Value::matrix(n, n, rtype, mr),
             Value::matrix(m, n, rtype, mr),
             Value::matrix(p, n, rtype, mr));
        return;
    }

    Ac = detail::widenSingleToDouble(Ac, mr);
    Bc = detail::widenSingleToDouble(Bc, mr);

    auto C = Value::matrix(m, n, ValueType::DOUBLE, mr);
    auto S_out = Value::matrix(p, n, ValueType::DOUBLE, mr);

    if (Ac.isComplex() || Bc.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto U = Value::complexMatrix(m, m, mr);
        auto V = Value::complexMatrix(p, n, mr);
        auto X = Value::complexMatrix(n, n, mr);
        (void)keel::linalg::gsvd_full(
            Ac.viewMatComplex(scratch),
            Bc.viewMatComplex(scratch),
            keel::MutMatRef<keel::c64>({U.complexDataMut(), m * m}, m, m),
            keel::MutMatRef<keel::c64>({V.complexDataMut(), p * n}, p, n),
            keel::MutMatRef<keel::c64>({X.complexDataMut(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({C.doubleDataMut(), m * n}, m, n),
            keel::MutMatRef<keel::f64>({S_out.doubleDataMut(), p * n}, p, n),
            mr);
        emit(detail::narrowDoubleToSingleIf(detail::narrow_if_real(U, mr), wantSingle, mr),
             detail::narrowDoubleToSingleIf(detail::narrow_if_real(V, mr), wantSingle, mr),
             detail::narrowDoubleToSingleIf(detail::narrow_if_real(X, mr), wantSingle, mr),
             detail::narrowDoubleToSingleIf(C, wantSingle, mr),
             detail::narrowDoubleToSingleIf(S_out, wantSingle, mr));
        return;
    }

    auto U = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto V = Value::matrix(p, n, ValueType::DOUBLE, mr);
    auto X = Value::matrix(n, n, ValueType::DOUBLE, mr);
    (void)keel::linalg::gsvd_full(
        keel::MatRef<keel::f64>({Ac.doubleData(), m * n}, m, n),
        keel::MatRef<keel::f64>({Bc.doubleData(), p * n}, p, n),
        keel::MutMatRef<keel::f64>({U.doubleDataMut(), m * m}, m, m),
        keel::MutMatRef<keel::f64>({V.doubleDataMut(), p * n}, p, n),
        keel::MutMatRef<keel::f64>({X.doubleDataMut(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({C.doubleDataMut(), m * n}, m, n),
        keel::MutMatRef<keel::f64>({S_out.doubleDataMut(), p * n}, p, n),
        mr);
    emit(detail::narrowDoubleToSingleIf(U, wantSingle, mr),
         detail::narrowDoubleToSingleIf(V, wantSingle, mr),
         detail::narrowDoubleToSingleIf(X, wantSingle, mr),
         detail::narrowDoubleToSingleIf(C, wantSingle, mr),
         detail::narrowDoubleToSingleIf(S_out, wantSingle, mr));
}

} // anonymous namespace

void gsvd(const Value &a, const Value &b, const Value &opt,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opt;
    if (outs.size() <= 1u) {
        if (!outs.empty()) outs[0] = gsvd_values(a, b, mr);
        return;
    }
    gsvd_full_impl(a, b, outs, mr);
}

} // namespace numkit::linalg
