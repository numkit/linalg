// gsvd -- Generalized Singular Value Decomposition via keel::linalg::gsvd_*.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace {

Value gsvd_values(const Value &A, const Value &B, keel::Allocator *mr)
{
    Value Ac = (A.type() == ValueType::LOGICAL) ? numkit::coerce::toDoubleValue(A, mr) : A;
    Value Bc = (B.type() == ValueType::LOGICAL) ? numkit::coerce::toDoubleValue(B, mr) : B;
    argcheck::requireFloat(Ac, "gsvd", "A", 1);
    argcheck::requireFloat(Bc, "gsvd", "B", 2);
    if (Ac.dims().ndim() != 2 || Bc.dims().ndim() != 2)
        throw Error("gsvd: A and B must be 2D matrices", 0, 0, "gsvd", "", "numkit:gsvd:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Ac.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Ac.dims().dim(1));
    const keel::usize p = keel::as<keel::usize>(Bc.dims().dim(0));
    if (keel::as<keel::usize>(Bc.dims().dim(1)) != n)
        throw Error("gsvd: A and B must have the same number of columns", 0, 0, "gsvd", "", "numkit:gsvd:badDims");

    const bool wantSingle = detail::isSingleFloat(Ac) || detail::isSingleFloat(Bc);
    if (m == 0 || n == 0 || p == 0)
        return Value::matrix(0, 1, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Ac = numkit::coerce::widenSingleToDouble(Ac, mr);
    Bc = numkit::coerce::widenSingleToDouble(Bc, mr);

    const keel::usize num_vals = keel::min(m, n);
    Value sigmas = Value::matrix(num_vals, 1, ValueType::DOUBLE, mr);

    if (Ac.isComplex() || Bc.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(keel::linalg::gsvd_values(
            coerce::viewMatComplex(Ac, scratch),
            coerce::viewMatComplex(Bc, scratch),
            keel::MutArrayRef<keel::f64>(sigmas.dataMut<keel::f64>(), num_vals),
            mr));
    } else {
        keel::discard(keel::linalg::gsvd_values(
            keel::MatRef<keel::f64>({Ac.data<keel::f64>(), m * n}, m, n),
            keel::MatRef<keel::f64>({Bc.data<keel::f64>(), p * n}, p, n),
            keel::MutArrayRef<keel::f64>(sigmas.dataMut<keel::f64>(), num_vals),
            mr));
    }

    return numkit::coerce::narrowDoubleToSingleIf(sigmas, wantSingle, mr);
}

void gsvd_full_impl(const Value &A, const Value &B, bool econ, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value Ac = (A.type() == ValueType::LOGICAL) ? numkit::coerce::toDoubleValue(A, mr) : A;
    Value Bc = (B.type() == ValueType::LOGICAL) ? numkit::coerce::toDoubleValue(B, mr) : B;
    argcheck::requireFloat(Ac, "gsvd", "A", 1);
    argcheck::requireFloat(Bc, "gsvd", "B", 2);
    if (Ac.dims().ndim() != 2 || Bc.dims().ndim() != 2)
        throw Error("gsvd: A and B must be 2D matrices", 0, 0, "gsvd", "", "numkit:gsvd:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Ac.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Ac.dims().dim(1));
    const keel::usize p = keel::as<keel::usize>(Bc.dims().dim(0));
    if (keel::as<keel::usize>(Bc.dims().dim(1)) != n)
        throw Error("gsvd: A and B must have the same number of columns", 0, 0, "gsvd", "", "numkit:gsvd:badDims");

    const bool wantSingle = detail::isSingleFloat(Ac) || detail::isSingleFloat(Bc);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    auto emit = [&](Value U, Value V, Value X, Value C, Value S) {
        if (!outs.empty()) outs[0] = keel::move(U);
        if (outs.size() >= 2u) outs[1] = keel::move(V);
        if (outs.size() >= 3u) outs[2] = keel::move(X);
        if (outs.size() >= 4u) outs[3] = keel::move(C);
        if (outs.size() >= 5u) outs[4] = keel::move(S);
    };
    if (m == 0 || n == 0 || p == 0) {
        const keel::usize mu = econ ? keel::min(m, n) : m;
        const keel::usize pu = econ ? keel::min(p, n) : p;
        emit(Value::matrix(m, mu, rtype, mr),
             Value::matrix(p, pu, rtype, mr),
             Value::matrix(n, n, rtype, mr),
             Value::matrix(mu, n, rtype, mr),
             Value::matrix(pu, n, rtype, mr));
        return;
    }

    Ac = numkit::coerce::widenSingleToDouble(Ac, mr);
    Bc = numkit::coerce::widenSingleToDouble(Bc, mr);

    auto C = Value::matrix(m, n, ValueType::DOUBLE, mr);
    auto S_out = Value::matrix(p, n, ValueType::DOUBLE, mr);
    auto sliceEcon = [&](Value U, Value V, Value X, Value Cval, Value Sval) {
        if (econ && m > n) {
            U = sliceCols(U, 0u, n, mr);
            Cval = sliceBlock(Cval, n, n, mr);
        }
        if (econ && p > n) {
            V = sliceCols(V, 0u, n, mr);
            Sval = sliceBlock(Sval, n, n, mr);
        }
        emit(keel::move(U), keel::move(V), keel::move(X), keel::move(Cval), keel::move(Sval));
    };

    if (Ac.isComplex() || Bc.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto U = createComplexMatrix(m, m, mr);
        auto V = createComplexMatrix(p, p, mr);
        auto X = createComplexMatrix(n, n, mr);
        keel::discard(keel::linalg::gsvd_full(
            coerce::viewMatComplex(Ac, scratch),
            coerce::viewMatComplex(Bc, scratch),
            keel::MutMatRef<keel::c64>({U.dataMut<keel::c64>(), m * m}, m, m),
            keel::MutMatRef<keel::c64>({V.dataMut<keel::c64>(), p * p}, p, p),
            keel::MutMatRef<keel::c64>({X.dataMut<keel::c64>(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({C.dataMut<keel::f64>(), m * n}, m, n),
            keel::MutMatRef<keel::f64>({S_out.dataMut<keel::f64>(), p * n}, p, n),
            mr));
        sliceEcon(numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(U, mr), wantSingle, mr),
                  numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(V, mr), wantSingle, mr),
                  numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(X, mr), wantSingle, mr),
                  numkit::coerce::narrowDoubleToSingleIf(C, wantSingle, mr),
                  numkit::coerce::narrowDoubleToSingleIf(S_out, wantSingle, mr));
        return;
    }

    auto U = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto V = Value::matrix(p, p, ValueType::DOUBLE, mr);
    auto X = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::gsvd_full(
        keel::MatRef<keel::f64>({Ac.data<keel::f64>(), m * n}, m, n),
        keel::MatRef<keel::f64>({Bc.data<keel::f64>(), p * n}, p, n),
        keel::MutMatRef<keel::f64>({U.dataMut<keel::f64>(), m * m}, m, m),
        keel::MutMatRef<keel::f64>({V.dataMut<keel::f64>(), p * p}, p, p),
        keel::MutMatRef<keel::f64>({X.dataMut<keel::f64>(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({C.dataMut<keel::f64>(), m * n}, m, n),
        keel::MutMatRef<keel::f64>({S_out.dataMut<keel::f64>(), p * n}, p, n),
        mr));
    sliceEcon(numkit::coerce::narrowDoubleToSingleIf(U, wantSingle, mr),
              numkit::coerce::narrowDoubleToSingleIf(V, wantSingle, mr),
              numkit::coerce::narrowDoubleToSingleIf(X, wantSingle, mr),
              numkit::coerce::narrowDoubleToSingleIf(C, wantSingle, mr),
              numkit::coerce::narrowDoubleToSingleIf(S_out, wantSingle, mr));
}

} // anonymous namespace

void gsvd(const Value &a, const Value &b, const Value &opt,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool econ = false;
    if (!opt.isUnset()) {
        if (opt.isText()) {
            keel::String s = opt.toString();
            s.to_ascii_lower_in_place();
            if (s == "econ") econ = true;
            else if (s != "full")
                throw Error(keel::format("gsvd: unknown option '{}'", s),
                            0, 0, "gsvd", "", "numkit:gsvd:badOption");
        } else if (opt.isNumeric() && opt.numel() == 1u && opt.toScalar() == 0.0) {
            econ = true;
        } else {
            throw Error("gsvd: optional third argument must be 0 or 'econ'",
                        0, 0, "gsvd", "", "numkit:gsvd:badOption");
        }
    }
    if (outs.size() <= 1u) {
        if (!outs.empty()) outs[0] = gsvd_values(a, b, mr);
        return;
    }
    gsvd_full_impl(a, b, econ, outs, mr);
}

} // namespace numkit::linalg
