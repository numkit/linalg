// Block LDL' factorization Value adapter over keel::linalg::ldl_factor.
//   L * D * L' = A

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

void ldl(const Value &a, const Value &opt1, const Value &opt2,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool upper_form = false;
    bool p_as_vector = false;
    auto parseOpt = [&](const Value &o) {
        if (o.isUnset()) return;
        if (!o.isText())
            throw Error("ldl: optional args must be 'lower'/'upper'/'matrix'/'vector'",
                        0, 0, "ldl", "", "numkit:ldl:BadOpt");
        const keel::String s = o.toString();
        if      (s == "lower")  upper_form = false;
        else if (s == "upper")  upper_form = true;
        else if (s == "matrix") p_as_vector = false;
        else if (s == "vector") p_as_vector = true;
        else
            throw Error(keel::format("ldl: unknown option '{}'", s),
                        0, 0, "ldl", "", "numkit:ldl:BadOpt");
    };
    parseOpt(opt1);
    parseOpt(opt2);

    argcheck::requireFloat(a, "ldl", "A", 1);
    argcheck::require2DMatrix(a, "ldl", "A", 1, "Not2D");
    const keel::usize n = a.dims().rows();
    if (a.dims().cols() != n)
        throw Error("ldl: matrix must be square",
                    0, 0, "ldl", "", "numkit:ldl:NotSquare");

    const bool wantSingle = detail::isSingleFloat(a);
    auto emit = [&](Value L, Value D, Value P) {
        if (!outs.empty()) outs[0] = keel::move(L);
        if (outs.size() >= 2u) outs[1] = keel::move(D);
        if (outs.size() >= 3u) outs[2] = keel::move(P);
    };

    if (n == 0) {
        Value L0 = Value::matrix(0, 0, a.type(), mr);
        Value D0 = Value::matrix(0, 0, a.type(), mr);
        Value P0 = p_as_vector ? Value::matrix(1, 0, ValueType::DOUBLE, mr)
                               : Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        emit(keel::move(L0), keel::move(D0), keel::move(P0));
        return;
    }

    const Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (Aw.isComplex()) {
        const keel::c64 *ad = Aw.data<keel::c64>();
        if (!keel::linalg::has_real_diagonal(keel::MatRef<keel::c64>({ad, n * n}, n, n), 0.0))
            throw Error("ldl: matrix must have real diagonal",
                        0, 0, "ldl", "", "numkit:ldl:ComplexDiag");

        keel::Array<keel::c64> L_buf(n * n, scratch.allocator());
        keel::Array<keel::f64> D_buf(n, scratch.allocator());
        if (!keel::linalg::ldl_factor(
                keel::MatRef<keel::c64>({ad, n * n}, n, n),
                keel::MutMatRef<keel::c64>({L_buf.data(), n * n}, n, n),
                keel::MutArrayRef<keel::f64>(D_buf.data(), n),
                mr).is_ok())
            throw Error("ldl: zero pivot encountered (matrix needs "
                        "Bunch-Kaufman pivoting; not supported in v1)",
                        0, 0, "ldl", "", "numkit:ldl:NeedsBKPivoting");

        Value L = createComplexMatrix(n, n, mr);
        keel::c64 *Ld = L.dataMut<keel::c64>();
        if (upper_form) {
            keel::linalg::ldl_lower_to_upper(
                keel::MatRef<keel::c64>({L_buf.data(), n * n}, n, n),
                keel::MutMatRef<keel::c64>({Ld, n * n}, n, n));
        } else {
            keel::copy(L_buf.begin(), L_buf.end(), Ld);
        }

        Value D = fromDiag(D_buf.as_ref(), n, n, ValueType::COMPLEX, mr);
        Value P = p_as_vector
            ? colonRange(1.0, keel::as<keel::f64>(n), mr)
            : numkit::coerce::narrowDoubleToSingleIf(createEye(n, ValueType::DOUBLE, mr), wantSingle, mr);
        emit(numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(L, mr), wantSingle, mr),
             numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(D, mr), wantSingle, mr),
             keel::move(P));
        return;
    }

    keel::Array<keel::f64> L_buf(n * n, scratch.allocator());
    keel::Array<keel::f64> D_buf(n, scratch.allocator());
    if (!keel::linalg::ldl_factor(
            keel::MatRef<keel::f64>({Aw.data<keel::f64>(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({L_buf.data(), n * n}, n, n),
            keel::MutArrayRef<keel::f64>(D_buf.data(), n),
            mr).is_ok())
        throw Error("ldl: zero pivot encountered (matrix needs "
                    "Bunch-Kaufman pivoting; not supported in v1)",
                    0, 0, "ldl", "", "numkit:ldl:NeedsBKPivoting");

    Value L = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::f64 *Ld = L.dataMut<keel::f64>();
    if (upper_form) {
        keel::linalg::ldl_lower_to_upper(
            keel::MatRef<keel::f64>({L_buf.data(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({Ld, n * n}, n, n));
    } else {
        keel::copy(L_buf.begin(), L_buf.end(), Ld);
    }

    Value D = fromDiag(D_buf.as_ref(), mr);
    Value P = p_as_vector
        ? colonRange(1.0, keel::as<keel::f64>(n), mr)
        : numkit::coerce::narrowDoubleToSingleIf(createEye(n, ValueType::DOUBLE, mr), wantSingle, mr);
    emit(numkit::coerce::narrowDoubleToSingleIf(L, wantSingle, mr),
         numkit::coerce::narrowDoubleToSingleIf(D, wantSingle, mr),
         keel::move(P));
}

} // namespace numkit::linalg
