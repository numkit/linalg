// qz -- Generalized Schur decomposition [AA, BB, Q, Z] = qz(A, B) via keel::linalg::qz_complex.

#include <keel/algo.h>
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
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

void qz(const Value &a, const Value &b, const Value &flag,
        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "qz", "A", 1);
    argcheck::requireFloat(b, "qz", "B", 2);
    if (a.dims().ndim() != 2 || b.dims().ndim() != 2)
        throw Error("qz: A and B must be 2D matrices", 0, 0, "qz", "", "numkit:qz:notMatrix");
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(0));
    if (n != keel::as<keel::usize>(a.dims().dim(1)) ||
        keel::as<keel::usize>(b.dims().dim(0)) != n ||
        keel::as<keel::usize>(b.dims().dim(1)) != n)
        throw Error("qz: A and B must be square matrices of the same size", 0, 0, "qz", "", "numkit:qz:badDims");

    bool wantReal = false;
    if (!flag.isUnset()) {
        if (!flag.isText())
            throw Error("qz: flag must be 'complex' or 'real'", 0, 0, "qz", "", "numkit:qz:badFlag");
        keel::String s = flag.toString();
        s.to_ascii_lower_in_place();
        if (s == "real") wantReal = true;
        else if (s != "complex")
            throw Error(keel::format("qz: unknown flag '{}'", s), 0, 0, "qz", "", "numkit:qz:badFlag");
    }

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 4u) outs[3] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 5u) outs[4] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 6u) outs[5] = Value::matrix(0, 0, rtype, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (wantReal && !a.isComplex() && !b.isComplex()) {
        const Value Aw = numkit::coerce::widenSingleToDouble(a, scratch.allocator());
        const Value Bw = numkit::coerce::widenSingleToDouble(b, scratch.allocator());
        auto AA_out = Value::matrix(n, n, ValueType::DOUBLE, mr);
        auto BB_out = Value::matrix(n, n, ValueType::DOUBLE, mr);
        auto Q_out  = Value::matrix(n, n, ValueType::DOUBLE, mr);
        auto Z_out  = Value::matrix(n, n, ValueType::DOUBLE, mr);
        if (!keel::linalg::qz_real(
                keel::MatRef<keel::f64>({Aw.data<keel::f64>(), n * n}, n, n),
                keel::MatRef<keel::f64>({Bw.data<keel::f64>(), n * n}, n, n),
                keel::MutMatRef<keel::f64>({AA_out.dataMut<keel::f64>(), n * n}, n, n),
                keel::MutMatRef<keel::f64>({BB_out.dataMut<keel::f64>(), n * n}, n, n),
                keel::MutMatRef<keel::f64>({Q_out.dataMut<keel::f64>(), n * n}, n, n),
                keel::MutMatRef<keel::f64>({Z_out.dataMut<keel::f64>(), n * n}, n, n),
                mr).is_ok()) {
            throw Error("qz: QZ iteration failed to converge", 0, 0, "qz", "", "numkit:qz:noConverge");
        }
        if (outs.size() >= 5u) {
            auto V_out = createComplexMatrix(n, n, mr);
            keel::Array<keel::c64> evals(n, scratch.allocator());
            keel::linalg::lapack::qz_real_eigenvectors(
                n, AA_out.data<keel::f64>(), n, BB_out.data<keel::f64>(), n, Z_out.data<keel::f64>(), n,
                V_out.dataMut<keel::c64>(), n, evals.data(), mr);
            outs[4] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(V_out, mr), wantSingle, mr);
        }
        if (outs.size() >= 6u) {
            auto W_out = createComplexMatrix(n, n, mr);
            keel::discard(keel::linalg::qz_complex_left_eigenvectors(
                coerce::viewMatComplex(AA_out, scratch),
                coerce::viewMatComplex(BB_out, scratch),
                coerce::viewMatComplex(Q_out, scratch),
                keel::MutMatRef<keel::c64>({W_out.dataMut<keel::c64>(), n * n}, n, n),
                mr));
            outs[5] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(W_out, mr), wantSingle, mr);
        }
        if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(AA_out, wantSingle, mr);
        if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(BB_out, wantSingle, mr);
        if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(Q_out, wantSingle, mr);
        if (outs.size() >= 4u) outs[3] = numkit::coerce::narrowDoubleToSingleIf(Z_out, wantSingle, mr);
        return;
    }

    auto Av = coerce::viewComplex(a, scratch);
    auto Bv = coerce::viewComplex(b, scratch);

    auto AA_out = createComplexMatrix(n, n, mr);
    auto BB_out = createComplexMatrix(n, n, mr);
    auto Q_out  = createComplexMatrix(n, n, mr);
    auto Z_out  = createComplexMatrix(n, n, mr);

    if (!keel::linalg::qz_complex(
            keel::MatRef<keel::c64>(Av, n, n),
            keel::MatRef<keel::c64>(Bv, n, n),
            keel::MutMatRef<keel::c64>({AA_out.dataMut<keel::c64>(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({BB_out.dataMut<keel::c64>(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Q_out.dataMut<keel::c64>(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Z_out.dataMut<keel::c64>(), n * n}, n, n),
            mr).is_ok()) {
        throw Error("qz: QZ iteration failed to converge", 0, 0, "qz", "", "numkit:qz:noConverge");
    }

    if (outs.size() >= 5u) {
        auto V_out = createComplexMatrix(n, n, mr);
        keel::Array<keel::c64> evals(n, scratch.allocator());
        keel::discard(keel::linalg::qz_complex_eigenvectors(
            keel::MatRef<keel::c64>({AA_out.data<keel::c64>(), n * n}, n, n),
            keel::MatRef<keel::c64>({BB_out.data<keel::c64>(), n * n}, n, n),
            keel::MatRef<keel::c64>({Z_out.data<keel::c64>(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({V_out.dataMut<keel::c64>(), n * n}, n, n),
            keel::MutArrayRef<keel::c64>(evals.data(), n),
            mr));
        outs[4] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(V_out, mr), wantSingle, mr);
    }
    if (outs.size() >= 6u) {
        auto W_out = createComplexMatrix(n, n, mr);
        keel::discard(keel::linalg::qz_complex_left_eigenvectors(
            keel::MatRef<keel::c64>({AA_out.data<keel::c64>(), n * n}, n, n),
            keel::MatRef<keel::c64>({BB_out.data<keel::c64>(), n * n}, n, n),
            keel::MatRef<keel::c64>({Q_out.data<keel::c64>(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({W_out.dataMut<keel::c64>(), n * n}, n, n),
            mr));
        outs[5] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(W_out, mr), wantSingle, mr);
    }

    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(AA_out, mr), wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(BB_out, mr), wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Q_out, mr), wantSingle, mr);
    if (outs.size() >= 4u) outs[3] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Z_out, mr), wantSingle, mr);
}

} // namespace numkit::linalg
