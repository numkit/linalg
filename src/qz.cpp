// qz -- Generalized Schur decomposition [AA, BB, Q, Z] = qz(A, B) via keel::linalg::qz_complex.

#include <keel/algo.h>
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

void qz(const Value &a, const Value &b, const Value &flag,
        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)flag;
    argcheck::requireFloat(a, "qz", "A", 1);
    argcheck::requireFloat(b, "qz", "B", 2);
    if (a.dims().ndim() != 2 || b.dims().ndim() != 2)
        throw Error("qz: A and B must be 2D matrices", 0, 0, "qz", "", "numkit:qz:notMatrix");
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(0));
    if (n != keel::as<keel::usize>(a.dims().dim(1)) ||
        keel::as<keel::usize>(b.dims().dim(0)) != n ||
        keel::as<keel::usize>(b.dims().dim(1)) != n)
        throw Error("qz: A and B must be square matrices of the same size", 0, 0, "qz", "", "numkit:qz:badDims");

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 4u) outs[3] = Value::matrix(0, 0, rtype, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto Av = a.viewComplex(scratch);
    auto Bv = b.viewComplex(scratch);

    auto AA_out = Value::complexMatrix(n, n, mr);
    auto BB_out = Value::complexMatrix(n, n, mr);
    auto Q_out  = Value::complexMatrix(n, n, mr);
    auto Z_out  = Value::complexMatrix(n, n, mr);

    if (!keel::linalg::qz_complex(
            keel::MatRef<keel::c64>(Av, n, n),
            keel::MatRef<keel::c64>(Bv, n, n),
            keel::MutMatRef<keel::c64>({AA_out.complexDataMut(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({BB_out.complexDataMut(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Q_out.complexDataMut(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Z_out.complexDataMut(), n * n}, n, n),
            mr).is_ok()) {
        throw Error("qz: QZ iteration failed to converge", 0, 0, "qz", "", "numkit:qz:noConverge");
    }

    if (!outs.empty()) outs[0] = numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(AA_out, mr), wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(BB_out, mr), wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(Q_out, mr), wantSingle, mr);
    if (outs.size() >= 4u) outs[3] = numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(Z_out, mr), wantSingle, mr);
}

} // namespace numkit::linalg
