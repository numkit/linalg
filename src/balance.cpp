// Diagonal-similarity scaling and permutation for eigenvalue computations.
// Parlett-Reinsch (1969) algorithm via keel::linalg::balance_matrix.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::linalg {

void balance(const Value &a, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "balance", "A", 1);
    if (a.dims().is3D())
        throw Error("balance: input must be 2D",
                    0, 0, "balance", "", "numkit:balance:Not2D");
    const keel::usize n = a.dims().rows();
    if (a.dims().cols() != n)
        throw Error("balance: matrix must be square",
                    0, 0, "balance", "", "numkit:balance:NotSquare");

    bool noperm = false;
    if (!opt.isUnset()) {
        if (!opt.isChar() && !opt.isString())
            throw Error("balance: optional arg must be 'noperm'",
                        0, 0, "balance", "", "numkit:balance:BadOpt");
        const keel::String s = opt.toString();
        if (s == "noperm") noperm = true;
        else
            throw Error(keel::format("balance: unknown option '{}'", s),
                        0, 0, "balance", "", "numkit:balance:BadOpt");
    }

    const bool wantSingle = (a.type() == ValueType::SINGLE);
    const Value Aw = detail::widenSingleToDouble(a, mr);
    Value B = Value::matrix(n, n, Aw.type(), mr);
    Value d_col;
    Value perm_col;

    if (n == 0) {
        d_col = Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        perm_col = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        B = detail::narrowDoubleToSingleIf(B, wantSingle, mr);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f64> d(n, scratch.allocator());
        keel::Array<keel::usize> perm(n, scratch.allocator());

        if (Aw.isComplex()) {
            keel::copy(Aw.complexData(), Aw.complexData() + n * n, B.complexDataMut());
            (void)keel::linalg::balance_matrix(
                !noperm,
                keel::MutMatRef<keel::c64>({B.complexDataMut(), n * n}, n, n),
                keel::MutArrayRef<keel::f64>(d.data(), n),
                keel::MutArrayRef<keel::usize>(perm.data(), n));
        } else {
            keel::copy(Aw.doubleData(), Aw.doubleData() + n * n, B.doubleDataMut());
            (void)keel::linalg::balance_matrix(
                !noperm,
                keel::MutMatRef<keel::f64>({B.doubleDataMut(), n * n}, n, n),
                keel::MutArrayRef<keel::f64>(d.data(), n),
                keel::MutArrayRef<keel::usize>(perm.data(), n));
        }

        perm_col = Value::fromIndices0Based(perm.as_ref(), /*asRow=*/false, mr);
        d_col = detail::narrowDoubleToSingleIf(Value::fromCol(d.as_ref(), mr), wantSingle, mr);
        B = detail::narrowDoubleToSingleIf(B, wantSingle, mr);
    }

    if (outs.size() <= 1u) {
        if (!outs.empty()) outs[0] = keel::move(B);
        return;
    }
    if (outs.size() == 2u) {
        if (n == 0) {
            outs[0] = Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        } else {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            Value T = Value::fromDiag(d_col.viewDouble(scratch), n, n, ValueType::DOUBLE, mr);
            outs[0] = detail::narrowDoubleToSingleIf(T, wantSingle, mr);
        }
        outs[1] = keel::move(B);
        return;
    }
    outs[0] = keel::move(d_col);
    outs[1] = keel::move(perm_col);
    outs[2] = keel::move(B);
}

} // namespace numkit::linalg
