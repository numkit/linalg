// toolboxes/linalg/src/misc.cpp
//
// Miscellaneous linalg utilities: rref (via keel::linalg::rref) + planerot.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>


namespace numkit::linalg {

namespace {

template <typename T>
keel::f64 single_rref_default_tol(const T *A, keel::usize M, keel::usize N)
{
    const keel::f64 anorm = keel::linalg::matrix_norm_inf(keel::MatRef<T>({A, M * N}, M, N));
    const keel::f32 anorm_f = keel::as<keel::f32>(anorm);
    const keel::f64 eps_anorm = keel::as<keel::f64>(keel::ulp(anorm_f));
    return keel::as<keel::f64>(keel::max(M, N)) * eps_anorm;
}

} // namespace

void rref(const Value &a, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "rref", "A", 1);
    argcheck::require2DMatrix(a, "rref", "A", 1, "Not2D");

    const bool have_tol = !tol.isUnset();
    const keel::f64 tol_user = have_tol ? tol.toScalar() : 0.0;
    const bool wantSingle = detail::isSingleFloat(a);
    const keel::usize M = a.dims().rows();
    const keel::usize N = a.dims().cols();
    if (M == 0 || N == 0) {
        if (!outs.empty())
            outs[0] = Value::matrix(M, N, a.type(), mr);
        if (outs.size() >= 2u)
            outs[1] = Value::matrix(1, 0, ValueType::DOUBLE, mr);
        return;
    }

    const Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> piv_cols(keel::min(M, N), scratch.allocator());

    if (Aw.isComplex()) {
        Value R = createComplexMatrix(M, N, mr);
        keel::copy(Aw.data<keel::c64>(), Aw.data<keel::c64>() + M * N, R.dataMut<keel::c64>());
        const keel::f64 cutoff = have_tol ? tol_user
            : (wantSingle ? single_rref_default_tol(R.data<keel::c64>(), M, N) : -1.0);
        const keel::usize rankVal = keel::linalg::rref(
            keel::MutMatRef<keel::c64>({R.dataMut<keel::c64>(), M * N}, M, N),
            cutoff,
            keel::MutArrayRef<keel::usize>(piv_cols.data(), piv_cols.size())).value_or(0);
        R = numkit::coerce::narrowComplex(R, mr);
        if (!outs.empty())
            outs[0] = numkit::coerce::narrowDoubleToSingleIf(R, wantSingle, mr);
        if (outs.size() >= 2u) {
            outs[1] = (rankVal == 0u)
                ? Value::matrix(0u, 0u, ValueType::DOUBLE, mr)
                : fromIndices0Based(piv_cols.as_ref().slice(0u, rankVal), /*asRow=*/true, mr);
        }
        return;
    }

    Value R = Value::matrix(M, N, ValueType::DOUBLE, mr);
    keel::copy(Aw.data<keel::f64>(), Aw.data<keel::f64>() + M * N, R.dataMut<keel::f64>());
    const keel::f64 cutoff = have_tol ? tol_user
        : (wantSingle ? single_rref_default_tol(R.data<keel::f64>(), M, N) : -1.0);
    const keel::usize rankVal = keel::linalg::rref(
        keel::MutMatRef<keel::f64>({R.dataMut<keel::f64>(), M * N}, M, N),
        cutoff,
        keel::MutArrayRef<keel::usize>(piv_cols.data(), piv_cols.size())).value_or(0);

    if (!outs.empty())
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(R, wantSingle, mr);
    if (outs.size() >= 2u) {
        outs[1] = (rankVal == 0u)
            ? Value::matrix(0u, 0u, ValueType::DOUBLE, mr)
            : fromIndices0Based(piv_cols.as_ref().slice(0u, rankVal), /*asRow=*/true, mr);
    }
}

void planerot(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!x.dims().isVector() || x.numel() != 2)
        throw Error("planerot: input must be a 2-element vector",
                    0, 0, "planerot", "", "numkit:planerot:BadShape");
    if (x.isComplex())
        throw Error("planerot: complex input not supported",
                    0, 0, "planerot", "", "numkit:planerot:NoComplex");

    const bool wantSingle = (x.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xyv = coerce::viewDouble(x, scratch);

    Value G = Value::matrix(2, 2, ValueType::DOUBLE, mr);
    const bool needY = outs.size() >= 2u;
    Value yo = needY ? Value::matrix(2, 1, ValueType::DOUBLE, mr) : Value();
    keel::discard(keel::linalg::planerot(
        xyv,
        keel::MutMatRef<keel::f64>({G.dataMut<keel::f64>(), 4u}, 2u, 2u),
        needY ? keel::MutArrayRef<keel::f64>(yo.dataMut<keel::f64>(), 2u) : keel::MutArrayRef<keel::f64>{}));
    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(G, wantSingle, mr);
    if (needY) outs[1] = numkit::coerce::narrowDoubleToSingleIf(yo, wantSingle, mr);
}

} // namespace numkit::linalg
