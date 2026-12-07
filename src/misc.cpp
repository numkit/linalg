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
    if (a.dims().is3D())
        throw Error("rref: input must be 2D",
                    0, 0, "rref", "", "numkit:rref:Not2D");

    const bool have_tol = !tol.isUnset();
    const keel::f64 tol_user = have_tol ? tol.toScalar() : 0.0;
    const bool wantSingle = (a.type() == ValueType::SINGLE);
    const keel::usize M = a.dims().rows();
    const keel::usize N = a.dims().cols();
    if (M == 0 || N == 0) {
        if (!outs.empty())
            outs[0] = Value::matrix(M, N, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (outs.size() >= 2u)
            outs[1] = Value::matrix(1, 0, ValueType::DOUBLE, mr);
        return;
    }

    const Value Aw = detail::widenSingleToDouble(a, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> piv_cols(keel::min(M, N), scratch.allocator());

    if (Aw.isComplex()) {
        Value R = Value::complexMatrix(M, N, mr);
        keel::copy(Aw.complexData(), Aw.complexData() + M * N, R.complexDataMut());
        const keel::f64 cutoff = have_tol ? tol_user
            : (wantSingle ? single_rref_default_tol(R.complexData(), M, N) : -1.0);
        const keel::usize rankVal = keel::linalg::rref(
            keel::MutMatRef<keel::c64>({R.complexDataMut(), M * N}, M, N),
            cutoff,
            keel::MutArrayRef<keel::usize>(piv_cols.data(), piv_cols.size())).value_or(0);
        R = detail::narrow_if_real(R, mr);
        if (!outs.empty())
            outs[0] = detail::narrowDoubleToSingleIf(R, wantSingle, mr);
        if (outs.size() >= 2u) {
            outs[1] = (rankVal == 0u)
                ? Value::matrix(0u, 0u, ValueType::DOUBLE, mr)
                : Value::fromIndices0Based(piv_cols.as_ref().slice(0u, rankVal), /*asRow=*/true, mr);
        }
        return;
    }

    Value R = Value::matrix(M, N, ValueType::DOUBLE, mr);
    keel::copy(Aw.doubleData(), Aw.doubleData() + M * N, R.doubleDataMut());
    const keel::f64 cutoff = have_tol ? tol_user
        : (wantSingle ? single_rref_default_tol(R.doubleData(), M, N) : -1.0);
    const keel::usize rankVal = keel::linalg::rref(
        keel::MutMatRef<keel::f64>({R.doubleDataMut(), M * N}, M, N),
        cutoff,
        keel::MutArrayRef<keel::usize>(piv_cols.data(), piv_cols.size())).value_or(0);

    if (!outs.empty())
        outs[0] = detail::narrowDoubleToSingleIf(R, wantSingle, mr);
    if (outs.size() >= 2u) {
        outs[1] = (rankVal == 0u)
            ? Value::matrix(0u, 0u, ValueType::DOUBLE, mr)
            : Value::fromIndices0Based(piv_cols.as_ref().slice(0u, rankVal), /*asRow=*/true, mr);
    }
}

void planerot(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (x.dims().is3D() || x.numel() != 2)
        throw Error("planerot: input must be a 2-element vector",
                    0, 0, "planerot", "", "numkit:planerot:BadShape");
    if (x.isComplex())
        throw Error("planerot: complex input not supported",
                    0, 0, "planerot", "", "numkit:planerot:NoComplex");

    const bool wantSingle = (x.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xyv = x.viewDouble(scratch);
    const keel::f64 xv = xyv[0];
    const keel::f64 yv = xyv[1];

    Value G = Value::matrix(2, 2, ValueType::DOUBLE, mr);
    Value yo = Value::matrix(2, 1, ValueType::DOUBLE, mr);
    keel::f64 *gd = G.doubleDataMut();
    keel::f64 *yd = yo.doubleDataMut();

    if (xv == 0.0 && yv == 0.0) {
        gd[0] = 1.0; gd[1] = 0.0; gd[2] = 0.0; gd[3] = 1.0;
        yd[0] = 0.0; yd[1] = 0.0;
    } else {
        const keel::f64 r = keel::hypot(xv, yv);
        const keel::f64 c = xv / r;
        const keel::f64 s = yv / r;
        gd[0] = c;
        gd[1] = -s;
        gd[2] = s;
        gd[3] = c;
        yd[0] = r;
        yd[1] = 0.0;
    }
    if (!outs.empty()) outs[0] = detail::narrowDoubleToSingleIf(G, wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = detail::narrowDoubleToSingleIf(yo, wantSingle, mr);
}

} // namespace numkit::linalg
