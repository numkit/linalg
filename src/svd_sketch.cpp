// linalg/src/svd_sketch.cpp
//
// svdsketch & svdappend — Value adapters over keel::linalg::svd_sketch and svd_append.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/random.h>
#include <keel/tuple.h>
#include <numkit/linalg.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

#include "linalg_internal.hpp"

namespace numkit::linalg {

void svdsketch(const Value &a, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (a.dims().ndim() != 2)
        throw Error("svdsketch: input A must be a 2D matrix", 0, 0, "svdsketch", "", "numkit:svdsketch:notMatrix");

    const keel::f64 tolVal = (!tol.isUnset() && !tol.isEmpty()) ? tol.toScalar() : 1e-6;
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    const keel::usize min_mn = keel::min(m, n);

    const bool wantSingle = a.type() == ValueType::SINGLE;
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (min_mn == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(m, 0, rtype, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(n, 0, rtype, mr);
        return;
    }

    Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    const keel::usize l = keel::min(min_mn, keel::as<keel::usize>(15));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    keel::Array<keel::f64> omega(n * l, sa);
    keel::random::Mt19937 gen(42u);
    keel::random::fill_normal(gen, omega.as_mut_ref());

    keel::Array<keel::f64> uBuf(m * l, sa);
    keel::Array<keel::f64> sBuf(l, sa);
    keel::Array<keel::f64> vBuf(n * l, sa);

    auto res = keel::linalg::svd_sketch(
        keel::MatRef<keel::f64>({Aw.data<keel::f64>(), m * n}, m, n),
        keel::MatRef<keel::f64>(omega.as_ref(), n, l),
        tolVal,
        keel::MutMatRef<keel::f64>({uBuf.data(), m * l}, m, l),
        keel::MutArrayRef<keel::f64>(sBuf.data(), l),
        keel::MutMatRef<keel::f64>({vBuf.data(), n * l}, n, l),
        sa);
    if (!res.is_ok())
        throw Error("svdsketch: SVD failed to converge", 0, 0, "svdsketch", "", "numkit:svdsketch:noConverge");

    const keel::usize rankVal = *res;
    auto Ur = Value::matrix(m, rankVal, ValueType::DOUBLE, mr);
    auto Vr = Value::matrix(n, rankVal, ValueType::DOUBLE, mr);

    keel::copy_n(uBuf.data(), m * rankVal, Ur.dataMut<keel::f64>());
    keel::copy_n(vBuf.data(), n * rankVal, Vr.dataMut<keel::f64>());
    auto Sr = fromDiag(sBuf.as_ref().slice(0u, rankVal), mr);

    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(Ur, wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(Sr, wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(Vr, wantSingle, mr);
}

void svdappend(const Value &u, const Value &s, const Value &v,
               const Value &a_new, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (u.dims().ndim() != 2 || s.dims().ndim() != 2 || v.dims().ndim() != 2 || a_new.dims().ndim() != 2)
        throw Error("svdappend: inputs must be 2D matrices", 0, 0, "svdappend", "", "numkit:svdappend:notMatrix");

    const keel::usize m = keel::as<keel::usize>(u.dims().dim(0));
    const keel::usize k = keel::as<keel::usize>(u.dims().dim(1));
    const keel::usize n = keel::as<keel::usize>(v.dims().dim(0));
    const keel::usize p = keel::as<keel::usize>(a_new.dims().dim(1));

    if (keel::as<keel::usize>(a_new.dims().dim(0)) != m)
        throw Error("svdappend: A_new must have the same number of rows as U", 0, 0, "svdappend", "", "numkit:svdappend:badDims");

    const bool wantSingle = u.type() == ValueType::SINGLE || s.type() == ValueType::SINGLE
        || v.type() == ValueType::SINGLE || a_new.type() == ValueType::SINGLE;
    Value Uw = numkit::coerce::widenSingleToDouble(u, mr);
    Value Sw = numkit::coerce::widenSingleToDouble(s, mr);
    Value Vw = numkit::coerce::widenSingleToDouble(v, mr);
    Value A_neww = numkit::coerce::widenSingleToDouble(a_new, mr);

    const keel::usize dim = k + p;
    const keel::usize n_new = n + p;
    auto U_out = Value::matrix(m, dim, ValueType::DOUBLE, mr);
    auto V_out = Value::matrix(n_new, dim, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> sVec(dim, scratch.allocator());

    if (!keel::linalg::svd_append(
            keel::MatRef<keel::f64>({Uw.data<keel::f64>(), m * k}, m, k),
            keel::MatRef<keel::f64>({Sw.data<keel::f64>(), k * k}, k, k),
            keel::MatRef<keel::f64>({Vw.data<keel::f64>(), n * k}, n, k),
            keel::MatRef<keel::f64>({A_neww.data<keel::f64>(), m * p}, m, p),
            keel::MutMatRef<keel::f64>({U_out.dataMut<keel::f64>(), m * dim}, m, dim),
            keel::MutArrayRef<keel::f64>(sVec.data(), dim),
            keel::MutMatRef<keel::f64>({V_out.dataMut<keel::f64>(), n_new * dim}, n_new, dim),
            scratch.allocator()).is_ok()) {
        throw Error("svdappend: incremental update failed", 0, 0, "svdappend", "", "numkit:svdappend:failed");
    }

    auto S_out = fromDiag(sVec.as_ref(), mr);

    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(U_out, wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(S_out, wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(V_out, wantSingle, mr);
}

} // namespace numkit::linalg
