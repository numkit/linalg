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
#include <numkit/linalg/svd_sketch.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "linalg_detail.hpp"

namespace numkit::linalg {

keel::Tuple<Value, Value, Value> svdsketch(const Value &A, keel::f64 tol, keel::Allocator *mr)
{
    if (A.dims().ndim() != 2)
        throw Error("svdsketch: input A must be a 2D matrix", 0, 0, "svdsketch", "", "numkit:svdsketch:notMatrix");

    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize min_mn = keel::min(m, n);

    const bool wantSingle = A.type() == ValueType::SINGLE;
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (min_mn == 0) {
        return {Value::matrix(m, 0, rtype, mr),
                Value::matrix(0, 0, rtype, mr),
                Value::matrix(n, 0, rtype, mr)};
    }

    Value Aw = detail::widenSingleToDouble(A, mr);
    const keel::usize l = keel::min(min_mn, keel::as<keel::usize>(15));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    keel::Array<keel::f64> omega(n * l, sa);
    keel::random::Mt19937 gen(42u);
    for (keel::usize i = 0; i < n * l; ++i)
        omega[i] = keel::random::normal_f64(gen);

    keel::Array<keel::f64> uBuf(m * l, sa);
    keel::Array<keel::f64> sBuf(l, sa);
    keel::Array<keel::f64> vBuf(n * l, sa);

    auto res = keel::linalg::svd_sketch(
        keel::MatRef<keel::f64>({Aw.doubleData(), m * n}, m, n),
        keel::MatRef<keel::f64>(omega.as_ref(), n, l),
        tol,
        keel::MutMatRef<keel::f64>({uBuf.data(), m * l}, m, l),
        keel::MutArrayRef<keel::f64>(sBuf.data(), l),
        keel::MutMatRef<keel::f64>({vBuf.data(), n * l}, n, l),
        sa);
    if (!res.is_ok())
        throw Error("svdsketch: SVD failed to converge", 0, 0, "svdsketch", "", "numkit:svdsketch:noConverge");

    const keel::usize rank = *res;
    auto Ur = Value::matrix(m, rank, ValueType::DOUBLE, mr);
    auto Sr = Value::matrix(rank, rank, ValueType::DOUBLE, mr);
    auto Vr = Value::matrix(n, rank, ValueType::DOUBLE, mr);

    keel::copy_n(uBuf.data(), m * rank, Ur.doubleDataMut());
    keel::copy_n(vBuf.data(), n * rank, Vr.doubleDataMut());
    keel::f64 *srd = Sr.doubleDataMut();
    keel::fill_n(srd, rank * rank, 0.0);
    for (keel::usize j = 0; j < rank; ++j)
        srd[j + j * rank] = sBuf[j];

    return {detail::narrowDoubleToSingleIf(Ur, wantSingle, mr),
            detail::narrowDoubleToSingleIf(Sr, wantSingle, mr),
            detail::narrowDoubleToSingleIf(Vr, wantSingle, mr)};
}

keel::Tuple<Value, Value, Value> svdappend(const Value &U, const Value &S, const Value &V,
                                           const Value &A_new, keel::Allocator *mr)
{
    if (U.dims().ndim() != 2 || S.dims().ndim() != 2 || V.dims().ndim() != 2 || A_new.dims().ndim() != 2)
        throw Error("svdappend: inputs must be 2D matrices", 0, 0, "svdappend", "", "numkit:svdappend:notMatrix");

    const keel::usize m = keel::as<keel::usize>(U.dims().dim(0));
    const keel::usize k = keel::as<keel::usize>(U.dims().dim(1));
    const keel::usize n = keel::as<keel::usize>(V.dims().dim(0));
    const keel::usize p = keel::as<keel::usize>(A_new.dims().dim(1));

    if (keel::as<keel::usize>(A_new.dims().dim(0)) != m)
        throw Error("svdappend: A_new must have the same number of rows as U", 0, 0, "svdappend", "", "numkit:svdappend:badDims");

    const bool wantSingle = U.type() == ValueType::SINGLE || S.type() == ValueType::SINGLE
        || V.type() == ValueType::SINGLE || A_new.type() == ValueType::SINGLE;
    Value Uw = detail::widenSingleToDouble(U, mr);
    Value Sw = detail::widenSingleToDouble(S, mr);
    Value Vw = detail::widenSingleToDouble(V, mr);
    Value A_neww = detail::widenSingleToDouble(A_new, mr);

    const keel::usize dim = k + p;
    const keel::usize n_new = n + p;
    auto U_out = Value::matrix(m, dim, ValueType::DOUBLE, mr);
    auto S_out = Value::matrix(dim, dim, ValueType::DOUBLE, mr);
    auto V_out = Value::matrix(n_new, dim, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> sVec(dim, scratch.allocator());

    if (!keel::linalg::svd_append(
            keel::MatRef<keel::f64>({Uw.doubleData(), m * k}, m, k),
            keel::MatRef<keel::f64>({Sw.doubleData(), k * k}, k, k),
            keel::MatRef<keel::f64>({Vw.doubleData(), n * k}, n, k),
            keel::MatRef<keel::f64>({A_neww.doubleData(), m * p}, m, p),
            keel::MutMatRef<keel::f64>({U_out.doubleDataMut(), m * dim}, m, dim),
            keel::MutArrayRef<keel::f64>(sVec.data(), dim),
            keel::MutMatRef<keel::f64>({V_out.doubleDataMut(), n_new * dim}, n_new, dim),
            scratch.allocator()).is_ok()) {
        throw Error("svdappend: incremental update failed", 0, 0, "svdappend", "", "numkit:svdappend:failed");
    }

    keel::f64 *sd = S_out.doubleDataMut();
    keel::fill_n(sd, dim * dim, 0.0);
    for (keel::usize j = 0; j < dim; ++j)
        sd[j + j * dim] = sVec[j];

    return {detail::narrowDoubleToSingleIf(U_out, wantSingle, mr),
            detail::narrowDoubleToSingleIf(S_out, wantSingle, mr),
            detail::narrowDoubleToSingleIf(V_out, wantSingle, mr)};
}

} // namespace numkit::linalg
