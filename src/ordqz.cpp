// ordqz -- Reorder Generalized Schur decomposition via keel::linalg::ordqz_complex.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::linalg {

namespace {

void ordqz_select(const Value &aa, const Value &bb, const Value &q, const Value &z,
                  const Value &select, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (aa.dims().ndim() != 2 || bb.dims().ndim() != 2 || q.dims().ndim() != 2 || z.dims().ndim() != 2)
        throw Error("ordqz: inputs must be 2D matrices", 0, 0, "ordqz", "", "numkit:ordqz:notMatrix");

    const keel::usize n = keel::as<keel::usize>(aa.dims().dim(0));
    if (n != keel::as<keel::usize>(aa.dims().dim(1)) ||
        keel::as<keel::usize>(bb.dims().dim(0)) != n || keel::as<keel::usize>(bb.dims().dim(1)) != n ||
        keel::as<keel::usize>(q.dims().dim(0)) != n || keel::as<keel::usize>(q.dims().dim(1)) != n ||
        keel::as<keel::usize>(z.dims().dim(0)) != n || keel::as<keel::usize>(z.dims().dim(1)) != n)
        throw Error("ordqz: AA, BB, Q, Z must be n x n square matrices", 0, 0, "ordqz", "", "numkit:ordqz:badDims");

    if (select.numel() != n)
        throw Error("ordqz: select must have length n", 0, 0, "ordqz", "", "numkit:ordqz:badSelect");

    const bool wantSingle = aa.type() == ValueType::SINGLE || bb.type() == ValueType::SINGLE
        || q.type() == ValueType::SINGLE || z.type() == ValueType::SINGLE;
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 4u) outs[3] = Value::matrix(0, 0, rtype, mr);
        return;
    }

    Value AAout = Value::complexMatrix(n, n, mr);
    Value BBout = Value::complexMatrix(n, n, mr);
    Value Qout  = Value::complexMatrix(n, n, mr);
    Value Zout  = Value::complexMatrix(n, n, mr);

    aa.copyAsComplex({AAout.complexDataMut(), n * n});
    bb.copyAsComplex({BBout.complexDataMut(), n * n});
    q.copyAsComplex({Qout.complexDataMut(), n * n});
    z.copyAsComplex({Zout.complexDataMut(), n * n});

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> sel(n, keel::u8(0), scratch.allocator());
    select.copyAsLogicalBytes(sel.as_mut_ref());

    (void)keel::linalg::ordqz_complex(
        sel.as_ref(),
        keel::MutMatRef<keel::c64>({AAout.complexDataMut(), n * n}, n, n),
        keel::MutMatRef<keel::c64>({BBout.complexDataMut(), n * n}, n, n),
        keel::MutMatRef<keel::c64>({Qout.complexDataMut(), n * n}, n, n),
        keel::MutMatRef<keel::c64>({Zout.complexDataMut(), n * n}, n, n),
        mr);

    if (!outs.empty()) outs[0] = detail::narrowDoubleToSingleIf(detail::narrow_if_real(AAout, mr), wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = detail::narrowDoubleToSingleIf(detail::narrow_if_real(BBout, mr), wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = detail::narrowDoubleToSingleIf(detail::narrow_if_real(Qout, mr), wantSingle, mr);
    if (outs.size() >= 4u) outs[3] = detail::narrowDoubleToSingleIf(detail::narrow_if_real(Zout, mr), wantSingle, mr);
}

void ordqz_domain(const Value &aa, const Value &bb, const Value &q, const Value &z,
                  keel::StringRef domain, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(aa.dims().dim(0));
    if (n == 0u) {
        ordqz_select(aa, bb, q, z, Value::matrix(1u, 0u, ValueType::LOGICAL, mr), outs, mr);
        return;
    }

    keel::linalg::EigenClusterDomain dom{};
    if (!keel::linalg::parse_eigen_cluster_domain(domain, dom))
        throw Error(keel::format("ordqz: unknown domain '{}'", domain), 0, 0, "ordqz", "", "numkit:ordqz:badDomain");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> sel(n, keel::u8{0}, scratch.allocator());
    keel::linalg::ordqz_domain_mask(
        aa.viewMatComplex(scratch),
        bb.viewMatComplex(scratch),
        dom,
        sel.as_mut_ref());
    Value select = (n == 1u)
        ? Value::logicalScalar(sel[0] != 0u, mr)
        : Value::fromVector(sel.as_ref(), /*asRow=*/true, ValueType::LOGICAL, mr);

    ordqz_select(aa, bb, q, z, select, outs, mr);
}

} // anonymous namespace

void ordqz(const Value &aa, const Value &bb, const Value &q, const Value &z,
           const Value &clusters, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (clusters.isChar() || clusters.isString()) {
        ordqz_domain(aa, bb, q, z, clusters.toString(), outs, mr);
    } else {
        ordqz_select(aa, bb, q, z, clusters, outs, mr);
    }
}

} // namespace numkit::linalg
