// ordschur -- Reorder Schur decomposition A = U * T * U^H via keel::linalg::ordschur_complex.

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
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace {

void ordschur_select(const Value &u, const Value &t, const Value &select,
                     keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(u, "ordschur", "U", 1);
    argcheck::requireFloat(t, "ordschur", "T", 2);
    {
        const ValueType st = select.type();
        if (st != ValueType::DOUBLE && st != ValueType::COMPLEX
            && st != ValueType::COMPLEX_SINGLE
            && st != ValueType::SINGLE && st != ValueType::LOGICAL
            && !isIntegerType(st))
            throw Error(keel::format("ordschur: input 3 (select) must be a numeric or"
                                     " logical vector (got a {} {} array).",
                                     select.dims().toString(), mtypeName(st)),
                        0, 0, "ordschur", "", "numkit:ordschur:badSelect");
    }
    if (u.dims().ndim() != 2 || t.dims().ndim() != 2)
        throw Error("ordschur: U and T must be 2D matrices", 0, 0, "ordschur", "", "numkit:ordschur:notMatrix");
    const keel::usize n = keel::as<keel::usize>(t.dims().dim(0));
    if (n != keel::as<keel::usize>(t.dims().dim(1)) ||
        keel::as<keel::usize>(u.dims().dim(0)) != n ||
        keel::as<keel::usize>(u.dims().dim(1)) != n)
        throw Error("ordschur: U and T must be n x n square matrices", 0, 0, "ordschur", "", "numkit:ordschur:badDims");

    if (select.numel() != n)
        throw Error("ordschur: select must have length n", 0, 0, "ordschur", "", "numkit:ordschur:badSelect");

    const bool wantSingle = detail::isSingleFloat(u) || detail::isSingleFloat(t);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0, 0, rtype, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> sel(n, scratch.allocator());
    coerce::copyAsLogicalBytes(select, sel.as_mut_ref());

    if (!u.isComplex() && !t.isComplex()) {
        auto U_out = Value::matrix(n, n, ValueType::DOUBLE, mr);
        auto T_out = Value::matrix(n, n, ValueType::DOUBLE, mr);
        coerce::copyAsDouble(u, {U_out.dataMut<keel::f64>(), n * n});
        coerce::copyAsDouble(t, {T_out.dataMut<keel::f64>(), n * n});
        keel::discard(keel::linalg::ordschur_real(
            sel.as_ref(),
            keel::MutMatRef<keel::f64>({U_out.dataMut<keel::f64>(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({T_out.dataMut<keel::f64>(), n * n}, n, n),
            mr));
        if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(U_out, wantSingle, mr);
        if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(T_out, wantSingle, mr);
        return;
    }

    auto U_out = createComplexMatrix(n, n, mr);
    auto T_out = createComplexMatrix(n, n, mr);
    keel::c64 *Uc = U_out.dataMut<keel::c64>();
    keel::c64 *Tc = T_out.dataMut<keel::c64>();

    coerce::copyAsComplex(t, {Tc, n * n});
    coerce::copyAsComplex(u, {Uc, n * n});

    keel::discard(keel::linalg::ordschur_complex(
        sel.as_ref(),
        keel::MutMatRef<keel::c64>({Uc, n * n}, n, n),
        keel::MutMatRef<keel::c64>({Tc, n * n}, n, n),
        mr));

    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(U_out, mr), wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(T_out, mr), wantSingle, mr);
}

void ordschur_domain(const Value &u, const Value &t, keel::StringRef domain,
                     keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(u, "ordschur", "U", 1);
    argcheck::requireFloat(t, "ordschur", "T", 2);
    const keel::usize n = keel::as<keel::usize>(t.dims().dim(0));
    if (n == 0u) {
        ordschur_select(u, t, Value::matrix(1u, 0u, ValueType::LOGICAL, mr), outs, mr);
        return;
    }

    keel::linalg::EigenClusterDomain dom{};
    if (!keel::linalg::parse_eigen_cluster_domain(domain, dom))
        throw Error(keel::format("ordschur: unknown domain keyword '{}'", domain), 0, 0, "ordschur", "", "numkit:ordschur:badDomain");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> sel(n, keel::u8{0}, scratch.allocator());
    if (!t.isComplex()) {
        keel::Array<keel::c64> evals(n, scratch.allocator());
        keel::discard(keel::linalg::schur_quasi_tri_eigvals(coerce::viewMatDouble(t, scratch), evals.as_mut_ref(), 1e-14));
        Value diagEval = fromDiag(evals.as_ref(), n, n, ValueType::COMPLEX, scratch.allocator());
        keel::linalg::ordschur_domain_mask(coerce::viewMatComplex(diagEval, scratch), dom, sel.as_mut_ref());
    } else {
        keel::linalg::ordschur_domain_mask(coerce::viewMatComplex(t, scratch), dom, sel.as_mut_ref());
    }
    Value select = (n == 1u)
        ? Value::logicalScalar(sel[0] != 0u, mr)
        : fromVector(sel.as_ref(), /*asRow=*/true, ValueType::LOGICAL, mr);

    ordschur_select(u, t, select, outs, mr);
}

} // anonymous namespace

void ordschur(const Value &u, const Value &t, const Value &clusters,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (clusters.isText()) {
        keel::String kw = clusters.toString();
        kw.to_ascii_lower_in_place();
        ordschur_domain(u, t, kw.as_ref(), outs, mr);
    } else {
        ordschur_select(u, t, clusters, outs, mr);
    }
}

} // namespace numkit::linalg
