// toolboxes/linalg/src/schur_convert.cpp
//
// cdf2rdf / rsf2csf — Value adapters over keel::linalg::cdf2rdf / keel::linalg::rsf2csf.

#include <keel/core.h>
#include <keel/tuple.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/linalg.h>
#include <numkit/linalg.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>


namespace numkit::linalg {

void cdf2rdf(const Value &v, const Value &d, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (v.dims().ndim() != 2 || d.dims().ndim() != 2)
        throw Error("cdf2rdf: V and D must be 2-D matrices",
                    0, 0, "cdf2rdf", "", "numkit:cdf2rdf:notMatrix");
    const keel::usize n = keel::as<keel::usize>(d.dims().dim(0));
    if (n != keel::as<keel::usize>(d.dims().dim(1)))
        throw Error("cdf2rdf: D must be square",
                    0, 0, "cdf2rdf", "", "numkit:cdf2rdf:notSquare");
    if (keel::as<keel::usize>(v.dims().dim(0)) != n
        || keel::as<keel::usize>(v.dims().dim(1)) != n)
        throw Error("cdf2rdf: V and D shape mismatch",
                    0, 0, "cdf2rdf", "", "numkit:cdf2rdf:shapeMismatch");
    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto Vv = v.viewComplex(scratch);
    auto Dv = d.viewComplex(scratch);

    auto VRout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    auto DRout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    if (!keel::linalg::cdf2rdf(
            keel::MatRef<keel::c64>(Vv, n, n),
            keel::MatRef<keel::c64>(Dv, n, n),
            keel::MutMatRef<keel::f64>({VRout.doubleDataMut(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({DRout.doubleDataMut(), n * n}, n, n)).is_ok()) {
        throw Error("cdf2rdf: complex eigenvalues must come in conjugate pairs",
                    0, 0, "cdf2rdf", "", "numkit:cdf2rdf:badPair");
    }
    if (!outs.empty()) outs[0] = keel::move(VRout);
    if (outs.size() >= 2u) outs[1] = keel::move(DRout);
}

void rsf2csf(const Value &u, const Value &t, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (u.dims().ndim() != 2 || t.dims().ndim() != 2)
        throw Error("rsf2csf: UR and TR must be 2-D matrices",
                    0, 0, "rsf2csf", "", "numkit:rsf2csf:notMatrix");
    const keel::usize n = keel::as<keel::usize>(t.dims().dim(0));
    if (n != keel::as<keel::usize>(t.dims().dim(1)))
        throw Error("rsf2csf: TR must be square",
                    0, 0, "rsf2csf", "", "numkit:rsf2csf:notSquare");
    if (keel::as<keel::usize>(u.dims().dim(0)) != n
        || keel::as<keel::usize>(u.dims().dim(1)) != n)
        throw Error("rsf2csf: UR and TR shape mismatch",
                    0, 0, "rsf2csf", "", "numkit:rsf2csf:shapeMismatch");
    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, ValueType::COMPLEX, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0, 0, ValueType::COMPLEX, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto Ur = u.viewMatDouble(scratch);
    auto Tr = t.viewMatDouble(scratch);

    auto Uout = Value::matrix(n, n, ValueType::COMPLEX, mr);
    auto Tout = Value::matrix(n, n, ValueType::COMPLEX, mr);
    (void)keel::linalg::rsf2csf(
        Ur,
        Tr,
        keel::MutMatRef<keel::c64>({Uout.complexDataMut(), n * n}, n, n),
        keel::MutMatRef<keel::c64>({Tout.complexDataMut(), n * n}, n, n));
    if (!outs.empty()) outs[0] = keel::move(Uout);
    if (outs.size() >= 2u) outs[1] = keel::move(Tout);
}

} // namespace numkit::linalg
