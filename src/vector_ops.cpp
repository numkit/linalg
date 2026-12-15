// cross / dot / kron implementations and public linear-algebra wrappers.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/linalg.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/coercions.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::linalg {

static Value narrowKronToInteger(const Value &d, ValueType vt,
                                 keel::Allocator *mr)
{
    return coerce::convertSaturateRound(d, vt, mr);
}

static ValueType kronIntegerClass(const Value &a, const Value &b)
{
    const bool aInt = isIntegerType(a.type());
    const bool bInt = isIntegerType(b.type());
    auto realScalarDouble = [](const Value &v) {
        return v.numel() == 1 && v.type() == ValueType::DOUBLE;
    };
    if (aInt && bInt && a.type() == b.type()) return a.type();
    if (aInt && !bInt && realScalarDouble(b)) return a.type();
    if (bInt && !aInt && realScalarDouble(a)) return b.type();
    return ValueType::DOUBLE;
}

static ValueType crossIntegerClass(const Value &a, const Value &b)
{
    const bool aInt = isIntegerType(a.type());
    const bool bInt = isIntegerType(b.type());
    if (aInt && bInt && a.type() == b.type()) return a.type();
    if (aInt && b.type() == ValueType::DOUBLE) return a.type();
    if (bInt && a.type() == ValueType::DOUBLE) return b.type();
    return ValueType::DOUBLE;
}

static Value crossToDouble(const Value &v, keel::Allocator *mr)
{
    return numkit::coerce::toDoubleValue(v, mr);
}

static Value crossIntegerSaturating(const Value &a, const Value &b, keel::i32 crossDim,
                                    ValueType outType, keel::usize nr, keel::usize nc,
                                    keel::Allocator *mr)
{
    keel::f64 lo = 0.0, hi = 0.0;
    keel::discard(tryIntTypeRange(outType, lo, hi));
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value dbl = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    keel::linalg::cross_2d_saturating(
        coerce::viewMatDouble(a, scratch), coerce::viewMatDouble(b, scratch),
        keel::as<keel::usize>(crossDim), lo, hi,
        keel::MutMatRef<keel::f64>({dbl.dataMut<keel::f64>(), nr * nc}, nr, nc));
    return narrowKronToInteger(dbl, outType, mr);
}

// Core cross-product along crossDim (0 = each column is a 3-vec, 1 = each row is a 3-vec).
static Value crossCore(const Value &a, const Value &b, keel::i32 crossDim,
                       keel::Allocator *mr)
{
    const keel::usize nr = a.dims().rows();
    const keel::usize nc = a.dims().cols();
    const keel::usize axis = keel::as<keel::usize>(crossDim);
    const bool wantSingle = (detail::isSingleFloat(a) || detail::isSingleFloat(b))
        && !isIntegerType(a.type()) && !isIntegerType(b.type());

    if (a.isComplex() || b.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto outc = Value::matrix(nr, nc, ValueType::COMPLEX, mr);
        keel::linalg::cross_2d(
            coerce::viewMatComplex(a, scratch), coerce::viewMatComplex(b, scratch),
            axis, keel::MutMatRef<keel::c64>({outc.dataMut<keel::c64>(), nr * nc}, nr, nc));
        return numkit::coerce::narrowDoubleToSingleIf(outc, wantSingle, mr);
    }

    const ValueType intClass = crossIntegerClass(a, b);
    if (intClass != ValueType::DOUBLE)
        return crossIntegerSaturating(a, b, crossDim, intClass, nr, nc, mr);
    Value aHold = crossToDouble(a, mr), bHold = crossToDouble(b, mr);

    auto out = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    keel::linalg::cross_2d(
        keel::MatRef<keel::f64>({aHold.data<keel::f64>(), nr * nc}, nr, nc),
        keel::MatRef<keel::f64>({bHold.data<keel::f64>(), nr * nc}, nr, nc),
        axis, keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), nr * nc}, nr, nc));
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

namespace detail {

Value cross_impl(const Value &a, const Value &b, keel::i32 dim, keel::Allocator *mr)
{
    const auto &da = a.dims();
    const auto &db = b.dims();
    if (da.rows() != db.rows() || da.cols() != db.cols())
        throw Error("cross: A and B must have the same shape",
                    0, 0, "cross", "", "numkit:cross:shapeMismatch");
    if (dim == 0) {
        keel::i32 crossDim = 0;
        if (da.rows() == 3)      crossDim = 0;
        else if (da.cols() == 3) crossDim = 1;
        else
            throw Error("cross: A and B must have at least one dimension of length 3",
                        0, 0, "cross", "", "numkit:cross:badSize");
        return crossCore(a, b, crossDim, mr);
    }
    if (da.ndim() > 2 || db.ndim() > 2)
        throw Error("cross: the dim argument supports 2-D inputs only",
                    0, 0, "cross", "", "numkit:cross:rank");
    if (dim != 1 && dim != 2)
        throw Error("cross: dim must be 1 or 2",
                    0, 0, "cross", "", "numkit:cross:badDim");
    const keel::usize lenAlongDim = (dim == 1) ? da.rows() : da.cols();
    if (lenAlongDim != 3)
        throw Error("cross: A and B must have length 3 in the operating dimension",
                    0, 0, "cross", "", "numkit:cross:badSize");
    return crossCore(a, b, dim - 1, mr);
}

Value dot_impl(const Value &a, const Value &b, keel::i32 dim, keel::Allocator *mr)
{
    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    const bool cplx = (a.isComplex() || b.isComplex());

    if (dim == 0 && a.dims().isVector() && b.dims().isVector()) {
        if (a.numel() != b.numel())
            throw Error("dot: A and B must be the same size",
                        0, 0, "dot", "", "numkit:dot:lengthMismatch");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (cplx) {
            const keel::ArrayRef<keel::c64> av = coerce::viewComplex(a, scratch);
            const keel::ArrayRef<keel::c64> bv = coerce::viewComplex(b, scratch);
            return numkit::coerce::narrowDoubleToSingleIf(
                Value::complexScalar(keel::vmath::dot_conj<keel::c64>(bv.data(), av.data(), a.numel()), mr),
                wantSingle, mr);
        }
        const keel::ArrayRef<keel::f64> av = coerce::viewDouble(a, scratch);
        const keel::ArrayRef<keel::f64> bv = coerce::viewDouble(b, scratch);
        return numkit::coerce::narrowDoubleToSingleIf(
            Value::scalar(keel::vmath::dot<keel::f64>(av.data(), bv.data(), a.numel()), mr),
            wantSingle, mr);
    }

    if (a.dims() != b.dims())
        throw Error("dot: A and B must be the same size",
                    0, 0, "dot", "", "numkit:dot:lengthMismatch");

    const auto &da = a.dims();
    const keel::i32 nd = da.ndim();
    if (dim == 0) dim = da.firstNonSingletonDim();
    if (dim < 1)
        throw Error("dot: dim must be a positive integer",
                    0, 0, "dot", "", "numkit:dot:badDim");

    const keel::usize axis = keel::as<keel::usize>(dim - 1);
    const keel::usize len = (dim <= nd) ? keel::as<keel::usize>(da.dim(dim - 1)) : 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize lead = (dim > nd) ? a.numel() : 1u;
    keel::usize trail = 1u;
    if (dim <= nd) {
        keel::Array<keel::usize> dIdx(keel::as<keel::usize>(nd), scratch.allocator());
        keel::iota(dIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(dIdx.as_ref(), [&](keel::usize d0) {
            const keel::usize ext = keel::as<keel::usize>(da.dim(keel::as<keel::i32>(d0)));
            if (d0 < axis) lead *= ext;
            else if (d0 > axis) trail *= ext;
        });
    }

    const Dims outDims = (dim <= nd) ? da.withDim(dim - 1, 1u) : da;
    Value out = Value::forDims(outDims, cplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    if (lead == 0u || trail == 0u || len == 0u)
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);

    keel::Array<keel::usize> tIdx(trail, scratch.allocator());
    keel::iota(tIdx.as_mut_ref(), keel::usize{0});
    const keel::usize pageIn = lead * len;
    if (cplx) {
        const keel::c64 *ap = coerce::viewComplex(a, scratch).data();
        const keel::c64 *bp = coerce::viewComplex(b, scratch).data();
        keel::c64 *op = out.dataMut<keel::c64>();
        keel::for_each(tIdx.as_ref(), [&](keel::usize t) {
            keel::linalg::dot_2d(
                keel::MatRef<keel::c64>({ap + t * pageIn, pageIn}, lead, len),
                keel::MatRef<keel::c64>({bp + t * pageIn, pageIn}, lead, len),
                1u, keel::MutArrayRef<keel::c64>(op + t * lead, lead));
        });
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    const keel::f64 *ap = coerce::viewDouble(a, scratch).data();
    const keel::f64 *bp = coerce::viewDouble(b, scratch).data();
    keel::f64 *op = out.dataMut<keel::f64>();
    keel::for_each(tIdx.as_ref(), [&](keel::usize t) {
        keel::linalg::dot_2d(
            keel::MatRef<keel::f64>({ap + t * pageIn, pageIn}, lead, len),
            keel::MatRef<keel::f64>({bp + t * pageIn, pageIn}, lead, len),
            1u, keel::MutArrayRef<keel::f64>(op + t * lead, lead));
    });
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace detail

Value cross(const Value &a, const Value &b, const Value &dim, keel::Allocator *mr)
{
    const keel::i32 d = (!dim.isUnset() && !dim.isEmpty()) ? argcheck::dimArg(dim, "cross") : 0;
    return numkit::coerce::narrowComplex(detail::cross_impl(a, b, d, mr), mr);
}

Value dot(const Value &a, const Value &b, const Value &dim, keel::Allocator *mr)
{
    const keel::i32 d = (!dim.isUnset() && !dim.isEmpty()) ? argcheck::dimArg(dim, "dot") : 0;
    return numkit::coerce::narrowComplex(detail::dot_impl(a, b, d, mr), mr);
}

Value kron(const Value &a, const Value &b, keel::Allocator *mr)
{
    auto checkKronArg = [](const Value &v) {
        const ValueType t = v.type();
        if (t == ValueType::CELL || t == ValueType::STRUCT
            || t == ValueType::STRING || t == ValueType::FUNC_HANDLE
            || t == ValueType::OBJECT)
            throw Error(keel::format("kron: inputs must be numeric, char, or logical (got a {} array).",
                                     mtypeName(t)),
                        0, 0, "kron", "", "numkit:kron:mustBeNumericCharOrLogical");
    };
    checkKronArg(a);
    checkKronArg(b);
    if (a.dims().ndim() > 2 || b.dims().ndim() > 2)
        throw Error("kron: inputs must be 2-D.",
                    0, 0, "kron", "", "numkit:kron:TwoDInput");
    if (a.isSparse() || b.isSparse())
        return numkit::sparseKron(a, b, mr);
    {
        const bool aInt = isIntegerType(a.type());
        const bool bInt = isIntegerType(b.type());
        auto dblScalar = [](const Value &v) {
            return v.numel() == 1 && v.type() == ValueType::DOUBLE;
        };
        const bool okMix =
            (!aInt && !bInt)
            || (aInt && bInt && a.type() == b.type())
            || (aInt && !bInt && dblScalar(b))
            || (bInt && !aInt && dblScalar(a));
        if (!okMix)
            throw Error("kron: integers can only be combined with "
                        "integers of the same class, or scalar doubles.",
                        0, 0, "kron", "", "numkit:kron:mixedClasses");
    }
    const keel::usize rA = a.dims().rows(), cA = a.dims().cols();
    const keel::usize rB = b.dims().rows(), cB = b.dims().cols();
    const keel::usize rOut = rA * rB, cOut = cA * cB;

    if (a.isComplex() || b.isComplex()) {
        auto outc = Value::matrix(rOut, cOut, ValueType::COMPLEX, mr);
        const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
        if (rOut == 0 || cOut == 0)
            return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(keel::move(outc), mr), wantSingle, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(keel::linalg::kron_2d(
            coerce::viewMatComplex(a, scratch), coerce::viewMatComplex(b, scratch),
            {{outc.dataMut<keel::c64>(), rOut * cOut}, rOut, cOut}));
        return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(keel::move(outc), mr), wantSingle, mr);
    }

    const ValueType intClass = kronIntegerClass(a, b);
    auto out = Value::matrix(rOut, cOut, ValueType::DOUBLE, mr);
    if (rOut == 0 || cOut == 0) {
        Value res = (intClass == ValueType::DOUBLE)
            ? keel::move(out)
            : narrowKronToInteger(out, intClass, mr);
        return numkit::coerce::narrowComplex(keel::move(res), mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(keel::linalg::kron_2d(
        coerce::viewMatDouble(a, scratch), coerce::viewMatDouble(b, scratch),
        {{out.dataMut<keel::f64>(), rOut * cOut}, rOut, cOut}));
    if (intClass != ValueType::DOUBLE)
        return numkit::coerce::narrowComplex(narrowKronToInteger(out, intClass, mr), mr);
    if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE)
        return numkit::coerce::narrowComplex(numkit::coerce::narrowDoubleToSingle(out, mr), mr);
    return numkit::coerce::narrowComplex(keel::move(out), mr);
}

} // namespace numkit::linalg
