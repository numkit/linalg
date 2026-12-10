// cross / dot / kron implementations and public linear-algebra wrappers.

#include <keel/arena.h>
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
    return Value::convertSaturateRound(d, vt, mr);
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
    return numkit::toDoubleArray(v, mr);
}

static Value crossIntegerSaturating(const Value &a, const Value &b, keel::i32 crossDim,
                                    ValueType outType, keel::usize nr, keel::usize nc,
                                    keel::Allocator *mr)
{
    keel::f64 lo = 0.0, hi = 0.0;
    (void)tryIntTypeRange(outType, lo, hi);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value dbl = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    keel::linalg::cross_2d_saturating(
        a.viewMatDouble(scratch), b.viewMatDouble(scratch),
        keel::as<keel::usize>(crossDim), lo, hi,
        keel::MutMatRef<keel::f64>({dbl.doubleDataMut(), nr * nc}, nr, nc));
    return narrowKronToInteger(dbl, outType, mr);
}

// Core cross-product along crossDim (0 = each column is a 3-vec, 1 = each row is a 3-vec).
static Value crossCore(const Value &a, const Value &b, keel::i32 crossDim,
                       keel::Allocator *mr)
{
    const keel::usize nr = a.dims().rows();
    const keel::usize nc = a.dims().cols();
    const keel::usize axis = keel::as<keel::usize>(crossDim);

    if (a.isComplex() || b.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto outc = Value::matrix(nr, nc, ValueType::COMPLEX, mr);
        keel::linalg::cross_2d(
            a.viewMatComplex(scratch), b.viewMatComplex(scratch),
            axis, keel::MutMatRef<keel::c64>({outc.complexDataMut(), nr * nc}, nr, nc));
        return outc;
    }

    const ValueType intClass = crossIntegerClass(a, b);
    if (intClass != ValueType::DOUBLE)
        return crossIntegerSaturating(a, b, crossDim, intClass, nr, nc, mr);
    Value aHold = crossToDouble(a, mr), bHold = crossToDouble(b, mr);

    auto out = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    keel::linalg::cross_2d(
        keel::MatRef<keel::f64>({aHold.doubleData(), nr * nc}, nr, nc),
        keel::MatRef<keel::f64>({bHold.doubleData(), nr * nc}, nr, nc),
        axis, keel::MutMatRef<keel::f64>({out.doubleDataMut(), nr * nc}, nr, nc));
    return out;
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
    if (dim == 0) {
        if (a.numel() != b.numel())
            throw Error("dot: A and B must be the same size",
                        0, 0, "dot", "", "numkit:dot:lengthMismatch");
        const auto &da = a.dims();
        const keel::usize H = da.rows(), W = da.cols();
        const bool isVector = da.isVector();

        if (a.isComplex() || b.isComplex()) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::c64> av = a.viewComplex(scratch);
            const keel::ArrayRef<keel::c64> bv = b.viewComplex(scratch);
            if (isVector)
                return Value::complexScalar(keel::vmath::dot_conj<keel::c64>(bv.data(), av.data(), a.numel()), mr);
            Value out = Value::matrixUninit(1, W, ValueType::COMPLEX, mr);
            keel::linalg::dot_2d(keel::MatRef<keel::c64>(av, H, W), keel::MatRef<keel::c64>(bv, H, W),
                                 0u, keel::MutArrayRef<keel::c64>(out.complexDataMut(), W));
            return out;
        }

        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> av = a.viewDouble(scratch);
        const keel::ArrayRef<keel::f64> bv = b.viewDouble(scratch);
        if (isVector)
            return Value::scalar(keel::vmath::dot<keel::f64>(av.data(), bv.data(), a.numel()), mr);
        Value out = Value::matrixUninit(1, W, ValueType::DOUBLE, mr);
        keel::linalg::dot_2d(keel::MatRef<keel::f64>(av, H, W), keel::MatRef<keel::f64>(bv, H, W),
                             0u, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), W));
        return out;
    }

    if (dim != 1 && dim != 2)
        throw Error("dot: dim must be 1 or 2",
                    0, 0, "dot", "", "numkit:dot:badDim");
    if (a.numel() != b.numel() || a.dims().rows() != b.dims().rows()
        || a.dims().cols() != b.dims().cols())
        throw Error("dot: A and B must be the same size",
                    0, 0, "dot", "", "numkit:dot:lengthMismatch");
    if (a.dims().ndim() > 2 || b.dims().ndim() > 2)
        throw Error("dot: the dim argument supports 2-D inputs only",
                    0, 0, "dot", "", "numkit:dot:rank");

    const keel::usize H = a.dims().rows(), W = a.dims().cols();
    const keel::usize outR = (dim == 1) ? 1 : H;
    const keel::usize outC = (dim == 1) ? W : 1;
    const keel::usize outLen = outR * outC;
    const keel::usize axis = keel::as<keel::usize>(dim - 1);
    const bool cplx = (a.isComplex() || b.isComplex());

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (cplx) {
        Value out = Value::matrixUninit(outR, outC, ValueType::COMPLEX, mr);
        keel::linalg::dot_2d(a.viewMatComplex(scratch), b.viewMatComplex(scratch),
                             axis, keel::MutArrayRef<keel::c64>(out.complexDataMut(), outLen));
        return out;
    }

    Value out = Value::matrixUninit(outR, outC, ValueType::DOUBLE, mr);
    keel::linalg::dot_2d(a.viewMatDouble(scratch), b.viewMatDouble(scratch),
                         axis, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), outLen));
    return out;
}

} // namespace detail

Value cross(const Value &a, const Value &b, const Value &dim, keel::Allocator *mr)
{
    const keel::i32 d = (!dim.isUnset() && !dim.isEmpty()) ? argcheck::dimArg(dim, "cross") : 0;
    return numkit::narrowComplex(detail::cross_impl(a, b, d, mr), mr);
}

Value dot(const Value &a, const Value &b, const Value &dim, keel::Allocator *mr)
{
    const keel::i32 d = (!dim.isUnset() && !dim.isEmpty()) ? argcheck::dimArg(dim, "dot") : 0;
    return numkit::narrowComplex(detail::dot_impl(a, b, d, mr), mr);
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
            return numkit::narrowDoubleToSingleIf(numkit::narrowComplex(keel::move(outc), mr), wantSingle, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)keel::linalg::kron_2d(
            a.viewMatComplex(scratch), b.viewMatComplex(scratch),
            {{outc.complexDataMut(), rOut * cOut}, rOut, cOut});
        return numkit::narrowDoubleToSingleIf(numkit::narrowComplex(keel::move(outc), mr), wantSingle, mr);
    }

    const ValueType intClass = kronIntegerClass(a, b);
    auto out = Value::matrix(rOut, cOut, ValueType::DOUBLE, mr);
    if (rOut == 0 || cOut == 0) {
        Value res = (intClass == ValueType::DOUBLE)
            ? keel::move(out)
            : narrowKronToInteger(out, intClass, mr);
        return numkit::narrowComplex(keel::move(res), mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)keel::linalg::kron_2d(
        a.viewMatDouble(scratch), b.viewMatDouble(scratch),
        {{out.doubleDataMut(), rOut * cOut}, rOut, cOut});
    if (intClass != ValueType::DOUBLE)
        return numkit::narrowComplex(narrowKronToInteger(out, intClass, mr), mr);
    if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE)
        return numkit::narrowComplex(numkit::narrowDoubleToSingle(out, mr), mr);
    return numkit::narrowComplex(keel::move(out), mr);
}

} // namespace numkit::linalg
