// toolboxes/linalg/src/vector_ops.cpp
//
// cross / dot / kron â€” implementations and engine adapters.
// Migrated from toolboxes/builtin/src/language/arrays/matrix.cpp.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include <keel/vmath.h>
#include <numkit/linalg/vector_ops.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/parallel_for.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value_type.hpp>


namespace numkit::linalg {

static Value narrowKronToInteger(const Value &d, ValueType vt,
                                 keel::Allocator *mr)
{
    Value r = Value::matrixUninit(d.dims().rows(), d.dims().cols(), vt, mr);
    const keel::usize n = d.numel();
    const keel::f64 *src = d.doubleData();
    switch (vt) {
    case ValueType::INT8:   keel::vmath::convert_saturate_round<keel::i8>(src, r.int8DataMut(), n);   break;
    case ValueType::INT16:  keel::vmath::convert_saturate_round<keel::i16>(src, r.int16DataMut(), n); break;
    case ValueType::INT32:  keel::vmath::convert_saturate_round<keel::i32>(src, r.int32DataMut(), n); break;
    case ValueType::INT64:  keel::vmath::convert_saturate_round<keel::i64>(src, r.int64DataMut(), n); break;
    case ValueType::UINT8:  keel::vmath::convert_saturate_round<keel::u8>(src, r.uint8DataMut(), n);  break;
    case ValueType::UINT16: keel::vmath::convert_saturate_round<keel::u16>(src, r.uint16DataMut(), n); break;
    case ValueType::UINT32: keel::vmath::convert_saturate_round<keel::u32>(src, r.uint32DataMut(), n); break;
    case ValueType::UINT64: keel::vmath::convert_saturate_round<keel::u64>(src, r.uint64DataMut(), n); break;
    default: break;
    }
    return r;
}

// kron's integer-class rule (MATLAB R2025b): the result keeps an integer
// class iff both operands share the same integer class, or one operand is
// integer and the other a real scalar double (the scalar is cast). Mixed
// integer classes, integer + non-scalar double, and integer + logical all
// ERROR in MATLAB; nk stays lenient there and returns double.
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

// Integer range [lo, hi] as doubles, for saturating casts.
static void intTypeRange(ValueType vt, keel::f64 &lo, keel::f64 &hi)
{
    switch (vt) {
    case ValueType::INT8:   lo = keel::Limits<keel::i8>::kMin;   hi = keel::Limits<keel::i8>::kMax;   break;
    case ValueType::INT16:  lo = keel::Limits<keel::i16>::kMin;  hi = keel::Limits<keel::i16>::kMax;  break;
    case ValueType::INT32:  lo = keel::Limits<keel::i32>::kMin;  hi = keel::Limits<keel::i32>::kMax;  break;
    case ValueType::INT64:  lo = keel::as<keel::f64>(keel::Limits<keel::i64>::kMin);  hi = keel::as<keel::f64>(keel::Limits<keel::i64>::kMax);  break;
    case ValueType::UINT8:  lo = 0; hi = keel::Limits<keel::u8>::kMax;  break;
    case ValueType::UINT16: lo = 0; hi = keel::Limits<keel::u16>::kMax; break;
    case ValueType::UINT32: lo = 0; hi = keel::Limits<keel::u32>::kMax; break;
    case ValueType::UINT64: lo = 0; hi = keel::as<keel::f64>(keel::Limits<keel::u64>::kMax); break;
    default:                lo = 0; hi = 0; break;
    }
}

// cross's integer-class rule (MATLAB R2025b): the result keeps an integer
// class iff both operands share the same integer class, or one operand is
// integer and the other a real double (ANY shape â€” unlike kron, because each
// element product is int-scalar Ã— double-scalar, an allowed mix). Different
// integer classes and integer + logical ERROR in MATLAB; nk stays lenient
// there and computes in double.
static ValueType crossIntegerClass(const Value &a, const Value &b)
{
    const bool aInt = isIntegerType(a.type());
    const bool bInt = isIntegerType(b.type());
    if (aInt && bInt && a.type() == b.type()) return a.type();
    if (aInt && b.type() == ValueType::DOUBLE) return a.type();
    if (bInt && a.type() == ValueType::DOUBLE) return b.type();
    return ValueType::DOUBLE;
}

// Element-wise copy of any numeric Value to a fresh DOUBLE Value (via
// elemAsDouble, so integer/logical operands are handled). DOUBLE is returned
// as-is. Used for the lenient double-output cross path.
static Value crossToDouble(const Value &v, keel::Allocator *mr)
{
    return ops::toDoubleArray(v, mr);
}

// Integer-class cross product with MATLAB's per-operation saturating integer
// arithmetic: each element product saturates to the int range BEFORE the
// subtraction, and the subtraction saturates too. e.g. cross(int8([100 100 0]),
// int8([0 100 100])) = [127 -127 127], not [127 -128 127]. Operands are read
// class-agnostically (elemAsDouble); the result is narrowed to outType.
static Value crossIntegerSaturating(const Value &a, const Value &b, keel::i32 crossDim,
                                    ValueType outType, keel::usize nr, keel::usize nc,
                                    keel::Allocator *mr)
{
    keel::f64 lo, hi;
    intTypeRange(outType, lo, hi);
    auto sat = [lo, hi](keel::f64 v) {
        v = keel::round(v);
        return v < lo ? lo : (v > hi ? hi : v);
    };
    auto comp = [&](keel::f64 p, keel::f64 q, keel::f64 r, keel::f64 s) {
        return sat(sat(p * q) - sat(r * s));
    };
    Value dbl = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    keel::f64 *od = dbl.doubleDataMut();
    auto ga = [&](keel::usize i) { return a.elemAsDouble(i); };
    auto gb = [&](keel::usize i) { return b.elemAsDouble(i); };
    if (crossDim == 0) {
        for (keel::usize c = 0; c < nc; ++c) {
            const keel::usize base = c * 3;
            const keel::f64 a0 = ga(base), a1 = ga(base + 1), a2 = ga(base + 2);
            const keel::f64 b0 = gb(base), b1 = gb(base + 1), b2 = gb(base + 2);
            od[base]     = comp(a1, b2, a2, b1);
            od[base + 1] = comp(a2, b0, a0, b2);
            od[base + 2] = comp(a0, b1, a1, b0);
        }
    } else {
        for (keel::usize r = 0; r < nr; ++r) {
            const keel::f64 a0 = ga(r), a1 = ga(r + nr), a2 = ga(r + 2 * nr);
            const keel::f64 b0 = gb(r), b1 = gb(r + nr), b2 = gb(r + 2 * nr);
            od[r]          = comp(a1, b2, a2, b1);
            od[r + nr]     = comp(a2, b0, a0, b2);
            od[r + 2 * nr] = comp(a0, b1, a1, b0);
        }
    }
    return narrowKronToInteger(dbl, outType, mr);
}

// Core cross-product along crossDim (0 = each column is a 3-vec / MATLAB
// dim 1; 1 = each row is a 3-vec / MATLAB dim 2). Shape already validated.
static Value crossCore(const Value &a, const Value &b, keel::i32 crossDim,
                       keel::Allocator *mr)
{
    const keel::usize nr = a.dims().rows();
    const keel::usize nc = a.dims().cols();

    // Complex cross-product â€” ordinary complex arithmetic, NO conjugation
    // (unlike dot). Either operand complex takes this path; reals -> z+0i.
    if (a.type() == ValueType::COMPLEX || b.type() == ValueType::COMPLEX) {
        const bool aCx = (a.type() == ValueType::COMPLEX);
        const bool bCx = (b.type() == ValueType::COMPLEX);
        auto ga = [&](keel::usize i) {
            return aCx ? a.complexData()[i] : keel::c64(a.elemAsDouble(i), 0.0);
        };
        auto gb = [&](keel::usize i) {
            return bCx ? b.complexData()[i] : keel::c64(b.elemAsDouble(i), 0.0);
        };
        auto outc = Value::matrix(nr, nc, ValueType::COMPLEX, mr);
        keel::c64 *oc = outc.complexDataMut();
        if (crossDim == 0) {
            for (keel::usize c = 0; c < nc; ++c) {
                const keel::usize base = c * 3;
                const keel::c64 a0 = ga(base), a1 = ga(base + 1), a2 = ga(base + 2);
                const keel::c64 b0 = gb(base), b1 = gb(base + 1), b2 = gb(base + 2);
                oc[base    ] = a1 * b2 - a2 * b1;
                oc[base + 1] = a2 * b0 - a0 * b2;
                oc[base + 2] = a0 * b1 - a1 * b0;
            }
        } else {
            for (keel::usize r = 0; r < nr; ++r) {
                const keel::c64 a0 = ga(r), a1 = ga(r + nr), a2 = ga(r + 2 * nr);
                const keel::c64 b0 = gb(r), b1 = gb(r + nr), b2 = gb(r + 2 * nr);
                oc[r           ] = a1 * b2 - a2 * b1;
                oc[r +     nr  ] = a2 * b0 - a0 * b2;
                oc[r + 2 * nr  ] = a0 * b1 - a1 * b0;
            }
        }
        return outc;
    }

    // Integer/logical operands: same int class (or int + double) preserves the
    // integer class with per-op saturation; other mixes (different int classes,
    // int + logical) are lenient -> computed in double.
    const ValueType intClass = crossIntegerClass(a, b);
    if (intClass != ValueType::DOUBLE)
        return crossIntegerSaturating(a, b, crossDim, intClass, nr, nc, mr);
    Value aHold = crossToDouble(a, mr), bHold = crossToDouble(b, mr);

    auto out = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    const keel::f64 *ad = aHold.doubleData();
    const keel::f64 *bd = bHold.doubleData();
    keel::f64 *od = out.doubleDataMut();

    if (crossDim == 0) {
        // 3xN: column-major storage, so col c starts at c*3.
        const keel::usize batches = nc;
        for (keel::usize c = 0; c < batches; ++c) {
            const keel::usize base = c * 3;
            const keel::f64 a0 = ad[base], a1 = ad[base + 1], a2 = ad[base + 2];
            const keel::f64 b0 = bd[base], b1 = bd[base + 1], b2 = bd[base + 2];
            od[base    ] = a1 * b2 - a2 * b1;
            od[base + 1] = a2 * b0 - a0 * b2;
            od[base + 2] = a0 * b1 - a1 * b0;
        }
    } else {
        // Nx3: column-major, so element (r, k) at r + k*nr.
        const keel::usize batches = nr;
        for (keel::usize r = 0; r < batches; ++r) {
            const keel::f64 a0 = ad[r], a1 = ad[r + nr], a2 = ad[r + 2 * nr];
            const keel::f64 b0 = bd[r], b1 = bd[r + nr], b2 = bd[r + 2 * nr];
            od[r           ] = a1 * b2 - a2 * b1;
            od[r +     nr  ] = a2 * b0 - a0 * b2;
            od[r + 2 * nr  ] = a0 * b1 - a1 * b0;
        }
    }
    return out;
}

Value cross(const Value &a, const Value &b, keel::Allocator *mr)
{
    // MATLAB: cross(A, B) operates along the FIRST dimension of size 3.
    // Common shapes: 1x3, 3x1, 3xN, Nx3. Result has the same shape as inputs.
    const auto &da = a.dims();
    const auto &db = b.dims();
    if (da.rows() != db.rows() || da.cols() != db.cols())
        throw Error("cross: A and B must have the same shape",
                     0, 0, "cross", "", "numkit:cross:shapeMismatch");
    keel::i32 crossDim;
    if (da.rows() == 3)      crossDim = 0; // each column is a 3-vec (dim 1)
    else if (da.cols() == 3) crossDim = 1; // each row is a 3-vec (dim 2)
    else
        throw Error("cross: A and B must have at least one dimension of length 3",
                     0, 0, "cross", "", "numkit:cross:badSize");
    return crossCore(a, b, crossDim, mr);
}

Value cross(const Value &a, const Value &b, keel::i32 dim, keel::Allocator *mr)
{
    if (dim == 0) return cross(a, b, mr);   // default: first length-3 dimension
    const auto &da = a.dims();
    const auto &db = b.dims();
    if (da.rows() != db.rows() || da.cols() != db.cols())
        throw Error("cross: A and B must have the same shape",
                     0, 0, "cross", "", "numkit:cross:shapeMismatch");
    if (da.is3D() || db.is3D())
        throw Error("cross: the dim argument supports 2-D inputs only",
                     0, 0, "cross", "", "numkit:cross:rank");
    if (dim != 1 && dim != 2)
        throw Error("cross: dim must be 1 or 2",
                     0, 0, "cross", "", "numkit:cross:badDim");
    // MATLAB: A and B must have length 3 along the operating dimension.
    const keel::usize lenAlongDim = (dim == 1) ? da.rows() : da.cols();
    if (lenAlongDim != 3)
        throw Error("cross: A and B must have length 3 in the operating dimension",
                     0, 0, "cross", "", "numkit:cross:badSize");
    return crossCore(a, b, /*crossDim=*/dim - 1, mr);
}

Value dot(const Value &a, const Value &b, keel::Allocator *mr)
{
    if (a.numel() != b.numel())
        throw Error("dot: A and B must be the same size",
                     0, 0, "dot", "", "numkit:dot:lengthMismatch");
    const auto &da = a.dims();
    const keel::usize H = da.rows(), W = da.cols();
    // Vectors (row or column) -> a single scalar.
    const bool isVector = (!da.is3D()) && (H == 1 || W == 1);

    // MATLAB: dot conjugates the FIRST argument â€” dot(a,b) = sum(conj(a).*b).
    // Complex inputs (either operand) take the complex path; the result is
    // complex (per-column for matrices). The real path below drops to scalar
    // doubles via elemAsDouble, which would discard the imaginary part.
    if (a.type() == ValueType::COMPLEX || b.type() == ValueType::COMPLEX) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::c64> av = a.viewComplex(scratch);
        const keel::ArrayRef<keel::c64> bv = b.viewComplex(scratch);
        const keel::c64 *pa = av.data();
        const keel::c64 *pb = bv.data();
        if (isVector)
            return Value::complexScalar(keel::vmath::dot_conj<keel::c64>(pb, pa, a.numel()), mr);
        Value out = Value::matrixUninit(1, W, ValueType::COMPLEX, mr);
        keel::c64 *od = out.complexDataMut();
        const keel::usize thresh = (H * W >= 32768u && W >= 2u) ? 2u : (W + 1u);
        numkit::detail::parallel_for(W, thresh,
            [=](keel::usize j0, keel::usize j1) {
                for (keel::usize j = j0; j < j1; ++j)
                    od[j] = keel::vmath::dot_conj<keel::c64>(pb + j * H, pa + j * H, H);
            }, numkit::detail::kElementwiseMaxWorkers);
        return out;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = a.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = b.viewDouble(scratch);
    const keel::f64 *pa = av.data();
    const keel::f64 *pb = bv.data();
    if (isVector)
        return Value::scalar(keel::vmath::dot<keel::f64>(pa, pb, a.numel()), mr);
    Value out = Value::matrixUninit(1, W, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    const keel::usize thresh = (H * W >= 65536u && W >= 2u) ? 2u : (W + 1u);
    numkit::detail::parallel_for(W, thresh,
        [=](keel::usize j0, keel::usize j1) {
            for (keel::usize j = j0; j < j1; ++j)
                od[j] = keel::vmath::dot<keel::f64>(pa + j * H, pb + j * H, H);
        }, numkit::detail::kElementwiseMaxWorkers);
    return out;
}

Value dot(const Value &a, const Value &b, keel::i32 dim, keel::Allocator *mr)
{
    if (dim == 0)
        return dot(a, b, mr);   // default (vector → scalar, matrix → per-column)
    if (dim != 1 && dim != 2)
        throw Error("dot: dim must be 1 or 2",
                     0, 0, "dot", "", "numkit:dot:badDim");
    if (a.numel() != b.numel() || a.dims().rows() != b.dims().rows()
        || a.dims().cols() != b.dims().cols())
        throw Error("dot: A and B must be the same size",
                     0, 0, "dot", "", "numkit:dot:lengthMismatch");
    if (a.dims().is3D() || b.dims().is3D())
        throw Error("dot: the dim argument supports 2-D inputs only",
                     0, 0, "dot", "", "numkit:dot:rank");

    const keel::usize H = a.dims().rows(), W = a.dims().cols();
    const keel::usize outR = (dim == 1) ? 1 : H;
    const keel::usize outC = (dim == 1) ? W : 1;
    const bool cplx = (a.type() == ValueType::COMPLEX || b.type() == ValueType::COMPLEX);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (cplx) {
        const keel::ArrayRef<keel::c64> av = a.viewComplex(scratch);
        const keel::ArrayRef<keel::c64> bv = b.viewComplex(scratch);
        Value out = Value::matrixUninit(outR, outC, ValueType::COMPLEX, mr);
        keel::c64 *od = out.complexDataMut();
        if (dim == 1) {
            for (keel::usize j = 0; j < W; ++j)
                od[j] = keel::vmath::dot_conj<keel::c64>(bv.data() + j * H, av.data() + j * H, H);
        } else {
            for (keel::usize i = 0; i < H; ++i) {
                keel::c64 s(0.0, 0.0);
                for (keel::usize j = 0; j < W; ++j) s += keel::conj(av[j * H + i]) * bv[j * H + i];
                od[i] = s;
            }
        }
        return out;
    }

    const keel::ArrayRef<keel::f64> av = a.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = b.viewDouble(scratch);
    Value out = Value::matrixUninit(outR, outC, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    if (dim == 1) {
        for (keel::usize j = 0; j < W; ++j)
            od[j] = keel::vmath::dot<keel::f64>(av.data() + j * H, bv.data() + j * H, H);
    } else {
        for (keel::usize i = 0; i < H; ++i) {
            keel::f64 s = 0.0;
            for (keel::usize j = 0; j < W; ++j) s += av[j * H + i] * bv[j * H + i];
            od[i] = s;
        }
    }
    return out;
}

Value kron(const Value &a, const Value &b, keel::Allocator *mr)
{
    for (const Value *v : {&a, &b}) {
        const ValueType t = v->type();
        if (t == ValueType::CELL || t == ValueType::STRUCT
            || t == ValueType::STRING || t == ValueType::FUNC_HANDLE
            || t == ValueType::OBJECT)
            throw Error(keel::format("kron: inputs must be numeric, char, or logical (got a {} array).",
                                     mtypeName(t)),
                        0, 0, "kron", "", "numkit:kron:mustBeNumericCharOrLogical");
    }
    if (a.dims().ndim() > 2 || b.dims().ndim() > 2)
        throw Error("kron: inputs must be 2-D.",
                     0, 0, "kron", "", "numkit:kron:TwoDInput");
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

    if (a.type() == ValueType::COMPLEX || b.type() == ValueType::COMPLEX) {
        auto outc = Value::matrix(rOut, cOut, ValueType::COMPLEX, mr);
        if (rOut == 0 || cOut == 0) return outc;
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::c64> av = a.viewComplex(scratch);
        const keel::ArrayRef<keel::c64> bv = b.viewComplex(scratch);
        keel::c64 *dst = outc.complexDataMut();
        for (keel::usize ja = 0; ja < cA; ++ja)
            for (keel::usize ia = 0; ia < rA; ++ia) {
                const keel::c64 aElem = av[ia + ja * rA];
                for (keel::usize jb = 0; jb < cB; ++jb) {
                    const keel::usize colOff = (ja * cB + jb) * rOut + ia * rB;
                    const keel::c64 *bCol = bv.data() + jb * rB;
                    for (keel::usize ib = 0; ib < rB; ++ib)
                        dst[colOff + ib] = aElem * bCol[ib];
                }
            }
        return outc;
    }

    const ValueType intClass = kronIntegerClass(a, b);
    auto out = Value::matrix(rOut, cOut, ValueType::DOUBLE, mr);
    if (rOut == 0 || cOut == 0)
        return intClass == ValueType::DOUBLE ? out
                                             : narrowKronToInteger(out, intClass, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = a.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = b.viewDouble(scratch);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize ja = 0; ja < cA; ++ja)
        for (keel::usize ia = 0; ia < rA; ++ia) {
            const keel::f64 aElem = av[ia + ja * rA];
            for (keel::usize jb = 0; jb < cB; ++jb) {
                const keel::usize colOff = (ja * cB + jb) * rOut + ia * rB;
                const keel::f64 *bCol = bv.data() + jb * rB;
                for (keel::usize ib = 0; ib < rB; ++ib)
                    dst[colOff + ib] = aElem * bCol[ib];
            }
        }
    if (intClass != ValueType::DOUBLE)
        return narrowKronToInteger(out, intClass, mr);
    if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE)
        return ops::narrowDoubleToSingle(out, mr);
    return out;
}

// â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
// Engine adapters â€” registered in LinalgLibrary::install
// â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

} // namespace numkit::linalg
