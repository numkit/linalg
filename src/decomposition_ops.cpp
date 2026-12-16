// Solve & arithmetic operations for the builtin `decomposition` class.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/vmath.h>

#include "linalg_internal.hpp"
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg::detail {

using keel::linalg::DecompFactors;
using keel::linalg::DecompKind;

const DecompositionPayload &requireDecompConst(const Value &v, keel::StringRef caller)
{
    if (v.isObject() && numkit::objects::classNameRef(v) == kDecompClass) {
        if (const auto *st = numkit::objects::stateConst(v); st && st->native)
            return *static_cast<const DecompositionPayload *>(st->native.get());
    }
    auto msg = keel::format("{}: invalid decomposition object", caller);
    throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidObject");
}

DecompositionPayload &requireDecompMut(Value &v, keel::StringRef caller)
{
    if (v.isObject() && numkit::objects::classNameRef(v) == kDecompClass) {
        if (auto *st = numkit::objects::stateMut(v); st && st->native)
            return *static_cast<DecompositionPayload *>(st->native.get());
    }
    auto msg = keel::format("{}: invalid decomposition object", caller);
    throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidObject");
}

bool isDecompObject(const Value &v) noexcept
{
    return v.isObject() && numkit::objects::classNameRef(v) == kDecompClass;
}

Value makeDecompValue(keel::Arc<DecompositionPayload> payload, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return numkit::objects::create(kDecompClass, keel::move(st), /*isHandle=*/false, a);
}

Value cloneDecompWithChanges(const DecompositionPayload &src, bool isConjTrans,
                             keel::c64 scaleFactor, bool scaleIsComplex,
                             bool checkCondition, keel::Allocator *mr)
{
    auto *a = mr ? mr : keel::default_allocator();
    auto p = keel::make_arc_in<DecompositionPayload>(a);
    p->factors = src.factors;
    p->isConjTrans = isConjTrans;
    p->scaleFactor = scaleFactor;
    p->scaleIsComplex = scaleIsComplex;
    p->checkCondition = checkCondition;
    return makeDecompValue(keel::move(p), a);
}

namespace {

Value solveRawValue(const DecompositionPayload &p, bool effectiveConjTrans,
                    const Value &b, bool wantComplex, bool wantSingle,
                    keel::Allocator *mr)
{
    const auto &f = *p.factors;
    const keel::usize opRows = effectiveConjTrans ? f.cols : f.rows;
    const keel::usize opCols = effectiveConjTrans ? f.rows : f.cols;
    const keel::usize nrhs = b.dims().cols();

    if (opCols == 0u || nrhs == 0u || opRows == 0u) {
        const ValueType outType = wantComplex ? ValueType::COMPLEX
                                : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(opCols, nrhs, outType, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (!f.is_complex && !b.isComplex()) {
        keel::Array<keel::f64> bBuf(opRows * nrhs, scratch.allocator());
        numkit::coerce::copyAsDouble(b, bBuf.as_mut_ref());
        keel::Array<keel::f64> xBuf(opCols * nrhs, scratch.allocator());
        keel::linalg::solve_decomp_factors<keel::f64>(
            f, effectiveConjTrans, bBuf.data(), nrhs, xBuf.data(), scratch.allocator());

        if (wantComplex)
            return fromBuffer(Dims(opCols, nrhs), xBuf.as_ref(), ValueType::COMPLEX, mr);
        if (wantSingle) {
            Value out = Value::matrixUninit(opCols, nrhs, ValueType::SINGLE, mr);
            keel::vmath::convert<keel::f64, keel::f32>(xBuf.data(), out.dataMut<keel::f32>(), opCols * nrhs);
            return out;
        }
        Value out = Value::matrixUninit(opCols, nrhs, ValueType::DOUBLE, mr);
        keel::copy_n(xBuf.data(), opCols * nrhs, out.dataMut<keel::f64>());
        return out;
    }

    if (!f.is_complex && b.isComplex()) {
        const auto bv = numkit::coerce::viewComplex(b, scratch);
        keel::Array<keel::f64> bre(opRows * nrhs, scratch.allocator());
        keel::Array<keel::f64> bim(opRows * nrhs, scratch.allocator());
        keel::vmath::unpack_complex(bv.data(), bre.data(), bim.data(), opRows * nrhs);
        keel::Array<keel::f64> xre(opCols * nrhs, scratch.allocator());
        keel::Array<keel::f64> xim(opCols * nrhs, scratch.allocator());
        keel::linalg::solve_decomp_factors<keel::f64>(
            f, effectiveConjTrans, bre.data(), nrhs, xre.data(), scratch.allocator());
        keel::linalg::solve_decomp_factors<keel::f64>(
            f, effectiveConjTrans, bim.data(), nrhs, xim.data(), scratch.allocator());

        Value out = createComplexMatrixUninit(opCols, nrhs, mr);
        keel::vmath::pack_complex(xre.data(), xim.data(), out.dataMut<keel::c64>(), opCols * nrhs);
        return out;
    }

    keel::Array<keel::c64> bBuf(opRows * nrhs, scratch.allocator());
    numkit::coerce::copyAsComplex(b, bBuf.as_mut_ref());
    Value out = createComplexMatrixUninit(opCols, nrhs, mr);
    keel::linalg::solve_decomp_factors<keel::c64>(
        f, effectiveConjTrans, bBuf.data(), nrhs, out.dataMut<keel::c64>(), scratch.allocator());
    return out;
}

void applyInverseScaleInPlace(Value &x, keel::c64 alpha, bool alphaIsComplex, bool wantSingle)
{
    if (!alphaIsComplex && alpha.real() == 1.0)
        return;
    const keel::usize n = x.numel();
    if (n == 0u)
        return;
    if (x.isComplex()) {
        keel::for_each(x.dataMut<keel::c64>(), n, [alpha](keel::c64 &v) { v = v / alpha; });
        return;
    }
    const keel::f64 a = alpha.real();
    if (wantSingle && x.type() == ValueType::SINGLE) {
        keel::for_each(x.dataMut<keel::f32>(), n, [a](keel::f32 &v) {
            v = keel::as<keel::f32>(keel::as<keel::f64>(v) / a);
        });
        return;
    }
    keel::for_each(x.dataMut<keel::f64>(), n, [a](keel::f64 &v) { v /= a; });
}

Value conjTransposeMatrix(const Value &m, keel::Allocator *mr)
{
    const keel::usize r = m.dims().rows();
    const keel::usize c = m.dims().cols();
    if (m.isComplex()) {
        Value out = createComplexMatrixUninit(c, r, mr);
        if (r > 0u && c > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::linalg::blas::transpose_complex_2d<keel::c64>(
                numkit::coerce::viewComplex(m, scratch).data(), out.dataMut<keel::c64>(), r, c, true);
        }
        return out;
    }
    if (m.type() == ValueType::SINGLE) {
        Value out = Value::matrixUninit(c, r, ValueType::SINGLE, mr);
        if (r > 0u && c > 0u) {
            keel::linalg::blas::transpose_bytes_2d(
                m.data<keel::f32>(), out.dataMut<keel::f32>(), r, c, sizeof(keel::f32));
        }
        return out;
    }
    Value out = Value::matrixUninit(c, r, ValueType::DOUBLE, mr);
    if (r > 0u && c > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::linalg::blas::transpose_bytes_2d(
            numkit::coerce::viewDouble(m, scratch).data(), out.dataMut<keel::f64>(), r, c, sizeof(keel::f64));
    }
    return out;
}

void validateRhsMatrix(const Value &b, keel::StringRef caller)
{
    if (isDecompObject(b)) {
        auto msg = keel::format("{}: cannot divide a decomposition by another decomposition", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidSolve");
    }
    if (!b.isNumeric() && !b.isLogical()) {
        auto msg = keel::format("{}: matrix operand must be numeric or logical", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidRHS");
    }
    if (b.dims().ndim() > 2) {
        auto msg = keel::format("{}: matrix operand must be 2-D", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:Not2D");
    }
}

void extractScaleScalar(const Value &s, keel::c64 &valOut, bool &isComplexOut,
                        keel::StringRef caller, keel::StringRef errId)
{
    if (isDecompObject(s) || (!s.isNumeric() && !s.isLogical()) || s.numel() != 1u) {
        auto msg = keel::format("{}: decomposition scaling requires a numeric scalar", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", errId);
    }
    valOut = s.toComplexScalar();
    isComplexOut = s.isComplex() && (valOut.imag() != 0.0);
}

} // namespace

Value doDecompMldivide(const Value &lhs, const Value &rhs, CallContext &ctx)
{
    if (!isDecompObject(lhs))
        throw Error("mldivide: left operand must be a decomposition object",
                    0, 0, "mldivide", "", "numkit:decomposition:InvalidSolve");
    validateRhsMatrix(rhs, "mldivide");
    const auto &p = requireDecompConst(lhs, "mldivide");
    const auto &f = *p.factors;

    if (f.kind == DecompKind::QR && p.isConjTrans)
        throw Error("mldivide: backslash is not supported for conjugate-transposed 'qr' decomposition; use 'cod' or construct decomposition of the transposed matrix",
                    0, 0, "mldivide", "", "numkit:decomposition:QRmldivideTransp");

    const keel::usize opRows = p.isConjTrans ? f.cols : f.rows;
    if (rhs.dims().rows() != opRows) {
        auto msg = keel::format("mldivide: matrix dimensions must agree (expected {} rows, got {})",
                                opRows, rhs.dims().rows());
        throw Error(msg.c_str(), 0, 0, "mldivide", "", "numkit:decomposition:DimMismatch");
    }

    const bool wantComplex = f.is_complex || p.scaleIsComplex || rhs.isComplex();
    const bool wantSingle = !wantComplex && (f.is_single || rhs.type() == ValueType::SINGLE);
    Value x = solveRawValue(p, p.isConjTrans, rhs, wantComplex, wantSingle, decompCtxAllocator(ctx));
    const keel::c64 alpha = p.isConjTrans ? keel::conj(p.scaleFactor) : p.scaleFactor;
    applyInverseScaleInPlace(x, alpha, p.scaleIsComplex, wantSingle);
    return x;
}

Value doDecompMrdivide(const Value &lhs, const Value &rhs, CallContext &ctx)
{
    keel::Allocator *mr = decompCtxAllocator(ctx);
    if (isDecompObject(lhs)) {
        const auto &p = requireDecompConst(lhs, "mrdivide");
        keel::c64 s{1.0, 0.0};
        bool sCpx = false;
        extractScaleScalar(rhs, s, sCpx, "mrdivide", "numkit:decomposition:InvalidDiv");
        const keel::c64 ns = p.scaleFactor / s;
        return cloneDecompWithChanges(p, p.isConjTrans, ns, (ns.imag() != 0.0), p.checkCondition, mr);
    }

    validateRhsMatrix(lhs, "mrdivide");
    const auto &p = requireDecompConst(rhs, "mrdivide");
    const auto &f = *p.factors;

    if (f.kind == DecompKind::QR && !p.isConjTrans)
        throw Error("mrdivide: forward slash is supported only for transposed 'qr' decomposition; use 'cod' or construct decomposition of the transposed matrix",
                    0, 0, "mrdivide", "", "numkit:decomposition:QRmrdivideTransp");

    const keel::usize opCols = p.isConjTrans ? f.rows : f.cols;
    if (lhs.dims().cols() != opCols) {
        auto msg = keel::format("mrdivide: matrix dimensions must agree (expected {} columns, got {})",
                                opCols, lhs.dims().cols());
        throw Error(msg.c_str(), 0, 0, "mrdivide", "", "numkit:decomposition:DimMismatch");
    }

    const bool wantComplex = f.is_complex || p.scaleIsComplex || lhs.isComplex();
    const bool wantSingle = !wantComplex && (f.is_single || lhs.type() == ValueType::SINGLE);
    Value bh = conjTransposeMatrix(lhs, mr);
    Value y = solveRawValue(p, !p.isConjTrans, bh, wantComplex, wantSingle, mr);
    Value x = conjTransposeMatrix(y, mr);
    const keel::c64 alpha = p.isConjTrans ? keel::conj(p.scaleFactor) : p.scaleFactor;
    applyInverseScaleInPlace(x, alpha, p.scaleIsComplex, wantSingle);
    return x;
}

Value doDecompScaleMul(const Value &lhs, const Value &rhs, keel::StringRef caller, CallContext &ctx)
{
    const bool lhsIsD = isDecompObject(lhs);
    if (lhsIsD && isDecompObject(rhs)) {
        auto msg = keel::format("{}: cannot multiply two decomposition objects", caller);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidMult");
    }
    const Value &dVal = lhsIsD ? lhs : rhs;
    const Value &sVal = lhsIsD ? rhs : lhs;
    const auto &p = requireDecompConst(dVal, caller);
    keel::c64 s{1.0, 0.0};
    bool sCpx = false;
    extractScaleScalar(sVal, s, sCpx, caller, "numkit:decomposition:InvalidMult");
    const keel::c64 ns = p.scaleFactor * s;
    return cloneDecompWithChanges(p, p.isConjTrans, ns, (ns.imag() != 0.0), p.checkCondition,
                                  decompCtxAllocator(ctx));
}

Value doDecompRdivide(const Value &lhs, const Value &rhs, CallContext &ctx)
{
    if (!isDecompObject(lhs))
        throw Error("rdivide: element-wise division requires decomposition on the left and a scalar on the right",
                    0, 0, "rdivide", "", "numkit:decomposition:InvalidDiv");
    const auto &p = requireDecompConst(lhs, "rdivide");
    keel::c64 s{1.0, 0.0};
    bool sCpx = false;
    extractScaleScalar(rhs, s, sCpx, "rdivide", "numkit:decomposition:InvalidDiv");
    const keel::c64 ns = p.scaleFactor / s;
    return cloneDecompWithChanges(p, p.isConjTrans, ns, (ns.imag() != 0.0), p.checkCondition,
                                  decompCtxAllocator(ctx));
}

Value doDecompLdivide(const Value &lhs, const Value &rhs, CallContext &ctx)
{
    if (!isDecompObject(rhs))
        throw Error("ldivide: element-wise left division requires a scalar on the left and decomposition on the right",
                    0, 0, "ldivide", "", "numkit:decomposition:InvalidDiv");
    const auto &p = requireDecompConst(rhs, "ldivide");
    keel::c64 s{1.0, 0.0};
    bool sCpx = false;
    extractScaleScalar(lhs, s, sCpx, "ldivide", "numkit:decomposition:InvalidDiv");
    const keel::c64 ns = p.scaleFactor / s;
    return cloneDecompWithChanges(p, p.isConjTrans, ns, (ns.imag() != 0.0), p.checkCondition,
                                  decompCtxAllocator(ctx));
}

} // namespace numkit::linalg::detail
