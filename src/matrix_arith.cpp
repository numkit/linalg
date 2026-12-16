// Matrix arithmetic operators: mtimes, mtimesTransposed, mtimesAccumulate,
// mrdivide, mldivide, and mpower.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <numkit/linalg.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::linalg {

namespace {

inline Value demoteRealIfNearlyZeroImag(const Value &val, keel::Allocator *mr)
{
    if (val.type() == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *cd = val.data<keel::c32>();
        const keel::usize num = val.numel();
        if (!keel::linalg::all_imag_nearly_zero_f32(cd, num))
            return val;
        if (num == 0u)
            return Value::like(val, ValueType::SINGLE, mr);
        Value out = Value::likeUninit(val, ValueType::SINGLE, mr);
        keel::vmath::real<keel::c32>(cd, out.dataMut<keel::f32>(), num);
        return out;
    }
    if (val.type() != ValueType::COMPLEX)
        return val;
    const keel::c64 *cd = val.data<keel::c64>();
    const keel::usize num = val.numel();
    if (!keel::linalg::all_imag_nearly_zero_f64(cd, num))
        return val;
    if (val.isScalar())
        return Value::scalar(num > 0u ? cd[0].real() : 0.0, mr);
    if (num == 0u)
        return Value::like(val, ValueType::DOUBLE, mr);
    Value out = Value::likeUninit(val, ValueType::DOUBLE, mr);
    keel::vmath::real<keel::c64>(cd, out.dataMut<keel::f64>(), num);
    return out;
}

template <typename T>
Value squareSolve(const T *aPtr, const T *bPtr, keel::usize n, keel::usize k,
                  ValueType /*outType*/, keel::Allocator *mr, keel::ArenaTemp &arena)
{
    Value x = createMatrixUninitTyped<T>(n, k, mr);
    if (n == 0u || k == 0u)
        return x;
    keel::linalg::lapack::la_solve_square_ieee<T>(
        aPtr, n, bPtr, n, x.dataMut<T>(), n, n, k, arena.allocator());
    return x;
}

inline void rejectIntegerMatrixOperand(const Value &op, keel::StringRef opname)
{
    const ValueType t = op.type();
    if (!isIntegerType(t))
        return;
    const Dims &d = op.dims();
    throw Error(keel::format("{}: integer matrices are not"
                " solved directly — convert with double() (got a {}x{} {} array).",
                opname, d.dim(0), d.dim(1), mtypeName(t)),
                0, 0, opname, "",
                keel::format("numkit:{}:integerUnsupported", opname));
}

Value matrixSolve(const Value &a, const Value &b, keel::StringRef opname, keel::Allocator *mr)
{
    rejectIntegerMatrixOperand(a, opname);
    rejectIntegerMatrixOperand(b, opname);

    const keel::usize m  = a.dims().rows();
    const keel::usize n  = a.dims().cols();
    const keel::usize bm = b.dims().rows();
    const keel::usize k  = b.dims().cols();
    if (bm != m)
        throw Error(keel::format("{}: matrix dimensions must agree", opname),
                    0, 0, opname, "", keel::format("numkit:{}:dim", opname));

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    const bool anyCplx = a.isComplex() || b.isComplex();
    if (m == 0 || n == 0 || k == 0) {
        const ValueType vt = anyCplx
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(n, k, vt, mr);
    }

    keel::ArenaTemp arena = keel::get_scratch(mr);

    if (anyCplx) {
        if (wantSingle) {
            auto av = coerce::viewComplexSingle(a, arena);
            auto bv = coerce::viewComplexSingle(b, arena);
            if (m == n) {
                Value x = squareSolve<keel::c32>(av.data(), bv.data(), n, k, ValueType::COMPLEX_SINGLE, mr, arena);
                return demoteRealIfNearlyZeroImag(x, mr);
            }
            Value x = createComplexSingleMatrixUninit(n, k, mr);
            if (!keel::linalg::lapack::la_solve(m, n, k, av.data(), m, bv.data(), m,
                                                x.dataMut<keel::c32>(), n, arena.allocator())) {
                throw Error(keel::format("{}: matrix is singular or rank-deficient", opname),
                            0, 0, opname, "",
                            keel::format("numkit:{}:singular", opname));
            }
            return demoteRealIfNearlyZeroImag(x, mr);
        }
        auto av = coerce::viewComplex(a, arena);
        auto bv = coerce::viewComplex(b, arena);
        if (m == n) {
            Value x = squareSolve<keel::c64>(av.data(), bv.data(), n, k, ValueType::COMPLEX, mr, arena);
            return demoteRealIfNearlyZeroImag(x, mr);
        }
        Value x = createComplexMatrixUninit(n, k, mr);
        if (!keel::linalg::lapack::la_solve(m, n, k, av.data(), m, bv.data(), m,
                                            x.dataMut<keel::c64>(), n, arena.allocator())) {
            throw Error(keel::format("{}: matrix is singular or rank-deficient", opname),
                        0, 0, opname, "",
                        keel::format("numkit:{}:singular", opname));
        }
        return demoteRealIfNearlyZeroImag(x, mr);
    }

    if (wantSingle) {
        auto av = coerce::viewSingle(a, arena);
        auto bv = coerce::viewSingle(b, arena);
        if (m == n)
            return squareSolve<keel::f32>(av.data(), bv.data(), n, k, ValueType::SINGLE, mr, arena);

        Value x = Value::matrixUninit(n, k, ValueType::SINGLE, mr);
        if (!keel::linalg::lapack::la_solve(m, n, k, av.data(), m, bv.data(), m,
                                            x.dataMut<keel::f32>(), n, arena.allocator())) {
            throw Error(keel::format("{}: matrix is singular or rank-deficient", opname),
                        0, 0, opname, "",
                        keel::format("numkit:{}:singular", opname));
        }
        return x;
    }

    auto av = coerce::viewDouble(a, arena);
    auto bv = coerce::viewDouble(b, arena);
    if (m == n)
        return squareSolve<keel::f64>(av.data(), bv.data(), n, k, ValueType::DOUBLE, mr, arena);

    Value x = Value::matrixUninit(n, k, ValueType::DOUBLE, mr);
    if (!keel::linalg::lapack::la_solve(m, n, k, av.data(), m, bv.data(), m,
                                        x.dataMut<keel::f64>(), n, arena.allocator())) {
        throw Error(keel::format("{}: matrix is singular or rank-deficient", opname),
                    0, 0, opname, "",
                    keel::format("numkit:{}:singular", opname));
    }
    return x;
}

inline keel::linalg::MatrixTranspose toBlasTransReal(keel::u8 tr) noexcept
{
    return (tr == 0u) ? keel::linalg::MatrixTranspose::NoTrans : keel::linalg::MatrixTranspose::Trans;
}

inline keel::linalg::MatrixTranspose toBlasTransCx(keel::u8 tr) noexcept
{
    if (tr == 1u) return keel::linalg::MatrixTranspose::Trans;
    if (tr == 2u) return keel::linalg::MatrixTranspose::ConjTrans;
    return keel::linalg::MatrixTranspose::NoTrans;
}

inline Value applyExplicitTransposeIfNeeded(const Value &v, keel::u8 tr, keel::Allocator *p)
{
    if (tr == 1u) return numkit::math::transposeNC(v, p);
    if (tr == 2u) return numkit::math::ctranspose(v, p);
    return v;
}

template <typename T>
inline bool isAliasedWithAcc(const Value &acc, const Value &a, const Value &b) noexcept
{
    const T *accPtr = acc.data<T>();
    return accPtr == a.data<T>() || accPtr == b.data<T>();
}

Value matpowPosInt(const Value &base, keel::u64 expAbs, keel::Allocator *mr)
{
    if (expAbs == 1u)
        return base;
    Value half = matpowPosInt(base, expAbs >> 1u, mr);
    Value sq = mtimes(half, half, mr);
    return ((expAbs & 1u) != 0u) ? mtimes(sq, base, mr) : sq;
}

} // namespace

Value mtimesTransposed(const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr)
{
    keel::Allocator *p = mr;

    if (a.isSparse() || b.isSparse()) {
        Value ta = (transA != 0u)
            ? (a.isSparse() ? numkit::sparseTranspose(a, transA == 2u, p) : applyExplicitTransposeIfNeeded(a, transA, p))
            : a;
        Value tb = (transB != 0u)
            ? (b.isSparse() ? numkit::sparseTranspose(b, transB == 2u, p) : applyExplicitTransposeIfNeeded(b, transB, p))
            : b;
        return numkit::sparseMtimes(ta, tb, p);
    }

    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mtimesTransposed(a.isLogical() ? numkit::coerce::toDoubleValue(a, p) : a, transA,
                                b.isLogical() ? numkit::coerce::toDoubleValue(b, p) : b, transB, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mtimesTransposed(a.isChar() ? numkit::coerce::toDoubleValue(a, p) : a, transA,
                                b.isChar() ? numkit::coerce::toDoubleValue(b, p) : b, transB, p);

    if ((a.dims().is3D() || b.dims().is3D() || a.dims().ndim() > 2 || b.dims().ndim() > 2)
        && !a.isScalar() && !b.isScalar()) {
        if (transA != 0u || transB != 0u) {
            Value ta = applyExplicitTransposeIfNeeded(a, transA, p);
            Value tb = applyExplicitTransposeIfNeeded(b, transB, p);
            return mtimesTransposed(ta, 0u, tb, 0u, p);
        }
        throw Error("MTIMES is not supported for N-D arrays",
                    0, 0, "mtimes", "", "numkit:mtimes:notSupportedND");
    }

    if (a.isScalar() || b.isScalar()) {
        if (transA != 0u || transB != 0u) {
            Value ta = applyExplicitTransposeIfNeeded(a, transA, p);
            Value tb = applyExplicitTransposeIfNeeded(b, transB, p);
            return mtimesTransposed(ta, 0u, tb, 0u, p);
        }
        if (a.isEmpty() || b.isEmpty())
            return numkit::emptyArithResult(a, b, p);
        if (a.isComplex() || b.isComplex()
            || (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE)
            || isIntegerType(a.type()) || isIntegerType(b.type()))
            return numkit::math::times(a, b, p);
        return numkit::elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return x * y; }, p);
    }

    const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
    const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
    const keel::usize M  = (transA == 0u) ? aR : aC;
    const keel::usize Ka = (transA == 0u) ? aC : aR;
    const keel::usize Kb = (transB == 0u) ? bR : bC;
    const keel::usize N  = (transB == 0u) ? bC : bR;
    if (Ka != Kb)
        throw Error("Inner matrix dimensions must agree", 0, 0, "mtimes", "", "numkit:innerdim");
    const keel::usize K = Ka;

    if (a.isComplex() || b.isComplex()) {
        const bool outSingle = a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                               b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE;
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, p);
        keel::ArenaTemp scratch = keel::get_scratch(p);
        if (outSingle) {
            const keel::ArrayRef<keel::c32> av = coerce::viewComplexSingle(a, scratch);
            const keel::ArrayRef<keel::c32> bv = coerce::viewComplexSingle(b, scratch);
            auto r = createComplexSingleMatrixUninit(M, N, p);
            keel::linalg::blas::gemm<keel::c32>(toBlasTransCx(transA), toBlasTransCx(transB),
                                                M, N, K,
                                                keel::c32(1.0f, 0.0f), av.data(), aR,
                                                bv.data(), bR,
                                                keel::c32(0.0f, 0.0f), r.dataMut<keel::c32>(), M);
            if (keel::vmath::all_imag_zero(r.data<keel::c32>(), M * N))
                return coerce::narrowComplex(keel::move(r), p);
            return r;
        }
        const keel::ArrayRef<keel::c64> av = coerce::viewComplex(a, scratch);
        const keel::ArrayRef<keel::c64> bv = coerce::viewComplex(b, scratch);
        auto r = createComplexMatrixUninit(M, N, p);
        keel::linalg::blas::gemm<keel::c64>(toBlasTransCx(transA), toBlasTransCx(transB),
                                            M, N, K,
                                            keel::c64(1.0, 0.0), av.data(), aR,
                                            bv.data(), bR,
                                            keel::c64(0.0, 0.0), r.dataMut<keel::c64>(), M);
        if (keel::vmath::all_imag_zero(r.data<keel::c64>(), M * N))
            return coerce::narrowComplex(keel::move(r), p);
        return r;
    }

    if ((a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) &&
        (a.type() == ValueType::SINGLE || a.type() == ValueType::DOUBLE) &&
        (b.type() == ValueType::SINGLE || b.type() == ValueType::DOUBLE)) {
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, ValueType::SINGLE, p);
        auto r = Value::matrixUninit(M, N, ValueType::SINGLE, p);
        keel::f32 *rd = r.dataMut<keel::f32>();
        if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
            keel::linalg::blas::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                                M, N, K,
                                                1.0f, a.data<keel::f32>(), aR,
                                                b.data<keel::f32>(), bR,
                                                0.0f, rd, M);
            return r;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::f32> afScratch(scratch.allocator()), bfScratch(scratch.allocator());
        const keel::f32 *afPtr = nullptr;
        if (a.type() == ValueType::SINGLE) {
            afPtr = a.data<keel::f32>();
        } else {
            const keel::usize na = aR * aC;
            afScratch.resize(na);
            keel::vmath::convert<keel::f64, keel::f32>(a.data<keel::f64>(), afScratch.data(), na);
            afPtr = afScratch.data();
        }
        const keel::f32 *bfPtr = nullptr;
        if (b.type() == ValueType::SINGLE) {
            bfPtr = b.data<keel::f32>();
        } else {
            const keel::usize nb = bR * bC;
            bfScratch.resize(nb);
            keel::vmath::convert<keel::f64, keel::f32>(b.data<keel::f64>(), bfScratch.data(), nb);
            bfPtr = bfScratch.data();
        }
        keel::linalg::blas::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                            M, N, K,
                                            1.0f, afPtr, aR,
                                            bfPtr, bR,
                                            0.0f, rd, M);
        return r;
    }

    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        if (M == 0u || N == 0u || K == 0u)
            return Value::matrix(M, N, ValueType::DOUBLE, p);
        auto r = Value::matrixUninit(M, N, ValueType::DOUBLE, p);
        keel::linalg::blas::gemm<keel::f64>(toBlasTransReal(transA), toBlasTransReal(transB),
                                            M, N, K,
                                            1.0, a.data<keel::f64>(), aR,
                                            b.data<keel::f64>(), bR,
                                            0.0, r.dataMut<keel::f64>(), M);
        return r;
    }
    throw Error("Unsupported types for *", 0, 0, "mtimes", "", "numkit:mtimes:unsupportedTypes");
}

Value mtimesAccumulate(Value &acc, bool isAdd,
                       const Value &a, keel::u8 transA, const Value &b, keel::u8 transB,
                       keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (!a.isScalar() && !b.isScalar() && !acc.isScalar()
        && a.dims().ndim() == 2 && b.dims().ndim() == 2 && acc.dims().ndim() == 2
        && acc.isUniquelyOwnedDense()) {
        const keel::usize aR = a.dims().rows(), aC = a.dims().cols();
        const keel::usize bR = b.dims().rows(), bC = b.dims().cols();
        const keel::usize M  = (transA == 0u) ? aR : aC;
        const keel::usize Ka = (transA == 0u) ? aC : aR;
        const keel::usize Kb = (transB == 0u) ? bR : bC;
        const keel::usize N  = (transB == 0u) ? bC : bR;
        if (Ka == Kb && M > 0u && N > 0u && Ka > 0u
            && acc.dims().rows() == M && acc.dims().cols() == N) {
            const keel::usize K = Ka;
            if (acc.type() == ValueType::DOUBLE
                && a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE
                && !isAliasedWithAcc<keel::f64>(acc, a, b)) {
                keel::linalg::blas::gemm<keel::f64>(toBlasTransReal(transA), toBlasTransReal(transB),
                                                    M, N, K,
                                                    isAdd ? 1.0 : -1.0, a.data<keel::f64>(), aR,
                                                    b.data<keel::f64>(), bR,
                                                    1.0, acc.dataMut<keel::f64>(), M);
                return keel::move(acc);
            }
            if (acc.type() == ValueType::SINGLE
                && a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE
                && !isAliasedWithAcc<keel::f32>(acc, a, b)) {
                keel::linalg::blas::gemm<keel::f32>(toBlasTransReal(transA), toBlasTransReal(transB),
                                                    M, N, K,
                                                    isAdd ? 1.0f : -1.0f, a.data<keel::f32>(), aR,
                                                    b.data<keel::f32>(), bR,
                                                    1.0f, acc.dataMut<keel::f32>(), M);
                return keel::move(acc);
            }
            if (acc.type() == ValueType::COMPLEX
                && a.type() == ValueType::COMPLEX && b.type() == ValueType::COMPLEX
                && !isAliasedWithAcc<keel::c64>(acc, a, b)) {
                keel::linalg::blas::gemm<keel::c64>(toBlasTransCx(transA), toBlasTransCx(transB),
                                                    M, N, K,
                                                    keel::c64(isAdd ? 1.0 : -1.0, 0.0), a.data<keel::c64>(), aR,
                                                    b.data<keel::c64>(), bR,
                                                    keel::c64(1.0, 0.0), acc.dataMut<keel::c64>(), M);
                if (keel::vmath::all_imag_zero(acc.data<keel::c64>(), M * N))
                    return coerce::narrowComplex(keel::move(acc), p);
                return keel::move(acc);
            }
            if (acc.type() == ValueType::COMPLEX_SINGLE
                && a.type() == ValueType::COMPLEX_SINGLE && b.type() == ValueType::COMPLEX_SINGLE
                && !isAliasedWithAcc<keel::c32>(acc, a, b)) {
                keel::linalg::blas::gemm<keel::c32>(toBlasTransCx(transA), toBlasTransCx(transB),
                                                    M, N, K,
                                                    keel::c32(isAdd ? 1.0f : -1.0f, 0.0f), a.data<keel::c32>(), aR,
                                                    b.data<keel::c32>(), bR,
                                                    keel::c32(1.0f, 0.0f), acc.dataMut<keel::c32>(), M);
                if (keel::vmath::all_imag_zero(acc.data<keel::c32>(), M * N))
                    return coerce::narrowComplex(keel::move(acc), p);
                return keel::move(acc);
            }
        }
    }
    Value prod = mtimesTransposed(a, transA, b, transB, p);
    return isAdd ? numkit::math::plus(acc, prod, p) : numkit::math::minus(acc, prod, p);
}

Value mtimes(const Value &a, const Value &b, keel::Allocator *mr)
{
    return mtimesTransposed(a, 0u, b, 0u, mr);
}

Value mrdivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isSparse() || b.isSparse())
        return numkit::sparseMrdivide(a, b, p);
    if (a.isEmpty() || b.isEmpty())
        return numkit::emptyArithResult(a, b, p);
    argcheck::require(a, "mrdivide", "A", 1, argcheck::kNumericLogicalChar);
    argcheck::require(b, "mrdivide", "B", 2, argcheck::kNumericLogicalChar);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mrdivide(a.isLogical() ? numkit::coerce::toDoubleValue(a, p) : a,
                        b.isLogical() ? numkit::coerce::toDoubleValue(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mrdivide(a.isChar() ? numkit::coerce::toDoubleValue(a, p) : a,
                        b.isChar() ? numkit::coerce::toDoubleValue(b, p) : b, p);
    if (a.isScalar() || b.isScalar()) {
        auto r = numkit::dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return keel::sat_div_round(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    if (b.isScalar()) {
        if (a.isComplex() || b.isComplex()
            || (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE)
            || (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE))
            return numkit::math::rdivide(a, b, p);
        return numkit::elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    if (a.isScalar() && !b.isScalar()) {
        if (b.dims().ndim() > 2)
            return numkit::math::rdivide(a, b, p);
        if (b.dims().cols() != 1)
            throw Error("mrdivide: matrix dimensions must agree",
                        0, 0, "mrdivide", "", "numkit:mrdivide:dim");
    }
    Value bt = numkit::math::ctranspose(b, p);
    Value at = numkit::math::ctranspose(a, p);
    Value y  = matrixSolve(bt, at, "mrdivide", p);
    return numkit::math::ctranspose(y, p);
}

Value mldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isSparse() || b.isSparse())
        return numkit::sparseMldivide(a, b, p);
    if (a.isEmpty() || b.isEmpty())
        return numkit::emptyArithResult(a, b, p);
    argcheck::require(a, "mldivide", "A", 1, argcheck::kNumericLogicalChar);
    argcheck::require(b, "mldivide", "B", 2, argcheck::kNumericLogicalChar);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mldivide(a.isLogical() ? numkit::coerce::toDoubleValue(a, p) : a,
                        b.isLogical() ? numkit::coerce::toDoubleValue(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mldivide(a.isChar() ? numkit::coerce::toDoubleValue(a, p) : a,
                        b.isChar() ? numkit::coerce::toDoubleValue(b, p) : b, p);
    if (a.isScalar() && b.isScalar()) {
        if (a.isComplex() || b.isComplex()) {
            const bool outSingle = (a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                                    b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE);
            const keel::c64 ca = coerce::toComplex(a);
            const keel::c64 cb = coerce::toComplex(b);
            const keel::c64 res = cb / ca;
            if (outSingle) {
                return demoteRealIfNearlyZeroImag(
                    Value::complexSingleScalar(keel::as<keel::f32>(res.real()),
                                               keel::as<keel::f32>(res.imag()), p), p);
            }
            return demoteRealIfNearlyZeroImag(Value::complexScalar(res.real(), res.imag(), p), p);
        }
        return Value::scalar(b.toScalar() / a.toScalar(), p);
    }
    if (a.isScalar() && !b.isScalar()) {
        if (a.isComplex() || b.isComplex()
            || (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE)
            || (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE))
            return numkit::math::rdivide(b, a, p);
        return numkit::elementwiseDouble(b, a, [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    return matrixSolve(a, b, "mldivide", p);
}

Value mpower(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return numkit::emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return mpower(a.isLogical() ? numkit::coerce::toDoubleValue(a, p) : a,
                      b.isLogical() ? numkit::coerce::toDoubleValue(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return mpower(a.isChar() ? numkit::coerce::toDoubleValue(a, p) : a,
                      b.isChar() ? numkit::coerce::toDoubleValue(b, p) : b, p);
    if (a.isScalar() && b.isScalar()) {
        if (numkit::isIntegerType(a.type()) || numkit::isIntegerType(b.type()))
            return numkit::math::elementPower(a, b, p);
        if (a.isComplex() || b.isComplex()) {
            const bool outSingle = (a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                                    b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE);
            const keel::c64 res = keel::pow(coerce::toComplex(a), coerce::toComplex(b));
            if (outSingle)
                return Value::complexSingleScalar(keel::as<keel::f32>(res.real()),
                                                  keel::as<keel::f32>(res.imag()), p);
            return Value::complexScalar(res, p);
        }
        const keel::f64 base = a.toScalar(), e = b.toScalar();
        if (base < 0.0 && e != keel::floor(e)) {
            const keel::c64 res = keel::pow(keel::c64(base, 0.0), e);
            if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE)
                return Value::complexSingleScalar(keel::as<keel::f32>(res.real()),
                                                  keel::as<keel::f32>(res.imag()), p);
            return Value::complexScalar(res, p);
        }
        if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) {
            Value r = Value::matrixUninit(1u, 1u, ValueType::SINGLE, p);
            r.dataMut<keel::f32>()[0] = keel::as<keel::f32>(keel::pow(base, e));
            return r;
        }
        return Value::scalar(keel::pow(base, e), p);
    }
    if (b.isScalar() && !a.isScalar()
        && a.dims().rows() == a.dims().cols()
        && a.dims().ndim() == 2) {
        const keel::usize r = a.dims().rows();
        const bool bCplx = b.isComplex();
        const keel::f64 bs = bCplx ? coerce::toComplex(b).real() : b.toScalar();
        const bool bRealInt = (!bCplx || coerce::toComplex(b).imag() == 0.0)
                              && keel::is_finite(bs) && keel::floor(bs) == bs
                              && keel::abs(bs) <= 1e9;
        if (bRealInt) {
            const keel::i64 n = keel::as<keel::i64>(bs);
            if (a.isSparse()) {
                if (n == 0)
                    return numkit::sparseEye(r, r, p);
                const keel::u64 expAbs = keel::as<keel::u64>(n > 0 ? n : -n);
                Value acc = matpowPosInt(a, expAbs, p);
                return (n < 0) ? mldivide(acc, numkit::sparseEye(r, r, p), p) : acc;
            }
            if (numkit::isIntegerType(a.type()))
                throw Error("Unsupported types for ^", 0, 0, "power", "", "numkit:power:unsupportedTypes");
            const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
            keel::ArenaTemp scratch = keel::get_scratch(p);
            if (a.isComplex()) {
                Value out = createComplexMatrixUninit(r, r, p);
                const keel::Error err = keel::linalg::matpow_int(
                    coerce::viewMatComplex(a, scratch), n,
                    keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), r * r}, r, r),
                    scratch.allocator());
                if (!err.is_ok()) {
                    if (err.code == keel::ErrorCode::Singular) {
                        keel::fill_n(out.dataMut<keel::c64>(), r * r,
                                     keel::c64(keel::Limits<keel::f64>::infinity(), 0.0));
                        return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(out, p), wantSingle, p);
                    }
                    throw Error("mpower: matrix power computation failed", 0, 0, "power", "", "numkit:power:failed");
                }
                return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(out, p), wantSingle, p);
            }
            Value out = Value::matrixUninit(r, r, ValueType::DOUBLE, p);
            const keel::Error err = keel::linalg::matpow_int(
                coerce::viewMatDouble(a, scratch), n,
                keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), r * r}, r, r),
                scratch.allocator());
            if (!err.is_ok()) {
                if (err.code == keel::ErrorCode::Singular) {
                    keel::fill_n(out.dataMut<keel::f64>(), r * r, keel::Limits<keel::f64>::infinity());
                    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, p);
                }
                throw Error("mpower: matrix power computation failed", 0, 0, "power", "", "numkit:power:failed");
            }
            return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, p);
        }
        const keel::c64 expC = bCplx ? coerce::toComplex(b) : keel::c64(bs, 0.0);
        const bool realOperands = !a.isComplex() && !bCplx;
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::c64> ac(r * r, scratch.allocator());
        coerce::copyAsComplex(a, {ac.data(), r * r});
        Value outC = Value::matrixUninit(r, r, ValueType::COMPLEX, p);
        bool outIsReal = false;
        const keel::Error err = keel::linalg::matpow_general(
            keel::MatRef<keel::c64>(ac.as_ref(), r, r),
            expC, realOperands,
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(outC.dataMut<keel::c64>(), r * r), r, r),
            outIsReal, p);
        if (!err.is_ok()) {
            if (err.code == keel::ErrorCode::NotConverged)
                throw Error("mpower: Schur iteration failed to converge", 0, 0, "power", "", "numkit:power:noConverge");
            throw Error("mpower: matrix power computation failed", 0, 0, "power", "", "numkit:power:failed");
        }
        if (outIsReal) {
            Value outR = Value::matrixUninit(r, r, ValueType::DOUBLE, p);
            keel::vmath::real<keel::c64>(outC.data<keel::c64>(), outR.dataMut<keel::f64>(), r * r);
            return outR;
        }
        return outC;
    }
    if (a.isScalar() && !b.isScalar()) {
        if (b.dims().ndim() != 2 || b.dims().rows() != b.dims().cols())
            throw Error("mpower: matrix exponent must be square", 0, 0, "mpower", "", "numkit:mpower:notSquare");
        argcheck::require(a, "mpower", "A", 1, argcheck::kNumericLogicalChar);
        argcheck::require(b, "mpower", "B", 2, argcheck::kNumericLogicalChar);
        const bool outSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
        if (b.isEmpty())
            return Value::matrix(0u, 0u, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, p);
        const keel::usize n = b.dims().rows();
        keel::ArenaTemp scratch = keel::get_scratch(p);
        auto throwScalarMatpowErr = [](const keel::Error &err) {
            throw Error(err.code == keel::ErrorCode::NotConverged
                            ? "expm: Pade denominator is singular"
                            : "mpower: matrix power computation failed",
                        0, 0, "mpower", "",
                        err.code == keel::ErrorCode::NotConverged
                            ? "numkit:expm:singular"
                            : "numkit:mpower:failed");
        };
        if (!a.isComplex() && !b.isComplex()) {
            const keel::f64 av = a.toScalar();
            if (av > 0.0 && keel::is_finite(av)) {
                Value out = Value::matrixUninit(n, n, ValueType::DOUBLE, p);
                const keel::Error err = keel::linalg::scalar_matpow(
                    av, coerce::viewMatDouble(b, scratch),
                    keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), n * n}, n, n),
                    scratch.allocator());
                if (!err.is_ok()) throwScalarMatpowErr(err);
                return numkit::coerce::narrowDoubleToSingleIf(out, outSingle, p);
            }
        }
        Value out = createComplexMatrixUninit(n, n, p);
        const keel::Error err = keel::linalg::scalar_matpow(
            coerce::toComplex(a), coerce::viewMatComplex(b, scratch),
            keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), n * n}, n, n),
            scratch.allocator());
        if (!err.is_ok()) throwScalarMatpowErr(err);
        return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(keel::move(out), p), outSingle, p);
    }
    throw Error("Matrix power not implemented", 0, 0, "power", "",
                "numkit:power:notImplemented");
}

namespace detail {

void registerOperatorHooks(PluginContext &ctx)
{
    ctx.registerBinaryOpFn("*",  &mtimes);
    ctx.registerBinaryOpFn("/",  &mrdivide);
    ctx.registerBinaryOpFn("\\", &mldivide);
    ctx.registerBinaryOpFn("^",  &mpower);
    ctx.registerGemmFastPaths(&mtimesTransposed, &mtimesAccumulate);
}

} // namespace detail

} // namespace numkit::linalg
