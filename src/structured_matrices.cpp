// Structured, diagonal, page-wise, and test/gallery matrices.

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
#include <keel/string.h>
#include <numkit/linalg.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/coercions.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/transform.hpp>

namespace numkit::linalg {

namespace {

template <typename T>
inline keel::MutMatRef<T> mutMatView(T *ptr, keel::usize r, keel::usize c) noexcept
{
    return keel::MutMatRef<T>(keel::MutArrayRef<T>(ptr, r * c), r, c);
}

inline keel::usize parseNonNegIntSize(const Value &nVal, keel::StringRef fn)
{
    if (!nVal.isScalar() || nVal.isComplex())
        throw Error(keel::format("{}: N must be a non-negative integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badN", fn));
    const keel::f64 nd = nVal.toScalar();
    if (!keel::is_finite(nd) || nd < 0.0 || nd != keel::floor(nd))
        throw Error(keel::format("{}: N must be a non-negative integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badN", fn));
    return keel::as<keel::usize>(nd);
}

inline Value trilTriuImpl(const Value &x, keel::i32 k, bool isLower, keel::StringRef fn, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
        || t == ValueType::FUNC_HANDLE || t == ValueType::OBJECT)
        throw Error(keel::format("{}: inputs must be numeric, char, or logical", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badType", fn));

    const auto &dd = x.dims();
    if (dd.ndim() > 2)
        throw Error(keel::format("{}: first input must be 2-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:ndNotSupported", fn));
    if (x.isSparse())
        return isLower ? numkit::sparseTril(x, k, mr) : numkit::sparseTriu(x, k, mr);

    const keel::usize R = dd.rows(), C = dd.cols();
    return transformByElemWidthToDims(x, dd, mr, [&](auto src, auto dst) {
        using Elem = typename decltype(src)::ValueType;
        if (isLower)
            keel::linalg::tril_bytes_2d(src.data(), dst.data(), R, C, keel::as<keel::i64>(k), sizeof(Elem));
        else
            keel::linalg::triu_bytes_2d(src.data(), dst.data(), R, C, keel::as<keel::i64>(k), sizeof(Elem));
    });
}

inline Value applyFloatClassname(Value m, const Value &clsVal, keel::StringRef fn, keel::Allocator *mr)
{
    if (clsVal.isUnset()) return m;
    if (!clsVal.isText() || (clsVal.isString() && !clsVal.isScalar()))
        throw Error(keel::format("{}: classname must be 'double' or 'single'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidClass", fn));
    keel::String cls = clsVal.toString();
    cls.to_ascii_lower_in_place();
    if (cls == "double") return m;
    if (cls == "single") return numkit::coerce::narrowDoubleToSingle(m, mr);
    throw Error(keel::format("{}: classname must be 'double' or 'single'", fn),
                0, 0, fn, "", keel::format("numkit:{}:invalidClass", fn));
}

Value convertDenseBlkdiagBlock(const Value &v, ValueType targetType, keel::Allocator *mr)
{
    if (v.type() == targetType) return v;
    if (targetType == ValueType::COMPLEX) {
        Value tmp = v.isComplex() ? v : numkit::cast(v, "double", mr);
        if (!tmp.isComplex()) coerce::promoteToComplex(tmp, mr);
        return tmp;
    }
    if (targetType == ValueType::COMPLEX_SINGLE) {
        if (v.type() == ValueType::COMPLEX)
            return numkit::coerce::narrowDoubleToSingle(v, mr);
        Value tmp = numkit::cast(v, "double", mr);
        if (!tmp.isComplex()) coerce::promoteToComplex(tmp, mr);
        return numkit::coerce::narrowDoubleToSingle(tmp, mr);
    }
    return numkit::cast(v, mtypeName(targetType), mr);
}

void fillPascalK1RowRec(keel::usize i, keel::usize j, keel::usize n, keel::f64 *dst) noexcept
{
    if (i >= n) return;
    dst[i + j * n] = (j == 0u) ? 1.0 : ((i == j) ? -dst[(i - 1u) + (j - 1u) * n]
                                                 : (dst[(i - 1u) + j * n] - dst[(i - 1u) + (j - 1u) * n]));
    fillPascalK1RowRec(i + 1u, j, n, dst);
}

void fillPascalK1ColRec(keel::usize j, keel::usize n, keel::f64 *dst) noexcept
{
    if (j >= n) return;
    fillPascalK1RowRec(j, j, n, dst);
    fillPascalK1ColRec(j + 1u, n, dst);
}

void fillVanderComplexCols(keel::usize col, keel::usize n, const keel::c64 *vv,
                           keel::c64 *mp, keel::ArrayRef<keel::usize> rIdx) noexcept
{
    const keel::usize off = col * n;
    if (col + 1u == n) {
        keel::for_each(rIdx, [&](keel::usize i) { mp[off + i] = keel::c64(1.0, 0.0); });
    } else {
        const keel::usize nextOff = (col + 1u) * n;
        keel::for_each(rIdx, [&](keel::usize i) { mp[off + i] = mp[nextOff + i] * vv[i]; });
    }
    if (col > 0u)
        fillVanderComplexCols(col - 1u, n, vv, mp, rIdx);
}

} // namespace

// ── tril / triu ──────────────────────────────────────────────────────────────

Value tril(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    return trilTriuImpl(x, k, /*isLower=*/true, "tril", mr);
}

Value tril(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::i32 kVal = (!k.isUnset() && !k.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(k, 2, "k", "tril"), 2, "k", "tril")
        : 0;
    return numkit::coerce::narrowComplex(tril(x, kVal, mr), mr);
}

Value triu(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    return trilTriuImpl(x, k, /*isLower=*/false, "triu", mr);
}

Value triu(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::i32 kVal = (!k.isUnset() && !k.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(k, 2, "k", "triu"), 2, "k", "triu")
        : 0;
    return numkit::coerce::narrowComplex(triu(x, kVal, mr), mr);
}

// ── diag / blkdiag ───────────────────────────────────────────────────────────

Value diag(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (t == ValueType::CELL || t == ValueType::STRING ||
        t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::OBJECT)
        throw Error("diag: inputs must be numeric, char, or logical",
                    0, 0, "diag", "", "numkit:diag:badType");
    if (x.dims().ndim() > 2)
        throw Error("diag: first input must be 2-D",
                    0, 0, "diag", "", "numkit:diag:ndNotSupported");
    if (x.isSparse())
        return numkit::sparseDiag(x, k, mr);

    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    if (R == 0u && C == 0u)
        return Value::matrix(0u, 0u, t, mr);

    const keel::usize ak = keel::as<keel::usize>(k < 0 ? -keel::as<keel::i64>(k) : keel::as<keel::i64>(k));
    if (x.dims().isVector()) {
        const keel::usize n = x.numel();
        const keel::usize m = n + ak;
        return transformByElemWidthToDims(x, Dims(m, m), mr, [&](auto src, auto dst) {
            using Elem = typename decltype(src)::ValueType;
            keel::linalg::diag_from_vec<Elem>(
                src, k, keel::MutMatRef<Elem>(dst, m, m));
        });
    }
    const keel::usize len = keel::linalg::diag_length(R, C, k);
    return transformByElemWidthToDims(x, Dims(len, 1u), mr, [&](auto src, auto dst) {
        using Elem = typename decltype(src)::ValueType;
        keel::linalg::diag_extract<Elem>(
            keel::MatRef<Elem>(src, R, C), k, dst);
    });
}

Value diag(const Value &x, const Value &k, keel::Allocator *mr)
{
    keel::i32 kVal = 0;
    if (!k.isUnset()) {
        const keel::i64 kv = argcheck::expectedInteger(
            argcheck::expectedReal(k, 2, "k", "diag"), 2, "k", "diag");
        kVal = keel::as<keel::i32>(kv);
    }
    return numkit::coerce::narrowComplex(diag(x, kVal, mr), mr);
}

Value blkdiag(keel::ArrayRef<Value> matrices, keel::Allocator *mr)
{
    if (matrices.empty())
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);

    keel::usize totalRows = 0u, totalCols = 0u;
    bool anySparse = false, anyComplex = false, anySingle = false;
    bool anyDouble = false, anyChar = false, allLogical = true, sawInt = false;
    ValueType intType = ValueType::DOUBLE;

    keel::for_each(matrices, [&](const Value &v) {
        if (v.dims().is3D() || v.dims().ndim() > 2)
            throw Error("blkdiag: 3D inputs are not supported",
                        0, 0, "blkdiag", "", "numkit:blkdiag:3D");
        totalRows += v.dims().rows();
        totalCols += v.dims().cols();
        const ValueType vt = v.type();
        if (vt == ValueType::CELL || vt == ValueType::STRING ||
            vt == ValueType::STRUCT || vt == ValueType::FUNC_HANDLE || vt == ValueType::OBJECT)
            throw Error("blkdiag: inputs must be numeric, char, or logical",
                        0, 0, "blkdiag", "", "numkit:blkdiag:badType");
        if (v.isSparse()) anySparse = true;
        if (v.isComplex()) anyComplex = true;
        if (vt != ValueType::LOGICAL) allLogical = false;
        if (vt == ValueType::SINGLE || vt == ValueType::COMPLEX_SINGLE) anySingle = true;
        else if (vt == ValueType::DOUBLE || vt == ValueType::COMPLEX) anyDouble = true;
        else if (vt == ValueType::CHAR) anyChar = true;
        else if (isIntegerType(vt)) {
            if (!sawInt) { intType = vt; sawInt = true; }
            else if (intType != vt)
                throw Error("blkdiag: mixed integer input types are not supported",
                            0, 0, "blkdiag", "", "numkit:blkdiag:mixedType");
        }
    });

    if (anySparse) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::i64> ri(scratch.allocator()), ci(scratch.allocator());
        keel::Array<keel::c64> cv(scratch.allocator());
        keel::usize rowOff = 0u, colOff = 0u;
        keel::for_each(matrices, [&](const Value &v) {
            const keel::usize R = v.dims().rows(), C = v.dims().cols();
            if (v.numel() > 0u) {
                Value spBlock = v.isSparse() ? v : SparseValueAccess::fromDense(v, scratch.allocator());
                SparseValueAccess::appendSparseTriplets(spBlock, ri, ci, cv, colOff, rowOff, anyComplex);
            }
            rowOff += R;
            colOff += C;
        });
        return SparseValueAccess::buildFromTripletArrays(
            totalRows, totalCols, allLogical, anyComplex, ri, ci, cv, mr);
    }

    if (sawInt && anyComplex)
        throw Error("blkdiag: cannot mix integer and complex types",
                    0, 0, "blkdiag", "", "numkit:blkdiag:mixedType");

    ValueType targetType = ValueType::DOUBLE;
    if (anyChar) targetType = ValueType::CHAR;
    else if (sawInt) targetType = intType;
    else if (anySingle) targetType = anyComplex ? ValueType::COMPLEX_SINGLE : ValueType::SINGLE;
    else if (anyDouble) targetType = anyComplex ? ValueType::COMPLEX : ValueType::DOUBLE;
    else targetType = allLogical ? ValueType::LOGICAL : ValueType::DOUBLE;

    Value out = Value::matrix(totalRows, totalCols, targetType, mr);
    if (totalRows == 0u || totalCols == 0u)
        return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize rowOff = 0u, colOff = 0u;
    keel::for_each(matrices, [&](const Value &v) {
        const keel::usize R = v.dims().rows(), C = v.dims().cols();
        if (v.numel() > 0u) {
            auto rowIdx = scratch.alloc_slice<keel::usize>(R);
            auto colIdx = scratch.alloc_slice<keel::usize>(C);
            keel::iota(rowIdx, rowOff);
            keel::iota(colIdx, colOff);
            Value converted = convertDenseBlkdiagBlock(v, targetType, scratch.allocator());
            indexSet2D(out, rowIdx.data(), R, colIdx.data(), C, converted);
        }
        rowOff += R;
        colOff += C;
    });
    return out;
}

// ── Test & Gallery Matrices ──────────────────────────────────────────────────

Value magic(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::magic_square(mutMatView<keel::f64>(m.dataMut<keel::f64>(), n, n), mr);
    return m;
}

Value magic(const Value &n, keel::Allocator *mr)
{
    return magic(parseNonNegIntSize(n, "magic"), mr);
}

Value hilb(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::hilbert(mutMatView<keel::f64>(m.dataMut<keel::f64>(), n, n));
    return m;
}

Value hilb(const Value &n, const Value &classname, keel::Allocator *mr)
{
    return applyFloatClassname(hilb(parseNonNegIntSize(n, "hilb"), mr), classname, "hilb", mr);
}

Value invhilb(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::inv_hilbert(mutMatView<keel::f64>(m.dataMut<keel::f64>(), n, n));
    return m;
}

Value invhilb(const Value &n, const Value &classname, keel::Allocator *mr)
{
    return applyFloatClassname(invhilb(parseNonNegIntSize(n, "invhilb"), mr), classname, "invhilb", mr);
}

Value pascal(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::pascal_symmetric(mutMatView<keel::f64>(m.dataMut<keel::f64>(), n, n));
    return m;
}

Value pascal(const Value &n, const Value &kOrClass, const Value &classname, keel::Allocator *mr)
{
    const keel::usize nv = parseNonNegIntSize(n, "pascal");
    keel::i32 kVal = 0;
    const Value *clsPtr = &classname;
    if (!kOrClass.isUnset()) {
        if (kOrClass.isText()) {
            if (!classname.isUnset())
                throw Error("pascal: too many arguments",
                            0, 0, "pascal", "", "numkit:pascal:tooManyArgs");
            clsPtr = &kOrClass;
        } else {
            const keel::i64 kv = argcheck::expectedInteger(
                argcheck::expectedReal(kOrClass, 2u, "k", "pascal"), 2u, "k", "pascal");
            if (kv < 0 || kv > 2)
                throw Error("pascal: k must be 0, 1, or 2",
                            0, 0, "pascal", "", "numkit:pascal:badK");
            kVal = keel::as<keel::i32>(kv);
        }
    }
    if (kVal == 0 || nv == 0u)
        return applyFloatClassname(pascal(nv, mr), *clsPtr, "pascal", mr);

    auto L = Value::matrix(nv, nv, ValueType::DOUBLE, mr);
    fillPascalK1ColRec(0u, nv, L.dataMut<keel::f64>());
    if (kVal == 1)
        return applyFloatClassname(keel::move(L), *clsPtr, "pascal", mr);

    auto P = Value::matrixUninit(nv, nv, ValueType::DOUBLE, mr);
    const keel::f64 *lp = L.data<keel::f64>();
    keel::f64 *pp = P.dataMut<keel::f64>();
    const keel::f64 sign = (nv % 2u == 0u) ? -1.0 : 1.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> idx(nv * nv, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0});
    keel::for_each(idx.as_ref(), [&](keel::usize k) {
        const keel::usize r = k % nv;
        const keel::usize c = k / nv;
        pp[r + c * nv] = sign * lp[(nv - 1u - c) + r * nv];
    });
    return applyFloatClassname(keel::move(P), *clsPtr, "pascal", mr);
}

Value wilkinson(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::wilkinson(mutMatView<keel::f64>(m.dataMut<keel::f64>(), n, n));
    return m;
}

Value wilkinson(const Value &n, const Value &classname, keel::Allocator *mr)
{
    return applyFloatClassname(wilkinson(parseNonNegIntSize(n, "wilkinson"), mr), classname, "wilkinson", mr);
}

Value hadamard(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    const keel::Error err = keel::linalg::hadamard(
        mutMatView<keel::f64>(m.dataMut<keel::f64>(), n, n));
    if (!err.is_ok())
        throw Error("hadamard: n, n/12, or n/20 must be a power of 2",
                    0, 0, "hadamard", "", "numkit:hadamard:badN");
    return m;
}

Value hadamard(const Value &n, const Value &classname, keel::Allocator *mr)
{
    Value m = hadamard(parseNonNegIntSize(n, "hadamard"), mr);
    if (classname.isUnset()) return m;
    if (!classname.isText())
        throw Error("hadamard: classname must be 'double', 'single', 'int8', 'int16', or 'int32'",
                    0, 0, "hadamard", "", "numkit:hadamard:invalidClass");
    keel::String cls = classname.toString();
    cls.to_ascii_lower_in_place();
    if (cls == "double") return m;
    if (cls == "single") return numkit::coerce::narrowDoubleToSingle(m, mr);
    if (cls == "int8")   return coerce::convertSaturateRound(m, ValueType::INT8, mr);
    if (cls == "int16")  return coerce::convertSaturateRound(m, ValueType::INT16, mr);
    if (cls == "int32")  return coerce::convertSaturateRound(m, ValueType::INT32, mr);
    throw Error("hadamard: classname must be 'double', 'single', 'int8', 'int16', or 'int32'",
                0, 0, "hadamard", "", "numkit:hadamard:invalidClass");
}

Value rosser(keel::Allocator *mr)
{
    auto m = Value::matrixUninit(8u, 8u, ValueType::DOUBLE, mr);
    keel::linalg::rosser(mutMatView<keel::f64>(m.dataMut<keel::f64>(), 8u, 8u));
    return m;
}

Value rosser(const Value &classname, keel::Allocator *mr)
{
    return applyFloatClassname(rosser(mr), classname, "rosser", mr);
}

Value toeplitz(const Value &cV, const Value &rV, keel::Allocator *mr)
{
    const bool single1 = rV.isEmpty();
    const bool anyCplx  = cV.isComplex() || (!single1 && rV.isComplex());
    const bool anySingle =
        (cV.type() == ValueType::SINGLE || cV.type() == ValueType::COMPLEX_SINGLE ||
         (!single1 && (rV.type() == ValueType::SINGLE || rV.type() == ValueType::COMPLEX_SINGLE)));

    const keel::usize m = cV.numel();
    const keel::usize n = single1 ? m : rV.numel();
    if (m == 0u || n == 0u)
        throw Error("toeplitz: inputs must be non-empty",
                    0, 0, "toeplitz", "", "numkit:toeplitz:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool preserveExactType = !anyCplx && !anySingle && (single1 || rV.type() == cV.type()) &&
        (isIntegerType(cV.type()) || cV.isLogical() || cV.isChar());
    if (anyCplx) {
        auto c = coerce::viewComplex(cV, scratch);
        keel::ArrayRef<keel::c64> r{};
        if (!single1) r = coerce::viewComplex(rV, scratch);
        auto out = Value::matrixUninit(m, n, ValueType::COMPLEX, mr);
        keel::linalg::toeplitz_complex(
            c, r, single1, mutMatView<keel::c64>(out.dataMut<keel::c64>(), m, n));
        return anySingle ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
    }

    const keel::ArrayRef<keel::f64> c = coerce::viewDouble(cV, scratch);
    const keel::ArrayRef<keel::f64> r = single1 ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(rV, scratch);
    if (anySingle) {
        auto out = Value::matrixUninit(m, n, ValueType::SINGLE, mr);
        keel::linalg::toeplitz_f64_to_f32(
            c, r, mutMatView<keel::f32>(out.dataMut<keel::f32>(), m, n));
        return out;
    }
    auto out = Value::matrixUninit(m, n, ValueType::DOUBLE, mr);
    keel::linalg::toeplitz(c, r, mutMatView<keel::f64>(out.dataMut<keel::f64>(), m, n));
    return preserveExactType ? numkit::cast(out, mtypeName(cV.type()), mr) : out;
}

Value hankel(const Value &cV, const Value &rV, keel::Allocator *mr)
{
    const bool single1 = rV.isEmpty();
    const bool anyCplx  = cV.isComplex() || (!single1 && rV.isComplex());
    const bool anySingle =
        (cV.type() == ValueType::SINGLE || cV.type() == ValueType::COMPLEX_SINGLE ||
         (!single1 && (rV.type() == ValueType::SINGLE || rV.type() == ValueType::COMPLEX_SINGLE)));

    const keel::usize m = cV.numel();
    const keel::usize n = single1 ? m : rV.numel();
    if (m == 0u || n == 0u)
        throw Error("hankel: inputs must be non-empty",
                    0, 0, "hankel", "", "numkit:hankel:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool preserveExactType = !anyCplx && !anySingle && (single1 || rV.type() == cV.type()) &&
        (isIntegerType(cV.type()) || cV.isLogical() || cV.isChar());
    if (anyCplx) {
        auto c = coerce::viewComplex(cV, scratch);
        keel::ArrayRef<keel::c64> r = single1 ? keel::ArrayRef<keel::c64>{} : coerce::viewComplex(rV, scratch);
        auto out = Value::matrixUninit(m, n, ValueType::COMPLEX, mr);
        keel::linalg::hankel_complex(
            c, r, mutMatView<keel::c64>(out.dataMut<keel::c64>(), m, n));
        return anySingle ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
    }

    const keel::ArrayRef<keel::f64> c = coerce::viewDouble(cV, scratch);
    const keel::ArrayRef<keel::f64> r = single1 ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(rV, scratch);
    if (anySingle) {
        auto out = Value::matrixUninit(m, n, ValueType::SINGLE, mr);
        keel::linalg::hankel_f64_to_f32(
            c, r, mutMatView<keel::f32>(out.dataMut<keel::f32>(), m, n));
        return out;
    }
    auto out = Value::matrixUninit(m, n, ValueType::DOUBLE, mr);
    keel::linalg::hankel(c, r, mutMatView<keel::f64>(out.dataMut<keel::f64>(), m, n));
    return preserveExactType ? numkit::cast(out, mtypeName(cV.type()), mr) : out;
}

Value vander(const Value &v, keel::Allocator *mr)
{
    const bool wantSingle = detail::isSingleFloat(v);
    const keel::usize n = v.numel();
    if (n == 0u) {
        const ValueType vt = v.isComplex()
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(0u, 0u, vt, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (v.isComplex()) {
        const keel::ArrayRef<keel::c64> vv = coerce::viewComplex(v, scratch);
        auto m = Value::matrixUninit(n, n, ValueType::COMPLEX, mr);
        keel::Array<keel::usize> rIdx(n, scratch.allocator());
        keel::iota(rIdx.as_mut_ref(), keel::usize{0});
        fillVanderComplexCols(n - 1u, n, vv.data(), m.dataMut<keel::c64>(), rIdx.as_ref());
        return numkit::coerce::narrowDoubleToSingleIf(m, wantSingle, mr);
    }
    const keel::ArrayRef<keel::f64> vv = coerce::viewDouble(v, scratch);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::vandermonde(vv, mutMatView<keel::f64>(m.dataMut<keel::f64>(), n, n));
    return numkit::coerce::narrowDoubleToSingleIf(m, wantSingle, mr);
}

Value compan(const Value &p, keel::Allocator *mr)
{
    argcheck::require(p, "compan", "p", 1u, argcheck::kNumericLogicalChar);
    if (!p.isEmpty() && !p.dims().isVector())
        throw Error("compan: input must be a vector",
                    0, 0, "compan", "", "numkit:compan:notVector");
    const bool wantSingle = detail::isSingleFloat(p);
    const keel::usize pn = p.numel();
    if (pn < 2u) {
        const ValueType vt = p.isComplex()
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(0u, 0u, vt, mr);
    }
    const keel::usize n = pn - 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (p.isComplex()) {
        const keel::ArrayRef<keel::c64> pv = coerce::viewComplex(p, scratch);
        if (pv[0].real() == 0.0 && pv[0].imag() == 0.0)
            throw Error("compan: leading coefficient must be non-zero",
                        0, 0, "compan", "", "numkit:compan:zeroLead");
        auto m = Value::matrix(n, n, ValueType::COMPLEX, mr);
        keel::c64 *mp = m.dataMut<keel::c64>();
        keel::Array<keel::usize> idx(n, scratch.allocator());
        keel::iota(idx.as_mut_ref(), keel::usize{0});
        keel::for_each(idx.as_ref(), [&](keel::usize j) {
            mp[j * n] = -pv[j + 1u] / pv[0];
            if (j + 1u < n)
                mp[j * n + (j + 1u)] = keel::c64(1.0, 0.0);
        });
        return numkit::coerce::narrowDoubleToSingleIf(m, wantSingle, mr);
    }
    const keel::ArrayRef<keel::f64> pv = coerce::viewDouble(p, scratch);
    auto m = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    const keel::Error err = keel::linalg::companion(
        pv, mutMatView<keel::f64>(m.dataMut<keel::f64>(), n, n));
    if (!err.is_ok())
        throw Error("compan: leading coefficient must be non-zero",
                    0, 0, "compan", "", "numkit:compan:zeroLead");
    return numkit::coerce::narrowDoubleToSingleIf(m, wantSingle, mr);
}

} // namespace numkit::linalg
