// Matrix functions: expm, logm, sqrtm, sylvester, expmv, funm.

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
#include <numkit/sys/plugin.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::linalg {

namespace {

Value funm_eval(const Value &A, keel::FunctionRef<keel::c64(keel::c64)> f, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "funm", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("funm: input must be a 2D matrix", 0, 0, "funm", "", "numkit:funm:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("funm: matrix must be square", 0, 0, "funm", "", "numkit:funm:notSquare");
    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0) return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value Aw = numkit::widenSingleToDouble(A, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    auto out = Value::complexMatrix(n, n, mr);
    if (!keel::linalg::funm(
            Aw.viewMatComplex(scratch),
            f,
            keel::MutMatRef<keel::c64>({out.complexDataMut(), n * n}, n, n),
            mr).is_ok())
        throw Error("funm: Schur iteration failed to converge", 0, 0, "funm", "", "numkit:funm:noConverge");

    return numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(out, mr), wantSingle, mr);
}

Value funm_by_name(const Value &A, keel::StringRef fnName, keel::Allocator *mr)
{
    if (fnName == "exp")  return expm(A, mr);
    if (fnName == "log")  return logm(A, mr);
    if (fnName == "sqrt") return sqrtm(A, mr);
    if (fnName == "sin")  return funm_eval(A, [](keel::c64 x) { return keel::sin(x); }, mr);
    if (fnName == "cos")  return funm_eval(A, [](keel::c64 x) { return keel::cos(x); }, mr);
    if (fnName == "sinh") return funm_eval(A, [](keel::c64 x) { return keel::sinh(x); }, mr);
    if (fnName == "cosh") return funm_eval(A, [](keel::c64 x) { return keel::cosh(x); }, mr);

    throw Error(keel::format("funm: unsupported function '{}'", fnName), 0, 0, "funm", "", "numkit:funm:unknownFn");
}

} // anonymous namespace

Value expm(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "expm", "A", 1);
    if (a.dims().ndim() != 2)
        throw Error("expm: input must be a 2D matrix",
                    0, 0, "expm", "", "numkit:expm:notMatrix");
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    if (m != n)
        throw Error("expm: matrix must be square",
                    0, 0, "expm", "", "numkit:expm:notSquare");
    if (n == 0) return Value::matrix(0, 0, a.type(), mr);

    const bool wantSingle = detail::isSingleFloat(a);
    Value Aw = numkit::widenSingleToDouble(a, mr);

    if (Aw.isComplex()) {
        auto out = Value::complexMatrix(n, n, mr);
        if (!keel::linalg::expm(
                keel::MatRef<keel::c64>({Aw.complexData(), n * n}, n, n),
                keel::MutMatRef<keel::c64>({out.complexDataMut(), n * n}, n, n),
                mr).is_ok())
            throw Error("expm: Pade denominator is singular",
                        0, 0, "expm", "", "numkit:expm:singular");
        return numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(out, mr), wantSingle, mr);
    }

    auto out = Value::matrix(n, n, ValueType::DOUBLE, mr);
    if (!keel::linalg::expm(
            keel::MatRef<keel::f64>({Aw.doubleData(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({out.doubleDataMut(), n * n}, n, n),
            mr).is_ok())
        throw Error("expm: Pade denominator is singular",
                    0, 0, "expm", "", "numkit:expm:singular");
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
}

namespace {

Value sqrtmSingleOut(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "sqrtm", "A", 1);
    if (a.dims().ndim() != 2)
        throw Error("sqrtm: input must be a 2D matrix", 0, 0, "sqrtm", "", "numkit:sqrtm:notMatrix");
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(0));
    if (n != keel::as<keel::usize>(a.dims().dim(1)))
        throw Error("sqrtm: matrix must be square", 0, 0, "sqrtm", "", "numkit:sqrtm:notSquare");
    const bool wantSingle = detail::isSingleFloat(a);
    if (n == 0) return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    if (!a.isComplex()) {
        if (n == 1) {
            const keel::f64 v = a.toScalar();
            if (keel::is_finite(v) && v >= 0.0) {
                Value out = Value::scalar(keel::sqrt(v), mr);
                return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
            }
        } else if (n == 2) {
            keel::ArenaTemp fastScratch = keel::get_scratch(mr);
            Value out = Value::matrix(2, 2, ValueType::DOUBLE, mr);
            if (keel::linalg::try_sqrtm_2x2_real(
                    a.viewMatDouble(fastScratch),
                    keel::MutMatRef<keel::f64>({out.doubleDataMut(), 4u}, 2u, 2u))) {
                return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
            }
        }
    }

    Value Aw = numkit::widenSingleToDouble(a, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    auto out = Value::complexMatrix(n, n, mr);
    if (!keel::linalg::sqrtm(
            Aw.viewMatComplex(scratch),
            keel::MutMatRef<keel::c64>({out.complexDataMut(), n * n}, n, n),
            mr).is_ok())
        throw Error("sqrtm: Schur iteration failed to converge", 0, 0, "sqrtm", "", "numkit:sqrtm:noConverge");

    return numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(out, mr), wantSingle, mr);
}

keel::f64 sqrtmRelResidual1(const Value &a, const Value &x, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(0));
    if (n == 0u) return 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Aw = numkit::widenSingleToDouble(a, scratch.allocator());
    const Value Xw = numkit::widenSingleToDouble(x, scratch.allocator());
    const keel::ArrayRef<keel::c64> ac = Aw.viewComplex(scratch);
    const keel::ArrayRef<keel::c64> xc = Xw.viewComplex(scratch);
    keel::Array<keel::c64> diff(n * n, scratch.allocator());
    keel::linalg::blas::gemm(
        keel::linalg::MatrixTranspose::NoTrans,
        keel::linalg::MatrixTranspose::NoTrans,
        n, n, n, keel::c64(1.0, 0.0),
        xc.data(), n, xc.data(), n,
        keel::c64(0.0, 0.0), diff.data(), n);
    keel::vmath::sub(ac.data(), diff.data(), diff.data(), n * n);
    const keel::f64 nA = keel::linalg::matrix_norm_1(keel::MatRef<keel::c64>(ac, n, n));
    const keel::f64 nR = keel::linalg::matrix_norm_1(keel::MatRef<keel::c64>(diff.as_ref(), n, n));
    return nR / keel::max(nA, keel::Limits<keel::f64>::kEpsilon);
}

Value logmSingleOut(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "logm", "A", 1);
    if (a.dims().ndim() != 2)
        throw Error("logm: input must be a 2D matrix", 0, 0, "logm", "", "numkit:logm:notMatrix");
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(0));
    if (n != keel::as<keel::usize>(a.dims().dim(1)))
        throw Error("logm: matrix must be square", 0, 0, "logm", "", "numkit:logm:notSquare");
    const bool wantSingle = detail::isSingleFloat(a);
    if (n == 0) return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value Aw = numkit::widenSingleToDouble(a, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    auto out = Value::complexMatrix(n, n, mr);
    if (!keel::linalg::logm(
            Aw.viewMatComplex(scratch),
            keel::MutMatRef<keel::c64>({out.complexDataMut(), n * n}, n, n),
            mr).is_ok())
        throw Error("logm: Schur iteration failed to converge", 0, 0, "logm", "", "numkit:logm:noConverge");

    return numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(out, mr), wantSingle, mr);
}

} // anonymous namespace

void sqrtm(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value X = sqrtmSingleOut(a, mr);
    if (!outs.empty()) outs[0] = X;
    if (outs.size() == 2u) {
        const bool wantSingle = detail::isSingleFloat(a);
        outs[1] = numkit::narrowDoubleToSingleIf(Value::scalar(sqrtmRelResidual1(a, X, mr), mr), wantSingle, mr);
    } else if (outs.size() >= 3u) {
        outs[1] = Value::scalar(0.0, mr);
        outs[2] = condest(a, Value(), mr);
    }
}

Value sylvester(const Value &a, const Value &b, const Value &c, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto checkSylvArg = [&](const Value &v) {
        const ValueType vt = v.type();
        if (vt != ValueType::DOUBLE && vt != ValueType::COMPLEX && vt != ValueType::COMPLEX_SINGLE && vt != ValueType::SINGLE)
            throw Error(keel::format("sylvester: inputs must be single or double (got a {} array).",
                                     mtypeName(vt)),
                        0, 0, "sylvester", "", "numkit:sylvester:inputType");
        const bool finite = v.isComplex()
            ? keel::linalg::is_all_finite(v.viewComplex(scratch))
            : keel::linalg::is_all_finite(v.viewDouble(scratch));
        if (!finite)
            throw Error("sylvester: inputs must be finite (NaN or Inf found).",
                        0, 0, "sylvester", "", "numkit:sylvester:inputWithNaNInf");
    };
    checkSylvArg(a);
    checkSylvArg(b);
    checkSylvArg(c);
    const bool wantSingle = detail::isSingleFloat(a)
        || detail::isSingleFloat(b) || detail::isSingleFloat(c);
    if (a.dims().ndim() != 2 || b.dims().ndim() != 2 || c.dims().ndim() != 2)
        throw Error("sylvester: inputs must be 2D matrices", 0, 0, "sylvester", "", "numkit:sylvester:notMatrix");
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    if (m != keel::as<keel::usize>(a.dims().dim(1)))
        throw Error(keel::format("sylvester: first and second inputs must be square (A is {}x{}).",
                                 a.dims().dim(0), a.dims().dim(1)),
                    0, 0, "sylvester", "", "numkit:sylvester:inputMustBeSquare");
    const keel::usize n = keel::as<keel::usize>(b.dims().dim(0));
    if (n != keel::as<keel::usize>(b.dims().dim(1)))
        throw Error(keel::format("sylvester: first and second inputs must be square (B is {}x{}).",
                                 b.dims().dim(0), b.dims().dim(1)),
                    0, 0, "sylvester", "", "numkit:sylvester:inputMustBeSquare");
    if (keel::as<keel::usize>(c.dims().dim(0)) != m || keel::as<keel::usize>(c.dims().dim(1)) != n)
        throw Error(keel::format("sylvester: inputs must have compatible size (C must be {}x{} to match A and B).",
                                 m, n),
                    0, 0, "sylvester", "", "numkit:sylvester:inputMustBeCompatibleSize");
    if (m == 0 || n == 0)
        return Value::matrix(m, n, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    const Value Aw = numkit::widenSingleToDouble(a, mr);
    const Value Bw = numkit::widenSingleToDouble(b, mr);
    const Value Cw = numkit::widenSingleToDouble(c, mr);

    auto out = Value::complexMatrix(m, n, mr);
    if (!keel::linalg::sylvester(
            Aw.viewMatComplex(scratch),
            Bw.viewMatComplex(scratch),
            Cw.viewMatComplex(scratch),
            keel::MutMatRef<keel::c64>({out.complexDataMut(), m * n}, m, n),
            mr).is_ok()) {
        const keel::f64 qnan = keel::Limits<keel::f64>::quiet_nan();
        if (!a.isComplex() && !b.isComplex() && !c.isComplex()) {
            Value r = Value::matrixUninit(m, n, ValueType::DOUBLE, mr);
            keel::fill_n(r.doubleDataMut(), m * n, qnan);
            return wantSingle ? numkit::narrowDoubleToSingle(r, mr) : r;
        }
        keel::fill_n(out.complexDataMut(), m * n, keel::c64(qnan, qnan));
        return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    Value res = numkit::narrowComplexIfReal(keel::move(out), mr);
    if (!a.isComplex() && !b.isComplex() && !c.isComplex() && res.isComplex()) {
        Value r = Value::matrixUninit(m, n, ValueType::DOUBLE, mr);
        keel::vmath::real(res.complexData(), r.doubleDataMut(), m * n);
        res = keel::move(r);
    }
    return numkit::narrowDoubleToSingleIf(res, wantSingle, mr);
}

void logm(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value L = logmSingleOut(a, mr);
    if (!outs.empty()) outs[0] = keel::move(L);
    if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
}

Value expmv(const Value &t, const Value &a, const Value &v, keel::Allocator *mr)
{
    const keel::f64 tv = t.toScalar();
    argcheck::requireFloat(a, "expmv", "A", 2);
    {
        const ValueType vt = v.type();
        if (vt != ValueType::DOUBLE && vt != ValueType::COMPLEX
            && vt != ValueType::COMPLEX_SINGLE
            && vt != ValueType::SINGLE && vt != ValueType::LOGICAL
            && vt != ValueType::CHAR && !isIntegerType(vt))
            throw Error(keel::format("expmv: input 3 (v) must be a numeric, logical or"
                                     " char vector (got a {} {} array).",
                                     v.shapeString(), mtypeName(vt)),
                        0, 0, "expmv", "", "numkit:expmv:inputType");
    }
    if (a.dims().ndim() != 2)
        throw Error("expmv: A must be a 2D matrix",
                    0, 0, "expmv", "", "numkit:expmv:notMatrix");
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(0));
    if (keel::as<keel::usize>(a.dims().dim(1)) != n)
        throw Error("expmv: A must be square",
                    0, 0, "expmv", "", "numkit:expmv:notSquare");
    if (v.numel() != n)
        throw Error("expmv: length(v) must equal size(A, 1)",
                    0, 0, "expmv", "", "numkit:expmv:badV");
    const bool wantSingle = a.type() == ValueType::SINGLE || v.type() == ValueType::SINGLE;
    if (n == 0)
        return Value::matrix(0, 1, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value Aw = numkit::widenSingleToDouble(a, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (!keel::linalg::expmv(
            keel::MatRef<keel::f64>({Aw.doubleData(), n * n}, n, n),
            v.viewDouble(scratch),
            tv,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n),
            mr).is_ok())
        throw Error("expmv: Pade denominator is singular", 0, 0, "expmv", "", "numkit:expmv:singular");

    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value funm(const Value &a, keel::FunctionRef<keel::c64(keel::c64)> fn, keel::Allocator *mr)
{
    return funm_eval(a, fn, mr);
}

Value funm(const Value &a, const Value &fn, PluginContext *ctx, keel::Allocator *mr)
{
    keel::StringRef knownName;
    if (fn.isText()) {
        knownName = fn.asStringRef();
    } else if (fn.isFuncHandle()) {
        knownName = fn.funcHandleNameRef();
    } else {
        throw Error("funm: second argument must be a function handle or function name",
                    0, 0, "funm", "", "numkit:funm:badFun");
    }

    if (knownName == "exp" || knownName == "log" || knownName == "sqrt"
        || knownName == "sin" || knownName == "cos"
        || knownName == "sinh" || knownName == "cosh") {
        return funm_by_name(a, knownName, mr);
    }

    PluginContext::requireContext(ctx, "funm", mr);
    Value handle = fn.isFuncHandle() ? fn : Value::funcHandle(knownName, mr);
    auto evalScalarFn = [&](keel::c64 z) -> keel::c64 {
        Value x = (z.imag() == 0.0) ? Value::scalar(z.real(), mr)
                                    : Value::complexScalar(z.real(), z.imag(), mr);
        Value y = ctx->callFunctionHandle(handle, keel::ArrayRef<Value>(&x, 1));
        if (y.isComplex()) return y.toComplex();
        return keel::c64(y.toScalar(), 0.0);
    };
    return funm_eval(a, evalScalarFn, mr);
}

void funm(const Value &a, const Value &fn, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value F = funm(a, fn, ctx, mr);
    if (!outs.empty()) outs[0] = keel::move(F);
    if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
}

} // namespace numkit::linalg
