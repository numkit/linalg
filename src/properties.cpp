// Matrix properties: inv, trace, det, rank, cond, normest, rcond, condest, condeig.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace {

Value cond_2norm(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "cond", "A", 1);
    const bool wantSingle = A.type() == ValueType::SINGLE;
    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    auto sv = detail::svd_values(Aw, mr);
    const keel::usize k = sv.numel();
    if (k == 0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
    const keel::f64 *s = sv.data<keel::f64>();
    const keel::f64 sigma_max = s[0];
    const keel::f64 sigma_min = s[k - 1];
    if (sigma_min <= 0.0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(keel::Limits<keel::f64>::infinity(), mr), wantSingle, mr);
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(sigma_max / sigma_min, mr), wantSingle, mr);
}

Value cond_pnorm(const Value &A, keel::i32 p_kind, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "cond", "A", 1);
    if (p_kind == 2) return cond_2norm(A, mr);

    if (A.dims().ndim() != 2)
        throw Error("cond: input must be a 2D matrix",
                    0, 0, "cond", "", "numkit:cond:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n)
        throw Error("cond: matrix must be square for non-2-norm forms",
                    0, 0, "cond", "", "numkit:cond:notSquare");
    const bool wantSingle = A.type() == ValueType::SINGLE;
    if (m == 0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);

    auto norm_for_kind = [&](const Value &X) -> keel::f64 {
        switch (p_kind) {
        case 1: return detail::norm_value(X, 1.0, mr).toScalar();
        case 3: return detail::norm_inf(X, mr).toScalar();
        case 4: return detail::norm_fro(X, mr).toScalar();
        default:
            throw Error("cond: p must be 1, 2, Inf, or 'fro'",
                        0, 0, "cond", "", "numkit:cond:badP");
        }
    };

    const keel::f64 an = norm_for_kind(A);
    if (an == 0.0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(keel::Limits<keel::f64>::infinity(), mr), wantSingle, mr);

    Value Ainv;
    try {
        Ainv = inv(A, mr);
    } catch (...) {
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(keel::Limits<keel::f64>::infinity(), mr), wantSingle, mr);
    }
    const keel::f64 in = norm_for_kind(Ainv);
    if (!keel::is_finite(in))
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(keel::Limits<keel::f64>::infinity(), mr), wantSingle, mr);
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(an * in, mr), wantSingle, mr);
}

Value condeig_vector(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "condeig", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("condeig: input must be a 2D matrix",
                    0, 0, "condeig", "", "numkit:condeig:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n)
        throw Error("condeig: matrix must be square",
                    0, 0, "condeig", "", "numkit:condeig:notSquare");
    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0)
        return Value::matrix(0, 1, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);

    if (!Aw.isComplex() && keel::linalg::is_symmetric_approx({{Aw.data<keel::f64>(), n * n}, n, n}, 1e-10)) {
        auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        keel::fill_n(out.dataMut<keel::f64>(), n, 1.0);
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    auto [V, D] = detail::eig_general_VD(Aw, mr);
    auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    keel::Error err = V.isComplex()
        ? keel::linalg::condeig_from_eig({{V.data<keel::c64>(), n * n}, n, n}, {out.dataMut<keel::f64>(), n}, mr)
        : keel::linalg::condeig_from_eig({{V.data<keel::f64>(), n * n}, n, n}, {out.dataMut<keel::f64>(), n}, mr);
    if (!err.is_ok())
        throw Error("condeig: right eigenvector matrix is singular",
                    0, 0, "condeig", "", "numkit:condeig:singular");
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // anonymous namespace

Value inv(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "inv", "A", 1);
    if (a.dims().ndim() != 2)
        throw Error("inv: input must be a 2D matrix",
                    0, 0, "inv", "", "numkit:inv:notMatrix");
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    if (m != n)
        throw Error("inv: matrix must be square",
                    0, 0, "inv", "", "numkit:inv:notSquare");
    if (m == 0)
        return a.isSparse() ? a : Value::matrix(0, 0, a.type(), mr);
    if (a.isSparse())
        return numkit::sparseMldivide(a, numkit::sparseEye(n, n, mr), mr);

    const bool wantSingle = detail::isSingleFloat(a);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        if (wantSingle) {
            auto av = coerce::viewComplexSingle(a, scratch);
            Value I_val = createEye(n, ValueType::COMPLEX_SINGLE, scratch.allocator());
            const keel::c32 oneC(1.0f, 0.0f);
            const keel::c32 *iPtr = (n == 1u) ? &oneC : I_val.data<keel::c32>();
            Value out = createComplexSingleMatrixUninit(n, n, mr);
            if (!keel::linalg::lapack::la_solve(n, n, n, av.data(), n, iPtr, n,
                                                out.dataMut<keel::c32>(), n, scratch.allocator())) {
                const keel::f32 inf = keel::Limits<keel::f32>::infinity();
                keel::fill_n(out.dataMut<keel::c32>(), n * n, keel::c32(inf, 0.0f));
            }
            return numkit::coerce::narrowComplex(out, mr);
        }
        auto av = coerce::viewComplex(a, scratch);
        Value I_val = createEye(n, ValueType::COMPLEX, scratch.allocator());
        const keel::c64 oneC(1.0, 0.0);
        const keel::c64 *iPtr = (n == 1u) ? &oneC : I_val.data<keel::c64>();
        Value out = createComplexMatrixUninit(n, n, mr);
        if (!keel::linalg::lapack::la_solve(n, n, n, av.data(), n, iPtr, n,
                                            out.dataMut<keel::c64>(), n, scratch.allocator())) {
            const keel::f64 inf = keel::Limits<keel::f64>::infinity();
            keel::fill_n(out.dataMut<keel::c64>(), n * n, keel::c64(inf, 0.0));
        }
        return numkit::coerce::narrowComplex(out, mr);
    }

    if (wantSingle) {
        auto av = coerce::viewSingle(a, scratch);
        Value I_val = createEye(n, ValueType::SINGLE, scratch.allocator());
        const keel::f32 oneF = 1.0f;
        const keel::f32 *iPtr = (n == 1u) ? &oneF : I_val.data<keel::f32>();
        Value out = Value::matrixUninit(n, n, ValueType::SINGLE, mr);
        if (!keel::linalg::lapack::la_solve(n, n, n, av.data(), n, iPtr, n,
                                            out.dataMut<keel::f32>(), n, scratch.allocator())) {
            const keel::f32 inf = keel::Limits<keel::f32>::infinity();
            keel::fill(out.dataMut<keel::f32>(), out.dataMut<keel::f32>() + n * n, inf);
        }
        return out;
    }

    auto av = coerce::viewDouble(a, scratch);
    Value I_val = createEye(n, ValueType::DOUBLE, scratch.allocator());
    const keel::f64 oneD = 1.0;
    const keel::f64 *iPtr = (n == 1u) ? &oneD : I_val.data<keel::f64>();

    Value out = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    if (!keel::linalg::lapack::la_solve(n, n, n, av.data(), n, iPtr, n,
                                        out.dataMut<keel::f64>(), n, scratch.allocator())) {
        const keel::f64 inf = keel::Limits<keel::f64>::infinity();
        keel::fill(out.dataMut<keel::f64>(), out.dataMut<keel::f64>() + n * n, inf);
    }
    return out;
}

Value trace(const Value &a, keel::Allocator *mr)
{
    const ValueType t = a.type();
    if (t != ValueType::DOUBLE && t != ValueType::COMPLEX
        && t != ValueType::COMPLEX_SINGLE
        && t != ValueType::SINGLE && t != ValueType::LOGICAL
        && !isIntegerType(t))
        throw Error(keel::format("trace: input 1 (A) must be a numeric or logical matrix"
                                 " (got a {} {} array).",
                                 a.dims().toString(), mtypeName(t)),
                    0, 0, "trace", "", "numkit:trace:inputType");
    if (a.dims().ndim() != 2)
        throw Error("trace: input must be a 2D matrix",
                    0, 0, "trace", "", "numkit:trace:notMatrix");
    if (a.dims().rows() != a.dims().cols())
        throw Error("trace: matrix must be square",
                    0, 0, "trace", "", "numkit:trace:notSquare");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        const keel::c64 s = keel::linalg::matrix_trace(coerce::viewMatComplex(a, scratch));
        return numkit::coerce::narrowDoubleToSingleIf(
            numkit::coerce::narrowComplex(Value::complexScalar(s, mr), mr),
            t == ValueType::COMPLEX_SINGLE, mr);
    }
    const keel::f64 s = keel::linalg::matrix_trace(coerce::viewMatDouble(a, scratch));
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(s, mr), t == ValueType::SINGLE, mr);
}

Value det(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "det", "A", 1);
    if (a.dims().ndim() != 2)
        throw Error("det: input must be a 2D matrix",
                    0, 0, "det", "", "numkit:det:notMatrix");
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    if (m != n)
        throw Error("det: matrix must be square",
                    0, 0, "det", "", "numkit:det:notSquare");
    const bool wantSingle = detail::isSingleFloat(a);
    if (m == 0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(1.0, mr), wantSingle, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        keel::Array<keel::c64> A_buf = coerce::toComplexArray(a, scratch.allocator());
        keel::Array<keel::i32> piv(n, scratch.allocator());
        if (!keel::linalg::lapack::lu_factor(n, n, A_buf.data(), n, piv.data()))
            return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
        const keel::c64 prod = keel::linalg::det_from_lu(
            keel::MatRef<keel::c64>({A_buf.data(), n * n}, n, n), piv.as_ref());
        return numkit::coerce::narrowDoubleToSingleIf(
            numkit::coerce::narrowComplex(Value::complexScalar(prod, mr), mr), wantSingle, mr);
    }

    Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    keel::Array<keel::f64> A_buf = coerce::toDoubleArray(Aw, scratch.allocator());
    keel::Array<keel::i32> piv(n, scratch.allocator());
    if (!keel::linalg::lapack::lu_factor(n, n, A_buf.data(), n, piv.data()))
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);

    const keel::f64 prod = keel::linalg::det_from_lu(
        keel::MatRef<keel::f64>({A_buf.data(), n * n}, n, n), piv.as_ref());
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(prod, mr), wantSingle, mr);
}

Value rank(const Value &a, const Value &tol, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "rank", "A", 1);
    argcheck::require2DMatrix(a, "rank", "A", 1, "notMatrix", "pagesvd");
    const keel::f64 tolVal = tol.isUnset() ? -1.0 : tol.toScalar();
    const bool isSingle = detail::isSingleFloat(a);
    Value Aw = numkit::coerce::widenSingleToDouble(a, mr);
    auto sv = detail::svd_values(Aw, mr);
    const keel::usize k = sv.numel();
    if (k == 0) return Value::scalar(0.0, mr);
    const keel::f64 *s = sv.data<keel::f64>();
    const keel::f64 sigma_max = s[0];
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    const keel::f64 cutoff = (tolVal < 0.0) ? detail::defaultRankTol(m, n, sigma_max, isSingle) : tolVal;
    const keel::usize r = keel::linalg::count_above(keel::ArrayRef<keel::f64>(s, k), cutoff);
    return Value::scalar(keel::as<keel::f64>(r), mr);
}

Value cond(const Value &a, const Value &p, keel::Allocator *mr)
{
    if (p.isUnset())
        return cond_2norm(a, mr);

    keel::i32 p_kind = 2;
    if (p.isText()) {
        const keel::String s = p.toString();
        if      (s.equals_ignore_ascii_case("fro")) p_kind = 4;
        else if (s.equals_ignore_ascii_case("inf")) p_kind = 3;
        else throw Error("cond: string p must be 'fro' or 'inf'",
                         0, 0, "cond", "", "numkit:cond:badStringP");
    } else {
        const keel::f64 pv = p.toScalar();
        if      (pv == 1.0) p_kind = 1;
        else if (pv == 2.0) p_kind = 2;
        else if (keel::is_inf(pv)) p_kind = 3;
        else throw Error("cond: numeric p must be 1, 2, or Inf",
                         0, 0, "cond", "", "numkit:cond:badP");
    }
    return cond_pnorm(a, p_kind, mr);
}

Value normest(const Value &a, keel::Allocator *mr)
{
    const ValueType t = a.type();
    if (t != ValueType::DOUBLE && t != ValueType::COMPLEX
        && t != ValueType::COMPLEX_SINGLE
        && t != ValueType::SINGLE && t != ValueType::LOGICAL
        && t != ValueType::CHAR)
        throw Error(keel::format("normest: input 1 (A) must be a double, single, logical"
                                 " or char matrix (got a {} {} array).",
                                 a.dims().toString(), mtypeName(t)),
                    0, 0, "normest", "", "numkit:normest:inputType");
    const bool wantSingle = detail::isSingleFloat(a);
    auto sv = detail::svd_values(numkit::coerce::widenToFloat64(a, mr), mr);
    if (sv.numel() == 0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(sv.data<keel::f64>()[0], mr), wantSingle, mr);
}

Value rcond(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "rcond", "A", 1);
    argcheck::require2DMatrix(a, "rcond", "A", 1, "Not2D");
    const keel::usize M = a.dims().rows();
    const keel::usize N = a.dims().cols();
    if (M != N)
        throw Error("rcond: matrix must be square",
                    0, 0, "rcond", "", "numkit:rcond:NotSquare");
    const bool wantSingle = detail::isSingleFloat(a);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Result<keel::f64> rc = a.isComplex()
        ? keel::linalg::rcond_1(coerce::viewMatComplex(a, scratch), scratch.allocator())
        : keel::linalg::rcond_1(coerce::viewMatDouble(a, scratch), scratch.allocator());
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(rc.value_or(0.0), mr), wantSingle, mr);
}

void condest(const Value &a, const Value &t, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "condest", "A", 1);
    argcheck::require2DMatrix(a, "condest", "A", 1, "Not2D");
    if (!t.isUnset()) {
        keel::discard(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(t, 2, "t", "condest"), 2, "t", "condest"));
    }
    const keel::usize M = a.dims().rows();
    const keel::usize N = a.dims().cols();
    if (M != N)
        throw Error("condest: matrix must be square",
                    0, 0, "condest", "", "numkit:condest:NotSquare");
    const bool wantSingle = detail::isSingleFloat(a);
    if (M == 0u) {
        if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 1u, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool needV = outs.size() >= 2u;
    if (a.isComplex()) {
        Value v = needV ? createComplexMatrix(M, 1u, mr) : Value();
        const keel::Result<keel::f64> est = keel::linalg::condest_1(
            coerce::viewMatComplex(a, scratch),
            needV ? keel::MutArrayRef<keel::c64>(v.dataMut<keel::c64>(), M) : keel::MutArrayRef<keel::c64>{},
            scratch.allocator());
        if (!outs.empty())
            outs[0] = numkit::coerce::narrowDoubleToSingleIf(Value::scalar(est.value_or(0.0), mr), wantSingle, mr);
        if (needV)
            outs[1] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(v, mr), wantSingle, mr);
        return;
    }

    Value v = needV ? Value::matrix(M, 1u, ValueType::DOUBLE, mr) : Value();
    const keel::Result<keel::f64> est = keel::linalg::condest_1(
        coerce::viewMatDouble(a, scratch),
        needV ? keel::MutArrayRef<keel::f64>(v.dataMut<keel::f64>(), M) : keel::MutArrayRef<keel::f64>{},
        scratch.allocator());
    if (!outs.empty())
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(Value::scalar(est.value_or(0.0), mr), wantSingle, mr);
    if (needV)
        outs[1] = numkit::coerce::narrowDoubleToSingleIf(v, wantSingle, mr);
}

void condeig(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.size() <= 1u) {
        if (!outs.empty()) outs[0] = condeig_vector(a, mr);
        return;
    }
    auto [V, D] = (!a.isComplex() && detail::isSymmetricApprox(a, 1e-10))
        ? detail::eig_symmetric(a, mr)
        : detail::eig_general_VD(a, mr);
    outs[0] = keel::move(V);
    outs[1] = keel::move(D);
    if (outs.size() >= 3u)
        outs[2] = condeig_vector(a, mr);
}

} // namespace numkit::linalg
