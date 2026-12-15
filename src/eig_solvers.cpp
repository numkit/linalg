// Characteristic polynomial and eigenvalue solvers:
// polyOfMatrix, eig (standard & generalized, left/right eigenvectors).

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
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <stem/poly.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace {

bool isHermitianComplexApprox(const Value &A, keel::f64 tol = 1e-10)
{
    if (A.dims().ndim() != 2 || !A.isComplex()) return false;
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n) return false;
    keel::ArenaTemp scratch = keel::get_scratch();
    return keel::linalg::is_hermitian_approx(coerce::viewMatComplex(A, scratch), tol);
}

Value eigValuesAuto(const Value &M, keel::Allocator *mr)
{
    if (M.isComplex())
        return detail::eig_general_values(M, mr);
    return detail::isSymmetricApprox(M, 1e-10) ? detail::eig_values(M, mr)
                                               : detail::eig_general_values(M, mr);
}

keel::Tuple<Value, Value> eigVDAuto(const Value &M, keel::Allocator *mr)
{
    if (M.isComplex())
        return detail::eig_general_VD(M, mr);
    return detail::isSymmetricApprox(M, 1e-10) ? detail::eig_symmetric(M, mr)
                                               : detail::eig_general_VD(M, mr);
}

Value leftEigenvectors(const Value &M, const Value &D, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(M.dims().dim(0));
    if (n == 0u)
        return Value::matrix(0u, 0u, M.type() == ValueType::SINGLE ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value Mt = Value::matrixUninit(n, n, ValueType::DOUBLE, scratch.allocator());
    if (!keel::linalg::transpose(
             coerce::viewMatDouble(M, scratch),
             keel::MutMatRef<keel::f64>({Mt.dataMut<keel::f64>(), n * n}, n, n)).is_ok()) {
        throw Error("eig: failed to transpose matrix",
                    0, 0, "eig", "", "numkit:eig:transposeFailed");
    }

    auto [VL, DL] = eigVDAuto(Mt, mr);
    const keel::ArrayRef<keel::f64> dRight = coerce::viewDouble(diagCol(D, scratch.allocator()), scratch);
    const keel::ArrayRef<keel::f64> dLeft = coerce::viewDouble(diagCol(DL, scratch.allocator()), scratch);

    Value W = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::linalg::match_and_normalize_left_eigvecs(
        coerce::viewMatDouble(VL, scratch),
        dRight,
        dLeft,
        keel::MutMatRef<keel::f64>({W.dataMut<keel::f64>(), n * n}, n, n),
        scratch.allocator());
    return numkit::coerce::narrowDoubleToSingleIf(W, M.type() == ValueType::SINGLE, mr);
}

keel::Tuple<Value, Value> eig_general_VDW(const Value &A, bool wantW, Value *wOut, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "eig", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("eig: input must be a 2D matrix",
                    0, 0, "eig", "", "numkit:eig:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("eig: matrix must be square",
                    0, 0, "eig", "", "numkit:eig:notSquare");
    if (n == 0) {
        if (wantW && wOut) *wOut = Value::matrix(0, 0, A.type(), mr);
        return keel::make_tuple(
            Value::matrix(0, 0, A.type(), mr),
            Value::matrix(0, 0, A.type(), mr));
    }

    const bool wantSingle = detail::isSingleFloat(A);
    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (Aw.isComplex() && isHermitianComplexApprox(Aw)) {
        const keel::MatRef<keel::c64> AcMat = coerce::viewMatComplex(Aw, scratch);
        keel::Array<keel::c64> Uc(n * n, scratch.allocator());
        keel::Array<keel::c64> Tc(n * n, scratch.allocator());
        if (!keel::linalg::schur_complex(
                AcMat,
                keel::MutMatRef<keel::c64>({Uc.data(), n * n}, n, n),
                keel::MutMatRef<keel::c64>({Tc.data(), n * n}, n, n),
                mr).is_ok()) {
            throw Error("eig: QR iteration failed to converge",
                        0, 0, "eig", "", "numkit:eig:qrNoConverge");
        }
        auto Vout = createComplexMatrix(n, n, mr);
        auto Dout = Value::matrix(n, n, ValueType::DOUBLE, mr);
        keel::linalg::sort_hermitian_schur_eigenpairs(
            keel::MatRef<keel::c64>(Uc.as_ref(), n, n),
            keel::MatRef<keel::c64>(Tc.as_ref(), n, n),
            keel::MutMatRef<keel::c64>({Vout.dataMut<keel::c64>(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({Dout.dataMut<keel::f64>(), n * n}, n, n),
            scratch.allocator());
        Value Vf = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Vout, mr), wantSingle, mr);
        if (wantW && wOut) *wOut = Vf;
        return keel::make_tuple(keel::move(Vf), numkit::coerce::narrowDoubleToSingleIf(Dout, wantSingle, mr));
    }

    auto Vout = createComplexMatrix(n, n, mr);
    Value Wout;
    keel::MutMatRef<keel::c64> wRef{};
    if (wantW) {
        Wout = createComplexMatrix(n, n, mr);
        wRef = keel::MutMatRef<keel::c64>({Wout.dataMut<keel::c64>(), n * n}, n, n);
    }
    keel::Array<keel::c64> evals(n, scratch.allocator());
    const keel::Error err = Aw.isComplex()
        ? keel::linalg::eig_general(
              coerce::viewMatComplex(Aw, scratch),
              keel::MutArrayRef<keel::c64>(evals.data(), n),
              wRef,
              keel::MutMatRef<keel::c64>({Vout.dataMut<keel::c64>(), n * n}, n, n),
              mr)
        : keel::linalg::eig_general(
              keel::MatRef<keel::f64>({Aw.data<keel::f64>(), n * n}, n, n),
              keel::MutArrayRef<keel::c64>(evals.data(), n),
              wRef,
              keel::MutMatRef<keel::c64>({Vout.dataMut<keel::c64>(), n * n}, n, n),
              mr);
    if (!err.is_ok()) {
        throw Error("eig: QR iteration failed to converge",
                    0, 0, "eig", "", "numkit:eig:qrNoConverge");
    }
    Value Dout = fromDiag(evals.as_ref(), n, n, ValueType::COMPLEX, mr);

    if (wantW && wOut)
        *wOut = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Wout, mr), wantSingle, mr);

    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Vout, mr), wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Dout, mr), wantSingle, mr));
}

keel::Tuple<Value, Value> eigVDAutoW(const Value &M, bool wantW, Value *wOut, keel::Allocator *mr)
{
    if (!M.isComplex() && detail::isSymmetricApprox(M, 1e-10)) {
        auto [V, D] = detail::eig_symmetric(M, mr);
        if (wantW && wOut) *wOut = V;
        return keel::make_tuple(keel::move(V), keel::move(D));
    }
    return eig_general_VDW(M, wantW, wOut, mr);
}

keel::Tuple<Value, Value>
eig_generalized_VDW(const Value &A, const Value &B, bool forceQz, bool wantW, Value *wOut, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "eig", "A", 1);
    argcheck::requireFloat(B, "eig", "B", 2);
    if (A.dims().ndim() != 2 || B.dims().ndim() != 2)
        throw Error("eig: inputs must be 2D matrices", 0, 0, "eig", "", "numkit:eig:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)) ||
        n != keel::as<keel::usize>(B.dims().dim(0)) ||
        n != keel::as<keel::usize>(B.dims().dim(1)))
        throw Error("eig: A and B must be square matrices of the same size",
                    0, 0, "eig", "", "numkit:eig:notSquare");

    const bool wantSingle = detail::isSingleFloat(A) || detail::isSingleFloat(B);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0) {
        if (wantW && wOut) *wOut = Value::matrix(0, 0, rtype, mr);
        return keel::make_tuple(Value::matrix(0, 0, rtype, mr), Value::matrix(0, 0, rtype, mr));
    }

    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    Value Bw = numkit::coerce::widenSingleToDouble(B, mr);

    if (!forceQz && !Aw.isComplex() && !Bw.isComplex() &&
        detail::isSymmetricApprox(Aw, 1e-8) && detail::isSymmetricApprox(Bw, 1e-8)) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f64> evals(n, scratch.allocator());
        auto V = Value::matrix(n, n, ValueType::DOUBLE, mr);
        if (keel::linalg::eig_sym_generalized(
                keel::MatRef<keel::f64>({Aw.data<keel::f64>(), n * n}, n, n),
                keel::MatRef<keel::f64>({Bw.data<keel::f64>(), n * n}, n, n),
                keel::MutMatRef<keel::f64>({V.dataMut<keel::f64>(), n * n}, n, n),
                keel::MutArrayRef<keel::f64>(evals.data(), n),
                mr).is_ok()) {
            auto D = fromDiag(evals.as_ref(), n, n, ValueType::DOUBLE, mr);
            Value Vf = numkit::coerce::narrowDoubleToSingleIf(V, wantSingle, mr);
            if (wantW && wOut) *wOut = Vf;
            return keel::make_tuple(keel::move(Vf), numkit::coerce::narrowDoubleToSingleIf(D, wantSingle, mr));
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::c64> Ac = coerce::viewMatComplex(Aw, scratch);
    const keel::MatRef<keel::c64> Bc = coerce::viewMatComplex(Bw, scratch);

    keel::Array<keel::c64> AAc(n * n, scratch.allocator());
    keel::Array<keel::c64> BBc(n * n, scratch.allocator());
    keel::Array<keel::c64> Qc(n * n, scratch.allocator());
    keel::Array<keel::c64> Zc(n * n, scratch.allocator());
    if (!keel::linalg::qz_complex(
            Ac, Bc,
            keel::MutMatRef<keel::c64>({AAc.data(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({BBc.data(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Qc.data(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Zc.data(), n * n}, n, n),
            mr).is_ok()) {
        throw Error("qz: QZ iteration failed to converge", 0, 0, "qz", "", "numkit:qz:noConverge");
    }

    auto Vout = createComplexMatrix(n, n, mr);
    keel::c64 *Vd = Vout.dataMut<keel::c64>();

    keel::Array<keel::c64> evals(n, scratch.allocator());
    keel::discard(keel::linalg::qz_complex_eigenvectors(
        keel::MatRef<keel::c64>(AAc.as_ref(), n, n),
        keel::MatRef<keel::c64>(BBc.as_ref(), n, n),
        keel::MatRef<keel::c64>(Zc.as_ref(), n, n),
        keel::MutMatRef<keel::c64>({Vd, n * n}, n, n),
        keel::MutArrayRef<keel::c64>(evals.data(), n),
        mr));
    Value Dout = fromDiag(evals.as_ref(), n, n, ValueType::COMPLEX, mr);
    keel::c64 *Dd = Dout.dataMut<keel::c64>();

    if (wantW && wOut) {
        auto Wout = createComplexMatrix(n, n, mr);
        keel::discard(keel::linalg::qz_complex_left_eigenvectors(
            keel::MatRef<keel::c64>(AAc.as_ref(), n, n),
            keel::MatRef<keel::c64>(BBc.as_ref(), n, n),
            keel::MatRef<keel::c64>(Qc.as_ref(), n, n),
            keel::MutMatRef<keel::c64>({Wout.dataMut<keel::c64>(), n * n}, n, n),
            mr));
        *wOut = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Wout, mr), wantSingle, mr);
    }

    if (!Aw.isComplex() && !Bw.isComplex()) {
        const keel::f64 aMax = keel::vmath::abs_max(AAc.data(), n * n);
        const keel::f64 bMax = keel::vmath::abs_max(BBc.data(), n * n);
        const keel::f64 abScale = keel::max(1.0, keel::max(aMax, bMax));
        const keel::f64 imagTol = 64.0 * keel::as<keel::f64>(n) *
                               keel::Limits<keel::f64>::kEpsilon * (1.0 + abScale);
        if (keel::linalg::clean_real_spectrum({{Vd, n * n}, n, n}, {{Dd, n * n}, n, n}, imagTol, true)) {
            auto Vr = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
            auto Dr = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
            keel::vmath::real(Vd, Vr.dataMut<keel::f64>(), n * n);
            keel::vmath::real(Dd, Dr.dataMut<keel::f64>(), n * n);
            return keel::make_tuple(
                numkit::coerce::narrowDoubleToSingleIf(Vr, wantSingle, mr),
                numkit::coerce::narrowDoubleToSingleIf(Dr, wantSingle, mr));
        }
    }

    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Vout, mr), wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Dout, mr), wantSingle, mr));
}

} // anonymous namespace

namespace detail {

Value eig_general_values(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "eig", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("eig: input must be a 2D matrix",
                    0, 0, "eig", "", "numkit:eig:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("eig: matrix must be square",
                    0, 0, "eig", "", "numkit:eig:notSquare");
    if (n == 0) return Value::matrix(0, 1, A.type(), mr);

    const bool wantSingle = detail::isSingleFloat(A);
    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);

    auto [U, T] = detail::schur_general(Aw, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (isHermitianComplexApprox(Aw)) {
        Value diagT = diagCol(T, scratch.allocator());
        auto out = Value::matrixUninit(n, 1, ValueType::DOUBLE, mr);
        keel::f64 *od = out.dataMut<keel::f64>();
        if (diagT.isComplex()) {
            keel::vmath::real(coerce::viewComplex(diagT, scratch).data(), od, n);
        } else {
            coerce::copyAsDouble(diagT, {od, n});
        }
        keel::sort(od, od + n);
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    auto out = createComplexMatrix(n, 1, mr);
    keel::c64 *o = out.dataMut<keel::c64>();

    if (T.isComplex()) {
        coerce::copyAsComplex(diagCol(T, scratch.allocator()), {o, n});
    } else {
        keel::discard(keel::linalg::schur_quasi_tri_eigvals(
            {{T.data<keel::f64>(), n * n}, n, n}, {o, n}, 0.0));
    }
    return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(out, mr), wantSingle, mr);
}

keel::Tuple<Value, Value>
eig_general_VD(const Value &A, keel::Allocator *mr)
{
    return eig_general_VDW(A, false, nullptr, mr);
}

bool isSymmetricApprox(const Value &A, keel::f64 tol)
{
    if (A.dims().ndim() != 2 || A.isComplex()) return false;
    if (!A.isNumeric() && !A.isLogical() && !A.isChar()) return false;
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n) return false;
    if (n == 0) return true;
    keel::ArenaTemp scratch = keel::get_scratch();
    return keel::linalg::is_symmetric_approx(coerce::viewMatDouble(A, scratch), tol);
}

keel::Tuple<Value, Value>
eig_symmetric(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "eig", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("eig: input must be a 2D matrix",
                    0, 0, "eig", "", "numkit:eig:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n)
        throw Error("eig: matrix must be square",
                    0, 0, "eig", "", "numkit:eig:notSquare");
    if (!isSymmetricApprox(A, 1e-10))
        throw Error("eig: internal symmetric path called with non-symmetric input",
                    0, 0, "eig", "", "numkit:eig:notSymmetric");
    if (n == 0) {
        return keel::make_tuple(
            Value::matrix(0, 0, A.type(), mr),
            Value::matrix(0, 0, A.type(), mr));
    }

    const bool wantSingle = detail::isSingleFloat(A);
    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> evals(n, scratch.allocator());

    auto Vout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::eig_sym(
        keel::MatRef<keel::f64>({Aw.data<keel::f64>(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({Vout.dataMut<keel::f64>(), n * n}, n, n),
        keel::MutArrayRef<keel::f64>(evals.data(), n),
        mr));

    auto Dout = fromDiag(evals.as_ref(), n, n, ValueType::DOUBLE, mr);

    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(Vout, wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(Dout, wantSingle, mr));
}

Value eig_values(const Value &A, keel::Allocator *mr)
{
    const bool wantSingle = detail::isSingleFloat(A);
    if (A.dims().ndim() == 2 && A.dims().dim(0) == 0u && A.dims().dim(1) == 0u)
        return Value::matrix(0u, 1u, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    auto [V, D] = eig_symmetric(Aw, mr);
    keel::unused(V);
    return numkit::coerce::narrowDoubleToSingleIf(diagCol(D, mr), wantSingle, mr);
}

keel::Tuple<Value, Value>
eig_generalized_VD(const Value &A, const Value &B, keel::Allocator *mr)
{
    return eig_generalized_VDW(A, B, false, false, nullptr, mr);
}

Value eig_generalized_values(const Value &A, const Value &B, keel::Allocator *mr)
{
    auto [V, D] = eig_generalized_VD(A, B, mr);
    keel::unused(V);
    return diagCol(D, mr);
}

bool try_eigs_generalized_smallestabs(const Value &A, const Value &B, keel::usize k,
                                      Value &Vout, Value &Dout,
                                      keel::Allocator *mr)
{
    if (A.isComplex() || B.isComplex() || A.dims().ndim() != 2 || B.dims().ndim() != 2)
        return false;
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n == 0 || k == 0 || k > n)
        return false;
    if (n != keel::as<keel::usize>(A.dims().dim(1)) ||
        n != keel::as<keel::usize>(B.dims().dim(0)) ||
        n != keel::as<keel::usize>(B.dims().dim(1)))
        return false;

    const bool wantSingle = detail::isSingleFloat(A) || detail::isSingleFloat(B);
    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    Value Bw = numkit::coerce::widenSingleToDouble(B, mr);
    if (!isSymmetricApprox(Aw, 1e-8) || !isSymmetricApprox(Bw, 1e-8))
        return false;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> evals(k, scratch.allocator());
    auto V = Value::matrix(n, k, ValueType::DOUBLE, mr);
    if (!keel::linalg::eigs_sym_generalized_smallest_abs(
            keel::MatRef<keel::f64>({Aw.data<keel::f64>(), n * n}, n, n),
            keel::MatRef<keel::f64>({Bw.data<keel::f64>(), n * n}, n, n),
            k,
            keel::MutMatRef<keel::f64>({V.dataMut<keel::f64>(), n * k}, n, k),
            keel::MutArrayRef<keel::f64>(evals.data(), k),
            mr).is_ok()) {
        return false;
    }

    auto D = fromDiag(evals.as_ref(), k, k, ValueType::DOUBLE, mr);

    Vout = numkit::coerce::narrowDoubleToSingleIf(V, wantSingle, mr);
    Dout = numkit::coerce::narrowDoubleToSingleIf(D, wantSingle, mr);
    return true;
}

} // namespace detail

Value polyOfMatrix(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "poly", "A", 1);
    if (a.dims().ndim() != 2)
        throw Error("poly: input must be a 2D matrix",
                    0, 0, "poly", "", "numkit:poly:notMatrix");
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    if (m != n)
        throw Error("poly: matrix must be square (use poly(roots) for vector input)",
                    0, 0, "poly", "", "numkit:poly:notSquare");
    const bool wantSingle = detail::isSingleFloat(a);
    if (n == 0) {
        auto out = Value::matrix(1, 1, ValueType::DOUBLE, mr);
        out.dataMut<keel::f64>()[0] = 1.0;
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    Value evals = detail::eig_general_values(a, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> evView = coerce::viewComplex(evals, scratch);

    if (!a.isComplex()) {
        auto out = Value::matrixUninit(1, n + 1, ValueType::DOUBLE, mr);
        keel::discard(stem::poly::from_roots_into(evView, {out.dataMut<keel::f64>(), n + 1}, scratch.allocator()));
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    auto out = Value::matrixUninit(1, n + 1, ValueType::COMPLEX, mr);
    keel::discard(stem::poly::from_roots_into(evView, {out.dataMut<keel::c64>(), n + 1}));
    return numkit::coerce::narrowComplex(numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr), mr);
}

void eig(const Value &a, const Value &opt1, const Value &opt2, const Value &opt3,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value *B = nullptr;
    bool wantMatrix = false;
    bool wantVector = false;
    bool forceQz = false;
    auto parseOpt = [&](const Value &o) {
        if (o.isUnset()) return;
        if (o.isText()) {
            keel::String s = o.toString();
            s.to_ascii_lower_in_place();
            if (s == "matrix") {
                wantMatrix = true;
                wantVector = false;
            } else if (s == "vector") {
                wantVector = true;
                wantMatrix = false;
            } else if (s == "qz") {
                forceQz = true;
            } else if (s == "balance" || s == "chol" || s == "nobalance") {
                /* accept */
            } else {
                throw Error(keel::format("eig: unknown option '{}'", s),
                            0, 0, "eig", "", "numkit:eig:badOption");
            }
        } else {
            if (B)
                throw Error("eig: at most one matrix B is allowed",
                            0, 0, "eig", "", "numkit:eig:tooManyMatrices");
            B = &o;
        }
    };
    parseOpt(opt1);
    parseOpt(opt2);
    parseOpt(opt3);

    const bool wantSingle = (a.type() == ValueType::SINGLE || (B && B->type() == ValueType::SINGLE));
    if (B) {
        if (outs.size() >= 2u) {
            Value W;
            const bool wantW = (outs.size() >= 3u);
            auto [V, D] = eig_generalized_VDW(a, *B, forceQz, wantW, wantW ? &W : nullptr, mr);
            outs[0] = keel::move(V);
            outs[1] = wantVector ? diagCol(D, mr) : keel::move(D);
            if (wantW) outs[2] = keel::move(W);
            return;
        }
        if (wantMatrix) {
            auto [V, D] = eig_generalized_VDW(a, *B, forceQz, false, nullptr, mr);
            keel::unused(V);
            if (!outs.empty()) outs[0] = keel::move(D);
            return;
        }
        if (!outs.empty()) {
            auto [V, D] = eig_generalized_VDW(a, *B, forceQz, false, nullptr, mr);
            keel::unused(V);
            outs[0] = (D.dims().rows() == 0u && D.dims().cols() == 0u)
                ? Value::matrix(0u, 1u, D.type(), mr)
                : diagCol(D, mr);
        }
        return;
    }

    if (outs.size() >= 2u) {
        Value W;
        const bool wantW = (outs.size() >= 3u);
        auto [V, D] = eigVDAutoW(a, wantW, wantW ? &W : nullptr, mr);
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(V, wantSingle, mr);
        Value Df = numkit::coerce::narrowDoubleToSingleIf(D, wantSingle, mr);
        outs[1] = wantVector ? diagCol(Df, mr) : keel::move(Df);
        if (wantW) outs[2] = numkit::coerce::narrowDoubleToSingleIf(W, wantSingle, mr);
        return;
    }
    if (wantMatrix) {
        auto [V, D] = eigVDAutoW(a, false, nullptr, mr);
        keel::unused(V);
        if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(D, wantSingle, mr);
        return;
    }
    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(eigValuesAuto(a, mr), wantSingle, mr);
}

} // namespace numkit::linalg
