// Hessenberg reduction, Schur decomposition, polyeig, and ordeig.

#include <keel/algo.h>
#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/linalg.hpp>
#include <numkit/value/coercions.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::linalg {

namespace {

keel::Tuple<Value, Value> hess_impl(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "hess", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("hess: input must be a 2D matrix",
                    0, 0, "hess", "", "numkit:hess:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    if (m != n)
        throw Error("hess: matrix must be square",
                    0, 0, "hess", "", "numkit:hess:notSquare");
    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0) {
        return keel::make_tuple(
            Value::matrix(0, 0, A.type(), mr),
            Value::matrix(0, 0, A.type(), mr));
    }
    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    if (Aw.isComplex()) {
        auto Hout = createComplexMatrix(n, n, mr);
        auto Pout = createComplexMatrix(n, n, mr);
        keel::copy(Aw.data<keel::c64>(), Aw.data<keel::c64>() + n * n, Hout.dataMut<keel::c64>());
        keel::discard(keel::linalg::hess_reduce(
            keel::MutMatRef<keel::c64>({Hout.dataMut<keel::c64>(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({Pout.dataMut<keel::c64>(), n * n}, n, n),
            mr));
        return keel::make_tuple(
            numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Pout, mr), wantSingle, mr),
            numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Hout, mr), wantSingle, mr));
    }
    auto Hout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    auto Pout = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::copy(Aw.data<keel::f64>(), Aw.data<keel::f64>() + n * n, Hout.dataMut<keel::f64>());
    keel::discard(keel::linalg::hess_reduce(
        keel::MutMatRef<keel::f64>({Hout.dataMut<keel::f64>(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({Pout.dataMut<keel::f64>(), n * n}, n, n),
        mr));
    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(Pout, wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(Hout, wantSingle, mr));
}

Value buildCompanionFromCoeffs(const Value &a0, const Value &a1, keel::ArrayRef<Value> tail,
                               keel::usize &nOut, keel::usize &kOut, bool &wantSingleOut,
                               keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize count = 0u;
    bool anyComplex = false;
    keel::Array<keel::f64> realPacked(scratch.allocator());
    keel::Array<keel::c64> cpxPacked(scratch.allocator());
    detail::packSquareMatrixSequence(a0, a1, tail, "polyeig",
                                     nOut, count, wantSingleOut, anyComplex,
                                     realPacked, cpxPacked);
    kOut = count - 1u;
    const keel::usize N = kOut * nOut;
    if (nOut == 0u) {
        return Value::matrix(0u, 0u, wantSingleOut ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }

    const Value &ak = (kOut == 1u) ? a1 : tail[kOut - 2u];
    Value akInv = numkit::coerce::widenSingleToDouble(inv(numkit::coerce::widenSingleToDouble(ak, mr), mr), mr);
    if (anyComplex) {
        Value L = createComplexMatrix(N, N, mr);
        keel::linalg::polyeig_build_companion(
            cpxPacked.as_ref(), nOut, kOut, coerce::viewMatComplex(akInv, scratch),
            keel::MutMatRef<keel::c64>({L.dataMut<keel::c64>(), N * N}, N, N));
        return L;
    }
    Value L = Value::matrix(N, N, ValueType::DOUBLE, mr);
    keel::linalg::polyeig_build_companion(
        realPacked.as_ref(), nOut, kOut, coerce::viewMatDouble(akInv, scratch),
        keel::MutMatRef<keel::f64>({L.dataMut<keel::f64>(), N * N}, N, N));
    return L;
}

} // anonymous namespace

namespace detail {

keel::Tuple<Value, Value>
schur_sym(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "schur", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("schur: input must be a 2D matrix",
                    0, 0, "schur", "", "numkit:schur:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("schur: matrix must be square",
                    0, 0, "schur", "", "numkit:schur:notSquare");
    return detail::eig_symmetric(A, mr);
}

keel::Tuple<Value, Value>
schur_general_ex(const Value &A, bool forceComplex, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "schur", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("schur: input must be a 2D matrix",
                    0, 0, "schur", "", "numkit:schur:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("schur: matrix must be square",
                    0, 0, "schur", "", "numkit:schur:notSquare");
    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0) {
        const ValueType emptyType = forceComplex
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : A.type();
        return keel::make_tuple(
            Value::matrix(0, 0, emptyType, mr),
            Value::matrix(0, 0, emptyType, mr));
    }
    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    if (Aw.isComplex() || forceComplex) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto U = createComplexMatrix(n, n, mr);
        auto T = createComplexMatrix(n, n, mr);
        if (!keel::linalg::schur_complex(
                coerce::viewMatComplex(Aw, scratch),
                keel::MutMatRef<keel::c64>({U.dataMut<keel::c64>(), n * n}, n, n),
                keel::MutMatRef<keel::c64>({T.dataMut<keel::c64>(), n * n}, n, n),
                mr).is_ok()) {
            throw Error("schur: QR iteration failed to converge",
                        0, 0, "schur", "", "numkit:schur:qrNoConverge");
        }
        if (forceComplex) {
            return keel::make_tuple(
                numkit::coerce::narrowDoubleToSingleIf(U, wantSingle, mr),
                numkit::coerce::narrowDoubleToSingleIf(T, wantSingle, mr));
        }
        return keel::make_tuple(
            numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(U, mr), wantSingle, mr),
            numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(T, mr), wantSingle, mr));
    }
    auto U = Value::matrix(n, n, ValueType::DOUBLE, mr);
    auto T = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::schur_real(
        keel::MatRef<keel::f64>({Aw.data<keel::f64>(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({U.dataMut<keel::f64>(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({T.dataMut<keel::f64>(), n * n}, n, n),
        mr));
    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(U, wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(T, wantSingle, mr));
}

keel::Tuple<Value, Value>
schur_general(const Value &A, keel::Allocator *mr)
{
    return schur_general_ex(A, false, mr);
}

} // namespace detail

void hess(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto [P, H] = hess_impl(a, mr);
    if (outs.size() >= 2u) {
        outs[0] = keel::move(P);
        outs[1] = keel::move(H);
    } else if (!outs.empty()) {
        outs[0] = keel::move(H);
    }
}

void schur(const Value &a, const Value &flag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool forceComplex = false;
    bool explicitReal = false;
    if (!flag.isUnset()) {
        if (!flag.isText()) {
            throw Error("schur: second argument must be 'real' or 'complex'",
                        0, 0, "schur", "", "numkit:schur:badFlag");
        }
        keel::String f = flag.toString();
        f.to_ascii_lower_in_place();
        if (f == "complex") {
            forceComplex = true;
        } else if (f == "real") {
            explicitReal = true;
        } else {
            throw Error(keel::format("schur: unknown option '{}'; expected 'real' or 'complex'", f),
                        0, 0, "schur", "", "numkit:schur:badFlag");
        }
    }
    if (explicitReal && a.isComplex()) {
        throw Error("schur: 'real' flag is not valid for a complex matrix",
                    0, 0, "schur", "", "numkit:schur:complexRealFlag");
    }
    auto [U, T] = (!a.isComplex() && !forceComplex && detail::isSymmetricApprox(a, 1e-10))
        ? detail::schur_sym(a, mr)
        : detail::schur_general_ex(a, forceComplex, mr);
    if (outs.size() >= 2u) {
        outs[0] = keel::move(U);
        outs[1] = keel::move(T);
    } else if (!outs.empty()) {
        outs[0] = keel::move(T);
    }
}

void polyeig(const Value &a0, const Value &a1, keel::ArrayRef<Value> higher_coeffs,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 0u, k = 0u;
    bool wantSingle = false;
    Value L = buildCompanionFromCoeffs(a0, a1, higher_coeffs, n, k, wantSingle, mr);
    if (outs.size() <= 1u) {
        if (!outs.empty())
            outs[0] = numkit::coerce::narrowDoubleToSingleIf(detail::eig_general_values(L, mr), wantSingle, mr);
        return;
    }

    const keel::usize N = k * n;
    if (N == 0u) {
        const ValueType vt = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
        outs[0] = Value::matrix(n, 0u, vt, mr);
        outs[1] = Value::matrix(0u, 1u, vt, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0u, 1u, vt, mr);
        return;
    }

    auto [V_big, D_big] = detail::eig_general_VD(L, mr);
    if (V_big.isComplex() || D_big.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value V = createComplexMatrix(n, N, mr);
        Value e = createComplexMatrix(N, 1, mr);
        keel::linalg::polyeig_extract_ve(
            coerce::viewMatComplex(V_big, scratch), coerce::viewMatComplex(D_big, scratch), n,
            keel::MutMatRef<keel::c64>({V.dataMut<keel::c64>(), n * N}, n, N),
            keel::MutArrayRef<keel::c64>(e.dataMut<keel::c64>(), N));
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(V, mr), wantSingle, mr);
        outs[1] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(e, mr), wantSingle, mr);
        if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(condeig(L, mr), wantSingle, mr);
        return;
    }

    Value V = Value::matrix(n, N, ValueType::DOUBLE, mr);
    Value e = Value::matrix(N, 1, ValueType::DOUBLE, mr);
    keel::linalg::polyeig_extract_ve(
        keel::MatRef<keel::f64>({V_big.data<keel::f64>(), N * N}, N, N),
        keel::MatRef<keel::f64>({D_big.data<keel::f64>(), N * N}, N, N),
        n,
        keel::MutMatRef<keel::f64>({V.dataMut<keel::f64>(), n * N}, n, N),
        keel::MutArrayRef<keel::f64>(e.dataMut<keel::f64>(), N));
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(V, wantSingle, mr);
    outs[1] = numkit::coerce::narrowDoubleToSingleIf(e, wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(condeig(L, mr), wantSingle, mr);
}

Value ordeig(const Value &t, const Value &b, keel::Allocator *mr)
{
    argcheck::requireFloat(t, "ordeig", "T", 1);
    if (t.dims().ndim() != 2)
        throw Error("ordeig: T must be a 2D matrix",
                    0, 0, "ordeig", "", "numkit:ordeig:notMatrix");
    const keel::usize n = keel::as<keel::usize>(t.dims().dim(0));
    if (n != keel::as<keel::usize>(t.dims().dim(1)))
        throw Error("ordeig: T must be square",
                    0, 0, "ordeig", "", "numkit:ordeig:notSquare");

    if (!b.isUnset()) {
        argcheck::requireFloat(b, "ordeig", "B", 2);
        if (b.dims().ndim() != 2)
            throw Error("ordeig: B must be a 2D matrix",
                        0, 0, "ordeig", "", "numkit:ordeig:notMatrix");
        if (keel::as<keel::usize>(b.dims().dim(0)) != n ||
            keel::as<keel::usize>(b.dims().dim(1)) != n)
            throw Error("ordeig: T and B must be square matrices of the same size",
                        0, 0, "ordeig", "", "numkit:ordeig:sizeMismatch");
        const bool wantSingle = detail::isSingleFloat(t) || detail::isSingleFloat(b);
        if (n == 0)
            return Value::matrix(0, 1, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (t.isComplex() || b.isComplex()) {
            const keel::ArrayRef<keel::c64> dt = coerce::viewComplex(diagCol(t, scratch.allocator()), scratch);
            const keel::ArrayRef<keel::c64> db = coerce::viewComplex(diagCol(b, scratch.allocator()), scratch);
            Value out = createComplexMatrix(n, 1, mr);
            keel::c64 *od = out.dataMut<keel::c64>();
            keel::Array<keel::usize> idx(n, scratch.allocator());
            keel::iota(idx.as_mut_ref(), keel::usize{0});
            keel::for_each(idx.as_ref(), [&](keel::usize i) {
                od[i] = dt[i] / db[i];
            });
            return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(out, mr), wantSingle, mr);
        }
        Value Tw = numkit::coerce::widenSingleToDouble(t, scratch.allocator());
        Value Bw = numkit::coerce::widenSingleToDouble(b, scratch.allocator());
        Value Zeye = createEye(n, ValueType::DOUBLE, scratch.allocator());
        Value Vdum = createComplexMatrix(n, n, scratch.allocator());
        keel::Array<keel::c64> evals(n, scratch.allocator());
        keel::linalg::lapack::qz_real_eigenvectors(
            n, Tw.data<keel::f64>(), n, Bw.data<keel::f64>(), n, Zeye.data<keel::f64>(), n,
            Vdum.dataMut<keel::c64>(), n, evals.data(), scratch.allocator());
        Value out = fromBuffer(Dims{n, 1}, evals.as_ref(), ValueType::COMPLEX, mr);
        return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(out, mr), wantSingle, mr);
    }

    if (n == 0)
        return Value::matrix(0, 1, t.type(), mr);

    if (t.isComplex())
        return numkit::coerce::narrowComplex(diagCol(t, mr), mr);

    const bool wantSingle = (t.type() == ValueType::SINGLE);
    Value Tw = numkit::coerce::widenSingleToDouble(t, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> out_complex(n, scratch.allocator());
    const bool any_complex = keel::linalg::schur_quasi_tri_eigvals(
        {{Tw.data<keel::f64>(), n * n}, n, n}, out_complex.as_mut_ref(), 1e-14);

    if (any_complex)
        return fromBuffer(Dims{n, 1}, out_complex.as_ref(), ValueType::COMPLEX, mr);
    auto out = Value::matrixUninit(n, 1, ValueType::DOUBLE, mr);
    keel::vmath::real(out_complex.data(), out.dataMut<keel::f64>(), n);
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace numkit::linalg
