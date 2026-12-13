// Matrix decompositions and factor updates:
// chol, lu, qr, svd, cholupdate, qrupdate, qrinsert, qrdelete.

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
#include <keel/tuple.h>
#include <numkit/linalg.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/tensor_ops.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::linalg {

namespace {

template <typename T>
keel::Tuple<Value, Value, Value>
lu_decompose_impl(const Value &A, keel::Allocator *mr)
{
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize k = keel::min(m, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<T> LU(m * n, scratch.allocator());
    keel::Array<keel::i32> piv(keel::max<keel::usize>(k, 1), scratch.allocator());
    const T *src = A.data<T>();
    keel::copy(src, src + m * n, LU.begin());
    const keel::MutMatRef<T> luRef({LU.data(), m * n}, m, n);
    const keel::MutArrayRef<keel::i32> pivRef(piv.data(), piv.size());
    if (m >= n) {
        if (!keel::linalg::lu_factor(luRef, pivRef).is_ok()) {
            keel::copy(src, src + m * n, LU.begin());
            keel::discard(keel::linalg::lu_factor_general(luRef, pivRef));
        }
    } else {
        keel::discard(keel::linalg::lu_factor_general(luRef, pivRef));
    }

    Value Lout = Value::matrixTyped<T>(m, k, mr);
    Value Uout = Value::matrixTyped<T>(k, n, mr);
    Value Pout = Value::matrix(m, m, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::lu_unpack(
        keel::MatRef<T>({LU.data(), m * n}, m, n),
        keel::ArrayRef<keel::i32>(piv.data(), piv.size()),
        Lout.mutMatRef<T>(),
        Uout.mutMatRef<T>(),
        Pout.mutMatRef<keel::f64>(),
        scratch.allocator()));

    return keel::make_tuple(numkit::narrowComplexIfReal(Lout, mr), numkit::narrowComplexIfReal(Uout, mr), keel::move(Pout));
}

template <typename T>
Value lu_combined_impl(const Value &A, keel::Allocator *mr)
{
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const keel::usize k = keel::min(m, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> piv(keel::max<keel::usize>(k, 1), scratch.allocator());
    Value out = Value::matrixUninitTyped<T>(m, n, mr);
    T *LU = out.dataMut<T>();
    const T *src = A.data<T>();
    keel::copy(src, src + m * n, LU);
    const keel::MutMatRef<T> luRef({LU, m * n}, m, n);
    const keel::MutArrayRef<keel::i32> pivRef(piv.data(), piv.size());
    if (m >= n) {
        if (!keel::linalg::lu_factor(luRef, pivRef).is_ok()) {
            keel::copy(src, src + m * n, LU);
            keel::discard(keel::linalg::lu_factor_general(luRef, pivRef));
        }
    } else {
        keel::discard(keel::linalg::lu_factor_general(luRef, pivRef));
    }
    return numkit::narrowComplexIfReal(out, mr);
}

} // anonymous namespace

namespace detail {

keel::Tuple<Value, Value, Value>
lu_decompose(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "lu", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("lu: input must be a 2D matrix",
                    0, 0, "lu", "", "numkit:lu:notMatrix");

    const bool wantSingle = detail::isSingleFloat(A);
    const Value Aw = numkit::widenSingleToDouble(A, mr);

    auto [L, U, P] = Aw.isComplex()
        ? lu_decompose_impl<keel::c64>(Aw, mr)
        : lu_decompose_impl<keel::f64>(Aw, mr);
    if (wantSingle) {
        L = numkit::narrowDoubleToSingle(L, mr);
        U = numkit::narrowDoubleToSingle(U, mr);
        P = numkit::narrowDoubleToSingle(P, mr);
    }
    return keel::make_tuple(keel::move(L), keel::move(U), keel::move(P));
}

Value lu_combined(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "lu", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("lu: input must be a 2D matrix",
                    0, 0, "lu", "", "numkit:lu:notMatrix");

    const bool wantSingle = detail::isSingleFloat(A);
    const Value Aw = numkit::widenSingleToDouble(A, mr);

    if (Aw.isComplex())
        return numkit::narrowDoubleToSingleIf(lu_combined_impl<keel::c64>(Aw, mr), wantSingle, mr);
    return numkit::narrowDoubleToSingleIf(lu_combined_impl<keel::f64>(Aw, mr), wantSingle, mr);
}

keel::Tuple<Value, Value>
qr_decompose(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "qr", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("qr: input must be a 2D matrix",
                    0, 0, "qr", "", "numkit:qr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0) {
        auto Q = Value::eye(m, ValueType::DOUBLE, mr);
        auto R = Value::matrix(m, 0, ValueType::DOUBLE, mr);
        return keel::make_tuple(
            numkit::narrowDoubleToSingleIf(Q, wantSingle, mr),
            numkit::narrowDoubleToSingleIf(R, wantSingle, mr));
    }
    const Value Aw = numkit::widenSingleToDouble(A, mr);
    if (Aw.isComplex()) {
        auto Q = Value::complexMatrix(m, m, mr);
        auto R = Value::complexMatrix(m, n, mr);
        keel::discard(keel::linalg::qr_householder(
            keel::MatRef<keel::c64>({Aw.complexData(), m * n}, m, n),
            keel::MutMatRef<keel::c64>({Q.complexDataMut(), m * m}, m, m),
            keel::MutMatRef<keel::c64>({R.complexDataMut(), m * n}, m, n),
            mr));
        return keel::make_tuple(
            numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(Q, mr), wantSingle, mr),
            numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(R, mr), wantSingle, mr));
    }
    auto Q = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto R = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::qr_householder(
        keel::MatRef<keel::f64>({Aw.doubleData(), m * n}, m, n),
        keel::MutMatRef<keel::f64>({Q.doubleDataMut(), m * m}, m, m),
        keel::MutMatRef<keel::f64>({R.doubleDataMut(), m * n}, m, n),
        mr));
    return keel::make_tuple(
        numkit::narrowDoubleToSingleIf(Q, wantSingle, mr),
        numkit::narrowDoubleToSingleIf(R, wantSingle, mr));
}

Value qr_R_only(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "qr", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("qr: input must be a 2D matrix",
                    0, 0, "qr", "", "numkit:qr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0)
        return Value::matrix(m, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    const Value Aw = numkit::widenSingleToDouble(A, mr);
    if (Aw.isComplex()) {
        auto R = Value::complexMatrix(m, n, mr);
        keel::discard(keel::linalg::qr_householder(
            keel::MatRef<keel::c64>({Aw.complexData(), m * n}, m, n),
            keel::MutMatRef<keel::c64>{},
            keel::MutMatRef<keel::c64>({R.complexDataMut(), m * n}, m, n),
            mr));
        return numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(R, mr), wantSingle, mr);
    }
    auto R = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::qr_householder(
        keel::MatRef<keel::f64>({Aw.doubleData(), m * n}, m, n),
        keel::MutMatRef<keel::f64>{},
        keel::MutMatRef<keel::f64>({R.doubleDataMut(), m * n}, m, n),
        mr));
    return numkit::narrowDoubleToSingleIf(R, wantSingle, mr);
}

keel::Tuple<Value, Value>
qr_pivoted(const Value &A, keel::Array<keel::usize> &perm,
           keel::Allocator *mr)
{
    argcheck::requireFloat(A, "qr", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("qr: input must be a 2D matrix",
                    0, 0, "qr", "", "numkit:qr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);
    perm.assign(n, 0);
    if (n == 0) {
        auto Q = Value::eye(m, ValueType::DOUBLE, mr);
        auto R = Value::matrix(m, 0, ValueType::DOUBLE, mr);
        return keel::make_tuple(
            numkit::narrowDoubleToSingleIf(Q, wantSingle, mr),
            numkit::narrowDoubleToSingleIf(R, wantSingle, mr));
    }
    const Value Aw = numkit::widenSingleToDouble(A, mr);
    if (Aw.isComplex()) {
        auto Q = Value::complexMatrix(m, m, mr);
        auto R = Value::complexMatrix(m, n, mr);
        keel::discard(keel::linalg::qr_pivoted(
            keel::MatRef<keel::c64>({Aw.complexData(), m * n}, m, n),
            keel::MutMatRef<keel::c64>({Q.complexDataMut(), m * m}, m, m),
            keel::MutMatRef<keel::c64>({R.complexDataMut(), m * n}, m, n),
            keel::MutArrayRef<keel::usize>(perm.data(), n),
            mr));
        return keel::make_tuple(
            numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(Q, mr), wantSingle, mr),
            numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(R, mr), wantSingle, mr));
    }
    auto Q = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto R = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::qr_pivoted(
        keel::MatRef<keel::f64>({Aw.doubleData(), m * n}, m, n),
        keel::MutMatRef<keel::f64>({Q.doubleDataMut(), m * m}, m, m),
        keel::MutMatRef<keel::f64>({R.doubleDataMut(), m * n}, m, n),
        keel::MutArrayRef<keel::usize>(perm.data(), n),
        mr));
    return keel::make_tuple(
        numkit::narrowDoubleToSingleIf(Q, wantSingle, mr),
        numkit::narrowDoubleToSingleIf(R, wantSingle, mr));
}

keel::Tuple<Value, Value, Value>
svd_decompose(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "svd", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("svd: input must be a 2D matrix",
                    0, 0, "svd", "", "numkit:svd:notMatrix");
    const keel::usize m_in = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize n_in = keel::as<keel::usize>(A.dims().dim(1));
    const bool wantSingle = detail::isSingleFloat(A);

    if (m_in == 0 || n_in == 0) {
        return keel::make_tuple(
            numkit::narrowDoubleToSingleIf(Value::matrixTyped<keel::f64>(m_in, m_in, mr), wantSingle, mr),
            numkit::narrowDoubleToSingleIf(Value::matrixTyped<keel::f64>(m_in, n_in, mr), wantSingle, mr),
            numkit::narrowDoubleToSingleIf(Value::matrixTyped<keel::f64>(n_in, n_in, mr), wantSingle, mr));
    }

    const Value Aw = numkit::widenSingleToDouble(A, mr);
    const keel::usize k = keel::min(m_in, n_in);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> sigma(k, 0.0, scratch.allocator());

    if (Aw.isComplex()) {
        auto Uout = Value::complexMatrix(m_in, m_in, mr);
        auto Vout = Value::complexMatrix(n_in, n_in, mr);
        keel::discard(keel::linalg::svd_full(
            keel::MatRef<keel::c64>({Aw.complexData(), m_in * n_in}, m_in, n_in),
            keel::MutMatRef<keel::c64>({Uout.complexDataMut(), m_in * m_in}, m_in, m_in),
            keel::MutArrayRef<keel::f64>(sigma.data(), k),
            keel::MutMatRef<keel::c64>({Vout.complexDataMut(), n_in * n_in}, n_in, n_in),
            mr));
        auto Sout = Value::fromDiagRect(sigma.as_ref(), m_in, n_in, mr);
        return keel::make_tuple(
            numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(Uout, mr), wantSingle, mr),
            numkit::narrowDoubleToSingleIf(Sout, wantSingle, mr),
            numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(Vout, mr), wantSingle, mr));
    }

    auto Uout = Value::matrix(m_in, m_in, ValueType::DOUBLE, mr);
    auto Vout = Value::matrix(n_in, n_in, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::svd_full(
        keel::MatRef<keel::f64>({Aw.doubleData(), m_in * n_in}, m_in, n_in),
        keel::MutMatRef<keel::f64>({Uout.doubleDataMut(), m_in * m_in}, m_in, m_in),
        keel::MutArrayRef<keel::f64>(sigma.data(), k),
        keel::MutMatRef<keel::f64>({Vout.doubleDataMut(), n_in * n_in}, n_in, n_in),
        mr));
    auto Sout = Value::fromDiagRect(sigma.as_ref(), m_in, n_in, mr);
    return keel::make_tuple(
        numkit::narrowDoubleToSingleIf(Uout, wantSingle, mr),
        numkit::narrowDoubleToSingleIf(Sout, wantSingle, mr),
        numkit::narrowDoubleToSingleIf(Vout, wantSingle, mr));
}

Value svd_values(const Value &A, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "svd", "A", 1);
    const bool wantSingle = detail::isSingleFloat(A);
    auto [U, S, V] = svd_decompose(numkit::widenSingleToDouble(A, mr), mr);
    keel::unused(U);
    keel::unused(V);
    return numkit::narrowDoubleToSingleIf(S.diagCol(mr), wantSingle, mr);
}

} // namespace detail

// ── Cholesky ─────────────────────────────────────────────────────────────────

void chol(const Value &a, const Value &opt1, const Value &opt2,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "chol", "A", 1);

    bool lower = false;
    bool vectorP = false;
    auto parseOpt = [&](const Value &o) {
        if (o.isUnset()) return;
        if (!o.isText())
            throw Error("chol: option must be 'lower', 'upper', 'vector', or 'matrix'",
                        0, 0, "chol", "", "numkit:chol:BadOpt");
        keel::String s = o.toString();
        s.to_ascii_lower_in_place();
        if      (s == "lower")  lower = true;
        else if (s == "upper")  lower = false;
        else if (s == "vector") vectorP = true;
        else if (s == "matrix") vectorP = false;
        else
            throw Error(keel::format("chol: unknown option '{}'", o.toString()),
                        0, 0, "chol", "", "numkit:chol:BadOpt");
    };
    parseOpt(opt1);
    parseOpt(opt2);

    if (a.dims().ndim() != 2)
        throw Error("chol: input must be a 2D matrix",
                    0, 0, "chol", "", "numkit:chol:notMatrix");
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    if (m != n)
        throw Error("chol: matrix must be square",
                    0, 0, "chol", "", "numkit:chol:notSquare");

    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, a.type(), mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(vectorP ? 1u : 0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    if (a.isSparse()) {
        keel::usize failPos = 0u;
        Value R, P;
        if (outs.size() >= 3u) {
            numkit::sparseCholOrd(a, lower, vectorP, failPos, R, P, mr);
            if (failPos != 0u) {
                outs[0] = keel::move(R);
                outs[1] = Value::scalar(keel::as<keel::f64>(failPos), mr);
                outs[2] = keel::move(P);
                return;
            }
            outs[0] = keel::move(R);
            outs[1] = Value::scalar(0.0, mr);
            outs[2] = keel::move(P);
            return;
        }
        R = numkit::sparseChol(a, lower, failPos, mr);
        if (failPos != 0u) {
            if (outs.size() < 2u)
                throw Error("chol: matrix is not positive-definite", 0, 0, "chol", "", "numkit:chol:notPosDef");
            outs[0] = R;
            outs[1] = Value::scalar(keel::as<keel::f64>(failPos), mr);
            return;
        }
        if (!outs.empty()) outs[0] = keel::move(R);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        return;
    }

    argcheck::checkNargout(outs.size(), 2u, "chol");

    const bool wantSingle = detail::isSingleFloat(a);
    const Value Aw = numkit::widenSingleToDouble(a, mr);

    if (Aw.isComplex()) {
        Value R = Value::complexMatrix(n, n, mr);
        const keel::usize fail = keel::linalg::cholesky_upper_checked(
            keel::MatRef<keel::c64>({Aw.complexData(), n * n}, n, n),
            keel::MutMatRef<keel::c64>({R.complexDataMut(), n * n}, n, n));
        if (fail != 0u) {
            if (outs.size() < 2u)
                throw Error("chol: matrix is not positive-definite",
                            0, 0, "chol", "", "numkit:chol:notPosDef");
            const keel::usize k = fail - 1u;
            Value sub = (k > 0u) ? R.sliceBlock(k, k, mr) : Value::complexMatrix(0, 0, mr);
            if (lower && k > 0u) {
                Value subT = Value::complexMatrix(k, k, mr);
                keel::linalg::conj_transpose_square(
                    keel::MatRef<keel::c64>({sub.complexData(), k * k}, k, k),
                    keel::MutMatRef<keel::c64>({subT.complexDataMut(), k * k}, k, k));
                sub = keel::move(subT);
            }
            outs[0] = numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(sub, mr), wantSingle, mr);
            outs[1] = Value::scalar(keel::as<keel::f64>(fail), mr);
            return;
        }
        if (lower) {
            Value Rt = Value::complexMatrix(n, n, mr);
            keel::linalg::conj_transpose_square(
                keel::MatRef<keel::c64>({R.complexData(), n * n}, n, n),
                keel::MutMatRef<keel::c64>({Rt.complexDataMut(), n * n}, n, n));
            R = keel::move(Rt);
        }
        if (!outs.empty())
            outs[0] = numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(R, mr), wantSingle, mr);
        if (outs.size() >= 2u)
            outs[1] = Value::scalar(0.0, mr);
        return;
    }

    Value R = Value::matrix(n, n, ValueType::DOUBLE, mr);
    const keel::usize fail = keel::linalg::cholesky_upper_checked(
        keel::MatRef<keel::f64>({Aw.doubleData(), n * n}, n, n),
        keel::MutMatRef<keel::f64>({R.doubleDataMut(), n * n}, n, n));
    if (fail != 0u) {
        if (outs.size() < 2u)
            throw Error("chol: matrix is not positive-definite",
                        0, 0, "chol", "", "numkit:chol:notPosDef");
        const keel::usize k = fail - 1u;
        Value sub = (k > 0u) ? R.sliceBlock(k, k, mr) : Value::matrix(0, 0, ValueType::DOUBLE, mr);
        if (lower && k > 0u) {
            Value subT = Value::matrix(k, k, ValueType::DOUBLE, mr);
            keel::linalg::conj_transpose_square(
                keel::MatRef<keel::f64>({sub.doubleData(), k * k}, k, k),
                keel::MutMatRef<keel::f64>({subT.doubleDataMut(), k * k}, k, k));
            sub = keel::move(subT);
        }
        outs[0] = numkit::narrowDoubleToSingleIf(sub, wantSingle, mr);
        outs[1] = Value::scalar(keel::as<keel::f64>(fail), mr);
        return;
    }
    if (lower) {
        Value Rt = Value::matrix(n, n, ValueType::DOUBLE, mr);
        keel::linalg::conj_transpose_square(
            keel::MatRef<keel::f64>({R.doubleData(), n * n}, n, n),
            keel::MutMatRef<keel::f64>({Rt.doubleDataMut(), n * n}, n, n));
        R = keel::move(Rt);
    }
    if (!outs.empty())
        outs[0] = numkit::narrowDoubleToSingleIf(R, wantSingle, mr);
    if (outs.size() >= 2u)
        outs[1] = Value::scalar(0.0, mr);
}

// ── LU ───────────────────────────────────────────────────────────────────────

void lu(const Value &a, const Value &opt,
        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool vectorP = false;
    if (!opt.isUnset()) {
        if (!opt.isText())
            throw Error("lu: second argument must be the flag 'vector'",
                        0, 0, "lu", "", "numkit:lu:badArg");
        keel::String s = opt.toString();
        s.to_ascii_lower_in_place();
        if      (s == "vector") vectorP = true;
        else if (s == "matrix") vectorP = false;
        else
            throw Error(keel::format("lu: unknown option '{}'", s),
                        0, 0, "lu", "", "numkit:lu:badOption");
    }

    if (a.isSparse()) {
        if (outs.size() >= 2u) {
            Value pOut, qOut, dOut;
            numkit::sparseLu(a, outs.size(), outs[0], outs[1], pOut, qOut, vectorP, mr,
                             outs.size() >= 5u ? &dOut : nullptr);
            if (outs.size() >= 3u) outs[2] = keel::move(pOut);
            if (outs.size() >= 4u) outs[3] = keel::move(qOut);
            if (outs.size() >= 5u) outs[4] = keel::move(dOut);
        } else if (!outs.empty()) {
            outs[0] = detail::lu_combined(a.toFull(mr), mr);
        }
        return;
    }

    argcheck::checkNargout(outs.size(), 3u, "lu");
    if (outs.size() >= 2u) {
        auto [L, U, P] = detail::lu_decompose(a, mr);
        outs[0] = (outs.size() == 2u) ? mtimes(numkit::transpose2D(P, "lu", mr), L, mr) : keel::move(L);
        outs[1] = keel::move(U);
        if (outs.size() >= 3u)
            outs[2] = vectorP ? P.permMatrixToRowVec1(mr) : keel::move(P);
    } else if (!outs.empty()) {
        outs[0] = detail::lu_combined(a, mr);
    }
}

// ── QR ───────────────────────────────────────────────────────────────────────

void qr(const Value &a, const Value &opt1, const Value &opt2,
        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool econ = false;
    bool vectorP = false;
    bool hasExplicitPerm = false;
    auto parseOpt = [&](const Value &o) {
        if (o.isUnset()) return;
        if (o.isText()) {
            keel::String s = o.toString();
            s.to_ascii_lower_in_place();
            if      (s == "econ")   econ = true;
            else if (s == "vector") { vectorP = true; hasExplicitPerm = true; }
            else if (s == "matrix") { vectorP = false; hasExplicitPerm = true; }
            else throw Error(keel::format("qr: unknown option '{}'", s),
                             0, 0, "qr", "", "numkit:qr:option");
        } else if (o.numel() == 1 && o.toScalar() == 0.0) {
            econ = true;
        } else {
            throw Error("qr: invalid option argument",
                        0, 0, "qr", "", "numkit:qr:option");
        }
    };
    parseOpt(opt1);
    parseOpt(opt2);

    if (a.isSparse()) {
        Value qOut, rOut, eOut;
        numkit::sparseQr(a, outs.size(), qOut, rOut, eOut, vectorP, econ, mr);
        if (outs.size() >= 3u) {
            outs[0] = keel::move(qOut);
            outs[1] = keel::move(rOut);
            outs[2] = keel::move(eOut);
        } else if (outs.size() >= 2u) {
            outs[0] = keel::move(qOut);
            outs[1] = keel::move(rOut);
        } else if (!outs.empty()) {
            outs[0] = keel::move(qOut);
        }
        return;
    }

    const keel::usize m = a.dims().rows(), n = a.dims().cols();
    if (outs.size() >= 3u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> perm(scratch.allocator());
        auto [Q, R] = detail::qr_pivoted(a, perm, mr);
        if (econ) {
            const keel::usize k = keel::min(m, n);
            Q = Q.sliceCols(0u, k, mr);
            R = R.sliceBlock(k, n, mr);
            if (!hasExplicitPerm) vectorP = true;
        }
        outs[0] = keel::move(Q);
        outs[1] = keel::move(R);
        outs[2] = Value::fromPerm0(perm.as_ref(), !vectorP, detail::isSingleFloat(a), mr);
        return;
    }

    if (a.isSparse()) {
        if (outs.size() >= 2u) {
            Value pOut, qOut;
            numkit::sparseLu(a, outs.size(), outs[0], outs[1], pOut, qOut, vectorP, mr);
            if (outs.size() >= 3u) outs[2] = keel::move(pOut);
            if (outs.size() >= 4u) outs[3] = keel::move(qOut);
        } else if (!outs.empty()) {
            outs[0] = detail::lu_combined(a.toFull(mr), mr);
        }
        return;
    }

    if (outs.size() >= 2u) {
        auto [Q, R] = detail::qr_decompose(a, mr);
        if (econ) {
            const keel::usize k = keel::min(m, n);
            Q = Q.sliceCols(0u, k, mr);
            R = R.sliceBlock(k, n, mr);
        }
        outs[0] = keel::move(Q);
        outs[1] = keel::move(R);
        return;
    }

    if (!outs.empty()) {
        Value R = detail::qr_R_only(a, mr);
        if (econ) R = R.sliceBlock(keel::min(m, n), n, mr);
        outs[0] = keel::move(R);
    }
}

// ── SVD ──────────────────────────────────────────────────────────────────────

void svd(const Value &a, const Value &opt1, const Value &opt2,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool econ = false;
    bool vectorS = false;
    auto parseOpt = [&](const Value &opt) {
        if (opt.isUnset()) return;
        if (opt.isText()) {
            keel::String s = opt.toString();
            s.to_ascii_lower_in_place();
            if      (s == "econ")   econ = true;
            else if (s == "vector") vectorS = true;
            else if (s == "matrix") vectorS = false;
            else throw Error(keel::format("svd: unknown option '{}'", s),
                             0, 0, "svd", "", "numkit:svd:badOption");
        } else if (opt.isScalar() && opt.toScalar() == 0.0) {
            econ = true;
        } else {
            throw Error("svd: invalid option argument",
                        0, 0, "svd", "", "numkit:svd:badArg");
        }
    };
    parseOpt(opt1);
    parseOpt(opt2);

    if (outs.size() >= 2u) {
        auto [U, S, V] = detail::svd_decompose(a, mr);
        if (econ) {
            const keel::usize m = a.dims().rows(), n = a.dims().cols();
            const keel::usize k = keel::min(m, n);
            U = U.sliceCols(0u, k, mr);
            S = S.sliceBlock(k, k, mr);
            V = V.sliceCols(0u, k, mr);
        }
        if (vectorS) {
            const ValueType sType = detail::isSingleFloat(a) ? ValueType::SINGLE : ValueType::DOUBLE;
            S = (S.dims().rows() == 0u || S.dims().cols() == 0u)
                ? Value::matrix(0u, 1u, sType, mr)
                : diag(S, Value(), mr);
        }
        outs[0] = keel::move(U);
        outs[1] = keel::move(S);
        if (outs.size() >= 3u) outs[2] = keel::move(V);
    } else if (!outs.empty()) {
        if (a.numel() == 0u) {
            const ValueType sType = detail::isSingleFloat(a) ? ValueType::SINGLE : ValueType::DOUBLE;
            outs[0] = Value::matrix(0u, 1u, sType, mr);
        } else {
            outs[0] = detail::svd_values(a, mr);
        }
    }
}

} // namespace numkit::linalg
