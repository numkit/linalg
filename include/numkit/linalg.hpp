/// @file linalg.hpp
/// @defgroup group_linalg Linear Algebra
/// @brief Dense matrix decompositions, eigenvalue/singular-value solvers, matrix functions, norms, predicates, linear solvers, and batched page operations.
#pragma once

#include <keel/core.h>
#include <keel/complex.h>
#include <keel/function_ref.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_LINALG_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_LINALG_EXPORTS)
#      define NUMKIT_LINALG_API __declspec(dllexport)
#    elif defined(NUMKIT_LINALG_STATIC)
#      define NUMKIT_LINALG_API
#    else
#      define NUMKIT_LINALG_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_LINALG_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_LINALG_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::linalg {

/// @addtogroup group_linalg
/// @{

/// @brief Register the linear algebra builtins into bare and `"linalg"` namespaces.
/// @param ctx  Target plugin context receiving the linear algebra entries.
NUMKIT_LINALG_API void install(PluginContext &ctx);

// ── Vector & Kronecker Operations ────────────────────────────────────────────

/// @brief Cross product of 3-vectors or 3-element slices (`cross(a, b[, dim])`).
/// @param a    First numeric or logical operand (Vector or 2-D matrix with extent 3 along `dim`).
/// @param b    Second operand with matching shape.
/// @param dim  Optional operating dimension (`1` or `2`; unset uses first extent-3 dimension).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Cross product with shape matching \p a (integer classes preserved when applicable).
[[nodiscard]] NUMKIT_LINALG_API Value cross(const Value &a, const Value &b, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Inner dot product conjugating the first operand (`dot(a, b[, dim])`).
/// @param a    First numeric or logical vector or matrix.
/// @param b    Second operand with matching shape/length.
/// @param dim  Optional reduction dimension (`1` down columns, `2` across rows).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Scalar or reduced slice containing `sum(conj(a) .* b, dim)`.
[[nodiscard]] NUMKIT_LINALG_API Value dot(const Value &a, const Value &b, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Kronecker tensor product (`kron(a, b)`).
/// @param a   First 2-D numeric, logical, or character matrix.
/// @param b   Second 2-D numeric, logical, or character matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Block matrix of size `(rows(a) * rows(b)) x (cols(a) * cols(b))`.
[[nodiscard]] NUMKIT_LINALG_API Value kron(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

// ── Vector & Matrix Norms ────────────────────────────────────────────────────

/// @brief Vector or matrix norm (`norm(x[, p])`).
/// @param x   Floating-point vector or 2-D matrix.
/// @param p   Norm order (`1`, `2`, `Inf`, `-Inf`, `"fro"`, `"inf"`, or positive real for vectors; default `2`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar norm value preserving `SINGLE` precision when \p x is `SINGLE`.
[[nodiscard]] NUMKIT_LINALG_API Value norm(const Value &x, const Value &p = Value(), keel::Allocator *mr = nullptr);

/// @brief Elementwise vector norm along a specified dimension (`vecnorm(x[, p[, dim]])`).
/// @param x    Floating-point 2-D matrix or vector.
/// @param p    Optional norm order (positive scalar, `Inf`, or `-Inf`; default `2`).
/// @param dim  Optional 1-based reduction dimension (`1` or `2`; default first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Reduced array of vector norms along \p dim.
[[nodiscard]] NUMKIT_LINALG_API Value vecnorm(const Value &x, const Value &p = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

// ── Matrix Properties ────────────────────────────────────────────────────────

/// @brief Matrix inverse (`inv(a)`).
/// @param a   Square floating-point 2-D matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Matrix inverse `a^-1`.
[[nodiscard]] NUMKIT_LINALG_API Value inv(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Sum of main diagonal elements (`trace(a)`).
/// @param a   2-D numeric or logical matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar trace sum.
[[nodiscard]] NUMKIT_LINALG_API Value trace(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Matrix determinant via pivoted LU (`det(a)`).
/// @param a   Square floating-point 2-D matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar determinant.
[[nodiscard]] NUMKIT_LINALG_API Value det(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Numerical matrix rank (`rank(a[, tol])`).
/// @param a    Floating-point 2-D matrix.
/// @param tol  Optional singular-value threshold (`max(size(a)) * eps(norm(a))` by default).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Scalar integer rank count.
[[nodiscard]] NUMKIT_LINALG_API Value rank(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr);

/// @brief Matrix condition number (`cond(a[, p])`).
/// @param a   Floating-point 2-D matrix.
/// @param p   Norm kind (`1`, `2`, `Inf`, `"fro"`, `"inf"`; default `2`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar condition number (`Inf` when singular).
[[nodiscard]] NUMKIT_LINALG_API Value cond(const Value &a, const Value &p = Value(), keel::Allocator *mr = nullptr);

/// @brief 2-norm estimate (`normest(a)`).
/// @param a   Numeric, logical, or character 2-D matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Estimated spectral norm.
[[nodiscard]] NUMKIT_LINALG_API Value normest(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Reciprocal 1-norm condition estimate (`rcond(a)`).
/// @param a   Square floating-point 2-D matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar reciprocal condition estimate in `[0, Inf]`.
[[nodiscard]] NUMKIT_LINALG_API Value rcond(const Value &a, keel::Allocator *mr = nullptr);

/// @brief 1-norm condition number estimate (`[c, v] = condest(a[, t])`).
/// @param a     Square floating-point 2-D matrix (dense or sparse).
/// @param t     Optional positive integer number of block columns.
/// @param outs  Output slice (`[c]` or `[c, v]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_LINALG_API void condest(const Value &a, const Value &t, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   Square floating-point 2-D matrix.
/// @param t   Optional positive integer parameter.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Scalar 1-norm condition estimate.
[[nodiscard]] inline Value condest(const Value &a, const Value &t = Value(), keel::Allocator *mr = nullptr) {
    Value c; condest(a, t, keel::MutArrayRef<Value>(&c, 1u), mr); return c;
}

/// @brief Typed multi-output @ref condest returning `[c, v]`.
/// @tparam N  Output arity (`2`).
/// @param a   Square floating-point 2-D matrix.
/// @param t   Optional positive integer parameter.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(c, v)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> condest(const Value &a, const Value &t = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; condest(a, t, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Eigenvalue condition numbers and optional eigendecomposition (`[V, D, s] = condeig(a)`).
/// @param a     Square floating-point 2-D matrix.
/// @param outs  Output slice (`[s]` or `[V, D]` or `[V, D, s]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_LINALG_API void condeig(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   Square floating-point 2-D matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Column vector `s` of eigenvalue condition numbers.
[[nodiscard]] inline Value condeig(const Value &a, keel::Allocator *mr = nullptr) {
    Value s; condeig(a, keel::MutArrayRef<Value>(&s, 1u), mr); return s;
}

/// @brief Typed multi-output @ref condeig returning `[V, D]` or `[V, D, s]`.
/// @tparam N  Output arity in `[2, 3]`.
/// @param a   Square floating-point 2-D matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple of eigenvectors, eigenvalue matrix, and condition numbers.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> condeig(const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; condeig(a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Decompositions & Factor Updates ──────────────────────────────────────────

/// @brief Cholesky factorization (`[R, flag] = chol(a[, opt1[, opt2]])`).
/// @param a     Symmetric/Hermitian positive-definite square matrix.
/// @param opt1  Optional `"upper"` / `"lower"` triangle selector.
/// @param opt2  Optional second option argument.
/// @param outs  Output slice (`[R]` or `[R, flag]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_LINALG_API void chol(const Value &a, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     Square floating-point matrix.
/// @param opt1  Optional `"upper"` / `"lower"` selector.
/// @param opt2  Optional second selector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Upper or lower Cholesky factor.
[[nodiscard]] inline Value chol(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) {
    Value out; chol(a, opt1, opt2, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref chol returning `[R, flag]`.
/// @tparam N    Output arity (`2`).
/// @param a     Square floating-point matrix.
/// @param opt1  Optional `"upper"` / `"lower"` selector.
/// @param opt2  Optional second selector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Tuple `(factor, flag)` where `flag == 0` on success.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> chol(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; chol(a, opt1, opt2, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Pivoted LU decomposition (`[L, U, P] = lu(a[, opt])`).
/// @param a     2-D floating-point matrix.
/// @param opt   Optional `"matrix"` (default) or `"vector"` permutation format.
/// @param outs  Output slice (`[LU]`, `[L, U]`, or `[L, U, P]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_LINALG_API void lu(const Value &a, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a    2-D floating-point matrix.
/// @param opt  Optional permutation option.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Combined `LU` factor matrix.
[[nodiscard]] inline Value lu(const Value &a, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value out; lu(a, opt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref lu returning `[L, U]` or `[L, U, P]`.
/// @tparam N   Output arity in `[2, 3]`.
/// @param a    2-D floating-point matrix.
/// @param opt  Optional `"matrix"` or `"vector"` permutation option.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `(L, U)` or `(L, U, P)`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> lu(const Value &a, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; lu(a, opt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Householder QR decomposition (`[Q, R, E] = qr(a[, opt1[, opt2]])`).
/// @param a     2-D floating-point matrix.
/// @param opt1  Optional `"econ"`, `0`, `"matrix"`, or `"vector"`.
/// @param opt2  Optional second option (`"econ"`, `0`, `"matrix"`, `"vector"`).
/// @param outs  Output slice (`[R]`, `[Q, R]`, or `[Q, R, E]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_LINALG_API void qr(const Value &a, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     2-D floating-point matrix.
/// @param opt1  Optional `"econ"` or `0` economy selector.
/// @param opt2  Optional second selector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Upper-triangular factor `R`.
[[nodiscard]] inline Value qr(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) {
    Value out; qr(a, opt1, opt2, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref qr returning `[Q, R]` or `[Q, R, E]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param a     2-D floating-point matrix.
/// @param opt1  Optional economy or permutation format selector.
/// @param opt2  Optional second selector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `(Q, R)` or `(Q, R, E)`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> qr(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; qr(a, opt1, opt2, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Singular value decomposition (`[U, S, V] = svd(a[, opt1[, opt2]])`).
/// @param a     2-D floating-point matrix.
/// @param opt1  Optional `"econ"`, `0`, `"vector"`, or `"matrix"` selector.
/// @param opt2  Optional second selector (`"vector"`, `"matrix"`, `"econ"`, or `0`).
/// @param outs  Output slice (`[s]`, `[U, S]`, or `[U, S, V]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_LINALG_API void svd(const Value &a, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     2-D floating-point matrix.
/// @param opt1  Optional `"econ"`, `0`, or `"vector"`.
/// @param opt2  Optional second selector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of singular values in descending order.
[[nodiscard]] inline Value svd(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) {
    Value out; svd(a, opt1, opt2, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref svd returning `[U, S]` or `[U, S, V]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param a     2-D floating-point matrix.
/// @param opt1  Optional `"econ"`, `0`, or `"vector"` selector.
/// @param opt2  Optional second selector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `(U, S)` or `(U, S, V)`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> svd(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; svd(a, opt1, opt2, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Rank-1 Cholesky update or downdate (`[R1, p] = cholupdate(r, x[, sign])`).
/// @param r     Upper-triangular Cholesky factor.
/// @param x     Update vector matching dimension of \p r.
/// @param sign  Optional `'+'` (default) or `'-'` (or +/- numeric scalar).
/// @param outs  Output slice (`[R1]` or `[R1, p]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_LINALG_API void cholupdate(const Value &r, const Value &x, const Value &sign, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param r     Upper-triangular Cholesky factor.
/// @param x     Update vector matching dimension of \p r.
/// @param sign  Optional `'+'` (default) or `'-'` (or +/- numeric scalar).
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Updated upper-triangular Cholesky factor.
[[nodiscard]] inline Value cholupdate(const Value &r, const Value &x, const Value &sign = Value(), keel::Allocator *mr = nullptr) {
    Value out; cholupdate(r, x, sign, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref cholupdate returning `[R1, p]`.
/// @tparam N    Output arity (`2`).
/// @param r     Upper-triangular Cholesky factor.
/// @param x     Update vector.
/// @param sign  Optional `'+'` or `'-'`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(R1, p)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> cholupdate(const Value &r, const Value &x, const Value &sign = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; cholupdate(r, x, sign, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Rank-1 QR update (`[Q1, R1] = qrupdate(q, r, u, v)`).
/// @param q     Orthogonal factor (`m x m`).
/// @param r     Upper-triangular factor (`m x n`).
/// @param u     Left rank-1 vector (`length m`).
/// @param v     Right rank-1 vector (`length n`).
/// @param outs  Output slice (`[Q1]` or `[Q1, R1]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_LINALG_API void qrupdate(const Value &q, const Value &r, const Value &u, const Value &v, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param q   Orthogonal factor.
/// @param r   Upper-triangular factor.
/// @param u   Left rank-1 vector.
/// @param v   Right rank-1 vector.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Updated orthogonal factor `Q1`.
[[nodiscard]] inline Value qrupdate(const Value &q, const Value &r, const Value &u, const Value &v, keel::Allocator *mr = nullptr) {
    Value out; qrupdate(q, r, u, v, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref qrupdate returning `[Q1, R1]`.
/// @tparam N  Output arity (`2`).
/// @param q   Orthogonal factor.
/// @param r   Upper-triangular factor.
/// @param u   Left rank-1 vector.
/// @param v   Right rank-1 vector.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(Q1, R1)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> qrupdate(const Value &q, const Value &r, const Value &u, const Value &v, keel::Allocator *mr = nullptr) {
    Value buf[N]; qrupdate(q, r, u, v, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Insert column or row into QR factorization (`[Q1, R1] = qrinsert(q, r, j, x[, orient])`).
/// @param q       Orthogonal factor.
/// @param r       Upper-triangular factor.
/// @param j       1-based insertion index.
/// @param x       Inserted column or row vector.
/// @param orient  Optional `"col"` (default) or `"row"`.
/// @param outs    Output slice (`[Q1]` or `[Q1, R1]`).
/// @param mr      Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void qrinsert(const Value &q, const Value &r, const Value &j, const Value &x, const Value &orient, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param q       Orthogonal factor.
/// @param r       Upper-triangular factor.
/// @param j       1-based insertion index.
/// @param x       Inserted vector.
/// @param orient  Optional `"col"` or `"row"`.
/// @param mr      Memory resource (`nullptr` for default).
/// @return        Updated orthogonal factor `Q1`.
[[nodiscard]] inline Value qrinsert(const Value &q, const Value &r, const Value &j, const Value &x, const Value &orient = Value(), keel::Allocator *mr = nullptr) {
    Value out; qrinsert(q, r, j, x, orient, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref qrinsert returning `[Q1, R1]`.
/// @tparam N      Output arity (`2`).
/// @param q       Orthogonal factor.
/// @param r       Upper-triangular factor.
/// @param j       1-based insertion index.
/// @param x       Inserted vector.
/// @param orient  Optional `"col"` or `"row"`.
/// @param mr      Memory resource (`nullptr` for default).
/// @return        Structured tuple `(Q1, R1)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> qrinsert(const Value &q, const Value &r, const Value &j, const Value &x, const Value &orient = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; qrinsert(q, r, j, x, orient, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Delete column or row from QR factorization (`[Q1, R1] = qrdelete(q, r, j[, orient])`).
/// @param q       Orthogonal factor.
/// @param r       Upper-triangular factor.
/// @param j       1-based deletion index.
/// @param orient  Optional `"col"` (default) or `"row"`.
/// @param outs    Output slice (`[Q1]` or `[Q1, R1]`).
/// @param mr      Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void qrdelete(const Value &q, const Value &r, const Value &j, const Value &orient, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param q       Orthogonal factor.
/// @param r       Upper-triangular factor.
/// @param j       1-based deletion index.
/// @param orient  Optional `"col"` or `"row"`.
/// @param mr      Memory resource (`nullptr` for default).
/// @return        Updated orthogonal factor `Q1`.
[[nodiscard]] inline Value qrdelete(const Value &q, const Value &r, const Value &j, const Value &orient = Value(), keel::Allocator *mr = nullptr) {
    Value out; qrdelete(q, r, j, orient, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref qrdelete returning `[Q1, R1]`.
/// @tparam N      Output arity (`2`).
/// @param q       Orthogonal factor.
/// @param r       Upper-triangular factor.
/// @param j       1-based deletion index.
/// @param orient  Optional `"col"` or `"row"`.
/// @param mr      Memory resource (`nullptr` for default).
/// @return        Structured tuple `(Q1, R1)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> qrdelete(const Value &q, const Value &r, const Value &j, const Value &orient = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; qrdelete(q, r, j, orient, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Generalized Schur (QZ) decomposition (`[AA, BB, Q, Z, V, W] = qz(a, b[, flag])`).
/// @param a     First square matrix.
/// @param b     Second square matrix of same size.
/// @param flag  Optional form selector (`"complex"` or `"real"`).
/// @param outs  Output slice (`[AA]`, `[AA, BB]`, ..., `[AA, BB, Q, Z, V, W]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void qz(const Value &a, const Value &b, const Value &flag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     First square matrix.
/// @param b     Second square matrix.
/// @param flag  Optional form selector.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Upper triangularized matrix `AA`.
[[nodiscard]] inline Value qz(const Value &a, const Value &b, const Value &flag = Value(), keel::Allocator *mr = nullptr) {
    Value out; qz(a, b, flag, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref qz returning up to 6 QZ factors.
/// @tparam N    Output arity in `[2, 6]`.
/// @param a     First square matrix.
/// @param b     Second square matrix.
/// @param flag  Optional form selector.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(AA, BB[, Q[, Z[, V[, W]]]])`.
template <keel::usize N>
requires (N >= 2u && N <= 6u)
[[nodiscard]] inline ValueOut<N> qz(const Value &a, const Value &b, const Value &flag = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; qz(a, b, flag, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Reorder generalized Schur decomposition (`[AAS, BBS, QS, ZS] = ordqz(aa, bb, q, z, clusters)`).
/// @param aa        Quasi-triangular Schur matrix `AA`.
/// @param bb        Upper-triangular Schur matrix `BB`.
/// @param q         Left unitary matrix `Q`.
/// @param z         Right unitary matrix `Z`.
/// @param clusters  Selection logical vector or domain keyword (`"lhp"`, `"rhp"`, `"udi"`, `"udo"`).
/// @param outs      Output slice of length 1 to 4.
/// @param mr        Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void ordqz(const Value &aa, const Value &bb, const Value &q, const Value &z, const Value &clusters, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param aa        Schur matrix `AA`.
/// @param bb        Schur matrix `BB`.
/// @param q         Left unitary matrix `Q`.
/// @param z         Right unitary matrix `Z`.
/// @param clusters  Selection vector or domain keyword.
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Reordered factor `AAS`.
[[nodiscard]] inline Value ordqz(const Value &aa, const Value &bb, const Value &q, const Value &z, const Value &clusters, keel::Allocator *mr = nullptr) {
    Value out; ordqz(aa, bb, q, z, clusters, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref ordqz returning `[AAS, BBS[, QS[, ZS]]]`.
/// @tparam N        Output arity in `[2, 4]`.
/// @param aa        Schur matrix `AA`.
/// @param bb        Schur matrix `BB`.
/// @param q         Left unitary matrix `Q`.
/// @param z         Right unitary matrix `Z`.
/// @param clusters  Selection vector or domain keyword.
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Structured tuple of reordered QZ factors.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> ordqz(const Value &aa, const Value &bb, const Value &q, const Value &z, const Value &clusters, keel::Allocator *mr = nullptr) {
    Value buf[N]; ordqz(aa, bb, q, z, clusters, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Generalized SVD (`[U, V, X, C, S] = gsvd(a, b[, opt])`).
/// @param a     First matrix (`m x n`).
/// @param b     Second matrix (`p x n`).
/// @param opt   Optional economy selector (`0` or `"econ"`).
/// @param outs  Output slice (`[sigma]` or `[U, V, X, C, S]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void gsvd(const Value &a, const Value &b, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a    First matrix.
/// @param b    Second matrix.
/// @param opt  Optional economy selector.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Vector of generalized singular values.
[[nodiscard]] inline Value gsvd(const Value &a, const Value &b, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value out; gsvd(a, b, opt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref gsvd returning up to 5 GSVD factors.
/// @tparam N   Output arity in `[2, 5]`.
/// @param a    First matrix.
/// @param b    Second matrix.
/// @param opt  Optional economy selector.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Structured tuple `(U, V[, X[, C[, S]]])`.
template <keel::usize N>
requires (N >= 2u && N <= 5u)
[[nodiscard]] inline ValueOut<N> gsvd(const Value &a, const Value &b, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; gsvd(a, b, opt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Reorder Schur decomposition (`[US, TS] = ordschur(u, t, clusters)`).
/// @param u         Unitary Schur factor `U`.
/// @param t         Upper (quasi-)triangular Schur factor `T`.
/// @param clusters  Selection vector or domain keyword (`"lhp"`, `"rhp"`, `"udi"`, `"udo"`).
/// @param outs      Output slice (`[US]` or `[US, TS]`).
/// @param mr        Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void ordschur(const Value &u, const Value &t, const Value &clusters, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param u         Unitary Schur factor `U`.
/// @param t         Schur factor `T`.
/// @param clusters  Selection vector or domain keyword.
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Reordered unitary matrix `US`.
[[nodiscard]] inline Value ordschur(const Value &u, const Value &t, const Value &clusters, keel::Allocator *mr = nullptr) {
    Value out; ordschur(u, t, clusters, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref ordschur returning `[US, TS]`.
/// @tparam N        Output arity (`2`).
/// @param u         Unitary Schur factor `U`.
/// @param t         Schur factor `T`.
/// @param clusters  Selection vector or domain keyword.
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Structured tuple `(US, TS)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> ordschur(const Value &u, const Value &t, const Value &clusters, keel::Allocator *mr = nullptr) {
    Value buf[N]; ordschur(u, t, clusters, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Subset of eigenvalues and eigenvectors (`[V, D, flag] = eigs(a, opts...)`).
/// @param a     Square floating-point matrix.
/// @param opts  Trailing optional arguments `[B, k, sigma, options]`.
/// @param outs  Output slice (`[d]`, `[V, D]`, or `[V, D, flag]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void eigs(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     Square floating-point matrix.
/// @param opts  Trailing optional arguments `[B, k, sigma, options]`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Column vector of selected eigenvalues.
[[nodiscard]] inline Value eigs(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; eigs(a, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref eigs returning `[V, D]` or `[V, D, flag]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param a     Square floating-point matrix.
/// @param opts  Trailing optional arguments `[B, k, sigma, options]`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(V, D)` or `(V, D, flag)`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> eigs(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; eigs(a, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Subset of largest/smallest singular values (`[U, S, V] = svds(a[, k[, sigma[, opts]]])`).
/// @param a      2-D floating-point matrix.
/// @param k      Optional number of singular values (default `6`).
/// @param sigma  Optional target singular value location.
/// @param opts   Optional solver options struct.
/// @param outs   Output slice (`[s]`, `[U, S]`, or `[U, S, V]`).
/// @param mr     Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void svds(const Value &a, const Value &k, const Value &sigma, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a      2-D matrix.
/// @param k      Optional number of singular values.
/// @param sigma  Optional target location.
/// @param opts   Optional options struct.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Vector of `k` leading singular values.
[[nodiscard]] inline Value svds(const Value &a, const Value &k = Value(), const Value &sigma = Value(), const Value &opts = Value(), keel::Allocator *mr = nullptr) {
    Value out; svds(a, k, sigma, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref svds returning `[U, S[, V[, flag]]]`.
/// @tparam N     Output arity in `[2, 4]`.
/// @param a      2-D matrix.
/// @param k      Optional count.
/// @param sigma  Optional target location.
/// @param opts   Optional options struct.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Structured tuple `(U, S[, V[, flag]])`.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> svds(const Value &a, const Value &k = Value(), const Value &sigma = Value(), const Value &opts = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; svds(a, k, sigma, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Randomized low-rank SVD sketch (`[U, S, V] = svdsketch(a[, tol])`).
/// @param a     2-D floating-point matrix.
/// @param tol   Optional approximation tolerance (default `1e-6`).
/// @param outs  Output slice of length 1 to 3 (`[U[, S[, V]]]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void svdsketch(const Value &a, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a    2-D matrix.
/// @param tol  Optional tolerance.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Left singular factor `U`.
[[nodiscard]] inline Value svdsketch(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr) {
    Value out; svdsketch(a, tol, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref svdsketch returning `[U, S]` or `[U, S, V]`.
/// @tparam N   Output arity in `[2, 3]`.
/// @param a    2-D matrix.
/// @param tol  Optional tolerance.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Structured tuple `(U, S[, V])`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> svdsketch(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; svdsketch(a, tol, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Incremental SVD append (`[U, S, V] = svdappend(u, s, v, a_new)`).
/// @param u      Existing left singular vectors (`m x k`).
/// @param s      Existing singular value diagonal matrix (`k x k`).
/// @param v      Existing right singular vectors (`n x k`).
/// @param a_new  New columns (`m x p`).
/// @param outs   Output slice (`[U[, S[, V]]]`).
/// @param mr     Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void svdappend(const Value &u, const Value &s, const Value &v, const Value &a_new, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param u      Existing left vectors.
/// @param s      Existing singular values.
/// @param v      Existing right vectors.
/// @param a_new  Appended columns.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Updated left factor `U`.
[[nodiscard]] inline Value svdappend(const Value &u, const Value &s, const Value &v, const Value &a_new, keel::Allocator *mr = nullptr) {
    Value out; svdappend(u, s, v, a_new, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref svdappend returning `[U, S]` or `[U, S, V]`.
/// @tparam N     Output arity in `[2, 3]`.
/// @param u      Existing left vectors.
/// @param s      Existing singular values.
/// @param v      Existing right vectors.
/// @param a_new  Appended columns.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Structured tuple `(U, S[, V])`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> svdappend(const Value &u, const Value &s, const Value &v, const Value &a_new, keel::Allocator *mr = nullptr) {
    Value buf[N]; svdappend(u, s, v, a_new, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Diagonal similarity balancing (`[T, B] = balance(a[, opt])` or `[S, P, B] = balance(a[, opt])`).
/// @param a     Square floating-point 2-D matrix.
/// @param opt   Optional `"noperm"` scaling-only flag.
/// @param outs  Output slice (`[B]`, `[T, B]`, or `[S, P, B]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void balance(const Value &a, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a    Square floating-point matrix.
/// @param opt  Optional `"noperm"` flag.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Balanced matrix `B`.
[[nodiscard]] inline Value balance(const Value &a, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value out; balance(a, opt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref balance returning `[T, B]` or `[S, P, B]`.
/// @tparam N   Output arity in `[2, 3]`.
/// @param a    Square floating-point matrix.
/// @param opt  Optional `"noperm"` flag.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Structured tuple `(T, B)` or `(S, P, B)`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> balance(const Value &a, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; balance(a, opt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Symmetric block LDL' factorization (`[L, D, P] = ldl(a[, opt1[, opt2]])`).
/// @param a     Square symmetric/Hermitian matrix.
/// @param opt1  Optional `"lower"` / `"upper"` or `"matrix"` / `"vector"` selector.
/// @param opt2  Optional second triangle or permutation selector.
/// @param outs  Output slice (`[L]`, `[L, D]`, or `[L, D, P]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void ldl(const Value &a, const Value &opt1, const Value &opt2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     Square symmetric matrix.
/// @param opt1  Optional triangle or permutation format selector.
/// @param opt2  Optional second selector.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Triangular factor `L`.
[[nodiscard]] inline Value ldl(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) {
    Value out; ldl(a, opt1, opt2, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref ldl returning `[L, D]` or `[L, D, P]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param a     Square symmetric matrix.
/// @param opt1  Optional selector.
/// @param opt2  Optional selector.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(L, D)` or `(L, D, P)`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> ldl(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; ldl(a, opt1, opt2, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Pseudo-Inverse & Subspace Operations ─────────────────────────────────────

/// @brief Moore-Penrose pseudoinverse (`pinv(a[, tol])`).
/// @param a    2-D floating-point matrix.
/// @param tol  Optional singular-value threshold.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Pseudoinverse matrix `a^+`.
[[nodiscard]] NUMKIT_LINALG_API Value pinv(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr);

/// @brief Orthonormal basis for matrix range (`orth(a[, tol])`).
/// @param a    2-D floating-point matrix.
/// @param tol  Optional rank threshold.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Orthonormal column basis matrix.
[[nodiscard]] NUMKIT_LINALG_API Value orth(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr);

/// @brief Orthonormal basis for null space (`null(a[, tol])`).
/// @param a    2-D floating-point matrix.
/// @param tol  Optional rank threshold.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Orthonormal null-space basis columns.
[[nodiscard]] NUMKIT_LINALG_API Value null(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr);

/// @brief Angle between two subspaces (`subspace(a, b)`).
/// @param a   First 2-D matrix (`m x p`).
/// @param b   Second 2-D matrix (`m x q`).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Principal angle in radians `[0, pi/2]`.
[[nodiscard]] NUMKIT_LINALG_API Value subspace(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

// ── Eigenvalues, Hessenberg, Schur, Sylvester & Companion ────────────────────

/// @brief Standard and generalized eigenvalues and eigenvectors (`[V, D, W] = eig(a[, opt1[, opt2[, opt3]]])`).
/// @param a     Square floating-point matrix.
/// @param opt1  Optional second matrix `B` or option `"matrix"` / `"vector"` / `"nobalance"` / `"chol"` / `"qz"`.
/// @param opt2  Optional option string when `opt1` is matrix `B`.
/// @param opt3  Optional output form flag (`"vector"` or `"matrix"`).
/// @param outs  Output slice (`[d]`, `[V, D]`, or `[V, D, W]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void eig(const Value &a, const Value &opt1, const Value &opt2, const Value &opt3, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     Square matrix.
/// @param opt1  Optional matrix `B` or option flag.
/// @param opt2  Optional option flag.
/// @param opt3  Optional output form flag.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Eigenvalue vector or diagonal matrix (`"matrix"`).
[[nodiscard]] inline Value eig(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), const Value &opt3 = Value(), keel::Allocator *mr = nullptr) {
    Value out; eig(a, opt1, opt2, opt3, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref eig returning `[V, D]` or `[V, D, W]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param a     Square matrix.
/// @param opt1  Optional matrix `B` or option flag.
/// @param opt2  Optional option flag.
/// @param opt3  Optional output form flag.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(V, D[, W])`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> eig(const Value &a, const Value &opt1 = Value(), const Value &opt2 = Value(), const Value &opt3 = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; eig(a, opt1, opt2, opt3, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Upper Hessenberg reduction (`[P, H] = hess(a)`).
/// @param a     Square floating-point matrix.
/// @param outs  Output slice (`[H]` or `[P, H]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void hess(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Upper Hessenberg matrix `H`.
[[nodiscard]] inline Value hess(const Value &a, keel::Allocator *mr = nullptr) {
    Value out; hess(a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref hess returning `[P, H]`.
/// @tparam N  Output arity (`2`).
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(P, H)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> hess(const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; hess(a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Schur decomposition (`[U, T] = schur(a[, flag])`).
/// @param a     Square floating-point matrix.
/// @param flag  Optional form selector (`"real"` or `"complex"`).
/// @param outs  Output slice (`[T]` or `[U, T]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void schur(const Value &a, const Value &flag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Upper (quasi-)triangular Schur matrix `T`.
[[nodiscard]] inline Value schur(const Value &a, keel::Allocator *mr = nullptr) {
    Value out; schur(a, Value(), keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @overload
/// @param a     Square floating-point matrix.
/// @param flag  Form selector (`"real"` or `"complex"`).
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Upper (quasi-)triangular Schur matrix `T`.
[[nodiscard]] inline Value schur(const Value &a, const Value &flag, keel::Allocator *mr = nullptr) {
    Value out; schur(a, flag, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref schur returning `[U, T]`.
/// @tparam N  Output arity (`2`).
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(U, T)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> schur(const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; schur(a, Value(), keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Typed multi-output @ref schur with form flag returning `[U, T]`.
/// @tparam N    Output arity (`2`).
/// @param a     Square floating-point matrix.
/// @param flag  Form selector (`"real"` or `"complex"`).
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(U, T)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> schur(const Value &a, const Value &flag, keel::Allocator *mr = nullptr) {
    Value buf[N]; schur(a, flag, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Solve continuous Sylvester equation `a * X + X * b = c`.
/// @param a   Square floating-point matrix (`m x m`).
/// @param b   Square floating-point matrix (`n x n`).
/// @param c   Right-hand matrix (`m x n`).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Solution matrix `X` (`m x n`).
[[nodiscard]] NUMKIT_LINALG_API Value sylvester(const Value &a, const Value &b, const Value &c, keel::Allocator *mr = nullptr);

/// @brief Convert complex diagonal eigendecomposition to real block-diagonal form (`[VR, DR] = cdf2rdf(v, d)`).
/// @param v     Complex eigenvector matrix.
/// @param d     Complex diagonal eigenvalue matrix.
/// @param outs  Output slice (`[VR]` or `[VR, DR]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void cdf2rdf(const Value &v, const Value &d, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param v   Complex eigenvector matrix.
/// @param d   Complex diagonal matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Real block basis matrix `VR`.
[[nodiscard]] inline Value cdf2rdf(const Value &v, const Value &d, keel::Allocator *mr = nullptr) {
    Value out; cdf2rdf(v, d, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref cdf2rdf returning `[VR, DR]`.
/// @tparam N  Output arity (`2`).
/// @param v   Complex eigenvector matrix.
/// @param d   Complex diagonal matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(VR, DR)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> cdf2rdf(const Value &v, const Value &d, keel::Allocator *mr = nullptr) {
    Value buf[N]; cdf2rdf(v, d, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Convert real Schur form to complex Schur form (`[UC, TC] = rsf2csf(u, t)`).
/// @param u     Real orthogonal Schur factor `U`.
/// @param t     Real quasi-triangular Schur factor `T`.
/// @param outs  Output slice (`[UC]` or `[UC, TC]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void rsf2csf(const Value &u, const Value &t, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param u   Real orthogonal factor.
/// @param t   Real Schur factor.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Complex unitary matrix `UC`.
[[nodiscard]] inline Value rsf2csf(const Value &u, const Value &t, keel::Allocator *mr = nullptr) {
    Value out; rsf2csf(u, t, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref rsf2csf returning `[UC, TC]`.
/// @tparam N  Output arity (`2`).
/// @param u   Real orthogonal factor.
/// @param t   Real Schur factor.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(UC, TC)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> rsf2csf(const Value &u, const Value &t, keel::Allocator *mr = nullptr) {
    Value buf[N]; rsf2csf(u, t, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Polynomial eigenvalue problem (`[X, e] = polyeig(a0, a1, higher_coeffs...)`).
/// @param a0             Constant-term `n x n` coefficient matrix.
/// @param a1             Linear-term `n x n` coefficient matrix.
/// @param higher_coeffs  Higher-degree coefficient matrices `[A2, ..., Ak]`.
/// @param outs           Output slice (`[e]` or `[X, e]`).
/// @param mr             Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void polyeig(const Value &a0, const Value &a1, keel::ArrayRef<Value> higher_coeffs, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a0             Constant coefficient matrix.
/// @param a1             Linear coefficient matrix.
/// @param higher_coeffs  Higher-degree coefficient matrices.
/// @param mr             Memory resource (`nullptr` for default).
/// @return               Column vector of polynomial eigenvalues.
[[nodiscard]] inline Value polyeig(const Value &a0, const Value &a1, keel::ArrayRef<Value> higher_coeffs = {}, keel::Allocator *mr = nullptr) {
    Value out; polyeig(a0, a1, higher_coeffs, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref polyeig returning `[X, e[, s]]`.
/// @tparam N             Output arity in `[2, 3]`.
/// @param a0             Constant coefficient matrix.
/// @param a1             Linear coefficient matrix.
/// @param higher_coeffs  Higher-degree coefficient matrices.
/// @param mr             Memory resource (`nullptr` for default).
/// @return               Structured tuple `(X, e[, s])`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> polyeig(const Value &a0, const Value &a1, keel::ArrayRef<Value> higher_coeffs = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; polyeig(a0, a1, higher_coeffs, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Eigenvalues ordered along a Schur or QZ factor diagonal (`ordeig(t[, b])`).
/// @param t   Quasi-triangular Schur factor.
/// @param b   Optional upper-triangular companion QZ factor.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Eigenvalues preserving diagonal block ordering.
[[nodiscard]] NUMKIT_LINALG_API Value ordeig(const Value &t, const Value &b = Value(), keel::Allocator *mr = nullptr);

/// @brief Characteristic polynomial coefficients of a square matrix (`det(lambda*I - a)`).
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Row vector of monic characteristic polynomial coefficients.
[[nodiscard]] NUMKIT_LINALG_API Value polyOfMatrix(const Value &a, keel::Allocator *mr = nullptr);

// ── Matrix Functions ─────────────────────────────────────────────────────────

/// @brief Matrix exponential via Pade approximation (`expm(a)`).
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Matrix exponential `exp(a)`.
[[nodiscard]] NUMKIT_LINALG_API Value expm(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Principal matrix logarithm (`[L, exitflag] = logm(a)`).
/// @param a     Square floating-point matrix.
/// @param outs  Output slice (`[L]` or `[L, exitflag]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void logm(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Matrix logarithm `log(a)`.
[[nodiscard]] inline Value logm(const Value &a, keel::Allocator *mr = nullptr) {
    Value out; logm(a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref logm returning `[L, exitflag]`.
/// @tparam N  Output arity (`2`).
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(L, exitflag)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> logm(const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; logm(a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Principal matrix square root (`[X, resnorm, condest] = sqrtm(a)`).
/// @param a     Square floating-point matrix.
/// @param outs  Output slice (`[X]`, `[X, resnorm]`, or `[X, alpha, condest]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void sqrtm(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Principal square root satisfying `X * X = a`.
[[nodiscard]] inline Value sqrtm(const Value &a, keel::Allocator *mr = nullptr) {
    Value out; sqrtm(a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref sqrtm returning `[X, resnorm[, condest]]`.
/// @tparam N  Output arity in `[2, 3]`.
/// @param a   Square floating-point matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(X, ...)` of length `N`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> sqrtm(const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; sqrtm(a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Action of matrix exponential on a vector (`expm(t * a) * v`).
/// @param t   Scalar time step.
/// @param a   Square matrix.
/// @param v   Right-hand vector.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Column vector `exp(t * a) * v`.
[[nodiscard]] NUMKIT_LINALG_API Value expmv(const Value &t, const Value &a, const Value &v, keel::Allocator *mr = nullptr);

/// @brief Evaluate scalar function on a square matrix via Schur-Parlett (C++ callback).
/// @param a   Square floating-point matrix.
/// @param fn  Scalar complex analytic function evaluator.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Matrix function evaluation `fn(a)`.
[[nodiscard]] NUMKIT_LINALG_API Value funm(const Value &a, keel::FunctionRef<keel::c64(keel::c64)> fn, keel::Allocator *mr = nullptr);

/// @brief Evaluate scalar function on a square matrix via built-in name or handle (`funm(a, fn)`).
/// @param a    Square floating-point matrix.
/// @param fn   Function name text scalar (`"exp"`, `"log"`, `"sqrt"`, `"sin"`, `"cos"`, `"sinh"`, `"cosh"`) or function handle.
/// @param ctx  Active plugin context used for non-builtin function handles (`nullptr` for builtin names).
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Matrix function evaluation `fn(a)`.
[[nodiscard]] NUMKIT_LINALG_API Value funm(const Value &a, const Value &fn, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Multi-output matrix function evaluation (`[F, exitflag] = funm(a, fn)`).
/// @param a     Square floating-point matrix.
/// @param fn    Function name text scalar or function handle.
/// @param ctx   Active plugin context (`nullptr` for builtin names).
/// @param outs  Output slice (`[F]` or `[F, exitflag]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void funm(const Value &a, const Value &fn, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref funm returning `[F, exitflag]`.
/// @tparam N    Output arity (`2`).
/// @param a     Square floating-point matrix.
/// @param fn    Function name text scalar or function handle.
/// @param ctx   Active plugin context (`nullptr` for builtin names).
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(F, exitflag)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> funm(const Value &a, const Value &fn, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr) {
    Value buf[N]; funm(a, fn, ctx, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Matrix Structure Predicates ──────────────────────────────────────────────

/// @brief Test whether matrix is symmetric or skew-symmetric (`issymmetric(a[, skew_opt])`).
/// @param a         2-D/N-D float or logical array.
/// @param skew_opt  Optional `"nonskew"` (default) or `"skew"`.
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Logical scalar.
[[nodiscard]] NUMKIT_LINALG_API Value issymmetric(const Value &a, const Value &skew_opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Test whether matrix is Hermitian or skew-Hermitian (`ishermitian(a[, skew_opt])`).
/// @param a         2-D/N-D float or logical array.
/// @param skew_opt  Optional `"nonskew"` (default) or `"skew"`.
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Logical scalar.
[[nodiscard]] NUMKIT_LINALG_API Value ishermitian(const Value &a, const Value &skew_opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Test whether matrix lies inside bandwidth `[lower, upper]` (`isbanded(a, lower, upper)`).
/// @param a      Input matrix or N-D array.
/// @param lower  Non-negative integer lower bandwidth.
/// @param upper  Non-negative integer upper bandwidth.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Logical scalar.
[[nodiscard]] NUMKIT_LINALG_API Value isbanded(const Value &a, const Value &lower, const Value &upper, keel::Allocator *mr = nullptr);

/// @brief Test whether matrix is diagonal (`isdiag(a)`).
/// @param a   Input matrix or N-D array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Logical scalar.
[[nodiscard]] NUMKIT_LINALG_API Value isdiag(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Test whether matrix is lower triangular (`istril(a)`).
/// @param a   Input matrix or N-D array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Logical scalar.
[[nodiscard]] NUMKIT_LINALG_API Value istril(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Test whether matrix is upper triangular (`istriu(a)`).
/// @param a   Input matrix or N-D array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Logical scalar.
[[nodiscard]] NUMKIT_LINALG_API Value istriu(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Lower and upper matrix bandwidths (`[lower, upper] = bandwidth(a)` or `bandwidth(a, type_opt)`).
/// @param a         2-D float or logical matrix.
/// @param type_opt  Optional `"lower"` or `"upper"` selector (single-output only).
/// @param outs      Output slice (`[val]` or `[lower, upper]`).
/// @param mr        Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void bandwidth(const Value &a, const Value &type_opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a         2-D float or logical matrix.
/// @param type_opt  Optional `"lower"` or `"upper"` selector.
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Lower bandwidth (default) or selected `"lower"` / `"upper"` bound.
[[nodiscard]] inline Value bandwidth(const Value &a, const Value &type_opt = Value(), keel::Allocator *mr = nullptr) {
    Value out; bandwidth(a, type_opt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref bandwidth returning `[lower, upper]`.
/// @tparam N        Output arity (`2`).
/// @param a         2-D float or logical matrix.
/// @param type_opt  Optional unused selector (must be unset when 2 outputs requested).
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Structured tuple `(lower, upper)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> bandwidth(const Value &a, const Value &type_opt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; bandwidth(a, type_opt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Linear System & Least-Squares Solvers ────────────────────────────────────

/// @brief Solve linear system `a * X = b` (`[X, R] = linsolve(a, b[, opts])`).
/// @param a     Coefficient 2-D matrix (`m x n`).
/// @param b     Right-hand side matrix (`m x nrhs`).
/// @param opts  Optional structure flags (`LT`, `UT`, `SYM`, `POSDEF`, `RECT`, `TRANSA`, `UHESS`).
/// @param outs  Output slice (`[X]` or `[X, R]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void linsolve(const Value &a, const Value &b, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     Coefficient 2-D matrix (`m x n`).
/// @param b     Right-hand side matrix (`m x nrhs`).
/// @param opts  Optional structure flags (`LT`, `UT`, `SYM`, `POSDEF`, `RECT`, `TRANSA`, `UHESS`).
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Solution matrix `X` (`n x nrhs`).
[[nodiscard]] inline Value linsolve(const Value &a, const Value &b, const Value &opts = Value(), keel::Allocator *mr = nullptr) {
    Value out; linsolve(a, b, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref linsolve returning `[X, R]`.
/// @tparam N    Output arity (`2`).
/// @param a     Coefficient 2-D matrix.
/// @param b     Right-hand side matrix.
/// @param opts  Optional structure flags.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(X, R)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> linsolve(const Value &a, const Value &b, const Value &opts = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; linsolve(a, b, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Minimum-norm least-squares solution (`lsqminnorm(a, b[, tol])`).
/// @param a    Coefficient 2-D matrix.
/// @param b    Right-hand side matrix.
/// @param tol  Optional singular-value tolerance.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Minimum-norm solution matrix `X`.
[[nodiscard]] NUMKIT_LINALG_API Value lsqminnorm(const Value &a, const Value &b, const Value &tol = Value(), keel::Allocator *mr = nullptr);

/// @brief Non-negative linear least squares (`[x, resnorm, residual, exitflag, output] = lsqnonneg(c, d[, opts])`).
/// @param c     Real design matrix (`m x n`).
/// @param d     Real observation vector (`m x 1`).
/// @param opts  Optional solver options struct or empty.
/// @param outs  Output slice of length 1 to 5.
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void lsqnonneg(const Value &c, const Value &d, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param c     Design matrix.
/// @param d     Observation vector.
/// @param opts  Optional options struct.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Non-negative solution vector `x`.
[[nodiscard]] inline Value lsqnonneg(const Value &c, const Value &d, const Value &opts = Value(), keel::Allocator *mr = nullptr) {
    Value out; lsqnonneg(c, d, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref lsqnonneg returning up to 5 solver outputs.
/// @tparam N    Output arity in `[2, 5]`.
/// @param c     Design matrix.
/// @param d     Observation vector.
/// @param opts  Optional options struct.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(x, resnorm[, residual[, exitflag[, output]]])`.
template <keel::usize N>
requires (N >= 2u && N <= 5u)
[[nodiscard]] inline ValueOut<N> lsqnonneg(const Value &c, const Value &d, const Value &opts = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; lsqnonneg(c, d, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Miscellaneous Linear Algebra ─────────────────────────────────────────────

/// @brief Reduced row echelon form (`[R, jb] = rref(a[, tol])`).
/// @param a     2-D floating-point matrix.
/// @param tol   Optional pivot tolerance.
/// @param outs  Output slice (`[R]` or `[R, jb]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void rref(const Value &a, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a    2-D floating-point matrix.
/// @param tol  Optional tolerance.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Reduced row echelon matrix `R`.
[[nodiscard]] inline Value rref(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr) {
    Value out; rref(a, tol, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref rref returning `[R, jb]`.
/// @tparam N   Output arity (`2`).
/// @param a    2-D floating-point matrix.
/// @param tol  Optional tolerance.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Structured tuple `(R, jb)` of matrix and 1-based pivot indices.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> rref(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; rref(a, tol, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Givens plane rotation (`[G, y] = planerot(x)`).
/// @param x     Real 2-element column or row vector.
/// @param outs  Output slice (`[G]` or `[G, y]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void planerot(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x   Real 2-element vector.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Orthogonal 2x2 Givens rotation `G`.
[[nodiscard]] inline Value planerot(const Value &x, keel::Allocator *mr = nullptr) {
    Value out; planerot(x, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref planerot returning `[G, y]`.
/// @tparam N  Output arity (`2`).
/// @param x   Real 2-element vector.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(G, y)` satisfying `G * x = y`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> planerot(const Value &x, keel::Allocator *mr = nullptr) {
    Value buf[N]; planerot(x, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Page-Wise Batched Linear Algebra ─────────────────────────────────────────

/// @brief Page-wise matrix inverse (`pageinv(a)`).
/// @param a   2-D or 3-D array of square pages.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Array of inverted pages.
[[nodiscard]] NUMKIT_LINALG_API Value pageinv(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Page-wise eigendecomposition (`[V, D] = pageeig(a)`).
/// @param a     2-D or 3-D array of square pages.
/// @param outs  Output slice (`[e]` or `[V, D]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void pageeig(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   2-D or 3-D array of square pages.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x 1 x pages` eigenvalue array.
[[nodiscard]] inline Value pageeig(const Value &a, keel::Allocator *mr = nullptr) {
    Value out; pageeig(a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref pageeig returning `[V, D]`.
/// @tparam N  Output arity (`2`).
/// @param a   2-D or 3-D array of square pages.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(V, D)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> pageeig(const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; pageeig(a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Page-wise singular value decomposition (`[U, S, V] = pagesvd(a)`).
/// @param a     2-D or 3-D floating-point array.
/// @param outs  Output slice (`[s]`, `[U, S]`, or `[U, S, V]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void pagesvd(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   2-D or 3-D array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `min(m, n) x 1 x pages` singular values array.
[[nodiscard]] inline Value pagesvd(const Value &a, keel::Allocator *mr = nullptr) {
    Value out; pagesvd(a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref pagesvd returning `[U, S]` or `[U, S, V]`.
/// @tparam N  Output arity in `[2, 3]`.
/// @param a   2-D or 3-D array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple `(U, S[, V])`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> pagesvd(const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; pagesvd(a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Page-wise Moore-Penrose pseudoinverse (`pagepinv(a[, tol])`).
/// @param a    2-D or 3-D floating-point array.
/// @param tol  Optional singular-value tolerance.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Array of pseudoinverse pages.
[[nodiscard]] NUMKIT_LINALG_API Value pagepinv(const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr);

/// @brief Page-wise matrix norm (`pagenorm(a[, p])`).
/// @param a   2-D or 3-D floating-point array.
/// @param p   Norm order (`1`, `2`, `Inf`, `"fro"`, or `"inf"`; default `2`).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `1 x 1 x pages` array of page norms.
[[nodiscard]] NUMKIT_LINALG_API Value pagenorm(const Value &a, const Value &p = Value(), keel::Allocator *mr = nullptr);

/// @brief Page-wise left matrix division (`pagemldivide(a, b)`).
/// @param a   N-D left operand.
/// @param b   N-D right operand (with matching or broadcastable batch dims).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Page-wise linear system solution.
[[nodiscard]] NUMKIT_LINALG_API Value pagemldivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @overload
/// @param a          N-D left operand.
/// @param transOrB   Transpose flag (`'none'`, `'transpose'`, `'ctranspose'`) or right operand.
/// @param maybeB     Right operand when \p transOrB is a transpose flag.
/// @param mr         Memory resource (`nullptr` for default).
/// @return           Page-wise linear system solution.
[[nodiscard]] NUMKIT_LINALG_API Value pagemldivide(const Value &a, const Value &transOrB, const Value &maybeB, keel::Allocator *mr = nullptr);

/// @brief Page-wise right matrix division (`pagemrdivide(a, b)`).
/// @param a   2-D or 3-D numerator operand.
/// @param b   2-D or 3-D denominator operand (with matching or singleton page count).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Page-wise solution to `X * b = a`.
[[nodiscard]] NUMKIT_LINALG_API Value pagemrdivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Page-wise minimum-norm least-squares (`pagelsqminnorm(a, b[, tol])`).
/// @param a    2-D or 3-D coefficient operand.
/// @param b    2-D or 3-D right-hand operand.
/// @param tol  Optional singular-value tolerance.
/// @param mr   Memory resource (`nullptr` for default).
/// @return     Page-wise minimum-norm solution.
[[nodiscard]] NUMKIT_LINALG_API Value pagelsqminnorm(const Value &a, const Value &b, const Value &tol = Value(), keel::Allocator *mr = nullptr);

// ── Matrix Arithmetic Operators ──────────────────────────────────────────────

/// @brief Matrix multiplication (`a * b`).
/// @param a   Left matrix (`M x K`) or scalar.
/// @param b   Right matrix (`K x N`) or scalar.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Matrix product (`M x N`) or scalar-scaled array.
[[nodiscard]] NUMKIT_LINALG_API Value mtimes(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Matrix multiplication with fused operand transpositions (`op(a) * op(b)`).
/// @param a       Left matrix or scalar.
/// @param transA  Transpose flag for \p a (`0`=NoTrans, `1`=Trans, `2`=ConjTrans).
/// @param b       Right matrix or scalar.
/// @param transB  Transpose flag for \p b (`0`=NoTrans, `1`=Trans, `2`=ConjTrans).
/// @param mr      Memory resource (`nullptr` for default).
/// @return        Matrix product.
[[nodiscard]] NUMKIT_LINALG_API Value mtimesTransposed(const Value &a, keel::u8 transA, const Value &b, keel::u8 transB, keel::Allocator *mr = nullptr);

/// @brief Fused matrix multiply-accumulate `acc +/- op(a) * op(b)`.
/// @param acc     Accumulator matrix (updated in place when uniquely owned).
/// @param isAdd   True to add `op(a) * op(b)`, false to subtract.
/// @param a       Left matrix or scalar.
/// @param transA  Transpose flag for \p a (`0`=NoTrans, `1`=Trans, `2`=ConjTrans).
/// @param b       Right matrix or scalar.
/// @param transB  Transpose flag for \p b (`0`=NoTrans, `1`=Trans, `2`=ConjTrans).
/// @param mr      Memory resource (`nullptr` for default).
/// @return        Accumulated matrix result.
[[nodiscard]] NUMKIT_LINALG_API Value mtimesAccumulate(Value &acc, bool isAdd, const Value &a, keel::u8 transA, const Value &b, keel::u8 transB, keel::Allocator *mr = nullptr);

/// @brief Matrix right division (`a / b`, solving `X * b = a`).
/// @param a   Numerator matrix or scalar.
/// @param b   Denominator matrix or scalar.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Solution matrix `X` or elementwise quotient when \p b is scalar.
[[nodiscard]] NUMKIT_LINALG_API Value mrdivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Matrix left division (`a \ b`, solving `a * X = b`).
/// @param a   Coefficient matrix or scalar.
/// @param b   Right-hand side matrix or scalar.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Solution matrix `X` or elementwise quotient when \p a is scalar.
[[nodiscard]] NUMKIT_LINALG_API Value mldivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Matrix power (`a ^ b`).
/// @param a   Square matrix or scalar base.
/// @param b   Scalar exponent.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Matrix raised to power \p b.
[[nodiscard]] NUMKIT_LINALG_API Value mpower(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

// ── Structured, Diagonal & Page Transformations ────────────────────────────────

/// @brief Lower triangular part of a matrix or N-D page slice (`tril(x, k)`).
/// @param x   Numeric, logical, or character array.
/// @param k   Diagonal offset (`0`=main, `>0`=above, `<0`=below).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Lower triangular array with elements above \p k-th diagonal zeroed.
[[nodiscard]] NUMKIT_LINALG_API Value tril(const Value &x, keel::i32 k, keel::Allocator *mr = nullptr);

/// @overload
/// @param x   Numeric, logical, or character array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Lower triangular array with elements above main diagonal zeroed.
[[nodiscard]] inline Value tril(const Value &x, keel::Allocator *mr = nullptr) {
    return tril(x, 0, mr);
}

/// @overload
/// @param x   Numeric, logical, or character array.
/// @param k   Optional scalar integer diagonal offset (default `0`).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Lower triangular array.
[[nodiscard]] NUMKIT_LINALG_API Value tril(const Value &x, const Value &k, keel::Allocator *mr = nullptr);

/// @brief Upper triangular part of a matrix or N-D page slice (`triu(x, k)`).
/// @param x   Numeric, logical, or character array.
/// @param k   Diagonal offset (`0`=main, `>0`=above, `<0`=below).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Upper triangular array with elements below \p k-th diagonal zeroed.
[[nodiscard]] NUMKIT_LINALG_API Value triu(const Value &x, keel::i32 k, keel::Allocator *mr = nullptr);

/// @overload
/// @param x   Numeric, logical, or character array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Upper triangular array with elements below main diagonal zeroed.
[[nodiscard]] inline Value triu(const Value &x, keel::Allocator *mr = nullptr) {
    return triu(x, 0, mr);
}

/// @overload
/// @param x   Numeric, logical, or character array.
/// @param k   Optional scalar integer diagonal offset (default `0`).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Upper triangular array.
[[nodiscard]] NUMKIT_LINALG_API Value triu(const Value &x, const Value &k, keel::Allocator *mr = nullptr);

/// @brief Extract main/offset diagonal or construct diagonal matrix (`diag(x, k)`).
/// @param x   Vector or 2-D matrix.
/// @param k   Diagonal offset (`0`=main, `>0`=above, `<0`=below).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    \p k-th diagonal vector or diagonal matrix.
[[nodiscard]] NUMKIT_LINALG_API Value diag(const Value &x, keel::i32 k, keel::Allocator *mr = nullptr);

/// @overload
/// @param x   Vector or 2-D matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Diagonal column vector or square diagonal matrix.
[[nodiscard]] inline Value diag(const Value &x, keel::Allocator *mr = nullptr) {
    return diag(x, 0, mr);
}

/// @overload
/// @param x   Vector or 2-D matrix.
/// @param k   Optional scalar integer diagonal offset (default `0`).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    \p k-th diagonal vector or diagonal matrix.
[[nodiscard]] NUMKIT_LINALG_API Value diag(const Value &x, const Value &k, keel::Allocator *mr = nullptr);

/// @brief Block diagonal concatenation of 2-D matrices (`blkdiag(A, B, ...)`).
/// @param matrices  Sequence of 2-D numeric, logical, or character matrices.
/// @param mr        Memory resource (`nullptr` for default).
/// @return          Block diagonal matrix.
[[nodiscard]] NUMKIT_LINALG_API Value blkdiag(keel::ArrayRef<Value> matrices, keel::Allocator *mr = nullptr);

/// @brief Page-wise non-conjugate transpose (`pagetranspose(x)`).
/// @param x   2-D or N-D numeric or logical array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Array with leading two dimensions transposed per page.
[[nodiscard]] NUMKIT_LINALG_API Value pagetranspose(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Page-wise complex conjugate transpose (`pagectranspose(x)`).
/// @param x   2-D or N-D numeric or logical array.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Array with leading two dimensions conjugate-transposed per page.
[[nodiscard]] NUMKIT_LINALG_API Value pagectranspose(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Transposition mode for @ref pagemtimes operands.
enum class TranspOp {
    None,       ///< No transposition
    Transpose,  ///< Non-conjugate transpose (.')
    CTranspose  ///< Complex conjugate transpose (')
};

/// @brief Page-wise matrix multiplication (`pagemtimes(a, b)`).
/// @param a   Left N-D floating-point operand.
/// @param b   Right N-D floating-point operand.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Batched page matrix product.
[[nodiscard]] NUMKIT_LINALG_API Value pagemtimes(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @overload
/// @param x   Left N-D floating-point operand.
/// @param tx  Transposition mode for \p x.
/// @param y   Right N-D floating-point operand.
/// @param ty  Transposition mode for \p y.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Batched page matrix product.
[[nodiscard]] NUMKIT_LINALG_API Value pagemtimes(const Value &x, TranspOp tx, const Value &y, TranspOp ty, keel::Allocator *mr = nullptr);

/// @overload
/// @param x   Left N-D floating-point operand.
/// @param a1  Right operand (2-arg form) or `"none"`/`"transpose"`/`"ctranspose"` flag for \p x.
/// @param a2  Right operand in 4-arg form (unset in 2-arg form).
/// @param a3  Transpose flag for \p a2 in 4-arg form (unset in 2-arg form).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Batched page matrix product.
[[nodiscard]] NUMKIT_LINALG_API Value pagemtimes(const Value &x, const Value &a1, const Value &a2, const Value &a3, keel::Allocator *mr = nullptr);

// ── Test & Gallery Matrices ──────────────────────────────────────────────────

/// @brief Magic square matrix of order `n` (`magic(n)`).
/// @param n   Non-negative integer order.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x n` magic square matrix.
[[nodiscard]] NUMKIT_LINALG_API Value magic(keel::usize n, keel::Allocator *mr = nullptr);

/// @overload
/// @param n   Scalar non-negative integer order.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x n` magic square matrix.
[[nodiscard]] NUMKIT_LINALG_API Value magic(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Hilbert matrix `H(i,j) = 1 / (i + j - 1)` (`hilb(n)`).
/// @param n   Non-negative integer order.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x n` Hilbert matrix.
[[nodiscard]] NUMKIT_LINALG_API Value hilb(keel::usize n, keel::Allocator *mr = nullptr);

/// @overload
/// @param n          Scalar non-negative integer order.
/// @param classname  Optional output class name (`"double"` or `"single"`).
/// @param mr         Memory resource (`nullptr` for default).
/// @return           `n x n` Hilbert matrix.
[[nodiscard]] NUMKIT_LINALG_API Value hilb(const Value &n, const Value &classname = Value(), keel::Allocator *mr = nullptr);

/// @brief Exact inverse Hilbert matrix (`invhilb(n)`).
/// @param n   Non-negative integer order.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x n` inverse Hilbert matrix.
[[nodiscard]] NUMKIT_LINALG_API Value invhilb(keel::usize n, keel::Allocator *mr = nullptr);

/// @overload
/// @param n          Scalar non-negative integer order.
/// @param classname  Optional output class name (`"double"` or `"single"`).
/// @param mr         Memory resource (`nullptr` for default).
/// @return           `n x n` inverse Hilbert matrix.
[[nodiscard]] NUMKIT_LINALG_API Value invhilb(const Value &n, const Value &classname = Value(), keel::Allocator *mr = nullptr);

/// @brief Symmetric Pascal matrix (`pascal(n)`).
/// @param n   Non-negative integer order.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x n` symmetric Pascal matrix.
[[nodiscard]] NUMKIT_LINALG_API Value pascal(keel::usize n, keel::Allocator *mr = nullptr);

/// @overload
/// @param n          Scalar non-negative integer order.
/// @param kOrClass   Optional form selector (`0`, `1`, `2`) or class name (`"double"`/`"single"`).
/// @param classname  Optional output class name when \p kOrClass is `k`.
/// @param mr         Memory resource (`nullptr` for default).
/// @return           `n x n` Pascal matrix.
[[nodiscard]] NUMKIT_LINALG_API Value pascal(const Value &n, const Value &kOrClass = Value(), const Value &classname = Value(), keel::Allocator *mr = nullptr);

/// @brief Toeplitz matrix from first column and optional first row (`toeplitz(c[, r])`).
/// @param c   First column vector.
/// @param r   Optional first row vector (defaults to Hermitian conjugate of \p c).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Toeplitz matrix.
[[nodiscard]] NUMKIT_LINALG_API Value toeplitz(const Value &c, const Value &r = Value(), keel::Allocator *mr = nullptr);

/// @brief Vandermonde matrix whose columns are powers of `v` (`vander(v)`).
/// @param v   Input vector of evaluation points.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x n` Vandermonde matrix.
[[nodiscard]] NUMKIT_LINALG_API Value vander(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Wilkinson symmetric tridiagonal eigenvalue test matrix (`wilkinson(n)`).
/// @param n   Non-negative integer order.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x n` Wilkinson matrix.
[[nodiscard]] NUMKIT_LINALG_API Value wilkinson(keel::usize n, keel::Allocator *mr = nullptr);

/// @overload
/// @param n          Scalar non-negative integer order.
/// @param classname  Optional output class name (`"double"` or `"single"`).
/// @param mr         Memory resource (`nullptr` for default).
/// @return           `n x n` Wilkinson matrix.
[[nodiscard]] NUMKIT_LINALG_API Value wilkinson(const Value &n, const Value &classname = Value(), keel::Allocator *mr = nullptr);

/// @brief Classic 8x8 Rosser symmetric eigenvalue test matrix (`rosser()`).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    8x8 Rosser matrix.
[[nodiscard]] NUMKIT_LINALG_API Value rosser(keel::Allocator *mr = nullptr);

/// @overload
/// @param classname  Output class name (`"double"` or `"single"`).
/// @param mr         Memory resource (`nullptr` for default).
/// @return           8x8 Rosser matrix.
[[nodiscard]] NUMKIT_LINALG_API Value rosser(const Value &classname, keel::Allocator *mr = nullptr);

/// @brief Hadamard matrix of order `n` (`hadamard(n)`).
/// @param n   Non-negative integer order (`0`, `1`, or `2^k * {1, 12, 20}`).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `n x n` Hadamard matrix.
[[nodiscard]] NUMKIT_LINALG_API Value hadamard(keel::usize n, keel::Allocator *mr = nullptr);

/// @overload
/// @param n          Scalar non-negative integer order.
/// @param classname  Optional output class name (`"double"`, `"single"`, `"int8"`, `"int16"`, `"int32"`).
/// @param mr         Memory resource (`nullptr` for default).
/// @return           `n x n` Hadamard matrix.
[[nodiscard]] NUMKIT_LINALG_API Value hadamard(const Value &n, const Value &classname = Value(), keel::Allocator *mr = nullptr);

/// @brief Hankel matrix from first column and optional last row (`hankel(c[, r])`).
/// @param c   First column vector.
/// @param r   Optional last row vector (defaults to zero below main anti-diagonal).
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Hankel matrix.
[[nodiscard]] NUMKIT_LINALG_API Value hankel(const Value &c, const Value &r = Value(), keel::Allocator *mr = nullptr);

/// @brief Companion matrix of polynomial coefficients (`compan(p)`).
/// @param p   Vector of polynomial coefficients in descending powers.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    `(length(p) - 1) x (length(p) - 1)` companion matrix.
[[nodiscard]] NUMKIT_LINALG_API Value compan(const Value &p, keel::Allocator *mr = nullptr);

/// @brief Approximate minimum degree permutation (`amd(A[, opts])`).
/// @param a     Square sparse or dense matrix.
/// @param opts  Optional options struct.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      `1 x n` 1-based fill-reducing permutation vector.
[[nodiscard]] NUMKIT_LINALG_API Value amd(const Value &a, const Value &opts = Value(), keel::Allocator *mr = nullptr);

/// @brief Symmetric approximate minimum degree permutation (`[p, stats] = symamd(A[, knobs])`).
/// @param a      Square matrix.
/// @param knobs  Optional knob vector.
/// @param outs   Output slice `[p[, stats]]`.
/// @param mr     Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void symamd(const Value &a, const Value &knobs, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a      Square matrix.
/// @param knobs  Optional knob vector.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       `1 x n` permutation vector.
[[nodiscard]] inline Value symamd(const Value &a, const Value &knobs = Value(), keel::Allocator *mr = nullptr) {
    Value out; symamd(a, knobs, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref symamd returning `[p, stats]`.
/// @tparam N     Output arity (`2`).
/// @param a      Square matrix.
/// @param knobs  Optional knob vector.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Structured tuple `(p, stats)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> symamd(const Value &a, const Value &knobs = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; symamd(a, knobs, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Column approximate minimum degree permutation (`[p, stats] = colamd(A[, knobs])`).
/// @param a      Sparse or dense matrix.
/// @param knobs  Optional knob vector.
/// @param outs   Output slice `[p[, stats]]`.
/// @param mr     Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void colamd(const Value &a, const Value &knobs, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a      Sparse or dense matrix.
/// @param knobs  Optional knob vector.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       `1 x n` column permutation vector.
[[nodiscard]] inline Value colamd(const Value &a, const Value &knobs = Value(), keel::Allocator *mr = nullptr) {
    Value out; colamd(a, knobs, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref colamd returning `[p, stats]`.
/// @tparam N     Output arity (`2`).
/// @param a      Sparse or dense matrix.
/// @param knobs  Optional knob vector.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Structured tuple `(p, stats)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> colamd(const Value &a, const Value &knobs = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; colamd(a, knobs, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Structural rank of a sparse/dense matrix (`sprank(A)`).
/// @param a   2-D matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Scalar structural rank.
[[nodiscard]] NUMKIT_LINALG_API Value sprank(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Dulmage-Mendelsohn permutation (`[p, q, r, s] = dmperm(A)`).
/// @param a     2-D matrix.
/// @param outs  Output slice (`[match]` or `[p, q, r, s, ...]`).
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void dmperm(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a   2-D matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Maximum matching row vector.
[[nodiscard]] inline Value dmperm(const Value &a, keel::Allocator *mr = nullptr) {
    Value out; dmperm(a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref dmperm returning `[p, q, r, s[, cc, rr]]`.
/// @tparam N  Output arity in `[2, 6]`.
/// @param a   2-D matrix.
/// @param mr  Memory resource (`nullptr` for default).
/// @return    Structured tuple of output vectors.
template <keel::usize N>
requires (N >= 2u && N <= 6u)
[[nodiscard]] inline ValueOut<N> dmperm(const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; dmperm(a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Elimination tree (`[parent, post] = etree(A[, mode])`).
/// @param a     2-D matrix.
/// @param mode  Optional `'sym'` or `'col'`.
/// @param outs  Output slice `[parent[, post]]`.
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void etree(const Value &a, const Value &mode, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     2-D matrix.
/// @param mode  Optional `'sym'` or `'col'`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Elimination tree parent vector.
[[nodiscard]] inline Value etree(const Value &a, const Value &mode = Value(), keel::Allocator *mr = nullptr) {
    Value out; etree(a, mode, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref etree returning `[parent, post]`.
/// @tparam N    Output arity (`2`).
/// @param a     2-D matrix.
/// @param mode  Optional `'sym'` or `'col'`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(parent, post)`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> etree(const Value &a, const Value &mode = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; etree(a, mode, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Symbolic Cholesky factorization (`[count, h, parent, post, R] = symbfact(A[, kind[, mode]])`).
/// @param a     2-D matrix.
/// @param kind  Optional `'sym'`, `'col'`, `'row'`, or `'lo'`.
/// @param mode  Optional `'upper'` or `'lower'`.
/// @param outs  Output slice `[count, h, parent, post, R]`.
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void symbfact(const Value &a, const Value &kind, const Value &mode, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     2-D matrix.
/// @param kind  Optional `'sym'`, `'col'`, `'row'`, or `'lo'`.
/// @param mode  Optional `'upper'` or `'lower'`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Symbolic column/row fill count vector.
[[nodiscard]] inline Value symbfact(const Value &a, const Value &kind = Value(), const Value &mode = Value(), keel::Allocator *mr = nullptr) {
    Value out; symbfact(a, kind, mode, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref symbfact returning `[count, h, parent, post, R]`.
/// @tparam N    Output arity in `[2, 5]`.
/// @param a     2-D matrix.
/// @param kind  Optional `'sym'`, `'col'`, `'row'`, or `'lo'`.
/// @param mode  Optional `'upper'` or `'lower'`.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(count, h[, ...])`.
template <keel::usize N>
requires (N >= 2u && N <= 5u)
[[nodiscard]] inline ValueOut<N> symbfact(const Value &a, const Value &kind = Value(), const Value &mode = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; symbfact(a, kind, mode, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Incomplete LU factorization (`[L, U[, P]] = ilu(A[, opts])`).
/// @param a     Square sparse matrix.
/// @param opts  Optional options struct (`type`, `droptol`, `milu`, `udiag`, `thresh`).
/// @param outs  Output slice `[L, U[, P]]`.
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_LINALG_API void ilu(const Value &a, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a     Square sparse matrix.
/// @param opts  Optional options struct.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Lower triangular factor `L`.
[[nodiscard]] inline Value ilu(const Value &a, const Value &opts = Value(), keel::Allocator *mr = nullptr) {
    Value out; ilu(a, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref ilu returning `[L, U[, P]]`.
/// @tparam N    Output arity in `[2, 3]`.
/// @param a     Square sparse matrix.
/// @param opts  Optional options struct.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Structured tuple `(L, U[, P])`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> ilu(const Value &a, const Value &opts = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; ilu(a, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @}

} // namespace numkit::linalg
