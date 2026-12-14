// Global and "linalg" namespace registration of all linear-algebra builtins via sys::entry*.

#include <keel/ref.h>

#include <numkit/linalg.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

#include "linalg_internal.hpp"

namespace numkit::linalg {

namespace {

using sys::entry;
using sys::entryMulti;
using sys::entryMultiCtx;
using sys::entryMultiOpts;
using sys::entryN;
using sys::entryOpts;

constexpr BuiltinEntry kLinalgBuiltins[] = {
    // Vector & Kronecker operations
    entry<"cross", &cross, 2u>(),
    entry<"dot",   &dot,   2u>(),
    entry<"kron",  &kron>(),

    // Vector & matrix norms
    entry<"norm",    &norm,    1u>(),
    entry<"vecnorm", &vecnorm, 1u>(),

    // Matrix properties
    entry<"inv",     &inv>(),
    entry<"trace",   &trace>(),
    entry<"det",     &det>(),
    entry<"rank",    &rank, 1u>(),
    entry<"cond",    &cond, 1u>(),
    entry<"normest", &normest>(),
    entry<"rcond",   &rcond>(),
    entryMulti<"condest", 1u, 2u, 2u, &condest>(),
    entryMulti<"condeig", 1u, 1u, 3u, &condeig>(),

    // Decompositions & factor updates
    entryMulti<"chol", 1u, 3u, 3u, &chol>(),
    entryMulti<"lu",   1u, 2u, 5u, &lu>(),
    entryMulti<"qr",   1u, 3u, 3u, &qr>(),
    entryMulti<"svd",  1u, 3u, 3u, &svd>(),
    entryMulti<"cholupdate", 2u, 3u, 2u, &cholupdate>(),
    entryMulti<"qrupdate",  4u, 4u, 2u, &qrupdate>(),
    entryMulti<"qrinsert",  4u, 5u, 2u, &qrinsert>(),
    entryMulti<"qrdelete",  3u, 4u, 2u, &qrdelete>(),
    entryMulti<"qz",        2u, 3u, 6u, &qz>(),
    entryMulti<"ordqz",     5u, 5u, 4u, &ordqz>(),
    entryMulti<"gsvd",      2u, 3u, 5u, &gsvd>(),
    entryMulti<"ordschur",  3u, 3u, 2u, &ordschur>(),
    entryMultiOpts<"eigs",  1u, 3u, &eigs>(),
    entryMulti<"svds",      1u, 4u, 4u, &svds>(),
    entryMulti<"svdsketch", 1u, 2u, 3u, &svdsketch>(),
    entryMulti<"svdappend", 4u, 4u, 3u, &svdappend>(),
    entryMulti<"balance",   1u, 2u, 3u, &balance>(),
    entryMulti<"ldl",       1u, 3u, 3u, &ldl>(),

    // Pseudo-inverse & subspaces
    entry<"pinv",     &pinv, 1u>(),
    entry<"orth",     &orth, 1u>(),
    entry<"null",     &null, 1u>(),
    entry<"subspace", &subspace>(),

    // Eigenvalues, Hessenberg, Schur, Sylvester
    entryMulti<"eig",     1u, 4u, 3u, &eig>(),
    entryMulti<"hess",    1u, 1u, 2u, &hess>(),
    entryMulti<"schur",   1u, 2u, 2u, &schur>(),
    entry<"sylvester",    &sylvester>(),
    entryMulti<"cdf2rdf", 2u, 2u, 2u, &cdf2rdf>(),
    entryMulti<"rsf2csf", 2u, 2u, 2u, &rsf2csf>(),
    entryMultiOpts<"polyeig", 2u, 3u, &polyeig>(),
    entryN<"ordeig", 1u, 2u, &ordeig>(),

    // Matrix functions
    entry<"expm",  &expm>(),
    entryMulti<"logm",  1u, 1u, 2u, &logm>(),
    entryMulti<"sqrtm", 1u, 1u, 3u, &sqrtm>(),
    entry<"expmv", &expmv>(),
    entryMultiCtx<"funm", 2u, 2u, 2u, static_cast<void (*)(const Value &, const Value &, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&funm)>(),

    // Matrix structure predicates
    entry<"issymmetric", &issymmetric, 1u>(),
    entry<"ishermitian", &ishermitian, 1u>(),
    entry<"isbanded",    &isbanded>(),
    entry<"isdiag",      &isdiag>(),
    entry<"istril",      &istril>(),
    entry<"istriu",      &istriu>(),
    entryMulti<"bandwidth", 1u, 2u, 2u, &bandwidth>(),

    // Linear solvers
    entryMulti<"linsolve", 2u, 3u, 2u, &linsolve>(),
    entry<"lsqminnorm", &lsqminnorm, 2u>(),
    entryMulti<"lsqnonneg", 2u, 3u, 5u, &lsqnonneg>(),

    // Miscellaneous
    entryMulti<"rref",     1u, 2u, 2u, &rref>(),
    entryMulti<"planerot", 1u, 1u, 2u, &planerot>(),

    // Page-wise batched operations
    entry<"pageinv",        &pageinv>(),
    entryMulti<"pageeig",   1u, 1u, 2u, &pageeig>(),
    entryMulti<"pagesvd",   1u, 1u, 3u, &pagesvd>(),
    entry<"pagepinv",       &pagepinv,       1u>(),
    entry<"pagenorm",       &pagenorm,       1u>(),
    entryN<"pagemldivide",  2u, 3u, static_cast<Value (*)(const Value &, const Value &, const Value &, keel::Allocator *)>(&pagemldivide)>(),
    entry<"pagemrdivide",   &pagemrdivide>(),
    entry<"pagelsqminnorm", &pagelsqminnorm, 2u>(),
    entry<"pagetranspose",  &pagetranspose>(),
    entry<"pagectranspose", &pagectranspose>(),
    entryN<"pagemtimes", 2u, 4u, &pagemtimes>(),

    // Matrix arithmetic operators
    entry<"mtimes",   &mtimes>(),
    entry<"mrdivide", &mrdivide>(),
    entry<"mldivide", &mldivide>(),
    entry<"mpower",   &mpower>(),

    // Structured, diagonal, and gallery matrices
    entryN<"tril",    1u, 2u, &tril>(),
    entryN<"triu",    1u, 2u, &triu>(),
    entryN<"diag",    1u, 2u, &diag>(),
    entryOpts<"blkdiag", 0u, &blkdiag>(),
    entryN<"magic",     1u, 1u, &magic>(),
    entryN<"hilb",      1u, 2u, static_cast<Value (*)(const Value &, const Value &, keel::Allocator *)>(&hilb)>(),
    entryN<"invhilb",   1u, 2u, static_cast<Value (*)(const Value &, const Value &, keel::Allocator *)>(&invhilb)>(),
    entryN<"pascal",    1u, 3u, static_cast<Value (*)(const Value &, const Value &, const Value &, keel::Allocator *)>(&pascal)>(),
    entryN<"toeplitz",  1u, 2u, &toeplitz>(),
    entry<"vander",     &vander>(),
    entryN<"wilkinson", 1u, 2u, static_cast<Value (*)(const Value &, const Value &, keel::Allocator *)>(&wilkinson)>(),
    entryN<"rosser",    0u, 1u, static_cast<Value (*)(const Value &, keel::Allocator *)>(&rosser)>(),
    entryN<"hadamard",  1u, 2u, static_cast<Value (*)(const Value &, const Value &, keel::Allocator *)>(&hadamard)>(),
    entryN<"hankel",    1u, 2u, &hankel>(),
    entry<"compan",     &compan>(),

    // Sparse graph, ordering, matching & incomplete factorizations
    entryN<"amd",         1u, 2u, &amd>(),
    entryMulti<"symamd",  1u, 2u, 2u, &symamd>(),
    entryMulti<"colamd",  1u, 2u, 2u, &colamd>(),
    entry<"sprank",       &sprank>(),
    entryMulti<"dmperm",  1u, 1u, 6u, &dmperm>(),
    entryMulti<"etree",   1u, 2u, 2u, &etree>(),
    entryMulti<"symbfact",1u, 3u, 5u, &symbfact>(),
    entryMulti<"ilu",     1u, 2u, 3u, &ilu>(),
};

constexpr HelpItem kLinalgHelp[] = {
    {"norm", "norm(A, [P])", "Matrix or vector norm"},
    {"normest", "normest(A)", "2-norm estimate"},
    {"rank", "rank(A, [TOL])", "Matrix rank"},
    {"det", "det(A)", "Determinant"},
    {"trace", "trace(A)", "Sum of diagonal elements"},
    {"null", "null(A)", "Orthonormal basis for null space"},
    {"orth", "orth(A)", "Orthonormal basis for range"},
    {"rref", "rref(A)", "Reduced row echelon form"},
    {"subspace", "subspace(A, B)", "Angle between two subspaces"},
    {"inv", "inv(X)", "Matrix inverse"},
    {"pinv", "pinv(X, [TOL])", "Moore-Penrose pseudoinverse"},
    {"linsolve", "linsolve(A, B, [OPTS])", "Solve linear system A*X = B"},
    {"cond", "cond(A, [P])", "Condition number"},
    {"rcond", "rcond(A)", "Reciprocal condition estimate"},
    {"lu", "[L, U, P] = lu(A)", "LU factorization"},
    {"decomposition", "D = decomposition(A, [TYPE])", "Reusable matrix decomposition"},
    {"qr", "[Q, R, P] = qr(A)", "QR factorization"},
    {"chol", "R = chol(A)", "Cholesky factorization"},
    {"ldl", "[L, D, P] = ldl(A)", "Block LDL' factorization"},
    {"svd", "[U, S, V] = svd(A)", "Singular value decomposition"},
    {"gsvd", "[U, V, X, C, S] = gsvd(A, B)", "Generalized SVD"},
    {"eig", "[V, D] = eig(A)", "Eigenvalues and eigenvectors"},
    {"schur", "[U, T] = schur(A)", "Schur decomposition"},
    {"hess", "[P, H] = hess(A)", "Hessenberg form"},
    {"qz", "[AA, BB, Q, Z] = qz(A, B)", "QZ generalized Schur decomposition"},
    {"expm", "expm(A)", "Matrix exponential"},
    {"logm", "logm(A)", "Matrix logarithm"},
    {"sqrtm", "sqrtm(A)", "Matrix square root"},
    {"funm", "funm(A, @fun)", "Evaluate general matrix function"},
    {"kron", "kron(A, B)", "Kronecker tensor product"},
    {"sylvester", "sylvester(A, B, C)", "Solve A*X + X*B = C"},
};

} // namespace

void install(PluginContext &ctx)
{
    const keel::ArrayRef<BuiltinEntry> entries(kLinalgBuiltins);
    ctx.registerFunctions("", entries);
    ctx.registerFunctions("linalg", entries);
    detail::registerOperatorHooks(ctx);
    detail::registerDecomposition(ctx);
    ctx.registerHelpTopic("matfun", "Matrix functions - numerical linear algebra.",
                          false, keel::ArrayRef<HelpItem>(kLinalgHelp));
}

} // namespace numkit::linalg
