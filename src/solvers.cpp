// Linear-system solvers: linsolve, lsqminnorm, lsqnonneg.

#include <keel/algo.h>
#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace detail {

Value lsqminnorm_impl(const Value &A, const Value &B, bool have_tol, keel::f64 tol_user,
                      keel::Allocator *mr)
{
    argcheck::requireFloat(A, "lsqminnorm", "A", 1);
    argcheck::requireFloat(B, "lsqminnorm", "B", 2);
    if (A.dims().ndim() > 2 || B.dims().ndim() > 2)
        throw Error("lsqminnorm: inputs must be 2D",
                    0, 0, "lsqminnorm", "", "numkit:lsqminnorm:Not2D");

    const keel::usize M = A.dims().rows();
    if (B.dims().rows() != M)
        throw Error("lsqminnorm: A and B must have same number of rows",
                    0, 0, "lsqminnorm", "", "numkit:lsqminnorm:DimMismatch");

    const bool wantSingle = detail::isSingleFloat(A) || detail::isSingleFloat(B);
    Value Ap = numkit::coerce::widenSingleToDouble(detail::pinv_impl(A, have_tol ? tol_user : -1.0, mr), mr);
    Value Bw = numkit::coerce::widenSingleToDouble(B, mr);
    const keel::usize N = Ap.dims().rows();
    const keel::usize nrhs = Bw.dims().cols();
    if (Ap.isComplex() || Bw.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto apc = coerce::viewComplex(Ap, scratch);
        const auto bwc = coerce::viewComplex(Bw, scratch);
        Value out = createComplexMatrix(N, nrhs, mr);
        if (N > 0 && M > 0 && nrhs > 0) {
            keel::linalg::blas::gemm(
                keel::linalg::MatrixTranspose::NoTrans,
                keel::linalg::MatrixTranspose::NoTrans,
                N, nrhs, M, keel::c64(1.0, 0.0),
                apc.data(), N, bwc.data(), M,
                keel::c64(0.0, 0.0), out.dataMut<keel::c64>(), N);
        }
        return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(out, mr), wantSingle, mr);
    }
    Value out = Value::matrix(N, nrhs, ValueType::DOUBLE, mr);
    if (N > 0 && M > 0 && nrhs > 0) {
        keel::linalg::blas::gemm(
            keel::linalg::MatrixTranspose::NoTrans,
            keel::linalg::MatrixTranspose::NoTrans,
            N, nrhs, M, 1.0,
            Ap.data<keel::f64>(), N, Bw.data<keel::f64>(), M,
            0.0, out.dataMut<keel::f64>(), N);
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace detail

void linsolve(const Value &a, const Value &b, const Value &opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "linsolve", "A", 1);
    argcheck::requireFloat(b, "linsolve", "B", 2);
    if (a.dims().ndim() != 2 || b.dims().ndim() != 2)
        throw Error("linsolve: A and B must be 2D matrices",
                    0, 0, "linsolve", "", "numkit:linsolve:notMatrix");

    bool optUT = false, optLT = false, optUHess = false;
    bool optSym = false, optPosDef = false, optRect = false, optTransA = false;
    if (!opts.isUnset() && !opts.isEmpty()) {
        if (!opts.isStruct() || opts.numel() != 1u)
            throw Error("linsolve: third argument OPTS must be a scalar struct",
                        0, 0, "linsolve", "", "numkit:linsolve:badOpts");
        keel::ArenaTemp oScratch = keel::get_scratch(mr);
        keel::Array<keel::String> names = structs::fieldNamesInOrder(opts, oScratch.allocator());
        keel::for_each(names.as_ref(), [&](const keel::String &fn) {
            const Value *fv = structs::tryField(opts, fn.as_ref());
            if (!fv || fv->numel() != 1u || fv->isComplex() ||
                (!fv->isLogical() && !fv->isNumeric())) {
                throw Error("linsolve: OPTS fields must be logical scalars",
                            0, 0, "linsolve", "", "numkit:linsolve:badOpts");
            }
            const keel::f64 raw = fv->toScalar();
            if (raw != 0.0 && raw != 1.0)
                throw Error("linsolve: OPTS fields must be true/false or 0/1 scalars",
                            0, 0, "linsolve", "", "numkit:linsolve:badOpts");
            const bool flag = (raw != 0.0);
            const keel::StringRef k = fn.as_ref();
            if      (k == "UT")     optUT = flag;
            else if (k == "LT")     optLT = flag;
            else if (k == "UHESS")  optUHess = flag;
            else if (k == "SYM")    optSym = flag;
            else if (k == "POSDEF") optPosDef = flag;
            else if (k == "RECT")   optRect = flag;
            else if (k == "TRANSA") optTransA = flag;
            else
                throw Error("linsolve: unknown field in OPTS struct",
                            0, 0, "linsolve", "", "numkit:linsolve:badOpts");
        });
        if ((optUT && optLT) || (optPosDef && !optSym) ||
            ((optUT || optLT) && (optSym || optPosDef || optUHess)) ||
            (optUHess && (optSym || optPosDef))) {
            throw Error("linsolve: incompatible fields in OPTS struct",
                        0, 0, "linsolve", "", "numkit:linsolve:badOpts");
        }
        keel::unused(optRect);
    }

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    Value Aw = a;
    if (optUT) Aw = triu(Aw, Value::scalar(0.0, mr), mr);
    else if (optLT) Aw = tril(Aw, Value::scalar(0.0, mr), mr);
    if (optTransA) Aw = pagectranspose(Aw, mr);

    const keel::usize m = keel::as<keel::usize>(Aw.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Aw.dims().dim(1));
    const keel::usize mb = keel::as<keel::usize>(b.dims().dim(0));
    const keel::usize nrhs = keel::as<keel::usize>(b.dims().dim(1));
    if ((optSym || optPosDef || optUHess) && m != n)
        throw Error("linsolve: OPTS requires square matrix A",
                    0, 0, "linsolve", "", "numkit:linsolve:badOpts");
    if (m != mb)
        throw Error("linsolve: A and B must have the same number of rows",
                    0, 0, "linsolve", "", "numkit:linsolve:badDims");

    Value X;
    if (m == 0u || n == 0u || nrhs == 0u) {
        X = Value::matrix(n, nrhs, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    } else if (Aw.isComplex() || b.isComplex()) {
        if (m < n) {
            throw Error("linsolve: complex wide matrices (m < n) deferred",
                        0, 0, "linsolve", "", "numkit:linsolve:wide");
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (wantSingle) {
            auto av = coerce::viewComplexSingle(Aw, scratch);
            auto bv = coerce::viewComplexSingle(b, scratch);
            Value out = createComplexSingleMatrixUninit(n, nrhs, mr);
            if (!keel::linalg::lapack::la_solve(m, n, nrhs, av.data(), m, bv.data(), m,
                                                out.dataMut<keel::c32>(), n, scratch.allocator())) {
                throw Error("linsolve: A is singular or rank-deficient",
                            0, 0, "linsolve", "", "numkit:linsolve:singular");
            }
            X = numkit::coerce::narrowComplex(out, mr);
        } else {
            keel::Array<keel::c64> A_buf = coerce::toComplexArray(Aw, scratch.allocator());
            keel::Array<keel::c64> B_buf = coerce::toComplexArray(b, scratch.allocator());
            Value out = createComplexMatrixUninit(n, nrhs, mr);
            if (!keel::linalg::lapack::la_solve(m, n, nrhs, A_buf.data(), m, B_buf.data(), m,
                                                out.dataMut<keel::c64>(), n, scratch.allocator())) {
                throw Error("linsolve: A is singular or rank-deficient",
                            0, 0, "linsolve", "", "numkit:linsolve:singular");
            }
            X = numkit::coerce::narrowComplex(out, mr);
        }
    } else if (wantSingle) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto av = coerce::viewSingle(Aw, scratch);
        auto bv = coerce::viewSingle(b, scratch);
        auto out = Value::matrixUninit(n, nrhs, ValueType::SINGLE, mr);
        if (!keel::linalg::lapack::la_solve(m, n, nrhs, av.data(), m, bv.data(), m,
                                            out.dataMut<keel::f32>(), n, scratch.allocator()))
            throw Error("linsolve: A is singular or rank-deficient",
                        0, 0, "linsolve", "", "numkit:linsolve:singular");
        X = keel::move(out);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto av = coerce::viewDouble(Aw, scratch);
        auto bv = coerce::viewDouble(b, scratch);
        auto out = Value::matrixUninit(n, nrhs, ValueType::DOUBLE, mr);
        if (!keel::linalg::lapack::la_solve(m, n, nrhs, av.data(), m, bv.data(), m,
                                            out.dataMut<keel::f64>(), n, scratch.allocator()))
            throw Error("linsolve: A is singular or rank-deficient",
                        0, 0, "linsolve", "", "numkit:linsolve:singular");
        X = keel::move(out);
    }

    if (!outs.empty()) outs[0] = keel::move(X);
    if (outs.size() >= 2u) {
        Value R = (m == n) ? rcond(Aw, mr) : rank(Aw, Value(), mr);
        outs[1] = numkit::coerce::narrowDoubleToSingleIf(R, wantSingle, mr);
    }
}

Value lsqminnorm(const Value &a, const Value &b, const Value &tol, keel::Allocator *mr)
{
    const bool have_tol = !tol.isUnset();
    const keel::f64 tol_user = have_tol ? tol.toScalar() : 0.0;
    return detail::lsqminnorm_impl(a, b, have_tol, tol_user, mr);
}

void lsqnonneg(const Value &c, const Value &d, const Value &opts,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opts);
    if (c.dims().ndim() > 2 || d.dims().ndim() > 2)
        throw Error("lsqnonneg: inputs must be 2D",
                    0, 0, "lsqnonneg", "", "numkit:lsqnonneg:Not2D");
    if (c.isComplex() || d.isComplex())
        throw Error("lsqnonneg: real-only inputs in v1",
                    0, 0, "lsqnonneg", "", "numkit:lsqnonneg:NoComplex");
    const keel::usize M = c.dims().rows();
    const keel::usize N = c.dims().cols();
    if (d.numel() != M)
        throw Error("lsqnonneg: C and d must have compatible sizes",
                    0, 0, "lsqnonneg", "", "numkit:lsqnonneg:DimMismatch");

    const bool wantSingle = c.type() == ValueType::SINGLE || d.type() == ValueType::SINGLE;
    Value Cw = numkit::coerce::widenSingleToDouble(c, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto db = coerce::viewDouble(d, scratch);

    Value x = Value::matrix(N, 1, ValueType::DOUBLE, mr);
    Value residual = Value::matrix(M, 1, ValueType::DOUBLE, mr);

    keel::linalg::NnlsStats st{};
    if (M == 0 || N == 0) {
        if (M > 0) {
            keel::copy_n(db.data(), M, residual.dataMut<keel::f64>());
            st.resnorm = keel::linalg::blas::dot(M, db.data(), db.data());
        }
        st.converged = true;
    } else {
        st = keel::linalg::lsqnonneg(
                 keel::MatRef<keel::f64>({Cw.data<keel::f64>(), M * N}, M, N),
                 db,
                 keel::MutArrayRef<keel::f64>(x.dataMut<keel::f64>(), N),
                 keel::MutArrayRef<keel::f64>(residual.dataMut<keel::f64>(), M),
                 mr).value_or(keel::linalg::NnlsStats{});
    }

    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(x, wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(Value::scalar(st.resnorm, mr), wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(residual, wantSingle, mr);
    if (outs.size() >= 4u) outs[3] = Value::scalar(1.0, mr);
    if (outs.size() >= 5u) {
        Value out_struct = structs::create(mr);
        structs::fieldMut(out_struct, "iterations") = Value::scalar(keel::as<keel::f64>(st.iterations), mr);
        structs::fieldMut(out_struct, "algorithm") = Value::fromString("active-set", mr);
        structs::fieldMut(out_struct, "message") = Value::fromString("Optimization terminated.", mr);
        outs[4] = keel::move(out_struct);
    }
}

} // namespace numkit::linalg
