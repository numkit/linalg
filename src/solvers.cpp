// Linear-system solvers: linsolve, lsqminnorm, lsqnonneg.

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
    Value Ap = numkit::widenSingleToDouble(detail::pinv_impl(A, have_tol ? tol_user : -1.0, mr), mr);
    Value Bw = numkit::widenSingleToDouble(B, mr);
    const keel::usize N = Ap.dims().rows();
    const keel::usize nrhs = Bw.dims().cols();
    if (Ap.isComplex() || Bw.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto apc = Ap.viewComplex(scratch);
        const auto bwc = Bw.viewComplex(scratch);
        Value out = Value::complexMatrix(N, nrhs, mr);
        if (N > 0 && M > 0 && nrhs > 0) {
            keel::linalg::blas::gemm(
                keel::linalg::MatrixTranspose::NoTrans,
                keel::linalg::MatrixTranspose::NoTrans,
                N, nrhs, M, keel::c64(1.0, 0.0),
                apc.data(), N, bwc.data(), M,
                keel::c64(0.0, 0.0), out.complexDataMut(), N);
        }
        return numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(out, mr), wantSingle, mr);
    }
    Value out = Value::matrix(N, nrhs, ValueType::DOUBLE, mr);
    if (N > 0 && M > 0 && nrhs > 0) {
        keel::linalg::blas::gemm(
            keel::linalg::MatrixTranspose::NoTrans,
            keel::linalg::MatrixTranspose::NoTrans,
            N, nrhs, M, 1.0,
            Ap.doubleData(), N, Bw.doubleData(), M,
            0.0, out.doubleDataMut(), N);
    }
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace detail

Value linsolve(const Value &a, const Value &b, const Value &opts, keel::Allocator *mr)
{
    (void)opts;
    argcheck::requireFloat(a, "linsolve", "A", 1);
    argcheck::requireFloat(b, "linsolve", "B", 2);
    if (a.dims().ndim() != 2 || b.dims().ndim() != 2)
        throw Error("linsolve: A and B must be 2D matrices",
                    0, 0, "linsolve", "", "numkit:linsolve:notMatrix");
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    const keel::usize mb = keel::as<keel::usize>(b.dims().dim(0));
    const keel::usize nrhs = keel::as<keel::usize>(b.dims().dim(1));
    if (m != mb)
        throw Error("linsolve: A and B must have the same number of rows",
                    0, 0, "linsolve", "", "numkit:linsolve:badDims");

    const bool wantSingle = detail::isSingleFloat(a) || detail::isSingleFloat(b);
    Value Aw = numkit::widenSingleToDouble(a, mr);
    Value Bw = numkit::widenSingleToDouble(b, mr);

    if (Aw.isComplex() || Bw.isComplex()) {
        if (m < n) {
            throw Error("linsolve: complex wide matrices (m < n) deferred",
                        0, 0, "linsolve", "", "numkit:linsolve:wide");
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::c64> A_buf = Aw.toComplexArray(scratch.allocator());
        keel::Array<keel::c64> B_buf = Bw.toComplexArray(scratch.allocator());

        Value out = Value::complexMatrix(n, nrhs, mr);
        if (!keel::linalg::lapack::la_solve(m, n, nrhs, A_buf.data(), m, B_buf.data(), m,
                                            out.complexDataMut(), n, mr)) {
            throw Error("linsolve: A is singular or rank-deficient",
                        0, 0, "linsolve", "", "numkit:linsolve:singular");
        }
        return numkit::narrowDoubleToSingleIf(numkit::narrowComplexIfReal(out, mr), wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto out = Value::matrix(n, nrhs, ValueType::DOUBLE, mr);
    if (!keel::linalg::lapack::la_solve(m, n, nrhs, Aw.doubleData(), m, Bw.doubleData(), m,
                                        out.doubleDataMut(), n, scratch.allocator()))
        throw Error("linsolve: A is singular or rank-deficient",
                    0, 0, "linsolve", "", "numkit:linsolve:singular");
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
    (void)opts;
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
    Value Cw = numkit::widenSingleToDouble(c, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto db = d.viewDouble(scratch);

    Value x = Value::matrix(N, 1, ValueType::DOUBLE, mr);
    Value residual = Value::matrix(M, 1, ValueType::DOUBLE, mr);

    keel::linalg::NnlsStats st{};
    if (M == 0 || N == 0) {
        if (M > 0) {
            keel::copy_n(db.data(), M, residual.doubleDataMut());
            st.resnorm = keel::linalg::blas::dot(M, db.data(), db.data());
        }
        st.converged = true;
    } else {
        st = keel::linalg::lsqnonneg(
                 keel::MatRef<keel::f64>({Cw.doubleData(), M * N}, M, N),
                 db,
                 keel::MutArrayRef<keel::f64>(x.doubleDataMut(), N),
                 keel::MutArrayRef<keel::f64>(residual.doubleDataMut(), M),
                 mr).value_or(keel::linalg::NnlsStats{});
    }

    if (!outs.empty()) outs[0] = numkit::narrowDoubleToSingleIf(x, wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::narrowDoubleToSingleIf(Value::scalar(st.resnorm, mr), wantSingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::narrowDoubleToSingleIf(residual, wantSingle, mr);
    if (outs.size() >= 4u) outs[3] = Value::scalar(1.0, mr);
    if (outs.size() >= 5u) {
        Value out_struct = Value::structure(mr);
        out_struct.field("iterations") = Value::scalar(keel::as<keel::f64>(st.iterations), mr);
        out_struct.field("algorithm") = Value::fromString("active-set", mr);
        out_struct.field("message") = Value::fromString("Optimization terminated.", mr);
        outs[4] = keel::move(out_struct);
    }
}

} // namespace numkit::linalg
