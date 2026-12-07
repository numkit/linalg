// Vector and matrix norms: norm / vecnorm.

#include <keel/arena.h>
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
#include <numkit/value/value.hpp>

namespace numkit::linalg {

namespace {

bool isVectorShape(const Value &x)
{
    if (x.dims().ndim() != 2) return false;
    return x.dims().dim(0) == 1 || x.dims().dim(1) == 1;
}

} // anonymous namespace

namespace detail {

Value norm_value(const Value &x, keel::f64 p, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "norm", "x", 1);
    const bool wantSingle = x.type() == ValueType::SINGLE;
    if (x.numel() == 0)
        return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (isVectorShape(x)) {
        const keel::f64 res = x.isComplex()
            ? keel::linalg::vector_p_norm(x.viewComplex(scratch), p)
            : keel::linalg::vector_p_norm(x.viewDouble(scratch), p);
        return detail::narrowDoubleToSingleIf(Value::scalar(res, mr), wantSingle, mr);
    }

    if (x.dims().ndim() != 2)
        throw Error("norm: input must be vector or 2D matrix",
                    0, 0, "norm", "", "numkit:norm:badShape");

    if (p == 2.0) {
        auto sv = detail::svd_values(x, mr);
        if (sv.numel() == 0)
            return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
        const keel::f64 s0 = sv.viewDouble(scratch)[0];
        return detail::narrowDoubleToSingleIf(Value::scalar(s0, mr), wantSingle, mr);
    }
    if (p == 1.0) {
        const keel::f64 mx = x.isComplex()
            ? keel::linalg::matrix_norm_1(x.viewMatComplex(scratch))
            : keel::linalg::matrix_norm_1(x.viewMatDouble(scratch));
        return detail::narrowDoubleToSingleIf(Value::scalar(mx, mr), wantSingle, mr);
    }
    throw Error("norm: matrix p-norms only support 1, 2, inf, 'fro'",
                0, 0, "norm", "", "numkit:norm:badP");
}

Value norm_inf(const Value &x, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "norm", "x", 1);
    const bool wantSingle = x.type() == ValueType::SINGLE;
    if (x.numel() == 0)
        return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (isVectorShape(x)) {
        const keel::f64 inf = keel::Limits<keel::f64>::infinity();
        const keel::f64 mx = x.isComplex()
            ? keel::linalg::vector_p_norm(x.viewComplex(scratch), inf)
            : keel::linalg::vector_p_norm(x.viewDouble(scratch), inf);
        return detail::narrowDoubleToSingleIf(Value::scalar(mx, mr), wantSingle, mr);
    }
    if (x.dims().ndim() != 2)
        throw Error("norm: input must be vector or 2D matrix",
                    0, 0, "norm", "", "numkit:norm:badShape");
    const keel::f64 mx = x.isComplex()
        ? keel::linalg::matrix_norm_inf(x.viewMatComplex(scratch))
        : keel::linalg::matrix_norm_inf(x.viewMatDouble(scratch));
    return detail::narrowDoubleToSingleIf(Value::scalar(mx, mr), wantSingle, mr);
}

Value norm_fro(const Value &x, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "norm", "x", 1);
    const bool wantSingle = x.type() == ValueType::SINGLE;
    const keel::usize n = x.numel();
    if (n == 0)
        return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 res = x.isComplex()
        ? keel::linalg::matrix_norm_fro(keel::MatRef<keel::c64>(x.viewComplex(scratch), n, 1u))
        : keel::linalg::matrix_norm_fro(keel::MatRef<keel::f64>(x.viewDouble(scratch), n, 1u));
    return detail::narrowDoubleToSingleIf(Value::scalar(res, mr), wantSingle, mr);
}

Value vecnorm_impl(const Value &A, keel::f64 p, keel::i32 dim, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "vecnorm", "A", 1);
    if (A.dims().is3D())
        throw Error("vecnorm: 3-D arrays not supported",
                    0, 0, "vecnorm", "", "numkit:vecnorm:3D");
    const bool wantSingle = A.type() == ValueType::SINGLE;
    const keel::usize R = A.dims().rows();
    const keel::usize C = A.dims().cols();

    if (dim == 0) {
        if (R == 0 && C == 0) dim = 1;
        else if (R != 1)      dim = 1;
        else                  dim = 2;
    }
    if (dim != 1 && dim != 2)
        throw Error("vecnorm: dim must be 1 or 2",
                    0, 0, "vecnorm", "", "numkit:vecnorm:BadDim");

    if (R == 0 && C == 0)
        return detail::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (dim == 1) {
        Value out = Value::matrix(1, C, ValueType::DOUBLE, mr);
        if (C == 0) return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
        keel::MutArrayRef<keel::f64> outRef(out.doubleDataMut(), C);
        if (A.isComplex())
            keel::linalg::vecnorm_2d(A.viewMatComplex(scratch), p, 0u, outRef);
        else
            keel::linalg::vecnorm_2d(A.viewMatDouble(scratch), p, 0u, outRef);
        return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
    Value out = Value::matrix(R, 1, ValueType::DOUBLE, mr);
    if (R == 0) return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
    keel::MutArrayRef<keel::f64> outRef(out.doubleDataMut(), R);
    if (A.isComplex())
        keel::linalg::vecnorm_2d(A.viewMatComplex(scratch), p, 1u, outRef);
    else
        keel::linalg::vecnorm_2d(A.viewMatDouble(scratch), p, 1u, outRef);
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace detail

Value norm(const Value &x, const Value &p, keel::Allocator *mr)
{
    if (p.isUnset())
        return detail::norm_value(x, 2.0, mr);
    if (p.isChar() || p.isString()) {
        const keel::String s = p.toString();
        if (s.equals_ignore_ascii_case("fro"))
            return detail::norm_fro(x, mr);
        if (s.equals_ignore_ascii_case("inf"))
            return detail::norm_inf(x, mr);
        throw Error("norm: string p must be 'fro' or 'inf'",
                    0, 0, "norm", "", "numkit:norm:badStringP");
    }
    const keel::f64 pv = p.toScalar();
    if (keel::is_inf(pv)) {
        if (pv > 0.0)
            return detail::norm_inf(x, mr);
        const bool isVec = !x.dims().is3D()
                           && (x.dims().rows() <= 1 || x.dims().cols() <= 1);
        if (!isVec)
            throw Error("norm: the only matrix norms available are 1, 2, Inf, and 'fro'",
                        0, 0, "norm", "", "numkit:norm:badMatrixP");
        return detail::vecnorm_impl(x, pv, 0, mr);
    }
    return detail::norm_value(x, pv, mr);
}

Value vecnorm(const Value &x, const Value &p, const Value &dim, keel::Allocator *mr)
{
    const keel::f64 pv = p.isUnset() ? 2.0 : p.toScalar();
    const keel::i32 dv = dim.isUnset() ? 0 : argcheck::dimArg(dim, "vecnorm");
    return detail::vecnorm_impl(x, pv, dv, mr);
}

} // namespace numkit::linalg
