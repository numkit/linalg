// Vector and matrix norms: norm / vecnorm.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/linalg.hpp>
#include <numkit/value/sparse_ops.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace detail {

Value norm_value(const Value &x, keel::f64 p, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "norm", "x", 1);
    const bool wantSingle = detail::isSingleFloat(x);
    if (x.numel() == 0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.dims().isVector()) {
        const keel::f64 res = x.isComplex()
            ? keel::linalg::vector_p_norm(coerce::viewComplex(x, scratch), p)
            : keel::linalg::vector_p_norm(coerce::viewDouble(x, scratch), p);
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(res, mr), wantSingle, mr);
    }

    if (x.dims().ndim() != 2)
        throw Error("norm: input must be vector or 2D matrix",
                    0, 0, "norm", "", "numkit:norm:badShape");

    if (p == 2.0) {
        auto sv = detail::svd_values(x, mr);
        if (sv.numel() == 0)
            return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
        const keel::f64 s0 = coerce::viewDouble(sv, scratch)[0];
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(s0, mr), wantSingle, mr);
    }
    if (p == 1.0) {
        const keel::f64 mx = x.isComplex()
            ? keel::linalg::matrix_norm_1(coerce::viewMatComplex(x, scratch))
            : keel::linalg::matrix_norm_1(coerce::viewMatDouble(x, scratch));
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(mx, mr), wantSingle, mr);
    }
    throw Error("norm: matrix p-norms only support 1, 2, inf, 'fro'",
                0, 0, "norm", "", "numkit:norm:badP");
}

Value norm_inf(const Value &x, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "norm", "x", 1);
    const bool wantSingle = detail::isSingleFloat(x);
    if (x.numel() == 0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.dims().isVector()) {
        const keel::f64 inf = keel::Limits<keel::f64>::infinity();
        const keel::f64 mx = x.isComplex()
            ? keel::linalg::vector_p_norm(coerce::viewComplex(x, scratch), inf)
            : keel::linalg::vector_p_norm(coerce::viewDouble(x, scratch), inf);
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(mx, mr), wantSingle, mr);
    }
    if (x.dims().ndim() != 2)
        throw Error("norm: input must be vector or 2D matrix",
                    0, 0, "norm", "", "numkit:norm:badShape");
    const keel::f64 mx = x.isComplex()
        ? keel::linalg::matrix_norm_inf(coerce::viewMatComplex(x, scratch))
        : keel::linalg::matrix_norm_inf(coerce::viewMatDouble(x, scratch));
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(mx, mr), wantSingle, mr);
}

Value norm_fro(const Value &x, keel::Allocator *mr)
{
    argcheck::requireFloat(x, "norm", "x", 1);
    const bool wantSingle = detail::isSingleFloat(x);
    const keel::usize n = x.numel();
    if (n == 0)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 res = x.isComplex()
        ? keel::linalg::matrix_norm_fro(keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), n, 1u))
        : keel::linalg::matrix_norm_fro(keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), n, 1u));
    return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(res, mr), wantSingle, mr);
}

Value vecnorm_impl(const Value &A, keel::f64 p, keel::i32 dim, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "vecnorm", "A", 1);
    if (keel::is_nan(p) || p <= 0.0)
        throw Error("vecnorm: norm type p must be a positive scalar or Inf",
                    0, 0, "vecnorm", "", "numkit:vecnorm:invalidP");
    const bool wantSingle = detail::isSingleFloat(A);
    const auto &dims = A.dims();
    const keel::i32 nd = dims.ndim();

    if (dim == 0) {
        if (nd == 2 && dims.rows() == 0u && dims.cols() == 0u)
            dim = 1;
        else
            dim = dims.firstNonSingletonDim();
    }
    if (dim < 1)
        throw Error("vecnorm: dim must be a positive integer",
                    0, 0, "vecnorm", "", "numkit:vecnorm:BadDim");

    if (nd == 2 && dims.rows() == 0u && dims.cols() == 0u && A.numel() == 0u)
        return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(0.0, mr), wantSingle, mr);

    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (dim > nd) {
        if (A.numel() == 0u)
            return Value::forDims(dims, rtype, mr);
        Value out = Value::forDims(dims, ValueType::DOUBLE, mr);
        keel::MutArrayRef<keel::f64> outRef(out.dataMut<keel::f64>(), A.numel());
        if (A.isComplex()) {
            const keel::ArrayRef<keel::c64> av = coerce::viewComplex(A, scratch);
            keel::linalg::vecnorm_2d(keel::MatRef<keel::c64>(av, 1u, A.numel()), p, 0u, outRef);
        } else {
            const keel::ArrayRef<keel::f64> av = coerce::viewDouble(A, scratch);
            keel::linalg::vecnorm_2d(keel::MatRef<keel::f64>(av, 1u, A.numel()), p, 0u, outRef);
        }
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    const keel::usize axis = keel::as<keel::usize>(dim - 1);
    const keel::usize len = keel::as<keel::usize>(dims.dim(dim - 1));
    keel::usize lead = 1u, trail = 1u;
    {
        keel::Array<keel::usize> dIdx(keel::as<keel::usize>(nd), scratch.allocator());
        keel::iota(dIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(dIdx.as_ref(), [&](keel::usize d0) {
            const keel::usize ext = keel::as<keel::usize>(dims.dim(keel::as<keel::i32>(d0)));
            if (d0 < axis) lead *= ext;
            else if (d0 > axis) trail *= ext;
        });
    }

    const Dims outDims = dims.withDim(dim - 1, 1u);
    Value out = Value::forDims(outDims, ValueType::DOUBLE, mr);
    if (lead == 0u || trail == 0u || len == 0u)
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);

    keel::Array<keel::usize> tIdx(trail, scratch.allocator());
    keel::iota(tIdx.as_mut_ref(), keel::usize{0});
    const keel::usize pageIn = lead * len;
    keel::f64 *op = out.dataMut<keel::f64>();
    if (A.isComplex()) {
        const keel::c64 *ap = coerce::viewComplex(A, scratch).data();
        keel::for_each(tIdx.as_ref(), [&](keel::usize t) {
            keel::linalg::vecnorm_2d(
                keel::MatRef<keel::c64>({ap + t * pageIn, pageIn}, lead, len),
                p, 1u, keel::MutArrayRef<keel::f64>(op + t * lead, lead));
        });
    } else {
        const keel::f64 *ap = coerce::viewDouble(A, scratch).data();
        keel::for_each(tIdx.as_ref(), [&](keel::usize t) {
            keel::linalg::vecnorm_2d(
                keel::MatRef<keel::f64>({ap + t * pageIn, pageIn}, lead, len),
                p, 1u, keel::MutArrayRef<keel::f64>(op + t * lead, lead));
        });
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace detail

Value norm(const Value &x, const Value &p, keel::Allocator *mr)
{
    if (x.isSparse())
        return Value::scalar(numkit::sparseNorm(x, p), mr);
    if (p.isUnset())
        return detail::norm_value(x, 2.0, mr);
    if (p.isText()) {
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
        const bool isVec = (x.dims().ndim() == 2)
                           && (x.dims().rows() <= 1 || x.dims().cols() <= 1);
        if (!isVec)
            throw Error("norm: the only matrix norms available are 1, 2, Inf, and 'fro'",
                        0, 0, "norm", "", "numkit:norm:badMatrixP");
        return detail::norm_value(x, pv, mr);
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
