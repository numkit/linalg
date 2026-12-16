// Matrix-structure predicates and bandwidth queries.

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/linalg.hpp>
#include <numkit/value/sparse_ops.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace {

bool isbandedImpl(const Value &A, keel::i64 lower, keel::i64 upper)
{
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    return A.isComplex()
        ? keel::linalg::is_banded(coerce::viewMatComplex(A, scratch), lower, upper)
        : keel::linalg::is_banded(coerce::viewMatDouble(A, scratch), lower, upper);
}

bool issymmetricImpl(const Value &A, bool skew)
{
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    return A.isComplex()
        ? keel::linalg::is_symmetric_exact(coerce::viewMatComplex(A, scratch), skew)
        : keel::linalg::is_symmetric_exact(coerce::viewMatDouble(A, scratch), skew);
}

bool ishermitianImpl(const Value &A, bool skew)
{
    if (!A.isComplex()) return issymmetricImpl(A, skew);
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    return keel::linalg::is_hermitian_exact(coerce::viewMatComplex(A, scratch), skew);
}

keel::Pair<keel::i64, keel::i64> bandwidthImpl(const Value &A)
{
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    return A.isComplex()
        ? keel::linalg::matrix_bandwidth(coerce::viewMatComplex(A, scratch))
        : keel::linalg::matrix_bandwidth(coerce::viewMatDouble(A, scratch));
}

bool parseSkewOpt(const Value &v, keel::StringRef who)
{
    if (v.isUnset()) return false;
    if (!v.isText())
        throw Error(keel::format_small<128>("{}: option must be 'skew' or 'nonskew'", who),
                    0, 0, who, "", keel::format_small<64>("numkit:{}:BadOpt", who));
    const keel::String s = v.toString();
    if (s == "skew") return true;
    if (s == "nonskew") return false;
    throw Error(keel::format_small<128>("{}: option must be 'skew' or 'nonskew'", who),
                0, 0, who, "", keel::format_small<64>("numkit:{}:BadOpt", who));
}

} // anonymous namespace

Value isbanded(const Value &a, const Value &lower, const Value &upper, keel::Allocator *mr)
{
    constexpr argcheck::ClassMask kMask = argcheck::kFloat | argcheck::classMaskOf(argcheck::ClsLog);
    argcheck::require(a, "isbanded", "A", 1, kMask);
    const keel::i64 lo = argcheck::expectedInteger(
        argcheck::expectedReal(lower, 2, "lower", "isbanded"), 2, "lower", "isbanded");
    const keel::i64 up = argcheck::expectedInteger(
        argcheck::expectedReal(upper, 3, "upper", "isbanded"), 3, "upper", "isbanded");
    if (a.dims().ndim() > 2)
        return Value::logicalScalar(false, mr);
    if (lo < 0 || up < 0)
        throw Error("isbanded: bandwidths must be non-negative",
                    0, 0, "isbanded", "", "numkit:isbanded:NegBand");
    return Value::logicalScalar(isbandedImpl(a, lo, up), mr);
}

Value isdiag(const Value &a, keel::Allocator *mr)
{
    constexpr argcheck::ClassMask kMask = argcheck::kFloat | argcheck::classMaskOf(argcheck::ClsLog);
    argcheck::require(a, "isdiag", "A", 1, kMask);
    if (a.dims().ndim() > 2)
        return Value::logicalScalar(false, mr);
    if (a.isSparse())
        return Value::logicalScalar(numkit::sparseIsDiag(a), mr);
    return Value::logicalScalar(isbandedImpl(a, 0, 0), mr);
}

Value istril(const Value &a, keel::Allocator *mr)
{
    constexpr argcheck::ClassMask kMask = argcheck::kFloat | argcheck::classMaskOf(argcheck::ClsLog);
    argcheck::require(a, "istril", "A", 1, kMask);
    if (a.dims().ndim() > 2)
        return Value::logicalScalar(false, mr);
    if (a.isSparse())
        return Value::logicalScalar(numkit::sparseIsTril(a), mr);
    const keel::i64 R = keel::as<keel::i64>(a.dims().rows());
    return Value::logicalScalar(isbandedImpl(a, R, 0), mr);
}

Value istriu(const Value &a, keel::Allocator *mr)
{
    constexpr argcheck::ClassMask kMask = argcheck::kFloat | argcheck::classMaskOf(argcheck::ClsLog);
    argcheck::require(a, "istriu", "A", 1, kMask);
    if (a.dims().ndim() > 2)
        return Value::logicalScalar(false, mr);
    if (a.isSparse())
        return Value::logicalScalar(numkit::sparseIsTriu(a), mr);
    const keel::i64 C = keel::as<keel::i64>(a.dims().cols());
    return Value::logicalScalar(isbandedImpl(a, 0, C), mr);
}

Value issymmetric(const Value &a, const Value &skew_opt, keel::Allocator *mr)
{
    constexpr argcheck::ClassMask kMask = argcheck::kFloat | argcheck::classMaskOf(argcheck::ClsLog);
    argcheck::require(a, "issymmetric", "A", 1, kMask);
    if (a.dims().ndim() > 2)
        return Value::logicalScalar(false, mr);
    const bool skew = parseSkewOpt(skew_opt, "issymmetric");
    if (a.isSparse())
        return Value::logicalScalar(numkit::sparseIsSymmetric(a, skew), mr);
    return Value::logicalScalar(issymmetricImpl(a, skew), mr);
}

Value ishermitian(const Value &a, const Value &skew_opt, keel::Allocator *mr)
{
    constexpr argcheck::ClassMask kMask = argcheck::kFloat | argcheck::classMaskOf(argcheck::ClsLog);
    argcheck::require(a, "ishermitian", "A", 1, kMask);
    if (a.dims().ndim() > 2)
        return Value::logicalScalar(false, mr);
    const bool skew = parseSkewOpt(skew_opt, "ishermitian");
    if (a.isSparse())
        return Value::logicalScalar(numkit::sparseIsHermitian(a, skew), mr);
    return Value::logicalScalar(ishermitianImpl(a, skew), mr);
}

void bandwidth(const Value &a, const Value &type_opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    constexpr argcheck::ClassMask kMask = argcheck::kFloat | argcheck::classMaskOf(argcheck::ClsLog);
    argcheck::require(a, "bandwidth", "A", 1, kMask);
    argcheck::require2DMatrix(a, "bandwidth", "A", 1, "Not2D");
    auto [lo, up] = bandwidthImpl(a);
    if (!type_opt.isUnset()) {
        if (!type_opt.isText())
            throw Error("bandwidth: option must be 'lower' or 'upper'",
                        0, 0, "bandwidth", "", "numkit:bandwidth:BadOpt");
        const keel::String which = type_opt.toString();
        if (outs.empty()) return;
        if (which == "lower") { outs[0] = Value::scalar(keel::as<keel::f64>(lo), mr); return; }
        if (which == "upper") { outs[0] = Value::scalar(keel::as<keel::f64>(up), mr); return; }
        throw Error("bandwidth: option must be 'lower' or 'upper'",
                    0, 0, "bandwidth", "", "numkit:bandwidth:BadOpt");
    }
    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(lo), mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(up), mr);
}

} // namespace numkit::linalg
