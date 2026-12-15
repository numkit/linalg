// eigs & svds: Subset of eigenvalues / singular values.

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
#include <keel/utf8.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace {

void parseSigmaOpt(const Value &sigma, keel::linalg::EigsSigmaMode &mode, keel::c64 &shiftVal)
{
    mode = keel::linalg::EigsSigmaMode::LargestAbs;
    shiftVal = keel::c64(0.0, 0.0);
    if (sigma.isUnset() || sigma.isEmpty()) return;

    if (sigma.isText()) {
        keel::String raw = sigma.toString();
        if (keel::linalg::parse_eigs_sigma_mode(raw.as_ref(), mode)) return;
        raw.to_ascii_lower_in_place();
        throw Error(keel::format("eigs: unknown sigma option '{}'", raw),
                    0, 0, "eigs", "", "numkit:eigs:badSigma");
    }
    if (sigma.isNumeric() && sigma.isScalar()) {
        mode = keel::linalg::EigsSigmaMode::Shift;
        shiftVal = sigma.isComplex() ? sigma.toComplexScalar() : keel::c64(sigma.toScalar(), 0.0);
    }
}

keel::Tuple<Value, Value> eig_auto(const Value &A, keel::Allocator *mr)
{
    if (!A.isComplex() && detail::isSymmetricApprox(A, 1e-10))
        return detail::eig_symmetric(A, mr);
    return detail::eig_general_VD(A, mr);
}

keel::Tuple<Value, Value> eigs_from_VD(const Value &V, const Value &D, keel::usize n,
                                       keel::usize k, const Value &sigma, bool wantSingle,
                                       keel::Allocator *mr)
{
    keel::linalg::EigsSigmaMode mode{};
    keel::c64 shift(0.0, 0.0);
    parseSigmaOpt(sigma, mode, shift);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value diagD = diagCol(D, scratch.allocator());
    auto Vk = createComplexMatrix(n, k, mr);
    auto Dk = createComplexMatrix(k, k, mr);
    keel::linalg::select_eigs_pairs(
        coerce::viewMatComplex(V, scratch), coerce::viewComplex(diagD, scratch),
        k, mode, shift,
        keel::MutMatRef<keel::c64>({Vk.dataMut<keel::c64>(), n * k}, n, k),
        keel::MutMatRef<keel::c64>({Dk.dataMut<keel::c64>(), k * k}, k, k),
        scratch.allocator());

    return {numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Vk, mr), wantSingle, mr),
            numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Dk, mr), wantSingle, mr)};
}

Value eigs_values_impl(const Value &A, keel::usize k, const Value &sigma, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "eigs", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("eigs: input must be a 2D matrix", 0, 0, "eigs", "", "numkit:eigs:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("eigs: matrix must be square", 0, 0, "eigs", "", "numkit:eigs:notSquare");

    const bool wantSingle = detail::isSingleFloat(A);
    if (n == 0 || k == 0)
        return Value::matrix(0, 1, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (k > n) k = n;

    keel::linalg::EigsSigmaMode mode{};
    keel::c64 shift(0.0, 0.0);
    parseSigmaOpt(sigma, mode, shift);

    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    Value ev = (Aw.isComplex() || !detail::isSymmetricApprox(Aw, 1e-10))
                   ? detail::eig_general_values(Aw, mr)
                   : detail::eig_values(Aw, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value out = createComplexMatrix(k, 1, mr);
    keel::linalg::select_eigs_values(
        coerce::viewComplex(ev, scratch), k, mode, shift,
        keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), k),
        scratch.allocator());

    return numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(out, mr), wantSingle, mr);
}

keel::Tuple<Value, Value> eigs_vd_impl(const Value &A, keel::usize k, const Value &sigma, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "eigs", "A", 1);
    if (A.dims().ndim() != 2)
        throw Error("eigs: input must be a 2D matrix", 0, 0, "eigs", "", "numkit:eigs:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)))
        throw Error("eigs: matrix must be square", 0, 0, "eigs", "", "numkit:eigs:notSquare");

    const bool wantSingle = detail::isSingleFloat(A);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0 || k == 0) {
        return {Value::matrix(0, 0, rtype, mr),
                Value::matrix(0, 0, rtype, mr)};
    }
    if (k > n) k = n;

    Value Aw = numkit::coerce::widenSingleToDouble(A, mr);
    auto [V, D] = eig_auto(Aw, mr);
    return eigs_from_VD(V, D, n, k, sigma, wantSingle, mr);
}

keel::Tuple<Value, Value> eigs_gen_vd_impl(const Value &A, const Value &B, keel::usize k,
                                           const Value &sigma, keel::Allocator *mr)
{
    argcheck::requireFloat(A, "eigs", "A", 1);
    argcheck::requireFloat(B, "eigs", "B", 2);
    if (A.dims().ndim() != 2 || B.dims().ndim() != 2)
        throw Error("eigs: inputs must be 2D matrices", 0, 0, "eigs", "", "numkit:eigs:notMatrix");
    const keel::usize n = keel::as<keel::usize>(A.dims().dim(0));
    if (n != keel::as<keel::usize>(A.dims().dim(1)) ||
        n != keel::as<keel::usize>(B.dims().dim(0)) ||
        n != keel::as<keel::usize>(B.dims().dim(1)))
        throw Error("eigs: A and B must be square matrices of the same size",
                    0, 0, "eigs", "", "numkit:eigs:notSquare");

    const bool wantSingle = detail::isSingleFloat(A) || detail::isSingleFloat(B);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0 || k == 0) {
        return {Value::matrix(0, 0, rtype, mr),
                Value::matrix(0, 0, rtype, mr)};
    }
    if (k > n) k = n;

    if (n > 96 && 2 * k < n && (sigma.isText())) {
        keel::String raw = sigma.toString();
        keel::StringRef sr = raw.as_ref();
        if (sr.equals_ignore_ascii_case("smallestabs") || sr.equals_ignore_ascii_case("sm")) {
            Value Vk, Dk;
            if (detail::try_eigs_generalized_smallestabs(A, B, k, Vk, Dk, mr))
                return {keel::move(Vk), keel::move(Dk)};
        }
    }

    auto [V, D] = detail::eig_generalized_VD(A, B, mr);
    return eigs_from_VD(V, D, n, k, sigma, wantSingle, mr);
}

Value eigs_gen_values_impl(const Value &A, const Value &B, keel::usize k,
                           const Value &sigma, keel::Allocator *mr)
{
    auto [V, D] = eigs_gen_vd_impl(A, B, k, sigma, mr);
    keel::unused(V);
    return diagCol(D, mr);
}

} // anonymous namespace

void eigs(const Value &a, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 6u, "eigs");

    bool hasB = false;
    if (!opts.empty() && !opts[0].isUnset() && !opts[0].isEmpty()
        && !opts[0].isText() && !opts[0].isStruct()) {
        if (!opts[0].isScalar()) {
            hasB = true;
        } else if (a.dims().rows() == 1 && a.dims().cols() == 1
                   && opts.size() >= 2u && !opts[1].isUnset()
                   && opts[1].isNumeric() && opts[1].isScalar()) {
            hasB = true;
        }
    }

    const keel::usize kIdx = hasB ? 1u : 0u;
    const keel::usize sigmaIdx = hasB ? 2u : 1u;

    keel::usize k = 6u;
    if (opts.size() > kIdx && !opts[kIdx].isUnset() && !opts[kIdx].isEmpty() && !opts[kIdx].isStruct()) {
        k = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(opts[kIdx], keel::as<keel::i32>(kIdx + 2u), "k", "eigs"),
            keel::as<keel::i32>(kIdx + 2u), "k", "eigs"));
    }

    Value sigma;
    if (opts.size() > sigmaIdx && !opts[sigmaIdx].isUnset() && !opts[sigmaIdx].isEmpty() && !opts[sigmaIdx].isStruct()) {
        sigma = opts[sigmaIdx];
    }

    const Value Ad = a.isSparse() ? SparseValueAccess::toFull(a, mr) : a;
    const Value Bd = (hasB && opts[0].isSparse()) ? SparseValueAccess::toFull(opts[0], mr) : (hasB ? opts[0] : Value());

    if (outs.size() <= 1u) {
        if (!outs.empty()) {
            outs[0] = hasB ? eigs_gen_values_impl(Ad, Bd, k, sigma, mr)
                           : eigs_values_impl(Ad, k, sigma, mr);
        }
        return;
    }

    auto [V, D] = hasB ? eigs_gen_vd_impl(Ad, Bd, k, sigma, mr)
                       : eigs_vd_impl(Ad, k, sigma, mr);
    outs[0] = keel::move(V);
    outs[1] = keel::move(D);
    if (outs.size() >= 3u) outs[2] = Value::scalar(0.0, mr);
}

void svds(const Value &a, const Value &k_val, const Value &sigma, const Value &opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opts);
    const Value Ad = a.isSparse() ? SparseValueAccess::toFull(a, mr) : a;
    argcheck::requireFloat(Ad, "svds", "A", 1);
    if (Ad.dims().ndim() != 2)
        throw Error("svds: input must be a 2D matrix", 0, 0, "svds", "", "numkit:svds:notMatrix");
    keel::usize k = (!k_val.isUnset() && !k_val.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(k_val, 2, "k", "svds"), 2, "k", "svds"))
        : 6u;

    bool wantSmallest = false;
    if (!sigma.isUnset() && !sigma.isEmpty()) {
        if (sigma.isText()) {
            keel::String s = sigma.toString();
            s.to_ascii_lower_in_place();
            if (s == "largest" || s == "l") {
                wantSmallest = false;
            } else if (s == "smallest" || s == "s" || s == "smallestnz") {
                wantSmallest = true;
            } else {
                throw Error(keel::format("svds: unknown sigma option '{}'", s),
                            0, 0, "svds", "", "numkit:svds:badSigma");
            }
        } else if (sigma.isNumeric() && sigma.isScalar() && !sigma.isComplex()) {
            const keel::f64 sv = sigma.toScalar();
            if (sv < 0.0 || keel::is_nan(sv))
                throw Error("svds: sigma must be non-negative",
                            0, 0, "svds", "", "numkit:svds:badSigma");
            wantSmallest = (sv == 0.0);
        } else {
            throw Error("svds: invalid sigma option",
                        0, 0, "svds", "", "numkit:svds:badSigma");
        }
    }

    const keel::usize m = keel::as<keel::usize>(Ad.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Ad.dims().dim(1));
    const keel::usize min_mn = keel::min(m, n);
    const bool wantSingle = detail::isSingleFloat(Ad);
    const ValueType rtype = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;

    if (outs.size() <= 1u) {
        if (min_mn == 0 || k == 0) {
            if (!outs.empty()) outs[0] = Value::matrix(0, 1, rtype, mr);
            return;
        }
        if (k > min_mn) k = min_mn;
        Value Aw = numkit::coerce::widenSingleToDouble(Ad, mr);
        Value sv = detail::svd_values(Aw, mr);
        const keel::usize offset = wantSmallest ? (min_mn - k) : 0u;
        Value out = Value::matrix(k, 1, ValueType::DOUBLE, mr);
        keel::copy(sv.data<keel::f64>() + offset, sv.data<keel::f64>() + offset + k, out.dataMut<keel::f64>());
        if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
        return;
    }

    if (min_mn == 0 || k == 0) {
        outs[0] = Value::matrix(m, 0, rtype, mr);
        outs[1] = Value::matrix(0, 0, rtype, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(n, 0, rtype, mr);
        if (outs.size() >= 4u) outs[3] = Value::scalar(0.0, mr);
        return;
    }
    if (k > min_mn) k = min_mn;

    Value Aw = numkit::coerce::widenSingleToDouble(Ad, mr);
    auto [U, S, V] = detail::svd_decompose(Aw, mr);
    const keel::usize offset = wantSmallest ? (min_mn - k) : 0u;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value sDiag = diagCol(S, scratch.allocator());
    Value Uk = sliceCols(U, offset, k, mr);
    Value Sk = fromDiag(keel::ArrayRef<keel::f64>(sDiag.data<keel::f64>() + offset, k),
                               k, k, ValueType::DOUBLE, mr);
    Value Vk = sliceCols(V, offset, k, mr);

    outs[0] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Uk, mr), wantSingle, mr);
    outs[1] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Sk, mr), wantSingle, mr);
    if (outs.size() >= 3u)
        outs[2] = numkit::coerce::narrowDoubleToSingleIf(numkit::coerce::narrowComplex(Vk, mr), wantSingle, mr);
    if (outs.size() >= 4u)
        outs[3] = Value::scalar(0.0, mr);
}

} // namespace numkit::linalg
