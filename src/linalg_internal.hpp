// PRIVATE (src-level) internal declarations and helpers for modules/linalg.
// Never part of the public <numkit/linalg.hpp> API.

#pragma once

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg/decomp_cache.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <numkit/linalg.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::linalg::detail {

[[nodiscard]] inline bool isSingleFloat(const Value &v) noexcept
{
    const ValueType t = v.type();
    return t == ValueType::SINGLE || t == ValueType::COMPLEX_SINGLE;
}

inline keel::f64 defaultRankTol(keel::usize m, keel::usize n, keel::f64 sigma_max, bool isSingle = false)
{
    const keel::f64 u = isSingle
        ? keel::as<keel::f64>(keel::ulp(keel::as<keel::f32>(sigma_max)))
        : keel::ulp(sigma_max);
    return keel::as<keel::f64>(keel::max(m, n)) * u;
}

/// Validate `2 + tail.size()` square float matrices of matching `n x n` dimensions,
/// packing them contiguously into `cpxPacked` (if any is complex) or `realPacked`.
inline void packSquareMatrixSequence(const Value &a0, const Value &a1,
                                     keel::ArrayRef<Value> tail, keel::StringRef fn,
                                     keel::usize &nOut, keel::usize &countOut,
                                     bool &anySingleOut, bool &anyComplexOut,
                                     keel::Array<keel::f64> &realPacked,
                                     keel::Array<keel::c64> &cpxPacked)
{
    countOut = 2u + tail.size();
    anySingleOut = false;
    anyComplexOut = false;

    auto getMat = [&](keel::usize idx) -> const Value & {
        if (idx == 0u) return a0;
        if (idx == 1u) return a1;
        return tail[idx - 2u];
    };

    for (keel::usize i = 0u; i < countOut; ++i) {
        const Value &m = getMat(i);
        argcheck::requireFloat(m, fn, "A", keel::as<keel::i32>(i + 1u));
        if (m.dims().ndim() != 2)
            throw Error(keel::format("{}: coefficient matrices must be 2D square", fn),
                        0, 0, fn, "", keel::format("numkit:{}:notMatrix", fn));
        if (isSingleFloat(m))
            anySingleOut = true;
        if (m.isComplex()) anyComplexOut = true;
    }

    nOut = keel::as<keel::usize>(a0.dims().dim(0));
    if (nOut != keel::as<keel::usize>(a0.dims().dim(1)))
        throw Error(keel::format("{}: coefficient matrices must be square", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notSquare", fn));
    for (keel::usize i = 1u; i < countOut; ++i) {
        const Value &m = getMat(i);
        if (keel::as<keel::usize>(m.dims().dim(0)) != nOut
            || keel::as<keel::usize>(m.dims().dim(1)) != nOut) {
            throw Error(keel::format("{}: all coefficient matrices must be n x n with matching n", fn),
                        0, 0, fn, "", keel::format("numkit:{}:shapeMismatch", fn));
        }
    }

    const keel::usize nn = nOut * nOut;
    if (anyComplexOut) {
        cpxPacked.resize(countOut * nn);
        if (nn > 0u) {
            for (keel::usize i = 0u; i < countOut; ++i)
                numkit::coerce::copyAsComplex(getMat(i), {cpxPacked.data() + i * nn, nn});
        }
    } else {
        realPacked.resize(countOut * nn);
        if (nn > 0u) {
            for (keel::usize i = 0u; i < countOut; ++i)
                numkit::coerce::copyAsDouble(getMat(i), {realPacked.data() + i * nn, nn});
        }
    }
}

// ── Internal typed kernels shared across src/*.cpp ───────────────────────────

Value norm_value(const Value &x, keel::f64 p, keel::Allocator *mr = nullptr);
Value norm_inf(const Value &x, keel::Allocator *mr = nullptr);
Value norm_fro(const Value &x, keel::Allocator *mr = nullptr);
Value vecnorm_impl(const Value &a, keel::f64 p, keel::i32 dim, keel::Allocator *mr = nullptr);
Value pinv_impl(const Value &a, keel::f64 tol, keel::Allocator *mr = nullptr);
Value lsqminnorm_impl(const Value &a, const Value &b, bool have_tol, keel::f64 tol_user, keel::Allocator *mr = nullptr);

keel::Tuple<Value, Value, Value> lu_decompose(const Value &a, keel::Allocator *mr = nullptr);
Value lu_combined(const Value &a, keel::Allocator *mr = nullptr);
keel::Tuple<Value, Value> qr_decompose(const Value &a, keel::Allocator *mr = nullptr);
Value qr_R_only(const Value &a, keel::Allocator *mr = nullptr);
keel::Tuple<Value, Value> qr_pivoted(const Value &a, keel::Array<keel::usize> &perm, keel::Allocator *mr = nullptr);
keel::Tuple<Value, Value, Value> svd_decompose(const Value &a, keel::Allocator *mr = nullptr);
Value svd_values(const Value &a, keel::Allocator *mr = nullptr);

bool isSymmetricApprox(const Value &a, keel::f64 tol);
keel::Tuple<Value, Value> eig_symmetric(const Value &a, keel::Allocator *mr = nullptr);
Value eig_values(const Value &a, keel::Allocator *mr = nullptr);
Value eig_general_values(const Value &a, keel::Allocator *mr = nullptr);
keel::Tuple<Value, Value> eig_general_VD(const Value &a, keel::Allocator *mr = nullptr);
Value eig_generalized_values(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
keel::Tuple<Value, Value> eig_generalized_VD(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
bool try_eigs_generalized_smallestabs(const Value &a, const Value &b, keel::usize k,
                                      Value &v_out, Value &d_out, keel::Allocator *mr = nullptr);
keel::Tuple<Value, Value> schur_sym(const Value &a, keel::Allocator *mr = nullptr);
keel::Tuple<Value, Value> schur_general(const Value &a, keel::Allocator *mr = nullptr);

Value cross_impl(const Value &a, const Value &b, keel::i32 dim, keel::Allocator *mr = nullptr);
Value dot_impl(const Value &a, const Value &b, keel::i32 dim, keel::Allocator *mr = nullptr);

void registerOperatorHooks(PluginContext &ctx);
void registerDecomposition(PluginContext &ctx);

// Shared decomposition internals (decomposition_class.cpp <-> decomposition_ops.cpp).
inline constexpr keel::StringRef kDecompClass = "decomposition";

struct DecompositionPayload final : NativePayload {
    keel::Arc<const keel::linalg::DecompFactors> factors;
    bool isConjTrans = false;
    keel::c64 scaleFactor{1.0, 0.0};
    bool scaleIsComplex = false;
    bool checkCondition = true;

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = alloc ? alloc : keel::default_allocator();
        auto cp = keel::make_arc_in<DecompositionPayload>(a);
        cp->factors = factors;
        cp->isConjTrans = isConjTrans;
        cp->scaleFactor = scaleFactor;
        cp->scaleIsComplex = scaleIsComplex;
        cp->checkCondition = checkCondition;
        return cp;
    }
};

inline keel::Allocator *decompCtxAllocator(CallContext &ctx) noexcept
{
    return ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
}

const DecompositionPayload &requireDecompConst(const Value &v, keel::StringRef caller);
DecompositionPayload &requireDecompMut(Value &v, keel::StringRef caller);
bool isDecompObject(const Value &v) noexcept;
Value makeDecompValue(keel::Arc<DecompositionPayload> payload, keel::Allocator *mr);
Value cloneDecompWithChanges(const DecompositionPayload &src, bool isConjTrans,
                             keel::c64 scaleFactor, bool scaleIsComplex,
                             bool checkCondition, keel::Allocator *mr);
Value doDecompMldivide(const Value &lhs, const Value &rhs, CallContext &ctx);
Value doDecompMrdivide(const Value &lhs, const Value &rhs, CallContext &ctx);
Value doDecompScaleMul(const Value &lhs, const Value &rhs, keel::StringRef caller, CallContext &ctx);
Value doDecompRdivide(const Value &lhs, const Value &rhs, CallContext &ctx);
Value doDecompLdivide(const Value &lhs, const Value &rhs, CallContext &ctx);

} // namespace numkit::linalg::detail
