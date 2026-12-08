// PRIVATE (src-level) internal declarations and helpers for modules/linalg.
// Never part of the public <numkit/linalg.hpp> API.

#pragma once

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <numkit/linalg.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::linalg::detail {

inline keel::f64 defaultRankTol(keel::usize m, keel::usize n, keel::f64 sigma_max, bool isSingle = false)
{
    const keel::f64 u = isSingle
        ? keel::as<keel::f64>(keel::ulp(keel::as<keel::f32>(sigma_max)))
        : keel::ulp(sigma_max);
    return keel::as<keel::f64>(keel::max(m, n)) * u;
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

} // namespace numkit::linalg::detail
