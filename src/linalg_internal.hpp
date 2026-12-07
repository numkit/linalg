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

inline void require2DMatrix(const Value &A, keel::StringRef fn,
                            keel::StringRef argName = "A",
                            keel::StringRef pageHint = {})
{
    if (A.dims().ndim() == 2)
        return;
    keel::String msg = keel::format("{}: input 1 ({}) must be a 2-D matrix (argument is {})",
                                    fn, argName, A.shapeString());
    if (!pageHint.empty())
        keel::format_into(msg, "; use {} to compute each N-D page separately", pageHint);
    msg.push_back('.');
    throw Error(keel::move(msg), 0, 0, fn, "",
                keel::format("numkit:{}:notMatrix", fn));
}

inline Value widenSingleToDouble(const Value &v, keel::Allocator *mr = nullptr)
{
    return ops::widenSingleToDouble(v, mr);
}

inline Value narrowDoubleToSingle(const Value &v, keel::Allocator *mr = nullptr)
{
    return ops::narrowDoubleToSingle(v, mr);
}

inline Value narrowDoubleToSingleIf(const Value &v, bool wantSingle, keel::Allocator *mr = nullptr)
{
    return ops::narrowDoubleToSingleIf(v, wantSingle, mr);
}

inline Value coerceToDoubleMatrix(const Value &A, keel::Allocator *mr)
{
    const ValueType t = A.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return A;
    if (t == ValueType::SINGLE || t == ValueType::LOGICAL
        || t == ValueType::CHAR || isIntegerType(t))
        return ops::toDoubleArray(A, mr);
    return A;
}

inline Value narrow_if_real(const Value &v, keel::Allocator *mr = nullptr)
{
    return ops::narrowComplexIfReal(v, mr);
}

template <typename T>
struct is_complex { static constexpr bool value = false; };

template <typename T>
struct is_complex<keel::Complex<T>> { static constexpr bool value = true; };

template <typename T>
inline constexpr bool is_complex_v = is_complex<T>::value;

template <typename T>
inline const T *get_data(const Value &v)
{
    if constexpr (is_complex_v<T>)
        return v.complexData();
    else
        return v.doubleData();
}

template <typename T>
inline T *get_data_mut(Value &v)
{
    if constexpr (is_complex_v<T>)
        return v.complexDataMut();
    else
        return v.doubleDataMut();
}

template <typename T>
inline Value make_matrix(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr)
{
    if constexpr (is_complex_v<T>)
        return Value::complexMatrix(rows, cols, mr);
    else
        return Value::matrix(rows, cols, ValueType::DOUBLE, mr);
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
