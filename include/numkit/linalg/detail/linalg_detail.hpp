// toolboxes/linalg/src/linalg_detail.hpp
//
// PRIVATE (src-level) header â€” NOT part of the public linalg API.
// Templated kernel access layer helpers for double & std::complex<double>.

#pragma once

#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/complex.h>
#include <keel/math.h>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>   // mtypeName (argcheck got-clauses)
#include <numkit/ops/blas.hpp>
#include <numkit/ops/coercions.hpp>

namespace numkit::linalg::detail {

inline keel::String shapeOf(const Value &v)
{
    return v.shapeString();
}

inline void requireDoubleInput(const Value &A, keel::StringRef fn,
                               keel::StringRef argName = "A",
                               keel::i32 argNum = 1)
{
    const ValueType t = A.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX || t == ValueType::SINGLE)
        return;
    throw Error(keel::format("{}: input {} ({}) must be a single, double or complex matrix "
                             "(got a {} {} array).",
                             fn, argNum, argName, A.shapeString(), mtypeName(t)),
                0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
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

inline void requireFloatOrLogicalInput(const Value &A, keel::StringRef fn,
                                       keel::StringRef argName = "A",
                                       keel::i32 argNum = 1)
{
    const ValueType t = A.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX
        || t == ValueType::SINGLE || t == ValueType::LOGICAL)
        return;
    throw Error(keel::format("{}: input {} ({}) must be a double, single or logical matrix "
                             "(got a {} {} array).",
                             fn, argNum, argName, A.shapeString(), mtypeName(t)),
                0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
}

inline Value coerceToDoubleMatrix(const Value &A, keel::Allocator *mr)
{
    const ValueType t = A.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return A;
    if (t == ValueType::SINGLE || t == ValueType::LOGICAL
        || t == ValueType::CHAR || isIntegerType(t)) {
        return ops::toDoubleArray(A, mr);
    }
    return A;
}

// 2-D requirement voiced per entry (pinv/orth/null/rank previously
// answered 3-D inputs with the internal svd diagnostic). pageHint names
// the page function the entry's family offers.
inline void require2DMatrix(const Value &A, keel::StringRef fn,
                            keel::StringRef argName = "A",
                            keel::StringRef pageHint = {})
{
    if (A.dims().ndim() == 2)
        return;
    keel::String msg = keel::format("{}: input 1 ({}) must be a 2-D matrix (argument is {})",
                                    fn, argName, shapeOf(A));
    if (!pageHint.empty())
        keel::format_into(msg, "; use {} to compute each N-D page separately", pageHint);
    msg.push_back('.');
    throw Error(keel::move(msg), 0, 0, fn, "",
                keel::format("numkit:{}:notMatrix", fn));
}

// Helper to determine if type is keel::Complex<T>
template <typename T>
struct is_complex { static constexpr bool value = false; };

template <typename T>
struct is_complex<keel::Complex<T>> { static constexpr bool value = true; };

template <typename T>
inline constexpr bool is_complex_v = is_complex<T>::value;

// Conjugate helper: conj for complex, identity for real
template <typename T>
inline T conj_if_complex(const T &val) {
    if constexpr (is_complex_v<T>) {
        return keel::conj(val);
    } else {
        return val;
    }
}

// Absolute value squared: |x|^2
template <typename T>
inline keel::f64 abs_sq(const T &val) {
    if constexpr (is_complex_v<T>) {
        return keel::norm(val);
    } else {
        return val * val;
    }
}

// Magnitude: |x|
template <typename T>
inline keel::f64 abs_val(const T &val) {
    if constexpr (is_complex_v<T>) {
        return keel::abs(val);
    } else {
        return keel::abs(val);
    }
}

// Real part helper
template <typename T>
inline keel::f64 real_part(const T &val) {
    if constexpr (is_complex_v<T>) {
        return val.real();
    } else {
        return val;
    }
}

// Data pointer accessors for Value
template <typename T>
inline const T *get_data(const Value &v) {
    if constexpr (is_complex_v<T>) {
        return v.complexData();
    } else {
        return v.doubleData();
    }
}

template <typename T>
inline T *get_data_mut(Value &v) {
    if constexpr (is_complex_v<T>) {
        return v.complexDataMut();
    } else {
        return v.doubleDataMut();
    }
}

// Value matrix factory for double / complex
template <typename T>
inline Value make_matrix(keel::usize rows, keel::usize cols,
                         keel::Allocator *mr = nullptr) {
    if constexpr (is_complex_v<T>) {
        return Value::complexMatrix(rows, cols, mr);
    } else {
        return Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    }
}

// Narrowing helper: converts a complex Value to a real Value if all imaginary parts are zero (+/- 0)
inline Value narrow_if_real(const Value &v, keel::Allocator *mr = nullptr) {
    return ops::narrowComplexIfReal(v, mr);
}

// In-place LU with partial pivoting on a column-major nÃ—n matrix (blocked dgetrf pattern).

} // namespace numkit::linalg::detail
