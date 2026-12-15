// Matrix factor updates and downdates: cholupdate, qrupdate, qrinsert, qrdelete.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <numkit/linalg.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg {

namespace {

keel::Tuple<Value, Value>
qrinsert_col(const Value &Q, const Value &R, keel::usize k_1based, const Value &x,
             keel::Allocator *mr)
{
    if (Q.dims().ndim() != 2 || R.dims().ndim() != 2)
        throw Error("qrinsert: Q and R must be 2D matrices",
                    0, 0, "qrinsert", "", "numkit:qrinsert:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Q.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(R.dims().dim(1));
    if (keel::as<keel::usize>(Q.dims().dim(1)) != m
        || keel::as<keel::usize>(R.dims().dim(0)) != m)
        throw Error("qrinsert: Q must be m x m and R must be m x n",
                    0, 0, "qrinsert", "", "numkit:qrinsert:badShape");
    if (x.numel() != m)
        throw Error("qrinsert: x must have length size(Q, 1)",
                    0, 0, "qrinsert", "", "numkit:qrinsert:badX");
    if (k_1based < 1 || k_1based > n + 1)
        throw Error("qrinsert: k must be in 1..n+1",
                    0, 0, "qrinsert", "", "numkit:qrinsert:badK");

    const bool wantSingle = (Q.type() == ValueType::SINGLE || R.type() == ValueType::SINGLE
                             || x.type() == ValueType::SINGLE);
    const Value Qw = numkit::coerce::widenSingleToDouble(Q, mr);
    const Value Rw = numkit::coerce::widenSingleToDouble(R, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xb = coerce::viewDouble(x, scratch);

    auto Q1 = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto R1 = Value::matrix(m, n + 1, ValueType::DOUBLE, mr);
    if (m > 0) {
        keel::discard(keel::linalg::qr_insert_col(
            keel::MatRef<keel::f64>({Qw.data<keel::f64>(), m * m}, m, m),
            (n > 0) ? keel::MatRef<keel::f64>({Rw.data<keel::f64>(), m * n}, m, n) : keel::MatRef<keel::f64>{},
            k_1based - 1,
            xb,
            keel::MutMatRef<keel::f64>({Q1.dataMut<keel::f64>(), m * m}, m, m),
            keel::MutMatRef<keel::f64>({R1.dataMut<keel::f64>(), m * (n + 1)}, m, n + 1),
            mr));
    }
    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(Q1, wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(R1, wantSingle, mr));
}

keel::Tuple<Value, Value>
qrinsert_row(const Value &Q, const Value &R, keel::usize k_1based, const Value &x,
             keel::Allocator *mr)
{
    if (Q.dims().ndim() != 2 || R.dims().ndim() != 2)
        throw Error("qrinsert: Q and R must be 2D matrices",
                    0, 0, "qrinsert", "", "numkit:qrinsert:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Q.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(R.dims().dim(1));
    if (keel::as<keel::usize>(Q.dims().dim(1)) != m
        || keel::as<keel::usize>(R.dims().dim(0)) != m)
        throw Error("qrinsert: Q must be m by m and R must be m by n",
                    0, 0, "qrinsert", "", "numkit:qrinsert:badShape");
    if (x.numel() != n)
        throw Error("qrinsert: x must have length size(R, 2) for 'row'",
                    0, 0, "qrinsert", "", "numkit:qrinsert:badX");
    if (k_1based < 1 || k_1based > m + 1)
        throw Error("qrinsert: j must be in 1..m+1 for 'row'",
                    0, 0, "qrinsert", "", "numkit:qrinsert:badK");

    const bool wantSingle = (Q.type() == ValueType::SINGLE || R.type() == ValueType::SINGLE
                             || x.type() == ValueType::SINGLE);
    const Value Qw = numkit::coerce::widenSingleToDouble(Q, mr);
    const Value Rw = numkit::coerce::widenSingleToDouble(R, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xb = coerce::viewDouble(x, scratch);

    auto Q1 = Value::matrix(m + 1, m + 1, ValueType::DOUBLE, mr);
    auto R1 = Value::matrix(m + 1, n, ValueType::DOUBLE, mr);
    keel::discard(keel::linalg::qr_insert_row(
        (m > 0) ? keel::MatRef<keel::f64>({Qw.data<keel::f64>(), m * m}, m, m) : keel::MatRef<keel::f64>{},
        (m > 0 && n > 0) ? keel::MatRef<keel::f64>({Rw.data<keel::f64>(), m * n}, m, n) : keel::MatRef<keel::f64>{},
        k_1based - 1,
        xb,
        keel::MutMatRef<keel::f64>({Q1.dataMut<keel::f64>(), (m + 1) * (m + 1)}, m + 1, m + 1),
        (n > 0) ? keel::MutMatRef<keel::f64>({R1.dataMut<keel::f64>(), (m + 1) * n}, m + 1, n) : keel::MutMatRef<keel::f64>{}));
    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(Q1, wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(R1, wantSingle, mr));
}

keel::Tuple<Value, Value>
qrdelete_col(const Value &Q, const Value &R, keel::usize k_1based,
             keel::Allocator *mr)
{
    if (Q.dims().ndim() != 2 || R.dims().ndim() != 2)
        throw Error("qrdelete: Q and R must be 2D matrices",
                    0, 0, "qrdelete", "", "numkit:qrdelete:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Q.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(R.dims().dim(1));
    if (keel::as<keel::usize>(Q.dims().dim(1)) != m
        || keel::as<keel::usize>(R.dims().dim(0)) != m)
        throw Error("qrdelete: Q must be m x m and R must be m x n",
                    0, 0, "qrdelete", "", "numkit:qrdelete:badShape");
    if (n == 0)
        throw Error("qrdelete: R has no columns to delete",
                    0, 0, "qrdelete", "", "numkit:qrdelete:empty");
    if (k_1based < 1 || k_1based > n)
        throw Error("qrdelete: k must be in 1..n",
                    0, 0, "qrdelete", "", "numkit:qrdelete:badK");

    const bool wantSingle = (Q.type() == ValueType::SINGLE || R.type() == ValueType::SINGLE);
    const Value Qw = numkit::coerce::widenSingleToDouble(Q, mr);
    const Value Rw = numkit::coerce::widenSingleToDouble(R, mr);

    auto Q1 = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto R1 = Value::matrix(m, n - 1, ValueType::DOUBLE, mr);
    if (m > 0 && n > 1) {
        keel::discard(keel::linalg::qr_delete_col(
            keel::MatRef<keel::f64>({Qw.data<keel::f64>(), m * m}, m, m),
            keel::MatRef<keel::f64>({Rw.data<keel::f64>(), m * n}, m, n),
            k_1based - 1,
            keel::MutMatRef<keel::f64>({Q1.dataMut<keel::f64>(), m * m}, m, m),
            keel::MutMatRef<keel::f64>({R1.dataMut<keel::f64>(), m * (n - 1)}, m, n - 1)));
    } else if (m > 0) {
        keel::copy_n(Qw.data<keel::f64>(), m * m, Q1.dataMut<keel::f64>());
    }
    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(Q1, wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(R1, wantSingle, mr));
}

keel::Tuple<Value, Value>
qrdelete_row(const Value &Q, const Value &R, keel::usize k_1based,
             keel::Allocator *mr)
{
    if (Q.dims().ndim() != 2 || R.dims().ndim() != 2)
        throw Error("qrdelete: Q and R must be 2D matrices",
                    0, 0, "qrdelete", "", "numkit:qrdelete:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Q.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(R.dims().dim(1));
    if (keel::as<keel::usize>(Q.dims().dim(1)) != m
        || keel::as<keel::usize>(R.dims().dim(0)) != m)
        throw Error("qrdelete: Q must be m by m and R must be m by n",
                    0, 0, "qrdelete", "", "numkit:qrdelete:badShape");
    if (m == 0)
        throw Error("qrdelete: R has no rows to delete",
                    0, 0, "qrdelete", "", "numkit:qrdelete:empty");
    if (k_1based < 1 || k_1based > m)
        throw Error("qrdelete: j must be in 1..m for 'row'",
                    0, 0, "qrdelete", "", "numkit:qrdelete:badK");

    const bool wantSingle = (Q.type() == ValueType::SINGLE || R.type() == ValueType::SINGLE);
    const Value Qw = numkit::coerce::widenSingleToDouble(Q, mr);
    const Value Rw = numkit::coerce::widenSingleToDouble(R, mr);

    auto Q1 = Value::matrix(m - 1, m - 1, ValueType::DOUBLE, mr);
    auto R1 = Value::matrix(m - 1, n, ValueType::DOUBLE, mr);
    if (m > 1) {
        keel::discard(keel::linalg::qr_delete_row(
            keel::MatRef<keel::f64>({Qw.data<keel::f64>(), m * m}, m, m),
            (n > 0) ? keel::MatRef<keel::f64>({Rw.data<keel::f64>(), m * n}, m, n) : keel::MatRef<keel::f64>{},
            k_1based - 1,
            keel::MutMatRef<keel::f64>({Q1.dataMut<keel::f64>(), (m - 1) * (m - 1)}, m - 1, m - 1),
            (n > 0) ? keel::MutMatRef<keel::f64>({R1.dataMut<keel::f64>(), (m - 1) * n}, m - 1, n) : keel::MutMatRef<keel::f64>{},
            mr));
    }
    return keel::make_tuple(
        numkit::coerce::narrowDoubleToSingleIf(Q1, wantSingle, mr),
        numkit::coerce::narrowDoubleToSingleIf(R1, wantSingle, mr));
}

} // anonymous namespace

void qrupdate(const Value &q, const Value &r, const Value &u, const Value &v,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (q.dims().ndim() != 2 || r.dims().ndim() != 2)
        throw Error("qrupdate: Q and R must be 2D matrices",
                    0, 0, "qrupdate", "", "numkit:qrupdate:notMatrix");
    const keel::usize m = keel::as<keel::usize>(q.dims().dim(0));
    const keel::usize mq = keel::as<keel::usize>(q.dims().dim(1));
    const keel::usize mr2 = keel::as<keel::usize>(r.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(r.dims().dim(1));
    if (mq != m || mr2 != m)
        throw Error("qrupdate: Q must be m x m and R must be m x n",
                    0, 0, "qrupdate", "", "numkit:qrupdate:badShape");
    if (u.numel() != m || v.numel() != n)
        throw Error("qrupdate: length(u) must equal size(R, 1) and length(v) must equal size(R, 2)",
                    0, 0, "qrupdate", "", "numkit:qrupdate:badVec");

    const bool wantSingle = (q.type() == ValueType::SINGLE || r.type() == ValueType::SINGLE
                             || u.type() == ValueType::SINGLE || v.type() == ValueType::SINGLE);
    const Value Qw = numkit::coerce::widenSingleToDouble(q, mr);
    const Value Rw = numkit::coerce::widenSingleToDouble(r, mr);

    auto Q1 = Value::matrix(m, m, ValueType::DOUBLE, mr);
    auto R1 = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::copy(Qw.data<keel::f64>(), Qw.data<keel::f64>() + m * m, Q1.dataMut<keel::f64>());
    keel::copy(Rw.data<keel::f64>(), Rw.data<keel::f64>() + m * n, R1.dataMut<keel::f64>());

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> ub = coerce::viewDouble(u, scratch);
    const keel::ArrayRef<keel::f64> vb = coerce::viewDouble(v, scratch);

    if (m > 0 && n > 0) {
        keel::discard(keel::linalg::qr_update(
            ub,
            vb,
            keel::MutMatRef<keel::f64>({Q1.dataMut<keel::f64>(), m * m}, m, m),
            keel::MutMatRef<keel::f64>({R1.dataMut<keel::f64>(), m * n}, m, n),
            mr));
    }
    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(Q1, wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(R1, wantSingle, mr);
}

void qrinsert(const Value &q, const Value &r, const Value &j, const Value &x,
              const Value &orient, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool isRow = false;
    if (!orient.isUnset()) {
        if (!orient.isText())
            throw Error("qrinsert: orient must be 'col' or 'row'",
                        0, 0, "qrinsert", "", "numkit:qrinsert:badOrient");
        const keel::String oStr = orient.toString();
        if (oStr == "row") isRow = true;
        else if (oStr != "col")
            throw Error("qrinsert: orient must be 'col' or 'row'",
                        0, 0, "qrinsert", "", "numkit:qrinsert:badOrient");
    }
    const keel::f64 kd = j.toScalar();
    if (kd < 1.0 || kd != keel::floor(kd))
        throw Error("qrinsert: k must be a positive integer",
                    0, 0, "qrinsert", "", "numkit:qrinsert:badK");
    auto [Q1, R1] = isRow
        ? qrinsert_row(q, r, keel::as<keel::usize>(kd), x, mr)
        : qrinsert_col(q, r, keel::as<keel::usize>(kd), x, mr);
    if (!outs.empty()) outs[0] = keel::move(Q1);
    if (outs.size() >= 2u) outs[1] = keel::move(R1);
}

void qrdelete(const Value &q, const Value &r, const Value &j, const Value &orient,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool isRow = false;
    if (!orient.isUnset()) {
        if (!orient.isText())
            throw Error("qrdelete: orient must be 'col' or 'row'",
                        0, 0, "qrdelete", "", "numkit:qrdelete:badOrient");
        const keel::String oStr = orient.toString();
        if (oStr == "row") isRow = true;
        else if (oStr != "col")
            throw Error("qrdelete: orient must be 'col' or 'row'",
                        0, 0, "qrdelete", "", "numkit:qrdelete:badOrient");
    }
    const keel::f64 kd = j.toScalar();
    if (kd < 1.0 || kd != keel::floor(kd))
        throw Error("qrdelete: k must be a positive integer",
                    0, 0, "qrdelete", "", "numkit:qrdelete:badK");
    auto [Q1, R1] = isRow
        ? qrdelete_row(q, r, keel::as<keel::usize>(kd), mr)
        : qrdelete_col(q, r, keel::as<keel::usize>(kd), mr);
    if (!outs.empty()) outs[0] = keel::move(Q1);
    if (outs.size() >= 2u) outs[1] = keel::move(R1);
}

void cholupdate(const Value &r, const Value &x, const Value &sign,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 sgn = 1;
    if (!sign.isUnset()) {
        if (sign.isText()) {
            const keel::String s = sign.toString();
            if      (s == "+") sgn = 1;
            else if (s == "-") sgn = -1;
            else throw Error("cholupdate: sign must be '+' or '-'",
                             0, 0, "cholupdate", "", "numkit:cholupdate:badSign");
        } else {
            sgn = (sign.toScalar() >= 0.0) ? 1 : -1;
        }
    }

    argcheck::requireFloat(r, "cholupdate", "R", 1);
    argcheck::requireFloat(x, "cholupdate", "x", 2);
    if (r.dims().ndim() != 2)
        throw Error("cholupdate: R must be a 2D matrix",
                    0, 0, "cholupdate", "", "numkit:cholupdate:notMatrix");
    const keel::usize n = keel::as<keel::usize>(r.dims().dim(0));
    if (n != keel::as<keel::usize>(r.dims().dim(1)))
        throw Error("cholupdate: R must be square",
                    0, 0, "cholupdate", "", "numkit:cholupdate:notSquare");
    if (x.numel() != n)
        throw Error("cholupdate: x must have length equal to size(R, 1)",
                    0, 0, "cholupdate", "", "numkit:cholupdate:badX");
    const bool wantSingle = (r.type() == ValueType::SINGLE || x.type() == ValueType::SINGLE);
    if (n == 0) {
        if (!outs.empty()) outs[0] = Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        return;
    }

    const Value Rw = numkit::coerce::widenSingleToDouble(r, mr);
    auto out = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::copy(Rw.data<keel::f64>(), Rw.data<keel::f64>() + n * n, out.dataMut<keel::f64>());

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xb = coerce::viewDouble(x, scratch);

    if (!keel::linalg::cholesky_update(
            xb,
            /*downdate=*/(sgn == -1),
            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), n * n}, n, n),
            mr).is_ok()) {
        if (outs.size() >= 2u) {
            outs[0] = numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
            outs[1] = Value::scalar(1.0, mr);
            return;
        }
        throw Error("cholupdate: downdate would break positive-definiteness",
                    0, 0, "cholupdate", "", "numkit:cholupdate:downdateFailed");
    }
    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
}

} // namespace numkit::linalg
