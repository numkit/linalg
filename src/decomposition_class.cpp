// Builtin `decomposition` class: cached matrix factorizations (LU, Chol, LDL,
// QR, COD, triangular, permutedTriangular, banded, hessenberg, diagonal).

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
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <numkit/linalg.hpp>
#include <numkit/sys/plugin.hpp>

#include "linalg_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::linalg::detail {

namespace {

using keel::linalg::DecompFactors;
using keel::linalg::DecompKind;
using keel::linalg::DecompStatus;
using keel::linalg::DecompTriFlag;

keel::StringRef kindName(DecompKind k) noexcept
{
    switch (k) {
    case DecompKind::LU:                 return "lu";
    case DecompKind::Chol:               return "chol";
    case DecompKind::LDL:                return "ldl";
    case DecompKind::QR:                 return "qr";
    case DecompKind::COD:                return "cod";
    case DecompKind::Triangular:         return "triangular";
    case DecompKind::PermutedTriangular: return "permutedTriangular";
    case DecompKind::Banded:             return "banded";
    case DecompKind::Hessenberg:         return "hessenberg";
    case DecompKind::Diagonal:           return "diagonal";
    }
    return "lu";
}

[[noreturn]] void throwDecompBuildError(DecompStatus st, DecompKind kind)
{
    switch (st) {
    case DecompStatus::NotSquare:
        switch (kind) {
        case DecompKind::Chol:
            throw Error("decomposition: Cholesky decomposition requires a square matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForCholSquare");
        case DecompKind::LDL:
            throw Error("decomposition: LDL decomposition requires a square matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForLDLSquare");
        case DecompKind::Triangular:
            throw Error("decomposition: triangular decomposition requires a square matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForTriangular");
        case DecompKind::PermutedTriangular:
            throw Error("decomposition: permutedTriangular decomposition requires a square matrix",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForPermTriang");
        case DecompKind::Diagonal:
            throw Error("decomposition: input matrix must be square diagonal",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidAForDiagonal");
        default:
            throw Error("decomposition: input matrix must be square for this decomposition type",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidASquare");
        }
    case DecompStatus::NotHessenberg:
        throw Error("decomposition: Hessenberg decomposition requires a matrix that is upper triangular with one lower subdiagonal",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidAForHessenberg");
    case DecompStatus::NotPositiveDefinite:
        throw Error("decomposition: Cholesky decomposition requires a symmetric positive-definite matrix",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidAForCholSPD");
    case DecompStatus::NotHermitianOrSymmetric:
        throw Error("decomposition: LDL decomposition requires a symmetric/Hermitian matrix",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidAForLDL");
    case DecompStatus::NotTriangular:
        throw Error("decomposition: input matrix must be square triangular (or specify 'upper'/'lower')",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidAForTriangular");
    case DecompStatus::NotPermutedTriangular:
        throw Error("decomposition: input matrix must be a permutation of a square triangular matrix",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidAForPermTriang");
    case DecompStatus::NotDiagonal:
        throw Error("decomposition: input matrix must be square diagonal",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidAForDiagonal");
    default:
        throw Error("decomposition: invalid input matrix",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidA");
    }
}

bool isIllConditionedFactors(const DecompFactors &f) noexcept
{
    if (f.has_rank) {
        const keel::usize k = keel::min(f.rows, f.cols);
        return k > 0u && f.num_rank < k;
    }
    if (f.rows == 0u || f.cols == 0u)
        return false;
    if (f.is_singular)
        return true;
    const keel::f64 eps = f.is_single
        ? keel::as<keel::f64>(keel::Limits<keel::f32>::kEpsilon)
        : keel::Limits<keel::f64>::kEpsilon;
    return keel::is_nan(f.rcond_val) || f.rcond_val < eps;
}

bool tryParseDecompType(keel::StringRef s, DecompKind &outKind, bool &isAuto) noexcept
{
    isAuto = false;
    if (s.equals_ignore_ascii_case("auto"))               { isAuto = true; return true; }
    if (s.equals_ignore_ascii_case("lu"))                 { outKind = DecompKind::LU; return true; }
    if (s.equals_ignore_ascii_case("chol"))               { outKind = DecompKind::Chol; return true; }
    if (s.equals_ignore_ascii_case("ldl"))                { outKind = DecompKind::LDL; return true; }
    if (s.equals_ignore_ascii_case("qr"))                 { outKind = DecompKind::QR; return true; }
    if (s.equals_ignore_ascii_case("cod"))                { outKind = DecompKind::COD; return true; }
    if (s.equals_ignore_ascii_case("triangular"))         { outKind = DecompKind::Triangular; return true; }
    if (s.equals_ignore_ascii_case("permutedTriangular")) { outKind = DecompKind::PermutedTriangular; return true; }
    if (s.equals_ignore_ascii_case("banded"))             { outKind = DecompKind::Banded; return true; }
    if (s.equals_ignore_ascii_case("hessenberg"))         { outKind = DecompKind::Hessenberg; return true; }
    if (s.equals_ignore_ascii_case("diagonal"))           { outKind = DecompKind::Diagonal; return true; }
    return false;
}

bool isKnownOptionName(keel::StringRef s) noexcept
{
    return s.is_one_of_ignore_ascii_case({
        "CheckCondition", "RankTolerance", "BandDensity",
        "LDLPivotTolerance", "LUPivotTolerance"});
}

bool extractLogicalScalar(const Value &v, keel::StringRef optName, keel::StringRef caller)
{
    if (v.numel() != 1u) {
        auto msg = keel::format("{}: '{}' must be a scalar logical value", caller, optName);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
    }
    if (v.isLogical())
        return v.logicalSpan().data()[0] != 0u;
    if (v.isNumeric() && !v.isComplex()) {
        const keel::f64 x = v.toScalar();
        if (keel::is_nan(x)) {
            auto msg = keel::format("{}: '{}' must not be NaN", caller, optName);
            throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
        }
        return x != 0.0;
    }
    auto msg = keel::format("{}: '{}' must be a scalar logical value", caller, optName);
    throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
}

keel::f64 extractRealScalarOption(const Value &v, keel::StringRef optName,
                                  keel::f64 lo, keel::f64 hi, keel::StringRef caller)
{
    if (v.numel() != 1u || !v.isNumeric() || v.isComplex()) {
        auto msg = keel::format("{}: '{}' must be a real numeric scalar", caller, optName);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
    }
    const keel::f64 x = v.toScalar();
    if (keel::is_nan(x) || x < lo || x > hi) {
        auto msg = keel::format("{}: '{}' out of valid range", caller, optName);
        throw Error(msg.c_str(), 0, 0, caller, "", "numkit:decomposition:InvalidOption");
    }
    return x;
}

void parseDecompNvPairs(keel::ArrayRef<Value> args, keel::usize idx,
                        bool &checkCondition, bool &hasUserRankTol, keel::f64 &userRankTol)
{
    if (idx >= args.size())
        return;
    if (!args[idx].isText())
        throw Error("decomposition: Name-Value parameter name must be text",
                    0, 0, "decomposition", "", "numkit:decomposition:invalidNameValue");
    const keel::String name = args[idx].toString();
    const Value &val = args[idx + 1u];
    if (name.equals_ignore_ascii_case("CheckCondition")) {
        checkCondition = extractLogicalScalar(val, "CheckCondition", "decomposition");
    } else if (name.equals_ignore_ascii_case("RankTolerance")) {
        userRankTol = extractRealScalarOption(val, "RankTolerance", 0.0, keel::kInf, "decomposition");
        hasUserRankTol = true;
    } else if (name.equals_ignore_ascii_case("BandDensity")) {
        keel::discard(extractRealScalarOption(val, "BandDensity", 0.0, 1.0, "decomposition"));
    } else if (name.equals_ignore_ascii_case("LDLPivotTolerance")) {
        keel::discard(extractRealScalarOption(val, "LDLPivotTolerance", 0.0, 0.5, "decomposition"));
    } else if (name.equals_ignore_ascii_case("LUPivotTolerance")) {
        keel::discard(extractRealScalarOption(val, "LUPivotTolerance", 0.0, 1.0, "decomposition"));
    } else {
        auto msg = keel::format("decomposition: unknown parameter '{}'", name);
        throw Error(msg.c_str(), 0, 0, "decomposition", "", "numkit:decomposition:unknownParameter");
    }
    parseDecompNvPairs(args, idx + 2u, checkCondition, hasUserRankTol, userRankTol);
}

template <typename T>
keel::Arc<DecompFactors> buildFactors(const T *a, keel::usize m, keel::usize n, bool isSingle,
                                      DecompKind kind, DecompTriFlag triFlag,
                                      bool hasUserRankTol, keel::f64 userRankTol,
                                      keel::Allocator *mr)
{
    auto f = keel::make_arc_in<DecompFactors>(mr, mr);
    const DecompStatus st = keel::linalg::build_decomp_factors<T>(
        a, m, n, isSingle, kind, triFlag, hasUserRankTol, userRankTol, *f, mr);
    if (st != DecompStatus::Ok)
        throwDecompBuildError(st, kind);
    return f;
}

Value constructDecomposition(keel::ArrayRef<Value> args, CallContext &ctx)
{
    keel::Allocator *mr = decompCtxAllocator(ctx);
    if (args.empty()) {
        auto f = buildFactors<keel::f64>(nullptr, 0u, 0u, false, DecompKind::Triangular,
                                         DecompTriFlag::None, false, 0.0, mr);
        auto p = keel::make_arc_in<DecompositionPayload>(mr);
        p->factors = keel::move(f);
        return makeDecompValue(keel::move(p), mr);
    }

    const Value &a = args[0];
    const ValueType vt = a.type();
    if ((vt != ValueType::DOUBLE && vt != ValueType::SINGLE &&
         vt != ValueType::COMPLEX && vt != ValueType::COMPLEX_SINGLE)
        || a.dims().ndim() > 2) {
        throw Error("decomposition: first input A must be a 2-D floating-point (double or single) matrix",
                    0, 0, "decomposition", "", "numkit:decomposition:InvalidA");
    }

    const keel::usize m = a.dims().rows();
    const keel::usize n = a.dims().cols();
    const bool isSingle = (vt == ValueType::SINGLE || vt == ValueType::COMPLEX_SINGLE);
    const bool isComplex = (vt == ValueType::COMPLEX || vt == ValueType::COMPLEX_SINGLE);

    bool isAuto = true;
    DecompKind kind = DecompKind::LU;
    DecompTriFlag triFlag = DecompTriFlag::None;
    bool checkCondition = true;
    bool hasUserRankTol = false;
    keel::f64 userRankTol = 0.0;

    keel::usize idx = 1u;
    if (idx < args.size()) {
        if (!args[idx].isText())
            throw Error("decomposition: optional arguments must be type/flag text or Name-Value pairs",
                        0, 0, "decomposition", "", "numkit:decomposition:InvalidOption");
        const keel::String s1 = args[idx].toString();
        if (tryParseDecompType(s1, kind, isAuto)) {
            ++idx;
            if (idx < args.size() && args[idx].isText()) {
                const keel::String s2 = args[idx].toString();
                if (s2.is_one_of_ignore_ascii_case({"upper", "lower"})) {
                    if (isAuto || (kind != DecompKind::Triangular && kind != DecompKind::Chol && kind != DecompKind::LDL)) {
                        auto msg = keel::format(
                            "decomposition: '{}' flag is only supported for 'triangular', 'chol', or 'ldl'", s2);
                        throw Error(msg.c_str(), 0, 0, "decomposition", "",
                                    "numkit:decomposition:unrecognizedStringChoice");
                    }
                    triFlag = s2.equals_ignore_ascii_case("upper") ? DecompTriFlag::Upper : DecompTriFlag::Lower;
                    ++idx;
                }
            }
        } else if (!isKnownOptionName(s1)) {
            auto msg = keel::format("decomposition: unrecognized decomposition type or option '{}'", s1);
            throw Error(msg.c_str(), 0, 0, "decomposition", "",
                        "numkit:decomposition:unrecognizedStringChoice");
        }
    }

    if ((args.size() - idx) % 2u != 0u)
        throw Error("decomposition: Name-Value arguments must appear in pairs",
                    0, 0, "decomposition", "", "numkit:decomposition:invalidNameValue");
    parseDecompNvPairs(args, idx, checkCondition, hasUserRankTol, userRankTol);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (isComplex) {
        const auto av = numkit::coerce::viewComplex(a, scratch);
        const keel::c64 *data = av.data();
        if (isAuto) {
            if (m != n) kind = DecompKind::QR;
            else if (m == 0u || keel::linalg::is_upper_tri_buf(data, n) || keel::linalg::is_lower_tri_buf(data, n))
                kind = DecompKind::Triangular;
            else kind = DecompKind::LU;
        }
        auto f = buildFactors<keel::c64>(data, m, n, isSingle, kind, triFlag,
                                         hasUserRankTol, userRankTol, mr);
        auto p = keel::make_arc_in<DecompositionPayload>(mr);
        p->factors = keel::move(f);
        p->checkCondition = checkCondition;
        return makeDecompValue(keel::move(p), mr);
    }

    const auto av = numkit::coerce::viewDouble(a, scratch);
    const keel::f64 *realPtr = av.data();
    if (isAuto) {
        if (m != n) kind = DecompKind::QR;
        else if (m == 0u || keel::linalg::is_upper_tri_buf(realPtr, n) || keel::linalg::is_lower_tri_buf(realPtr, n))
            kind = DecompKind::Triangular;
        else kind = DecompKind::LU;
    }

    auto f = buildFactors<keel::f64>(realPtr, m, n, isSingle, kind, triFlag,
                                     hasUserRankTol, userRankTol, mr);
    auto p = keel::make_arc_in<DecompositionPayload>(mr);
    p->factors = keel::move(f);
    p->checkCondition = checkCondition;
    return makeDecompValue(keel::move(p), mr);
}

Value makeScaleFactorValue(const DecompositionPayload &p, keel::Allocator *mr)
{
    if (p.scaleIsComplex)
        return Value::complexScalar(p.scaleFactor, mr);
    if (p.factors->is_single) {
        Value out = Value::matrix(1u, 1u, ValueType::SINGLE, mr);
        out.dataMut<keel::f32>()[0] = keel::as<keel::f32>(p.scaleFactor.real());
        return out;
    }
    return Value::scalar(p.scaleFactor.real(), mr);
}

bool propGetDecomp(const Value &self, keel::StringRef name, Value &out, CallContext &ctx)
{
    const auto &p = requireDecompConst(self, "decomposition");
    const auto &f = *p.factors;
    keel::Allocator *mr = decompCtxAllocator(ctx);

    if (name == "Type")                  { out = Value::fromString(kindName(f.kind), mr); return true; }
    if (name == "ScaleFactor")           { out = makeScaleFactorValue(p, mr); return true; }
    if (name == "IsSparse")              { out = Value::logicalScalar(false, mr); return true; }
    if (name == "IsReal")                { out = Value::logicalScalar(!f.is_complex, mr); return true; }
    if (name == "IsConjugateTransposed") { out = Value::logicalScalar(p.isConjTrans, mr); return true; }
    if (name == "Datatype")              { out = Value::fromString(f.is_single ? "single" : "double", mr); return true; }
    if (name == "CheckCondition")        { out = Value::logicalScalar(p.checkCondition, mr); return true; }
    if (name == "MatrixSize") {
        Value sz = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        sz.dataMut<keel::f64>()[0] = keel::as<keel::f64>(f.rows);
        sz.dataMut<keel::f64>()[1] = keel::as<keel::f64>(f.cols);
        out = keel::move(sz);
        return true;
    }
    return false;
}

bool propSetDecomp(Value &self, keel::StringRef name, const Value &val, CallContext &ctx)
{
    keel::unused(ctx);
    if (name == "CheckCondition") {
        const bool b = extractLogicalScalar(val, "CheckCondition", "decomposition");
        requireDecompMut(self, "decomposition").checkCondition = b;
        return true;
    }
    if (name == "Type" || name == "ScaleFactor" || name == "IsSparse" || name == "IsReal"
        || name == "MatrixSize" || name == "IsConjugateTransposed" || name == "Datatype") {
        auto msg = keel::format("You cannot set the read-only property '{}' of decomposition.", name);
        throw Error(msg.c_str(), 0, 0, "decomposition", "", "numkit:decomposition:ReadOnlyProperty");
    }
    return false;
}

keel::String dispDecomp(const Value &self)
{
    if (numkit::objects::count(self) != 1u)
        return {};
    const auto &p = requireDecompConst(self, "decomposition");
    const auto &f = *p.factors;
    keel::String scaleStr = p.scaleIsComplex
        ? keel::format("{:.6g}{:+.6g}i", p.scaleFactor.real(), p.scaleFactor.imag())
        : keel::format("{:.6g}", p.scaleFactor.real());
    return keel::format(
        "  decomposition with properties:\n\n"
        "                     Type: '{}'\n"
        "              ScaleFactor: {}\n"
        "                 IsSparse: 0\n"
        "                   IsReal: {}\n"
        "               MatrixSize: [{} {}]\n"
        "    IsConjugateTransposed: {}\n"
        "                 Datatype: '{}'\n"
        "           CheckCondition: {}\n",
        kindName(f.kind), scaleStr, f.is_complex ? 0 : 1, f.rows, f.cols,
        p.isConjTrans ? 1 : 0, f.is_single ? "single" : "double", p.checkCondition ? 1 : 0);
}

void methodRcond(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::unused(nargout);
    argcheck::checkNargin(args.size(), 0u, 0u, "rcond");
    const auto &p = requireDecompConst(self, "rcond");
    const auto &f = *p.factors;
    const auto rc = keel::linalg::factor_rcond(f);
    if (!rc.is_ok()) {
        auto msg = keel::format("rcond: reciprocal condition number is not supported for decomposition type '{}'",
                                kindName(f.kind));
        throw Error(msg.c_str(), 0, 0, "rcond", "", "numkit:decomposition:RcondNotSupported");
    }
    keel::Allocator *mr = decompCtxAllocator(ctx);
    if (f.is_single) {
        Value out = Value::matrix(1u, 1u, ValueType::SINGLE, mr);
        out.dataMut<keel::f32>()[0] = keel::as<keel::f32>(rc.value());
        outs[0] = keel::move(out);
    } else {
        outs[0] = Value::scalar(rc.value(), mr);
    }
}

void methodRank(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::unused(nargout);
    argcheck::checkNargin(args.size(), 0u, 0u, "rank");
    const auto &p = requireDecompConst(self, "rank");
    const auto &f = *p.factors;
    const auto rk = keel::linalg::factor_rank(f);
    if (!rk.is_ok()) {
        auto msg = keel::format("rank: numerical rank is not supported for decomposition type '{}' (supported for 'qr' and 'cod')",
                                kindName(f.kind));
        throw Error(msg.c_str(), 0, 0, "rank", "", "numkit:decomposition:RankNotSupported");
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(rk.value()), decompCtxAllocator(ctx));
}

void methodIsIllConditioned(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                            keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::unused(nargout);
    argcheck::checkNargin(args.size(), 0u, 0u, "isIllConditioned");
    const auto &p = requireDecompConst(self, "isIllConditioned");
    outs[0] = Value::logicalScalar(isIllConditionedFactors(*p.factors), decompCtxAllocator(ctx));
}

void opCtranspose(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::unused(nargout);
    argcheck::checkNargin(args.size(), 0u, 0u, "ctranspose");
    const auto &p = requireDecompConst(self, "ctranspose");
    outs[0] = cloneDecompWithChanges(p, !p.isConjTrans, p.scaleFactor, p.scaleIsComplex,
                                     p.checkCondition, decompCtxAllocator(ctx));
}

void opTranspose(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::unused(self); keel::unused(args); keel::unused(nargout); keel::unused(outs); keel::unused(ctx);
    throw Error("Transpose operator .' not supported for decomposition. Use the complex conjugate transpose operator ' instead.",
                0, 0, "transpose", "", "numkit:decomposition:TransposeNotSupported");
}

void opUminus(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
              keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::unused(nargout);
    argcheck::checkNargin(args.size(), 0u, 0u, "uminus");
    const auto &p = requireDecompConst(self, "uminus");
    const keel::c64 ns(-p.scaleFactor.real(), -p.scaleFactor.imag());
    outs[0] = cloneDecompWithChanges(p, p.isConjTrans, ns, p.scaleIsComplex,
                                     p.checkCondition, decompCtxAllocator(ctx));
}

void opUplus(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
             keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::unused(nargout);
    argcheck::checkNargin(args.size(), 0u, 0u, "uplus");
    const auto &p = requireDecompConst(self, "uplus");
    outs[0] = cloneDecompWithChanges(p, p.isConjTrans, p.scaleFactor, p.scaleIsComplex,
                                     p.checkCondition, decompCtxAllocator(ctx));
}

} // namespace

void registerDecomposition(PluginContext &ctx)
{
    BuiltinClass cls;
    cls.name = keel::String(kDecompClass);
    cls.isHandle = false;
    cls.isSealed = true;
    cls.construct = &constructDecomposition;
    cls.propGet = &propGetDecomp;
    cls.propSet = &propSetDecomp;
    cls.dispText = &dispDecomp;

    constexpr keel::StringRef kProps[] = {
        "Type", "ScaleFactor", "IsSparse", "IsReal",
        "MatrixSize", "IsConjugateTransposed", "Datatype", "CheckCondition",
    };
    keel::for_each(keel::ArrayRef<keel::StringRef>(kProps), [&](keel::StringRef pn) {
        cls.propNames.push_back(keel::String(pn));
        PropMeta pm;
        pm.name = keel::String(pn);
        pm.getAccess = keel::String("public");
        pm.setAccess = keel::String((pn == "CheckCondition") ? "public" : "private");
        cls.propMeta.push_back(keel::move(pm));
    });

    cls.ops.put(keel::String("mldivide"),
        [](Value &, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 2u, 2u, "mldivide");
            outs[0] = doDecompMldivide(args[0], args[1], c);
        });
    cls.ops.put(keel::String("mrdivide"),
        [](Value &, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 2u, 2u, "mrdivide");
            outs[0] = doDecompMrdivide(args[0], args[1], c);
        });
    cls.ops.put(keel::String("mtimes"),
        [](Value &, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 2u, 2u, "mtimes");
            outs[0] = doDecompScaleMul(args[0], args[1], "mtimes", c);
        });
    cls.ops.put(keel::String("times"),
        [](Value &, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 2u, 2u, "times");
            outs[0] = doDecompScaleMul(args[0], args[1], "times", c);
        });
    cls.ops.put(keel::String("rdivide"),
        [](Value &, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 2u, 2u, "rdivide");
            outs[0] = doDecompRdivide(args[0], args[1], c);
        });
    cls.ops.put(keel::String("ldivide"),
        [](Value &, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 2u, 2u, "ldivide");
            outs[0] = doDecompLdivide(args[0], args[1], c);
        });
    cls.ops.put(keel::String("ctranspose"), &opCtranspose);
    cls.ops.put(keel::String("transpose"),  &opTranspose);
    cls.ops.put(keel::String("uminus"),     &opUminus);
    cls.ops.put(keel::String("uplus"),      &opUplus);

    cls.methods.put(keel::String("rcond"),            &methodRcond);
    cls.methods.put(keel::String("rank"),             &methodRank);
    cls.methods.put(keel::String("isIllConditioned"), &methodIsIllConditioned);
    cls.methods.put(keel::String("ctranspose"),       &opCtranspose);
    cls.methods.put(keel::String("transpose"),        &opTranspose);
    cls.methods.put(keel::String("uminus"),           &opUminus);
    cls.methods.put(keel::String("uplus"),            &opUplus);
    cls.methods.put(keel::String("mldivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 1u, 1u, "mldivide");
            outs[0] = doDecompMldivide(self, args[0], c);
        });
    cls.methods.put(keel::String("mrdivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 1u, 1u, "mrdivide");
            outs[0] = doDecompMrdivide(self, args[0], c);
        });
    cls.methods.put(keel::String("mtimes"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 1u, 1u, "mtimes");
            outs[0] = doDecompScaleMul(self, args[0], "mtimes", c);
        });
    cls.methods.put(keel::String("times"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 1u, 1u, "times");
            outs[0] = doDecompScaleMul(self, args[0], "times", c);
        });
    cls.methods.put(keel::String("rdivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 1u, 1u, "rdivide");
            outs[0] = doDecompRdivide(self, args[0], c);
        });
    cls.methods.put(keel::String("ldivide"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargin(args.size(), 1u, 1u, "ldivide");
            outs[0] = doDecompLdivide(self, args[0], c);
        });

    constexpr keel::StringRef kMethods[] = {
        "rcond", "rank", "isIllConditioned",
        "mldivide", "mrdivide", "mtimes", "times", "rdivide", "ldivide",
        "ctranspose", "transpose", "uminus", "uplus",
    };
    keel::for_each(keel::ArrayRef<keel::StringRef>(kMethods), [&](keel::StringRef mn) {
        MethodMeta mm;
        mm.name = keel::String(mn);
        cls.methodMeta.push_back(keel::move(mm));
    });

    ctx.registerClass(keel::move(cls));
}

} // namespace numkit::linalg::detail
