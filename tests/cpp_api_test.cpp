// Engine-free direct C++ API tests covering numkit::linalg single-output,
// ValueOut<N> structured bindings, callback overloads, error contracts,
// and LitePluginContext registration.

#include <gtest/gtest.h>

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/linalg.hpp>
#include <numkit/sys/lite_context.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/object.hpp>

#include <initializer_list>

namespace la = numkit::linalg;
using numkit::Value;
using numkit::ValueType;

namespace {

Value makeMatColMajor(keel::Allocator *mr, keel::usize r, keel::usize c,
                      std::initializer_list<double> vals)
{
    Value v = Value::matrix(r, c, ValueType::DOUBLE, mr);
    double *dst = v.dataMut<keel::f64>();
    keel::usize i = 0u;
    for (double x : vals) dst[i++] = x;
    return v;
}

Value makeDiagMat(keel::Allocator *mr, std::initializer_list<double> dvals)
{
    const keel::usize n = dvals.size();
    Value v = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::usize i = 0u;
    for (double d : dvals) {
        v.dataMut<keel::f64>()[i + i * n] = d;
        ++i;
    }
    return v;
}

} // namespace

TEST(LinalgCppApiTest, ScalarPropertiesAndLinearSolvers)
{
    keel::Allocator *mr = keel::default_allocator();
    // [4 1; 2 3] -> col-major: {4, 2, 1, 3}, det = 10, trace = 7
    Value A = makeMatColMajor(mr, 2u, 2u, {4.0, 2.0, 1.0, 3.0});
    EXPECT_NEAR(la::det(A, mr).toScalar(), 10.0, 1e-12);
    EXPECT_NEAR(la::trace(A, mr).toScalar(), 7.0, 1e-12);
    EXPECT_NEAR(la::rank(A, Value(), mr).toScalar(), 2.0, 1e-12);

    Value Ainv = la::inv(A, mr);
    EXPECT_NEAR(numkit::doubleElem(Ainv, 0u, 0u),  0.3, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(Ainv, 1u, 0u), -0.2, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(Ainv, 0u, 1u), -0.1, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(Ainv, 1u, 1u),  0.4, 1e-12);

    Value b = makeMatColMajor(mr, 2u, 1u, {5.0, 5.0});
    Value x = la::linsolve(A, b, Value(), mr);
    EXPECT_NEAR(numkit::doubleElem(x, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(x, 1u), 1.0, 1e-12);

    Value pinvA = la::pinv(A, Value(), mr);
    EXPECT_NEAR(numkit::doubleElem(pinvA, 0u, 0u), 0.3, 1e-10);
    EXPECT_NEAR(numkit::doubleElem(la::polyOfMatrix(A, mr), 1u), -7.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(la::polyOfMatrix(A, mr), 2u), 10.0, 1e-12);
}

TEST(LinalgCppApiTest, VectorNormsAndPredicates)
{
    keel::Allocator *mr = keel::default_allocator();
    Value u = makeMatColMajor(mr, 1u, 3u, {1.0, 0.0, 0.0});
    Value v = makeMatColMajor(mr, 1u, 3u, {0.0, 1.0, 0.0});
    Value c = la::cross(u, v, Value(), mr);
    EXPECT_NEAR(numkit::doubleElem(c, 0u), 0.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(c, 1u), 0.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(c, 2u), 1.0, 1e-12);
    EXPECT_NEAR(la::dot(u, u, Value(), mr).toScalar(), 1.0, 1e-12);
    EXPECT_EQ(la::kron(u, v, mr).numel(), 9u);

    Value x = makeMatColMajor(mr, 1u, 2u, {3.0, 4.0});
    EXPECT_NEAR(la::norm(x, Value(), mr).toScalar(), 5.0, 1e-12);
    EXPECT_NEAR(la::vecnorm(x, Value::scalar(1.0, mr), Value::scalar(2.0, mr), mr).toScalar(), 7.0, 1e-12);

    Value D = makeDiagMat(mr, {2.0, 5.0});
    EXPECT_TRUE(la::issymmetric(D, Value(), mr).toBool());
    EXPECT_TRUE(la::ishermitian(D, Value(), mr).toBool());
    EXPECT_TRUE(la::isdiag(D, mr).toBool());
    EXPECT_TRUE(la::istril(D, mr).toBool());
    EXPECT_TRUE(la::istriu(D, mr).toBool());

    auto [lo, up] = la::bandwidth<2>(D, Value(), mr);
    EXPECT_EQ(lo.toScalar(), 0.0);
    EXPECT_EQ(up.toScalar(), 0.0);
}

TEST(LinalgCppApiTest, StructuredBindingsDecompositionsAndSolvers)
{
    keel::Allocator *mr = keel::default_allocator();
    Value SPD = makeMatColMajor(mr, 2u, 2u, {4.0, 2.0, 2.0, 3.0});

    auto [R, flag] = la::chol<2>(SPD, Value(), Value(), mr);
    EXPECT_EQ(flag.toScalar(), 0.0);
    EXPECT_NEAR(numkit::doubleElem(R, 0u, 0u), 2.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(R, 0u, 1u), 1.0, 1e-12);

    Value Indef = makeDiagMat(mr, {1.0, -2.0});
    auto [Rfail, flagFail] = la::chol<2>(Indef, Value(), Value(), mr);
    (void)Rfail;
    EXPECT_EQ(flagFail.toScalar(), 2.0);

    auto [L2, U2] = la::lu<2>(SPD, Value(), mr);
    EXPECT_EQ(L2.dims().rows(), 2u);
    EXPECT_EQ(U2.dims().cols(), 2u);

    auto [L3, U3, P3] = la::lu<3>(SPD, Value::fromString("vector", mr), mr);
    (void)L3; (void)U3;
    EXPECT_EQ(P3.dims().rows(), 1u);
    EXPECT_EQ(P3.dims().cols(), 2u);

    auto [Q2, R2] = la::qr<2>(SPD, Value(), Value(), mr);
    EXPECT_EQ(Q2.dims().rows(), 2u);
    EXPECT_NEAR(keel::abs(numkit::doubleElem(R2, 1u, 0u)), 0.0, 1e-12);

    auto [U, S, V] = la::svd<3>(SPD, Value(), Value(), mr);
    EXPECT_EQ(U.dims().rows(), 2u);
    EXPECT_GE(numkit::doubleElem(S, 0u, 0u), numkit::doubleElem(S, 1u, 1u));
    EXPECT_EQ(V.dims().rows(), 2u);

    auto [Ve, De] = la::eig<2>(SPD, Value(), Value(), Value(), mr);
    EXPECT_EQ(Ve.dims().rows(), 2u);
    EXPECT_LT(numkit::doubleElem(De, 0u, 0u), numkit::doubleElem(De, 1u, 1u));

    auto [Us, Ts] = la::schur<2>(SPD, mr);
    EXPECT_EQ(Us.dims().rows(), 2u);
    EXPECT_EQ(Ts.dims().rows(), 2u);

    auto [Ll, Dl] = la::ldl<2>(SPD, Value(), Value(), mr);
    EXPECT_NEAR(numkit::doubleElem(Ll, 0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(Dl, 0u, 0u), 4.0, 1e-12);

    auto [Rr, jb] = la::rref<2>(SPD, Value(), mr);
    EXPECT_NEAR(numkit::doubleElem(Rr, 0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(jb, 0u), 1.0, 1e-12);

    auto [G, yrot] = la::planerot<2>(makeMatColMajor(mr, 2u, 1u, {3.0, 4.0}), mr);
    (void)G;
    EXPECT_NEAR(numkit::doubleElem(yrot, 0u), 5.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(yrot, 1u), 0.0, 1e-12);
}

TEST(LinalgCppApiTest, MatrixFunctionsPageOpsAndCallbacks)
{
    keel::Allocator *mr = keel::default_allocator();
    Value D = makeDiagMat(mr, {0.0, 2.0});
    Value E = la::expm(D, mr);
    EXPECT_NEAR(numkit::doubleElem(E, 0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(E, 1u, 1u), keel::exp(2.0), 1e-12);

    Value S = la::sqrtm(makeDiagMat(mr, {4.0, 9.0}), mr);
    EXPECT_NEAR(numkit::doubleElem(S, 0u, 0u), 2.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(S, 1u, 1u), 3.0, 1e-12);

    Value F = la::funm(D, [](keel::c64 z) -> keel::c64 {
        return z + keel::c64(1.0, 0.0);
    }, mr);
    EXPECT_NEAR(numkit::doubleElem(F, 0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(F, 1u, 1u), 3.0, 1e-12);

    Value P = Value::matrix3d(2u, 2u, 2u, ValueType::DOUBLE, mr);
    P.dataMut<keel::f64>()[0] = 2.0; P.dataMut<keel::f64>()[3] = 4.0;
    P.dataMut<keel::f64>()[4] = 1.0; P.dataMut<keel::f64>()[7] = 5.0;
    auto [Vp, Dp] = la::pageeig<2>(P, mr);
    EXPECT_EQ(Vp.dims().pages(), 2u);
    EXPECT_EQ(Dp.dims().pages(), 2u);

    auto [Up, Sp, Vps] = la::pagesvd<3>(P, mr);
    EXPECT_EQ(Up.dims().pages(), 2u);
    EXPECT_EQ(Sp.dims().pages(), 2u);
    EXPECT_EQ(Vps.dims().pages(), 2u);

    Value Pinv = la::pageinv(P, mr);
    EXPECT_NEAR(Pinv.data<keel::f64>()[0], 0.5, 1e-12);
}

TEST(LinalgCppApiTest, ArgcheckRejectionsAndPluginContext)
{
    keel::Allocator *mr = keel::default_allocator();
    Value rect = Value::matrix(2u, 3u, ValueType::DOUBLE, mr);
    EXPECT_THROW((void)la::det(rect, mr), numkit::Error);
    EXPECT_THROW((void)la::norm(rect, Value::fromString("bad", mr), mr), numkit::Error);
    EXPECT_THROW((void)la::linsolve(rect, Value::matrix(3u, 1u, ValueType::DOUBLE, mr), Value(), mr), numkit::Error);

    numkit::sys::LitePluginContext ctx;
    la::install(ctx);

    Value arg = makeDiagMat(ctx.allocator(), {2.0, 4.0});
    Value out;
    const numkit::ExternalFunc *invBare = ctx.findExternal("inv", nullptr);
    ASSERT_NE(invBare, nullptr);
    numkit::CallContext cctx{ &ctx, nullptr };
    (*invBare)(keel::ArrayRef<Value>(&arg, 1u), 1u, keel::MutArrayRef<Value>(&out, 1u), cctx);
    EXPECT_NEAR(numkit::doubleElem(out, 0u, 0u), 0.5, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(out, 1u, 1u), 0.25, 1e-12);

    const numkit::ExternalFunc *invNs = ctx.findExternal("linalg.inv", nullptr);
    ASSERT_NE(invNs, nullptr);
}

TEST(LinalgCppApiTest, MatrixArithmeticOperators)
{
    keel::Allocator *mr = keel::default_allocator();
    // A = [1 2; 3 4] -> col-major: {1, 3, 2, 4}
    Value A = makeMatColMajor(mr, 2u, 2u, {1.0, 3.0, 2.0, 4.0});
    // B = [5 6; 7 8] -> col-major: {5, 7, 6, 8}
    Value B = makeMatColMajor(mr, 2u, 2u, {5.0, 7.0, 6.0, 8.0});

    Value C = la::mtimes(A, B, mr);
    EXPECT_NEAR(numkit::doubleElem(C, 0u, 0u), 19.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(C, 1u, 0u), 43.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(C, 0u, 1u), 22.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(C, 1u, 1u), 50.0, 1e-12);

    Value Ct = la::mtimesTransposed(A, 1u, B, 0u, mr);
    EXPECT_NEAR(numkit::doubleElem(Ct, 0u, 0u), 26.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(Ct, 1u, 0u), 38.0, 1e-12);

    Value acc = makeMatColMajor(mr, 2u, 2u, {1.0, 0.0, 0.0, 1.0});
    acc = la::mtimesAccumulate(acc, true, A, 0u, B, 0u, mr);
    EXPECT_NEAR(numkit::doubleElem(acc, 0u, 0u), 20.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(acc, 1u, 1u), 51.0, 1e-12);

    Value b = makeMatColMajor(mr, 2u, 1u, {5.0, 11.0});
    Value x = la::mldivide(A, b, mr);
    EXPECT_NEAR(numkit::doubleElem(x, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(x, 1u), 2.0, 1e-12);

    Value row = makeMatColMajor(mr, 1u, 2u, {7.0, 10.0});
    Value xr = la::mrdivide(row, A, mr);
    EXPECT_NEAR(numkit::doubleElem(xr, 0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(xr, 0u, 1u), 2.0, 1e-12);

    Value A2 = la::mpower(A, Value::scalar(2.0, mr), mr);
    EXPECT_NEAR(numkit::doubleElem(A2, 0u, 0u), 7.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(A2, 1u, 0u), 15.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(A2, 0u, 1u), 10.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(A2, 1u, 1u), 22.0, 1e-12);

    Value A0 = la::mpower(A, Value::scalar(0.0, mr), mr);
    EXPECT_NEAR(numkit::doubleElem(A0, 0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(A0, 0u, 1u), 0.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(A0, 1u, 1u), 1.0, 1e-12);

    Value Ahalf = la::mpower(makeDiagMat(mr, {4.0, 9.0}), Value::scalar(0.5, mr), mr);
    EXPECT_NEAR(numkit::doubleElem(Ahalf, 0u, 0u), 2.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(Ahalf, 1u, 1u), 3.0, 1e-12);
}

TEST(LinalgCppApiTest, StructuredPageAndGalleryMatrices)
{
    keel::Allocator *mr = keel::default_allocator();
    Value A = makeMatColMajor(mr, 2u, 2u, {1.0, 3.0, 2.0, 4.0});

    Value L = la::tril(A, mr);
    EXPECT_NEAR(numkit::doubleElem(L, 0u, 1u), 0.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(L, 1u, 0u), 3.0, 1e-12);

    Value U = la::triu(A, 1, mr);
    EXPECT_NEAR(numkit::doubleElem(U, 0u, 0u), 0.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(U, 0u, 1u), 2.0, 1e-12);

    Value d = la::diag(A, mr);
    EXPECT_EQ(d.dims().rows(), 2u);
    EXPECT_EQ(d.dims().cols(), 1u);
    EXPECT_NEAR(numkit::doubleElem(d, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(d, 1u), 4.0, 1e-12);

    Value Dk = la::diag(makeMatColMajor(mr, 1u, 2u, {5.0, 6.0}), Value::scalar(1.0, mr), mr);
    EXPECT_EQ(Dk.dims().rows(), 3u);
    EXPECT_EQ(Dk.dims().cols(), 3u);
    EXPECT_NEAR(numkit::doubleElem(Dk, 0u, 1u), 5.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(Dk, 1u, 2u), 6.0, 1e-12);

    Value B1 = makeMatColMajor(mr, 1u, 2u, {1.0, 2.0});
    Value B2 = makeMatColMajor(mr, 2u, 1u, {3.0, 4.0});
    Value BD = la::blkdiag({B1, B2}, mr);
    EXPECT_EQ(BD.dims().rows(), 3u);
    EXPECT_EQ(BD.dims().cols(), 3u);
    EXPECT_NEAR(numkit::doubleElem(BD, 0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(BD, 0u, 1u), 2.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(BD, 1u, 2u), 3.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(BD, 2u, 2u), 4.0, 1e-12);

    Value P = Value::matrix3d(2u, 3u, 2u, ValueType::DOUBLE, mr);
    P.dataMut<keel::f64>()[2] = 7.0;
    Value Pt = la::pagetranspose(P, mr);
    EXPECT_EQ(Pt.dims().rows(), 3u);
    EXPECT_EQ(Pt.dims().cols(), 2u);
    EXPECT_EQ(Pt.dims().pages(), 2u);
    EXPECT_NEAR(numkit::doubleElem(Pt, 1u, 0u, 0u), 7.0, 1e-12);

    Value B = makeMatColMajor(mr, 2u, 2u, {5.0, 7.0, 6.0, 8.0});
    Value PM = la::pagemtimes(A, B, mr);
    EXPECT_NEAR(numkit::doubleElem(PM, 0u, 0u), 19.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(PM, 1u, 1u), 50.0, 1e-12);

    Value H = la::hilb(3u, mr);
    EXPECT_NEAR(numkit::doubleElem(H, 0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(H, 1u, 2u), 0.25, 1e-12);

    Value M = la::magic(3u, mr);
    EXPECT_NEAR(numkit::doubleElem(M, 0u, 0u) + numkit::doubleElem(M, 1u, 0u) + numkit::doubleElem(M, 2u, 0u), 15.0, 1e-12);

    Value T = la::toeplitz(makeMatColMajor(mr, 1u, 3u, {1.0, 2.0, 3.0}), Value(), mr);
    EXPECT_NEAR(numkit::doubleElem(T, 0u, 2u), 3.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(T, 2u, 0u), 3.0, 1e-12);

    EXPECT_NEAR(numkit::doubleElem(la::pascal(3u, mr), 2u, 2u), 6.0, 1e-12);
    EXPECT_EQ(la::rosser(mr).dims().rows(), 8u);
}

TEST(LinalgCppApiTest, DecompositionClassViaPluginContext)
{
    numkit::sys::LitePluginContext ctx;
    la::install(ctx);
    keel::Allocator *mr = ctx.allocator();

    Value A = makeMatColMajor(mr, 2u, 2u, {4.0, 2.0, 1.0, 3.0});
    Value b = makeMatColMajor(mr, 2u, 1u, {5.0, 5.0});

    Value d;
    ctx.invoke("", "decomposition", keel::ArrayRef<Value>(&A, 1u), 1u,
               keel::MutArrayRef<Value>(&d, 1u));
    ASSERT_TRUE(d.isObject());
    EXPECT_EQ(numkit::objects::classNameRef(d), "decomposition");

    const Value solveArgs[2] = {d, b};
    Value x;
    ctx.invoke("", "mldivide", keel::ArrayRef<Value>(solveArgs, 2u), 1u,
               keel::MutArrayRef<Value>(&x, 1u));
    EXPECT_NEAR(numkit::doubleElem(x, 0u), 1.0, 1e-12);
    EXPECT_NEAR(numkit::doubleElem(x, 1u), 1.0, 1e-12);

    Value rc;
    ctx.invoke("", "rcond", keel::ArrayRef<Value>(&d, 1u), 1u,
               keel::MutArrayRef<Value>(&rc, 1u));
    EXPECT_GT(rc.toScalar(), 0.0);

    Value ill;
    ctx.invoke("", "isIllConditioned", keel::ArrayRef<Value>(&d, 1u), 1u,
               keel::MutArrayRef<Value>(&ill, 1u));
    EXPECT_FALSE(ill.toBool());

    const Value qrArgs[2] = {A, Value::fromString("qr", mr)};
    Value dqr;
    ctx.invoke("", "decomposition", keel::ArrayRef<Value>(qrArgs, 2u), 1u,
               keel::MutArrayRef<Value>(&dqr, 1u));
    Value rk;
    ctx.invoke("", "rank", keel::ArrayRef<Value>(&dqr, 1u), 1u,
               keel::MutArrayRef<Value>(&rk, 1u));
    EXPECT_DOUBLE_EQ(rk.toScalar(), 2.0);
}
