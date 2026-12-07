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

#include <initializer_list>

namespace la = numkit::linalg;
using numkit::Value;
using numkit::ValueType;

namespace {

Value makeMatColMajor(keel::Allocator *mr, keel::usize r, keel::usize c,
                      std::initializer_list<double> vals)
{
    Value v = Value::matrix(r, c, ValueType::DOUBLE, mr);
    double *dst = v.doubleDataMut();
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
        v.doubleDataMut()[i + i * n] = d;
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
    EXPECT_NEAR(Ainv(0u, 0u),  0.3, 1e-12);
    EXPECT_NEAR(Ainv(1u, 0u), -0.2, 1e-12);
    EXPECT_NEAR(Ainv(0u, 1u), -0.1, 1e-12);
    EXPECT_NEAR(Ainv(1u, 1u),  0.4, 1e-12);

    Value b = makeMatColMajor(mr, 2u, 1u, {5.0, 5.0});
    Value x = la::linsolve(A, b, Value(), mr);
    EXPECT_NEAR(x(0u), 1.0, 1e-12);
    EXPECT_NEAR(x(1u), 1.0, 1e-12);

    Value pinvA = la::pinv(A, Value(), mr);
    EXPECT_NEAR(pinvA(0u, 0u), 0.3, 1e-10);
    EXPECT_NEAR(la::polyOfMatrix(A, mr)(1u), -7.0, 1e-12);
    EXPECT_NEAR(la::polyOfMatrix(A, mr)(2u), 10.0, 1e-12);
}

TEST(LinalgCppApiTest, VectorNormsAndPredicates)
{
    keel::Allocator *mr = keel::default_allocator();
    Value u = makeMatColMajor(mr, 1u, 3u, {1.0, 0.0, 0.0});
    Value v = makeMatColMajor(mr, 1u, 3u, {0.0, 1.0, 0.0});
    Value c = la::cross(u, v, Value(), mr);
    EXPECT_NEAR(c(0u), 0.0, 1e-12);
    EXPECT_NEAR(c(1u), 0.0, 1e-12);
    EXPECT_NEAR(c(2u), 1.0, 1e-12);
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
    EXPECT_NEAR(R(0u, 0u), 2.0, 1e-12);
    EXPECT_NEAR(R(0u, 1u), 1.0, 1e-12);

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
    EXPECT_NEAR(keel::abs(R2(1u, 0u)), 0.0, 1e-12);

    auto [U, S, V] = la::svd<3>(SPD, Value(), mr);
    EXPECT_EQ(U.dims().rows(), 2u);
    EXPECT_GE(S(0u, 0u), S(1u, 1u));
    EXPECT_EQ(V.dims().rows(), 2u);

    auto [Ve, De] = la::eig<2>(SPD, Value(), Value(), mr);
    EXPECT_EQ(Ve.dims().rows(), 2u);
    EXPECT_LT(De(0u, 0u), De(1u, 1u));

    auto [Us, Ts] = la::schur<2>(SPD, mr);
    EXPECT_EQ(Us.dims().rows(), 2u);
    EXPECT_EQ(Ts.dims().rows(), 2u);

    auto [Ll, Dl] = la::ldl<2>(SPD, Value(), Value(), mr);
    EXPECT_NEAR(Ll(0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(Dl(0u, 0u), 4.0, 1e-12);

    auto [Rr, jb] = la::rref<2>(SPD, Value(), mr);
    EXPECT_NEAR(Rr(0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(jb(0u), 1.0, 1e-12);

    auto [G, yrot] = la::planerot<2>(makeMatColMajor(mr, 2u, 1u, {3.0, 4.0}), mr);
    (void)G;
    EXPECT_NEAR(yrot(0u), 5.0, 1e-12);
    EXPECT_NEAR(yrot(1u), 0.0, 1e-12);
}

TEST(LinalgCppApiTest, MatrixFunctionsPageOpsAndCallbacks)
{
    keel::Allocator *mr = keel::default_allocator();
    Value D = makeDiagMat(mr, {0.0, 2.0});
    Value E = la::expm(D, mr);
    EXPECT_NEAR(E(0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(E(1u, 1u), keel::exp(2.0), 1e-12);

    Value S = la::sqrtm(makeDiagMat(mr, {4.0, 9.0}), mr);
    EXPECT_NEAR(S(0u, 0u), 2.0, 1e-12);
    EXPECT_NEAR(S(1u, 1u), 3.0, 1e-12);

    Value F = la::funm(D, [](keel::c64 z) -> keel::c64 {
        return z + keel::c64(1.0, 0.0);
    }, mr);
    EXPECT_NEAR(F(0u, 0u), 1.0, 1e-12);
    EXPECT_NEAR(F(1u, 1u), 3.0, 1e-12);

    Value P = Value::matrix3d(2u, 2u, 2u, ValueType::DOUBLE, mr);
    P.doubleDataMut()[0] = 2.0; P.doubleDataMut()[3] = 4.0;
    P.doubleDataMut()[4] = 1.0; P.doubleDataMut()[7] = 5.0;
    auto [Vp, Dp] = la::pageeig<2>(P, mr);
    EXPECT_EQ(Vp.dims().pages(), 2u);
    EXPECT_EQ(Dp.dims().pages(), 2u);

    auto [Up, Sp, Vps] = la::pagesvd<3>(P, mr);
    EXPECT_EQ(Up.dims().pages(), 2u);
    EXPECT_EQ(Sp.dims().pages(), 2u);
    EXPECT_EQ(Vps.dims().pages(), 2u);

    Value Pinv = la::pageinv(P, mr);
    EXPECT_NEAR(Pinv.doubleData()[0], 0.5, 1e-12);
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
    EXPECT_NEAR(out(0u, 0u), 0.5, 1e-12);
    EXPECT_NEAR(out(1u, 1u), 0.25, 1e-12);

    const numkit::ExternalFunc *invNs = ctx.findExternal("linalg.inv", nullptr);
    ASSERT_NE(invNs, nullptr);
}
