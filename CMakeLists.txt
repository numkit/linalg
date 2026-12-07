cmake_minimum_required(VERSION 3.20)
project(numkit_linalg VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Highway SIMD acceleration" ON)
option(NUMKIT_LINALG_BUILD_TESTS "Build numkit_linalg C++ unit tests" ON)

include(FetchContent)

if(NOT TARGET numkit_ops)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../ops/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../ops" _deps/numkit_ops)
    else()
        FetchContent_Declare(
            numkit_ops
            GIT_REPOSITORY https://github.com/numkit/ops.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_ops)
    endif()
endif()

if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/numkit_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

add_library(numkit_linalg STATIC
    src/balance.cpp
    src/decompositions.cpp
    src/eig_solvers.cpp
    src/eigs.cpp
    src/factor_updates.cpp
    src/gsvd.cpp
    src/hess_schur_polyeig.cpp
    src/ldl.cpp
    src/matrix_functions.cpp
    src/misc.cpp
    src/module.cpp
    src/norms.cpp
    src/ordqz.cpp
    src/ordschur.cpp
    src/page_ops.cpp
    src/predicates.cpp
    src/properties.cpp
    src/pseudo_subspace.cpp
    src/qz.cpp
    src/schur_convert.cpp
    src/solvers.cpp
    src/svd_sketch.cpp
    src/vector_ops.cpp
)
add_library(numkit::linalg ALIAS numkit_linalg)

target_compile_definitions(numkit_linalg PUBLIC NUMKIT_LINALG_STATIC=1)

target_include_directories(numkit_linalg
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_linalg
    PUBLIC numkit_value numkit_ops keel::linalg keel::vmath keel::random
    PRIVATE numkit_sys stem::poly
)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_linalg PUBLIC NUMKIT_WITH_SIMD=1)
    target_link_libraries(numkit_linalg PRIVATE hwy hwy_contrib)
endif()

if(MSVC)
    target_compile_options(numkit_linalg PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_linalg PRIVATE -Wall -Wextra -fPIC)
endif()

if(NUMKIT_LINALG_BUILD_TESTS AND NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(numkit_linalg_test tests/cpp_api_test.cpp)
    target_link_libraries(numkit_linalg_test PRIVATE numkit_linalg numkit_sys GTest::gtest_main)
    if(NUMKIT_WITH_SIMD)
        target_link_libraries(numkit_linalg_test PRIVATE hwy hwy_contrib)
    endif()
    if(MSVC)
        target_compile_options(numkit_linalg_test PRIVATE /W4 /MP /bigobj)
    endif()
    add_test(NAME numkit_linalg_test COMMAND numkit_linalg_test)
endif()
