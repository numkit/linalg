cmake_minimum_required(VERSION 3.20)
project(numkit_linalg VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Highway SIMD acceleration" ON)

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

add_library(numkit_linalg STATIC
    src/balance.cpp
    src/decompositions.cpp
    src/eig_solvers.cpp
    src/eigs.cpp
    src/gsvd.cpp
    src/hess_schur_polyeig.cpp
    src/ldl.cpp
    src/matrix_functions.cpp
    src/misc.cpp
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

target_include_directories(numkit_linalg
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include/numkit/linalg/detail
)

target_link_libraries(numkit_linalg
    PUBLIC numkit_value numkit_ops keel::linalg keel::vmath keel::random
    PRIVATE stem::poly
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
