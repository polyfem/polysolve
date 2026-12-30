# Detects whether this is a top-level project
get_directory_property(HAS_PARENT PARENT_DIRECTORY)
if(HAS_PARENT)
    set(POLYSOLVE_TOPLEVEL_PROJECT OFF)
else()
    set(POLYSOLVE_TOPLEVEL_PROJECT ON)
endif()

# Check required CMake version
set(REQUIRED_CMAKE_VERSION "3.24.0")
if(POLYSOLVE_TOPLEVEL_PROJECT)
    cmake_minimum_required(VERSION ${REQUIRED_CMAKE_VERSION})
    SET(CMAKE_POLICY_VERSION_MINIMUM ${REQUIRED_CMAKE_VERSION})
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.0.0")
        message(WARNING "CMake version ${CMAKE_VERSION} >= 4.0.0, setting CMAKE_POLICY_VERSION_MINIMUM to ${REQUIRED_CMAKE_VERSION}.")
        SET(CMAKE_POLICY_VERSION_MINIMUM ${REQUIRED_CMAKE_VERSION})
    endif()
else()
    # Don't use cmake_minimum_required here to avoid implicitly overriding parent policies
    if(${CMAKE_VERSION} VERSION_LESS ${REQUIRED_CMAKE_VERSION})
        message(FATAL_ERROR "CMake required version to build PolySolve is ${REQUIRED_CMAKE_VERSION}")
    endif()
endif()

# Include user-provided default options if available. We do that before the main
# `project()` so that we can define the C/C++ compilers from the option file.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/PolySolveOptions.cmake)
    message(STATUS "Using local options file: ${CMAKE_CURRENT_SOURCE_DIR}/PolySolveOptions.cmake")
    include(${CMAKE_CURRENT_SOURCE_DIR}/PolySolveOptions.cmake)
endif()

# Enable ccache if available
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    option(POLYSOLVE_WITH_CCACHE "Enable ccache when building Polysolve" ${POLYSOLVE_TOPLEVEL_PROJECT})
else()
    option(POLYSOLVE_WITH_CCACHE "Enable ccache when building Polysolve" OFF)
endif()
if(POLYSOLVE_WITH_CCACHE AND CCACHE_PROGRAM)
    set(ccacheEnv
        CCACHE_BASEDIR=${CMAKE_BINARY_DIR}
        CCACHE_SLOPPINESS=clang_index_store,include_file_ctime,include_file_mtime,locale,pch_defines,time_macros
    )
    foreach(lang IN ITEMS C CXX)
        set(CMAKE_${lang}_COMPILER_LAUNCHER
            ${CMAKE_COMMAND} -E env ${ccacheEnv} ${CCACHE_PROGRAM}
        )
    endforeach()
endif()

################################################################################
# CMake Policies
################################################################################

cmake_policy(SET CMP0054 NEW) # Only interpret if() arguments as variables or keywords when unquoted.
cmake_policy(SET CMP0076 NEW) # target_sources() command converts relative paths to absolute.
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW) # MSVC runtime library flags are selected by an abstraction.
set(CMAKE_POLICY_DEFAULT_CMP0135 NEW) # Set the timestamps of all extracted contents to the time of the extraction.

################################################################################

project(PolySolve
        DESCRIPTION "Easy-to-use wrapper for linear solver"
        LANGUAGES C CXX) # C: for the checks in FindSuperLU

if(CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "arm64" AND APPLE)
    set(POLYSOLVE_ON_APPLE_SILICON ON)
else()
    set(POLYSOLVE_ON_APPLE_SILICON OFF)
endif()

# The MKL recipe only has binaries for x86-64 Linux and Windows
if(NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(POLYSOLVE_WITH_MKL_DEFAULT ON)
else()
    set(POLYSOLVE_WITH_MKL_DEFAULT OFF)
endif()

if(NOT WIN32)
    set(POLYSOLVE_WITH_MPI_DEFAULT ON)
else()
    set(POLYSOLVE_WITH_MPI_DEFAULT OFF)
endif()

# Polysolve options
option(POLYSOLVE_WITH_SANITIZERS    "Enable sanitizers in compilation targets"          OFF)
option(POLYSOLVE_WITH_UNICODE       "Use Unicode in logging messages"                    ON)
option(POLYSOLVE_WITH_CUDA          "Enable cuda support"                               OFF)

# Polysolve options for enabling/disabling optional libraries
option(POLYSOLVE_WITH_MPI           "Enable MPI support"      ${POLYSOLVE_WITH_MPI_DEFAULT})
option(POLYSOLVE_WITH_ACCELERATE    "Enable Apple Accelerate" ${POLYSOLVE_ON_APPLE_SILICON})
option(POLYSOLVE_WITH_CHOLMOD       "Enable Cholmod library"                             ON)
option(POLYSOLVE_WITH_UMFPACK       "Enable UmfPack library"                             ON)
option(POLYSOLVE_WITH_SUPERLU       "Enable SuperLU library"                             ON)
option(POLYSOLVE_WITH_SPQR          "Enable SPQR library"                                ON)
option(POLYSOLVE_WITH_MKL           "Enable MKL library"      ${POLYSOLVE_WITH_MKL_DEFAULT})
option(POLYSOLVE_WITH_CUSOLVER      "Enable cuSOLVER library"                           OFF)
option(POLYSOLVE_WITH_PARDISO       "Enable Pardiso library"                            OFF)
option(POLYSOLVE_WITH_HYPRE         "Enable hypre"                                       ON)
option(POLYSOLVE_WITH_AMGCL         "Use AMGCL"                                          ON)
option(POLYSOLVE_WITH_SPECTRA       "Enable Spectra library"                             ON)

# Polysolve options for optional components
option(POLYSOLVE_WITH_MIXED_INTEGER "Build the mixed-integer solver (polysolve::mixed_integer)" ON)

# Sanitizer options
option(POLYSOLVE_SANITIZE_ADDRESS   "Sanitize Address"                                  OFF)
option(POLYSOLVE_SANITIZE_MEMORY    "Sanitize Memory"                                   OFF)
option(POLYSOLVE_SANITIZE_THREAD    "Sanitize Thread"                                   OFF)
option(POLYSOLVE_SANITIZE_UNDEFINED "Sanitize Undefined"                                OFF)

# Misc.
option(POLYSOLVE_LARGE_INDEX        "Build for large indices"                           OFF)
option(POLYSOLVE_WITH_TESTS         "Build unit-tests"        ${POLYSOLVE_TOPLEVEL_PROJECT})
option(POLYSOLVE_WITH_DOC_EXAMPLES  "Build and test the C++ programs in README.md" OFF)

include(CMakeDependentOption)
cmake_dependent_option(EIGEN_WITH_MKL "Use Eigen with MKL" ON "POLYSOLVE_WITH_MKL" OFF)

option(POLYSOLVE_CODE_COVERAGE "Enable coverage reporting" OFF)

add_library(polysolve_coverage_config INTERFACE)
if(POLYSOLVE_CODE_COVERAGE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # Add required flags (GCC & LLVM/Clang)
  target_compile_options(polysolve_coverage_config INTERFACE
    -g         # generate debug info
    --coverage # sets all required flags
    # Count with atomic increments: the solvers run on several threads, and
    # plain increments lose updates, which gcov can report as negative counts
    # (an error from lcov 2).
    -fprofile-update=atomic
  )
  target_link_options(polysolve_coverage_config INTERFACE --coverage)
endif()

# Set default minimum C++ standard
if(POLYSOLVE_TOPLEVEL_PROJECT)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
endif()

if(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /bigobj")
endif()

### Configuration
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/polysolve/")
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/recipes/")
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/find/")

# General CMake utils
include(polysolve_cpm_cache)
include(polysolve_use_colors)

# Sort projects inside the solution
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# Generate position independent code by default
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Since MKL comes precompiled with /MD on Windows, we need to use the same MSVC runtime library flag
# globally for the whole project (otherwise in Debug we will have a mismatch between /MD and /MDd).
if(POLYSOLVE_WITH_MKL)
    # Set MSVC runtime library globally for all targets
    message(STATUS "Forcing /MD globally due MKL being enabled")
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL" CACHE STRING "Select the MSVC runtime library")
endif()

################################################################################
# CUDA
################################################################################

if (POLYSOLVE_WITH_CUDA)
  # If CMAKE_CUDA_ARCHITECTURES was not specified, set it to native.
  if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    message(STATUS "CMAKE_CUDA_ARCHITECTURES was specified, skipping auto-detection")
  else()
    message(STATUS "CMAKE_CUDA_ARCHITECTURES was not specified, set it to native")
    set(CMAKE_CUDA_ARCHITECTURES "native")
  endif()
  message(STATUS "Targeting CUDA_ARCHITECTURES \"${CMAKE_CUDA_ARCHITECTURES}\"")

  # Enable CUDA support
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

################################################################################
# MPI
################################################################################

# MPI here is nano-mpi: ranks are threads of this process, so there is no MPI
# installation to look for and nothing for the user to launch. The recipe brings
# it in and puts a FindMPI shim on the module path so that dependencies calling
# find_package(MPI) -- hypre does -- resolve to it.
if(POLYSOLVE_WITH_MPI)
    include(nanompi)
endif()

################################################################################
# PolySolve Library
################################################################################

# Add empty library target. Setup later.
add_library(polysolve)
add_library(polysolve::polysolve ALIAS polysolve)
add_library(polysolve_linear)
add_library(polysolve::linear ALIAS polysolve_linear)
if(POLYSOLVE_WITH_MIXED_INTEGER)
    add_library(polysolve_mixed_integer)
    add_library(polysolve::mixed_integer ALIAS polysolve_mixed_integer)
endif()

if (POLYSOLVE_WITH_CUDA)
  set_target_properties(polysolve PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )
  set_target_properties(polysolve_linear PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )

  # Enable __device__ lambda
  target_compile_options(polysolve PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
  )
  target_compile_options(polysolve_linear PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
  )
  # Relax device constexpr usage
  target_compile_options(polysolve PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_compile_options(polysolve_linear PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )

  if(APPLE)
      # We need to add the path to the driver (libcuda.dylib) as an rpath,
      # so that the static cuda runtime can find it at runtime.
      set_property(TARGET polysolve
                  PROPERTY
                  BUILD_RPATH ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
  endif()
endif()

add_subdirectory(src/polysolve)
add_subdirectory(src/polysolve/linear)

add_subdirectory(src/polysolve/nonlinear)

if(POLYSOLVE_WITH_MIXED_INTEGER)
    add_subdirectory(src/polysolve/mixed_integer)
endif()

# Ensure that changes in the CUDA linear library
# trigger relinking of the aggregate polysolve
# static library (and its CUDA device-link step).
set_property(TARGET polysolve APPEND PROPERTY LINK_DEPENDS
    "$<TARGET_FILE:polysolve_linear>")

target_link_libraries(polysolve_linear PUBLIC polysolve_coverage_config)
target_link_libraries(polysolve PUBLIC polysolve_coverage_config)

target_compile_features(polysolve_linear PUBLIC cxx_std_17)
target_compile_features(polysolve PUBLIC cxx_std_17)

# Public include directory for Polysolve
target_include_directories(polysolve_linear PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_include_directories(polysolve PUBLIC ${PROJECT_SOURCE_DIR}/src)

################################################################################
# Definitions
################################################################################

if(POLYSOLVE_LARGE_INDEX)
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_LARGE_INDEX)
endif()

if(POLYSOLVE_WITH_CUDA)
  target_compile_definitions(polysolve PUBLIC POLYSOLVE_WITH_CUDA)
  target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_CUDA)
endif()

if(POLYSOLVE_WITH_CUDA AND NOT POLYSOLVE_LARGE_INDEX)
  target_compile_definitions(polysolve PUBLIC POLYSOLVE_WITH_CUDSS)
  target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_CUDSS)
endif()

if(POLYSOLVE_WITH_CUDA AND POLYSOLVE_WITH_HYPRE AND NOT POLYSOLVE_LARGE_INDEX)
  target_compile_definitions(polysolve PUBLIC POLYSOLVE_WITH_GPU_HYBRID)
  target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_GPU_HYBRID)
endif()

if(POLYSOLVE_WITH_MPI AND POLYSOLVE_WITH_HYPRE AND NOT POLYSOLVE_LARGE_INDEX)
  target_compile_definitions(polysolve PUBLIC POLYSOLVE_WITH_CPU_HYBRID)
  target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_CPU_HYBRID)
endif()

# Graph partition library Kaminpar does not support windows.
if(POLYSOLVE_WITH_CUDA AND NOT WIN32 AND NOT POLYSOLVE_LARGE_INDEX AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
  target_compile_definitions(polysolve PUBLIC POLYSOLVE_WITH_MAS)
  target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_MAS)
endif()

################################################################################
# Dependencies
################################################################################

# cuDSS
if (POLYSOLVE_WITH_CUDA)
  include(cudss)
  target_link_libraries(polysolve_linear PRIVATE cudss)
endif()

# CCCL
if(POLYSOLVE_WITH_CUDA AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
  include(cccl)
  target_link_libraries(polysolve_linear PUBLIC CCCL::CCCL)
  target_link_libraries(polysolve PUBLIC CCCL::CCCL)
endif()

# Cuda runtime and cuSparse
if (POLYSOLVE_WITH_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(polysolve PUBLIC CUDA::cudart CUDA::cusparse)
    target_link_libraries(polysolve_linear PUBLIC CUDA::cudart CUDA::cusparse)
endif()

# ------
# Linear
# ------

if(POLYSOLVE_WITH_MPI)
    message(STATUS "MPI enabled for PolySolve.")
    
    # nanompi::nanompi, not MPI::MPI_CXX: the shim's MPI target carries only the
    # header path, for the try_compile reason spelled out there.
    target_link_libraries(polysolve_linear PUBLIC nanompi::nanompi)
    
    # Define POLYSOLVE_WITH_MPI for your C++ #ifdef checks
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_MPI)
endif()

# Accelerate solver (Include before Eigen)
if(POLYSOLVE_WITH_ACCELERATE)
    if(POLYSOLVE_LARGE_INDEX)
        message(STATUS "POLYSOLVE_LARGE_INDEX is ON: disabling Apple Accelerate (it only supports 32-bit sparse indices).")
    else()
        set(BLA_VENDOR Apple)
        find_package(BLAS REQUIRED)
        find_package(LAPACK REQUIRED)
        target_link_libraries(polysolve_linear PRIVATE BLAS::BLAS LAPACK::LAPACK)
        target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_ACCELERATE)
    endif()
endif()

include(eigen)
target_link_libraries(polysolve_linear PUBLIC Eigen3::Eigen)

# spdlog
include(spdlog)
target_link_libraries(polysolve_linear PUBLIC spdlog::spdlog)

# JSON (MIT)
include(json)
target_link_libraries(polysolve_linear PUBLIC nlohmann_json::nlohmann_json)

# JSON Specification Engine library
include(jse)
target_link_libraries(polysolve_linear PUBLIC jse::jse)

# Hypre (GNU Lesser General Public License)
if(POLYSOLVE_WITH_HYPRE)
    include(hypre)
    target_link_libraries(polysolve_linear PUBLIC HYPRE::HYPRE)
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_HYPRE)
    if(HYPRE_ENABLE_MPI)
        target_compile_definitions(polysolve_linear PUBLIC HYPRE_ENABLE_MPI)
    endif()
    # hypre is built with CUDA whenever polysolve is (see the hypre recipe), which
    # lets the Hypre solver run on the GPU when its "use_gpu" option is set.
    if(POLYSOLVE_WITH_CUDA)
        target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_HYPRE_GPU)
    endif()
endif()

# CHOLMOD solver
if(POLYSOLVE_WITH_CHOLMOD)
    include(suitesparse)
    target_link_libraries(polysolve_linear PRIVATE SuiteSparse::CHOLMOD)
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_CHOLMOD)
endif()

# MKL library
if(POLYSOLVE_WITH_MKL)
    include(mkl)
    target_link_libraries(polysolve_linear PRIVATE mkl::mkl)
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_MKL)
endif()

# Pardiso solver
if(POLYSOLVE_WITH_PARDISO)
    include(pardiso)
    if(TARGET Pardiso::Pardiso)
        target_link_libraries(polysolve_linear PRIVATE Pardiso::Pardiso)
        target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_PARDISO)
    else()
        message(WARNING "Pardiso not found, solver will not be available.")
    endif()
endif()

# UmfPack solver
if(POLYSOLVE_WITH_UMFPACK)
    include(suitesparse)
    target_link_libraries(polysolve_linear PRIVATE SuiteSparse::UMFPACK)
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_UMFPACK)
endif()

# SuperLU solver
if(POLYSOLVE_WITH_SUPERLU AND NOT POLYSOLVE_LARGE_INDEX) # SuperLU has 32-bit indices
    include(superlu)
    if(TARGET SuperLU::SuperLU)
        target_link_libraries(polysolve_linear PRIVATE SuperLU::SuperLU)
        target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_SUPERLU)
    else()
        message(WARNING "SuperLU not found, solver will not be available.")
    endif()
endif()

# SuperLU solver
if(POLYSOLVE_WITH_SPQR)
    include(spqr)
    if(TARGET SuiteSparse::SPQR)
        target_link_libraries(polysolve_linear PRIVATE SuiteSparse::SPQR)
        target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_SPQR)
    else()
        message(WARNING "SPQR Not found, solver will not be available.")
    endif()
endif()

# AMGCL solver
if(POLYSOLVE_WITH_AMGCL)
    include(amgcl)
    target_link_libraries(polysolve_linear PUBLIC amgcl::amgcl)
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_AMGCL)
endif()

# Spectra (MPL 2.0)
if(POLYSOLVE_WITH_SPECTRA)
    include(spectra)
    target_link_libraries(polysolve_linear PUBLIC Spectra::Spectra)
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_SPECTRA)
endif()

# cuSolver solvers
if(POLYSOLVE_WITH_CUSOLVER)
    if (NOT POLYSOLVE_WITH_CUDA)
      message(FATAL_ERROR "Expect POLYSOLVE_WITH_CUDA set to ON when CUSOLVER is enabled")
    endif()

    include(cusolverdn)
    if(TARGET CUDA::cusolver)
        target_link_libraries(polysolve_linear PUBLIC CUDA::cusolver)
        target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_CUSOLVER)
    else()
        message(WARNING "cuSOLVER not found, solver will not be available.")
    endif()
endif()

# Sanitizers
if(POLYSOLVE_WITH_SANITIZERS)
    include(sanitizers)
    add_sanitizers(polysolve_linear)
endif()

# Extra warnings (include last for highest priority)
include(polysolve_warnings)
target_link_libraries(polysolve_linear PRIVATE polysolve::warnings)

# Unicode
if(POLYSOLVE_WITH_UNICODE)
    target_compile_definitions(polysolve_linear PUBLIC POLYSOLVE_WITH_UNICODE)
    if(MSVC)
        # PUBLIC, so it also reaches consumers' CUDA sources, where nvcc would
        # take a bare /utf-8 for a second input file. Their host pass gets it
        # through -Xcompiler instead.
        target_compile_options(polysolve_linear PUBLIC
            $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        )
    endif()
endif()

# KaMinPar
# KaMinPar requires onetbb
if(POLYSOLVE_WITH_CUDA AND NOT WIN32 AND NOT POLYSOLVE_LARGE_INDEX AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
  include(kaminpar)
  target_link_libraries(polysolve_linear PRIVATE KaMinPar::KaMinPar)
endif()

# ---------
# Nonlinear
# ---------

# polysolve::linear
target_link_libraries(polysolve PUBLIC polysolve::linear)

# LBFGSpp
include(LBFGSpp)
target_link_libraries(polysolve PRIVATE LBFGSpp::LBFGSpp)

# finite-diff (include this after eigen)
include(finite-diff)
target_link_libraries(polysolve PRIVATE finitediff::finitediff)

# Sanitizers
if(POLYSOLVE_WITH_SANITIZERS)
    include(sanitizers)
    add_sanitizers(polysolve)
endif()

# Extra warnings (include last for highest priority)
include(polysolve_warnings)
target_link_libraries(polysolve PRIVATE polysolve::warnings)

# -------------
# Mixed integer
# -------------

# Only the linear solvers: no nonlinear dependency
if(POLYSOLVE_WITH_MIXED_INTEGER)
    target_link_libraries(polysolve_mixed_integer PUBLIC polysolve::linear)
    target_compile_features(polysolve_mixed_integer PUBLIC cxx_std_17)

    if(POLYSOLVE_WITH_SANITIZERS)
        include(sanitizers)
        add_sanitizers(polysolve_mixed_integer)
    endif()

    target_link_libraries(polysolve_mixed_integer PRIVATE polysolve::warnings)
endif()


################################################################################
# Specs
################################################################################


set(POLYSOLVE_GENERATED_SPEC_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/polysolve")

# jse depends on every JSON file below the directory of its input. In the source directory these
# include the test data, which is downloaded during the build: a copy in a directory of its own.
set(POLYSOLVE_SPEC_DIR "${CMAKE_CURRENT_BINARY_DIR}/specs")
foreach(spec IN ITEMS linear nonlinear mixed-integer)
    configure_file("${PROJECT_SOURCE_DIR}/${spec}-solver-spec.json" "${POLYSOLVE_SPEC_DIR}/${spec}-solver-spec.json" COPYONLY)
endforeach()

jse_add_spec(linear_spec
	ALIAS polysolve::linear::spec
    INPUT "${POLYSOLVE_SPEC_DIR}/linear-solver-spec.json"
    OUTPUT "${POLYSOLVE_GENERATED_SPEC_DIR}/linear-solver-spec.hpp"
    NAMESPACE "jse::embed::linear_spec::solver_spec"
)

jse_add_spec(non_linear_spec
	ALIAS polysolve::polysolve::spec
    INPUT "${POLYSOLVE_SPEC_DIR}/nonlinear-solver-spec.json"
    OUTPUT "${POLYSOLVE_GENERATED_SPEC_DIR}/nonlinear-solver-spec.hpp"
    NAMESPACE "jse::embed::non_linear_spec::solver_spec"
)

target_link_libraries(polysolve_linear PUBLIC polysolve::linear::spec)
target_link_libraries(polysolve PUBLIC polysolve::polysolve::spec)

if(POLYSOLVE_WITH_MIXED_INTEGER)
    jse_add_spec(mixed_integer_spec
        ALIAS polysolve::mixed_integer::spec
        INPUT "${POLYSOLVE_SPEC_DIR}/mixed-integer-solver-spec.json"
        OUTPUT "${POLYSOLVE_GENERATED_SPEC_DIR}/mixed-integer-solver-spec.hpp"
        NAMESPACE "jse::embed::mixed_integer_spec::solver_spec"
    )
    target_link_libraries(polysolve_mixed_integer PUBLIC polysolve::mixed_integer::spec)
endif()

################################################################################
# Tests
################################################################################

# Compile extras only if this is a top-level project
if(POLYSOLVE_WITH_TESTS OR POLYSOLVE_WITH_DOC_EXAMPLES)
    enable_testing()
endif()

if(POLYSOLVE_WITH_DOC_EXAMPLES)
    add_subdirectory(docs)
endif()

if(POLYSOLVE_WITH_TESTS)
    # Unit tests
    include(CTest)
    enable_testing()

    # Include Catch2 and provide function `catch_discover_tests` to register tests.
    include(catch2)
    FetchContent_GetProperties(catch2)
    include("${catch2_SOURCE_DIR}/contrib/Catch.cmake")

    add_subdirectory(tests)
endif()
