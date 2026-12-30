################################################################################
# Tests
################################################################################

set(test_sources
	main.cpp
	test_linear_solver.cpp
	test_nonlinear_solver.cpp
	test_json.cpp
	test_audit_regressions.cpp
	test_reaudit_json.cpp
)
if(POLYSOLVE_WITH_CUDA)
	list(APPEND test_sources test_gpu_audit.cpp test_gpu_review.cpp)
endif()
if(POLYSOLVE_WITH_MIXED_INTEGER)
	list(APPEND test_sources test_mixed_integer_solver.cpp)
endif()
add_executable(unit_tests ${test_sources})

################################################################################
# Required Libraries
################################################################################

include(catch2)
target_link_libraries(unit_tests PUBLIC Catch2::Catch2)

target_link_libraries(unit_tests PUBLIC polysolve::polysolve)
target_link_libraries(unit_tests PRIVATE LBFGSpp::LBFGSpp)
if(POLYSOLVE_WITH_MIXED_INTEGER)
	target_link_libraries(unit_tests PUBLIC polysolve::mixed_integer)
endif()

include(polysolve_warnings)
target_link_libraries(unit_tests PRIVATE polysolve::warnings)

if(POLYSOLVE_WITH_SANITIZERS)
	add_sanitizers(unit_tests)
endif()

if(POLYSOLVE_WITH_AMGCL)
    target_compile_definitions(unit_tests PRIVATE -DPOLYSOLVE_WITH_AMGCL)
endif()

include(polyfem-data)
target_link_libraries(unit_tests PRIVATE polyfem::data)

################################################################################
# Register tests
################################################################################

foreach(source IN ITEMS ${test_sources})
    source_group("tests" FILES "${source}")
endforeach()

# Register tests
set(PARSE_CATCH_TESTS_ADD_TO_CONFIGURE_DEPENDS ON)
catch_discover_tests(unit_tests)

# Standalone SPMD driver. Every rank enters the
# solve, which is how the hybrid solver is meant to be driven -- the Catch2
# binary drives it from rank 0 only, so it cannot time the multi-rank path.
add_executable(bench_spmd bench_spmd.cpp)
target_link_libraries(bench_spmd PUBLIC polysolve::polysolve)
