set(SOURCES
	FixedSystem.cpp
	FixedSystem.hpp
	RoundingPolicy.hpp
	Solver.cpp
	Solver.hpp
)

source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}" PREFIX "Source Files" FILES ${SOURCES})
target_sources(polysolve_mixed_integer PRIVATE ${SOURCES})
