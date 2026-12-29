set(SOURCES
    FEMSolver.cpp
    FEMSolver.hpp
    Solver.cpp
    Solver.hpp
    AMGCL.cpp
    AMGCL.hpp
    EigenSolver.hpp
    EigenSolver.tpp
    HypreSolver.cpp
    HypreSolver.hpp
    Pardiso.cpp
    Pardiso.hpp
    SaddlePointSolver.cpp
    SaddlePointSolver.hpp
    hybrid_utils/DisjointSet.cpp
    hybrid_utils/DisjointSet.hpp
)

# CuSolverDN.cu is all inside #ifdef POLYSOLVE_WITH_CUSOLVER. Listed in a build
# without cuSOLVER, it is still compiled as CUDA wherever a parent project
# enabled the language, and the build fails to generate there.
if(POLYSOLVE_WITH_CUSOLVER)
    list(APPEND SOURCES
        CuSolverDN.cu
        CuSolverDN.cuh
    )
endif()

if(POLYSOLVE_WITH_CUDA)
    list(APPEND SOURCES
        cuDSS.hpp
        cuDSS.cpp
    )
endif()

# The hybrid solvers precondition with hypre, so they need it to compile.
if(POLYSOLVE_WITH_CUDA AND POLYSOLVE_WITH_HYPRE)
    list(APPEND SOURCES
        GPUHybridSolver.cu
        GPUHybridSolver.hpp
    )
endif()

if(POLYSOLVE_WITH_MPI)
    list(APPEND SOURCES
        mpi_utils/RankTeam.cpp
        mpi_utils/RankTeam.hpp
    )
endif()

if(POLYSOLVE_WITH_MPI AND POLYSOLVE_WITH_HYPRE AND NOT POLYSOLVE_LARGE_INDEX)
    list(APPEND SOURCES
        CPUHybridSolver.cpp
        CPUHybridSolver.hpp
    )
endif()

if(POLYSOLVE_WITH_CUDA AND NOT WIN32 AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
    list(APPEND SOURCES
        MASSolver.cu
        MASSolver.hpp
        mas_utils/BSRAdjacency.cu
        mas_utils/BSRAdjacency.hpp
        mas_utils/BSRMatrix.cu
        mas_utils/BSRMatrix.hpp
        mas_utils/CuSparseWrapper.hpp
        mas_utils/CudaUtils.cuh
        mas_utils/InnerProduct.cu
        mas_utils/InnerProduct.hpp
        mas_utils/MASPreconditioner.cu
        mas_utils/MASPreconditioner.hpp
        mas_utils/GraphPartition.cpp
        mas_utils/GraphPartition.hpp
    )
endif()

source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}" PREFIX "Source Files" FILES ${SOURCES})
target_sources(polysolve_linear PRIVATE ${SOURCES})
