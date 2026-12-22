# HYPRE GNU Lesser General Public License

if(TARGET HYPRE::HYPRE)
    return()
endif()

message(STATUS "Third-party: creating target 'HYPRE::HYPRE'")

set(HYPRE_ENABLE_PRINT_ERRORS  ON  CACHE INTERNAL "" FORCE)
set(HYPRE_ENABLE_BIGINT        OFF CACHE INTERNAL "" FORCE)
set(HYPRE_ENABLE_MIXEDINT      OFF CACHE BOOL     "" FORCE)
set(HYPRE_ENABLE_FEI           OFF CACHE INTERNAL "" FORCE)
set(HYPRE_ENABLE_OPENMP        OFF CACHE INTERNAL "" FORCE)
set(HYPRE_ENABLE_UMPIRE        OFF CACHE INTERNAL "" FORCE)

# On by default in hypre's Debug builds: HYPRE_Initialize() then calls feenableexcept() (Linux), and
# from there on any 0/0, division by zero or overflow on that thread raises SIGFPE, also outside
# hypre. MKL's kernels and applications that test for inf or nan rely on the default, no traps.
set(HYPRE_ENABLE_FPE_TRAP      OFF CACHE INTERNAL "" FORCE)
# hypre never resets this one, so a build directory configured with the trap would keep it.
set(HYPRE_USING_FPE_TRAP       OFF CACHE INTERNAL "" FORCE)

if (POLYSOLVE_WITH_CUDA)
    set(HYPRE_USING_GPU            ON  CACHE INTERNAL "" FORCE)
    set(HYPRE_ENABLE_CUDA          ON  CACHE INTERNAL "" FORCE)
else()
    set(HYPRE_USING_GPU            OFF CACHE INTERNAL "" FORCE)
    set(HYPRE_ENABLE_CUDA          OFF CACHE INTERNAL "" FORCE)
endif()

# hypre is built as an ordinary MPI build. What is different is the MPI: with
# POLYSOLVE_WITH_MPI on, the nanompi recipe has already put a FindMPI shim on the
# module path, so hypre's own find_package(MPI REQUIRED) resolves to nano-mpi --
# whose ranks are threads of this process.
#
# Because the ranks are threads, hypre's process-wide state (its handle, error
# flag, random seed, ...) must be per thread, or the ranks race on it.
# HYPRE_ENABLE_THREAD_LOCAL does that. It means every thread that calls hypre
# runs HYPRE_Initialize() itself, which the solvers do.
if (POLYSOLVE_WITH_MPI)
    include(nanompi)
    set(HYPRE_ENABLE_MPI          ON  CACHE INTERNAL "" FORCE)
    set(HYPRE_ENABLE_THREAD_LOCAL ON  CACHE INTERNAL "" FORCE)
else()
    set(HYPRE_ENABLE_MPI          OFF CACHE INTERNAL "" FORCE)
    set(HYPRE_ENABLE_THREAD_LOCAL OFF CACHE INTERNAL "" FORCE)
endif()

# HYPRE unconditionally defines an "uninstall" target, which conflicts with other buggy libraries
# as modern cmake requires unique target name. This is a hacky workaround until upstream is fixed.
macro(add_custom_target _target_name)
  if("${_target_name}" STREQUAL "uninstall" AND TARGET uninstall)
    # skip: HYPRE's uninstall target conflicts with an existing one
  else()
    _add_custom_target(${_target_name} ${ARGN})
  endif()
endmacro()

include(CPM)
CPMAddPackage(
    NAME hypre
    GITHUB_REPOSITORY hypre-space/hypre
    GIT_TAG 3fabfe43175f621c17eb215e896b3b699c18baf6
    SOURCE_SUBDIR src
)

# hypre links MPI::MPI_C, which here carries only the header path -- see the
# FindMPI shim for why it cannot carry the library. Supply the library here.
if (POLYSOLVE_WITH_MPI)
    target_link_libraries(HYPRE PUBLIC nanompi::nanompi)
endif()
