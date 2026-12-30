#
# Copyright 2020 Adobe. All rights reserved.
# This file is licensed to you under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy
# of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under
# the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR REPRESENTATIONS
# OF ANY KIND, either express or implied. See the License for the specific language
# governing permissions and limitations under the License.
#

if(TARGET amgcl::amgcl)
    return()
endif()

message(STATUS "Third-party: creating target 'amgcl::amgcl'")

function(amgcl_import_target)
    macro(ignore_package NAME VERSION_NUM)
        include(CMakePackageConfigHelpers)
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${NAME}/${NAME}Config.cmake "")
        write_basic_package_version_file(
            ${CMAKE_CURRENT_BINARY_DIR}/${NAME}/${NAME}ConfigVersion.cmake
            VERSION ${VERSION_NUM}
            COMPATIBILITY AnyNewerVersion
        )
        set(${NAME}_DIR ${CMAKE_CURRENT_BINARY_DIR}/${NAME} CACHE PATH "")
        set(${NAME}_ROOT ${CMAKE_CURRENT_BINARY_DIR}/${NAME} CACHE PATH "")
    endmacro()

    include(boost)

    ignore_package(Boost 1.71.0)
    set(Boost_ROOT "")
    set(Boost_INCLUDE_DIRS "")
    set(Boost_LIBRARIES "")

    # Prefer Config mode before Module mode to prevent lib from loading its own FindXXX.cmake
    set(CMAKE_FIND_PACKAGE_PREFER_CONFIG TRUE)

    # AMGCL's own build optionally calls find_package(MPI) to enable its
    # distributed-memory backend. When nano-mpi is in play, CMAKE_FIND_PACKAGE_PREFER_CONFIG
    # above makes that call skip Module mode entirely -- bypassing
    # CMAKE_MODULE_PATH and nano-mpi's FindMPI shim -- and resolve via Config
    # mode straight to a real system MPI instead (Homebrew's Open MPI ships
    # an MPIConfig.cmake). Since MPI::MPI_C is a single GLOBAL imported
    # target, that unconditionally overwrites its INTERFACE_INCLUDE_DIRECTORIES
    # for everyone, including hypre, silently pointing their #include <mpi.h>
    # at a real MPI nano-mpi cannot run against. AMGCL's distributed backend
    # would need a real launcher anyway, which nano-mpi does not provide, so
    # disable that find_package(MPI) call here rather than let it corrupt the
    # shared target.
    if(TARGET nanompi::nanompi)
        set(CMAKE_DISABLE_FIND_PACKAGE_MPI TRUE)
    endif()

    # Ready to include third-party lib
    include(CPM)
    CPMAddPackage(
        NAME amgcl
        GITHUB_REPOSITORY ddemidov/amgcl
        GIT_TAG 1.4.6 # the first ones fail to configure with CMake 4
    )

    target_link_libraries(amgcl INTERFACE Boost::boost)

    # AMGCL pollutes all downstream target with their aggressive diagostic flags,
    # which causes cuda code to vomit warnings every line cause nvcc generates gcc specific intrinsics.
    # Use hacky regex replacement to purge -Wpedantic, -Wall, and -Wextra.
    get_target_property(AMGCL_OPTIONS amgcl INTERFACE_COMPILE_OPTIONS)
    if(AMGCL_OPTIONS)
        string(REGEX REPLACE ";?-Wpedantic" "" AMGCL_OPTIONS_CLEAN "${AMGCL_OPTIONS}")
        string(REGEX REPLACE ";?-Wextra" "" AMGCL_OPTIONS_CLEAN "${AMGCL_OPTIONS_CLEAN}")
        string(REGEX REPLACE ";?-Wall" "" AMGCL_OPTIONS_CLEAN "${AMGCL_OPTIONS_CLEAN}")
        set_target_properties(amgcl PROPERTIES INTERFACE_COMPILE_OPTIONS "${AMGCL_OPTIONS_CLEAN}")
    endif()

endfunction()

amgcl_import_target()
