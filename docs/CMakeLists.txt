find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(example_dir "${CMAKE_CURRENT_BINARY_DIR}/examples")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/README.md"
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_examples.py")
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/extract_examples.py"
        "${PROJECT_SOURCE_DIR}/README.md" "${example_dir}"
    COMMAND_ERROR_IS_FATAL ANY)

foreach(example IN ITEMS linear nonlinear mixed_integer)
    if(example STREQUAL "mixed_integer" AND NOT POLYSOLVE_WITH_MIXED_INTEGER)
        continue()
    endif()
    add_executable(doc_${example} "${example_dir}/${example}.cpp")
    if(example STREQUAL "nonlinear")
        target_link_libraries(doc_${example} PRIVATE polysolve::polysolve)
    elseif(example STREQUAL "mixed_integer")
        target_link_libraries(doc_${example} PRIVATE polysolve::mixed_integer)
    else()
        target_link_libraries(doc_${example} PRIVATE polysolve::linear)
    endif()
    add_test(NAME doc_${example} COMMAND doc_${example})
    set_tests_properties(doc_${example} PROPERTIES LABELS documentation TIMEOUT 30)
endforeach()
