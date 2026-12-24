cmake_minimum_required(VERSION 3.20)
project(uriel LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_path(UMFPACK_INCLUDE umfpack.h PATH_SUFFIXES suitesparse REQUIRED)
find_library(UMFPACK_LIBRARY umfpack REQUIRED)

add_library(uriel src/uriel.cpp)
target_include_directories(uriel PUBLIC include PRIVATE ${UMFPACK_INCLUDE})
target_link_libraries(uriel PRIVATE ${UMFPACK_LIBRARY})
target_compile_features(uriel PUBLIC cxx_std_17)
target_compile_options(uriel PRIVATE -Wall -Wextra)

add_executable(test_scalar2d test/scalar2d.cpp)
target_link_libraries(test_scalar2d PRIVATE uriel)
target_compile_definitions(test_scalar2d PRIVATE REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/test/reference.txt")
enable_testing()
add_test(NAME scalar2d COMMAND test_scalar2d)

add_executable(bench_ldos bench/ldos.cpp)
target_link_libraries(bench_ldos PRIVATE uriel)
