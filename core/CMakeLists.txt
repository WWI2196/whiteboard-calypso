cmake_minimum_required(VERSION 3.18...3.31)
project(calypso_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(Threads REQUIRED)

# Keep the C++ kernels independent of the Python bindings.
add_library(calypso_kernels STATIC src/kernels.cpp)
target_include_directories(calypso_kernels PUBLIC include)
target_link_libraries(calypso_kernels PUBLIC Threads::Threads)
set_target_properties(calypso_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(calypso_kernels PRIVATE /O2 /fp:precise /W3)
else()
  # Disable fused multiply-add to keep numerical results close to the Python implementation.
  target_compile_options(calypso_kernels PRIVATE -O3 -ffp-contract=off -Wall -Wextra)
endif()

nanobind_add_module(_core NB_STATIC src/bindings.cpp)
target_link_libraries(_core PRIVATE calypso_kernels)

install(TARGETS _core LIBRARY DESTINATION calypso_core)
