cmake_minimum_required(VERSION 3.18...4.0)
project(lsharp_square LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CADICAL_SOURCE_DIR "" CACHE PATH "CaDiCaL source tree to use instead of downloading one")
option(LSHARP_SQUARE_CHECKS "Verify the apartness relation in every learning round (slow)" OFF)

if(NOT CADICAL_SOURCE_DIR)
  include(FetchContent)
  FetchContent_Declare(cadical
    URL https://github.com/arminbiere/cadical/archive/refs/tags/rel-1.9.5.tar.gz
    URL_HASH SHA256=fb1850e08c578229c8a3a020673fd65ae271c54f0ce660386a0de952bfd7b2b0
    # CaDiCaL has no CMake build, so this only downloads it.
    SOURCE_SUBDIR none)
  FetchContent_MakeAvailable(cadical)
  set(CADICAL_SOURCE_DIR ${cadical_SOURCE_DIR})
endif()

# All library sources, without the command-line solver and the model-based tester.
file(GLOB CADICAL_SOURCES CONFIGURE_DEPENDS ${CADICAL_SOURCE_DIR}/src/*.cpp)
list(FILTER CADICAL_SOURCES EXCLUDE REGEX "/(cadical|mobical)\\.cpp$")
if(NOT CADICAL_SOURCES)
  message(FATAL_ERROR "No CaDiCaL sources in ${CADICAL_SOURCE_DIR}/src")
endif()
add_library(cadical STATIC ${CADICAL_SOURCES})
target_include_directories(cadical SYSTEM PUBLIC ${CADICAL_SOURCE_DIR}/src)
target_compile_definitions(cadical PRIVATE NBUILD QUIET)
target_compile_features(cadical PRIVATE cxx_std_17)
set_target_properties(cadical PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC NOMINSIZE
  cpp/bindings.cpp cpp/dfa_encoding.cpp cpp/learner.cpp cpp/observation_tree.cpp)
target_compile_features(_core PRIVATE cxx_std_20)
target_compile_options(_core PRIVATE -Wall -Wextra)
target_link_libraries(_core PRIVATE cadical)
if(LSHARP_SQUARE_CHECKS)
  target_compile_definitions(_core PRIVATE LSHARP_SQUARE_CHECKS)
endif()

install(TARGETS _core LIBRARY DESTINATION lsharp_square)
