cmake_minimum_required(VERSION 3.24)
project(bcmix VERSION 1.0.0 LANGUAGES CXX)

option(BCMIX_CUDA "Build the GPU decoder (needs the CUDA toolkit)" ON)
option(BCMIX_TOOLS "Build the bcmix command-line tool" ON)
option(BCMIX_TESTS "Build the tests" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(BCMIX_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  else()
    message(WARNING "No CUDA compiler found: building without the GPU decoder")
    set(BCMIX_CUDA OFF)
  endif()
endif()

# zstd: its CMake package if installed, else a plain library search.
find_package(zstd CONFIG QUIET)
if(TARGET zstd::libzstd_shared)
  set(BCMIX_ZSTD zstd::libzstd_shared)
elseif(TARGET zstd::libzstd_static)
  set(BCMIX_ZSTD zstd::libzstd_static)
else()
  find_path(ZSTD_INCLUDE_DIR zstd.h REQUIRED)
  find_library(ZSTD_LIBRARY NAMES zstd REQUIRED)
  add_library(bcmix_zstd INTERFACE)
  target_include_directories(bcmix_zstd INTERFACE ${ZSTD_INCLUDE_DIR})
  target_link_libraries(bcmix_zstd INTERFACE ${ZSTD_LIBRARY})
  set(BCMIX_ZSTD bcmix_zstd)
endif()
find_package(Threads REQUIRED)

add_library(bcmix
  src/bc7/format.cpp
  src/container.cpp
  src/dds.cpp
  src/encoder.cpp
  src/mixer.cpp
  src/model.cpp
  src/tables.cpp)
if(BCMIX_CUDA)
  target_sources(bcmix PRIVATE src/gpu_decoder.cu)
  set_target_properties(bcmix PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
else()
  target_sources(bcmix PRIVATE src/gpu_unavailable.cpp)
endif()
target_include_directories(bcmix PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(bcmix PRIVATE ${BCMIX_ZSTD} Threads::Threads)

# The encoder and both decoders must evaluate the model identically: no contraction into fused multiply-adds.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(bcmix PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off -Wall -Wextra>)
elseif(MSVC)
  target_compile_options(bcmix PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/fp:precise /W4>)
endif()
target_compile_options(bcmix PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

if(BCMIX_TOOLS)
  add_executable(bcmix_cli tools/bcmix.cpp)
  set_target_properties(bcmix_cli PROPERTIES OUTPUT_NAME bcmix)
  target_link_libraries(bcmix_cli PRIVATE bcmix ${BCMIX_ZSTD} Threads::Threads)
  add_executable(bcmix_probability_check tools/probability_check.cpp)
  target_include_directories(bcmix_probability_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(bcmix_probability_check PRIVATE bcmix Threads::Threads)
endif()

if(BCMIX_TESTS)
  enable_testing()
  add_executable(bcmix_tests tests/tests.cpp)
  target_include_directories(bcmix_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(bcmix_tests PRIVATE bcmix Threads::Threads)
  add_test(NAME bcmix_tests COMMAND bcmix_tests)
endif()

include(GNUInstallDirs)
install(TARGETS bcmix ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/bcmix DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(BCMIX_TOOLS)
  install(TARGETS bcmix_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
