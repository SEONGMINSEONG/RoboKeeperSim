cmake_minimum_required(VERSION 3.16)
project(airy_core CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=x86-64-v3")   # 배포용: 최근 10년 x86 (AVX2) 공통

set(RGL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/rgl_src/include)
set(RGL_LIB ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/rgl/libRobotecGPULidar.so)

add_library(airy_core SHARED airy_core.cpp)
target_include_directories(airy_core PRIVATE ${RGL_INCLUDE})
target_link_libraries(airy_core PRIVATE ${RGL_LIB})
set_target_properties(airy_core PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../lib
  BUILD_RPATH "\$ORIGIN/../third_party/rgl"
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "\$ORIGIN/../third_party/rgl")
