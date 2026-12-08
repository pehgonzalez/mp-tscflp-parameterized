cmake_minimum_required(VERSION 3.16)
project(mp_forest_dp CXX)

# The runs reported in the paper used g++ -O2 -std=c++20 without further flags.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_CXX_FLAGS "-O2")
endif()

add_executable(mp_forest_dp mp_forest_dp.cpp)
