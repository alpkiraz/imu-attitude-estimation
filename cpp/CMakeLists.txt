cmake_minimum_required(VERSION 3.20)
project(imu_kalman CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# The filter itself, as a small library.
add_library(kalman src/kalman.cpp)
target_include_directories(kalman PUBLIC include)

# Command-line tool: reads "rate,angle_meas" lines, prints "angle,bias" lines.
# Python uses it to check that the C++ and Python filters agree.
add_executable(kalman_cli src/kalman_cli.cpp)
target_link_libraries(kalman_cli PRIVATE kalman)

# C++ unit tests, run with ctest.
add_executable(test_kalman tests/test_kalman.cpp)
target_link_libraries(test_kalman PRIVATE kalman)

# On Windows with MinGW, bundle the C++ runtime so the .exe runs anywhere.
if(MINGW)
    target_link_options(kalman_cli PRIVATE -static)
    target_link_options(test_kalman PRIVATE -static)
endif()

enable_testing()
add_test(NAME test_kalman COMMAND test_kalman)
