cmake_minimum_required(VERSION 3.16)
project(mobile_flash_kv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_executable(mobile_flash_bench mobile_flash_bench.cpp)
target_link_libraries(mobile_flash_bench PRIVATE Threads::Threads)
target_compile_options(mobile_flash_bench PRIVATE -O2 -Wall -Wextra)
