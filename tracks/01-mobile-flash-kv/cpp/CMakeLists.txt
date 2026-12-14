cmake_minimum_required(VERSION 3.16)
project(mobile_flash_kv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(DIMENSITY_9400_ARMV9 "Enable ARMv9.2 dotprod+i8mm+fp16 flags for MediaTek Dimensity 9400" OFF)

find_package(Threads REQUIRED)

add_executable(mobile_flash_bench mobile_flash_bench.cpp)
target_link_libraries(mobile_flash_bench PRIVATE Threads::Threads)
target_compile_options(mobile_flash_bench PRIVATE -O3 -Wall -Wextra)

if(DIMENSITY_9400_ARMV9)
    target_compile_options(mobile_flash_bench PRIVATE -march=armv9-a+dotprod+i8mm+fp16)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(mobile_flash_bench PRIVATE -march=armv8.2-a+dotprod)
endif()
