cmake_minimum_required(VERSION 3.16)
project(a LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
list(APPEND CMAKE_PREFIX_PATH "$ENV{HOME}/ortools-v9.14")

find_package(ortools CONFIG REQUIRED)

add_executable(solution main.cpp)

target_compile_features(solution PRIVATE cxx_std_23)

target_compile_options(solution PRIVATE
    -Wfatal-errors
    -Wall
    -Wextra
    -O2
    -g
)

target_compile_definitions(solution PRIVATE
    HITONANODE_LOCAL
    LOCAL
)

target_link_directories(solution PRIVATE
    /opt/homebrew/lib
)

target_link_libraries(solution PRIVATE
    ortools::ortools
    gmpxx
    gmp
)

if(APPLE)
    target_link_options(solution PRIVATE
        -Wl,-stack_size
        -Wl,0x20000000
    )
endif()

set_target_properties(solution PROPERTIES
    OUTPUT_NAME "a.out"
)
