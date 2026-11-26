cmake_minimum_required(VERSION 3.22)
project(rocksql VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

find_package(RocksDB CONFIG REQUIRED)
find_package(unofficial-libpg-query CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)

add_library(rocksql_core STATIC
  src/common/value.cpp
)

# Expose src/ publicly so all engine modules and tests include headers uniformly
# as "common/status.hpp", "storage/key_codec.hpp", etc.
target_include_directories(rocksql_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(rocksql_core PRIVATE -Wall -Wextra -Wpedantic)

target_link_libraries(rocksql_core PUBLIC
  RocksDB::rocksdb
  unofficial::libpg-query::libpg-query
  nlohmann_json::nlohmann_json
  spdlog::spdlog
)

if(BUILD_TESTING)
  add_executable(common_test tests/unit/common_test.cpp)
  target_link_libraries(common_test PRIVATE rocksql_core GTest::gtest_main)
  target_compile_options(common_test PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME common_test COMMAND common_test)
endif()
