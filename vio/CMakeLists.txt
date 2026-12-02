# Offline Sqrt-VINS replay: recording dir (frames.txt, img/, imu.txt) -> poses.csv
#   cmake -S vio -B vio/build && cmake --build vio/build -j
# The estimator (modules/sqrt_vins) is third-party LGPL code copied from SmartGaze3's vendor/sqrt_vins.
cmake_minimum_required(VERSION 3.10)
project(spotter_vio CXX)

set(CMAKE_CXX_STANDARD 14)          # ov_srvins is C++14
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 REQUIRED)
# ov_srvins' standalone.cmake hard-requires the bare EIGEN3_INCLUDE_DIR variable.
if(NOT EIGEN3_INCLUDE_DIR)
  set(EIGEN3_INCLUDE_DIR "${EIGEN3_INCLUDE_DIRS}")
endif()
if(NOT EIGEN3_INCLUDE_DIR AND TARGET Eigen3::Eigen)
  get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
endif()
find_package(Boost REQUIRED COMPONENTS system filesystem thread date_time)

# ov_srvins declares cmake_minimum_required(3.3), which CMake >= 4 rejects: relax the floor for that subtree.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../modules/sqrt_vins/ov_srvins ov_srvins EXCLUDE_FROM_ALL)
unset(CMAKE_POLICY_VERSION_MINIMUM)
if(TARGET ov_srvins_lib)
  target_compile_options(ov_srvins_lib PRIVATE -w)   # silence vendor warnings
endif()

find_package(OpenCV REQUIRED core imgcodecs imgproc)
add_executable(vio_replay vio_replay.cpp)
target_link_libraries(vio_replay ov_srvins_lib ${OpenCV_LIBS} Eigen3::Eigen)
