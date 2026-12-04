cmake_minimum_required(VERSION 3.15)

project(${SKBUILD_PROJECT_NAME} LANGUAGES C CXX)

# -----------------------------------------------------------------------------
# Source revision metadata
# -----------------------------------------------------------------------------
find_package(Git QUIET)

set(PYVALE_GIT_COMMIT "unknown")
set(PYVALE_GIT_BRANCH "unknown")
set(PYVALE_GIT_CLEAN 0)

if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE PYVALE_GIT_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE PYVALE_GIT_COMMIT_RESULT)

    execute_process(
        COMMAND ${GIT_EXECUTABLE} branch --show-current
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE PYVALE_GIT_BRANCH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE PYVALE_GIT_BRANCH_RESULT)

    if(PYVALE_GIT_BRANCH STREQUAL "")
        set(PYVALE_GIT_BRANCH "unknown")
    endif()

    execute_process(
        COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=all
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE PYVALE_GIT_STATUS
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE PYVALE_GIT_STATUS_RESULT)

    if(PYVALE_GIT_COMMIT_RESULT EQUAL 0 AND PYVALE_GIT_STATUS_RESULT EQUAL 0 AND
       PYVALE_GIT_STATUS STREQUAL "")
        set(PYVALE_GIT_CLEAN 1)
    endif()
endif()

# ----------------------------
# C++ standard
# ----------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ----------------------------
# Ensure CMAKE_BUILD_TYPE and install config
# ----------------------------
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_INSTALL_CONFIG_NAME ${CMAKE_BUILD_TYPE})

message(STATUS "CMake build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CMake install config name: ${CMAKE_INSTALL_CONFIG_NAME}")

# ----------------------------
# Dependencies
# ----------------------------
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
message(STATUS "Python executable: ${Python_EXECUTABLE}")
message(STATUS "Python version: ${Python_VERSION}")
message(STATUS "Python SOABI: ${Python_SOABI}")

find_package(OpenMP REQUIRED)
message(STATUS "OpenMP_FOUND = ${OpenMP_FOUND}")
message(STATUS "OpenMP_CXX_FOUND = ${OpenMP_CXX_FOUND}")
message(STATUS "OpenMP_CXX_VERSION = ${OpenMP_CXX_VERSION}")
message(STATUS "OpenMP_CXX_FLAGS = ${OpenMP_CXX_FLAGS}")
message(STATUS "OpenMP_CXX_LIBRARIES = ${OpenMP_CXX_LIBRARIES}")

#find_package(OpenCV REQUIRED)
find_package(TIFF REQUIRED)
message(STATUS "TIFF_FOUND = ${TIFF_FOUND}")
message(STATUS "TIFF_INCLUDE_DIR = ${TIFF_INCLUDE_DIR}")
message(STATUS "TIFF_LIBRARIES = ${TIFF_LIBRARIES}")

# nanobind for the ray tracer module
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
list(APPEND CMAKE_PREFIX_PATH "${nanobind_ROOT}")
find_package(nanobind CONFIG REQUIRED)

# ----------------------------
# Eigen3
# ----------------------------
find_package(Eigen3 3.4 QUIET)

if (Eigen3_FOUND)
    message(STATUS "Using system-installed Eigen3")
    if (TARGET Eigen3::Eigen)
        get_target_property(EIGEN_INC Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
        message(STATUS "Eigen3 include dir: ${EIGEN_INC}")
    endif()
    if (DEFINED Eigen3_DIR)
        message(STATUS "Eigen3 CMake config located at: ${Eigen3_DIR}")
    endif()
else()
    message(STATUS "System Eigen3 not found. fetching with FetchContent")
    include(FetchContent)

    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
    )
    FetchContent_MakeAvailable(eigen)

    message(STATUS "Using Eigen3 from FetchContent")
    message(STATUS "Eigen3 source dir: ${eigen_SOURCE_DIR}")
    message(STATUS "Eigen3 binary dir: ${eigen_BINARY_DIR}")
endif()

# -----------------------------------------------------------------------------
# compile/link flags based on platform
# -----------------------------------------------------------------------------
function(apply_compile_flags target_name)
    if(MSVC)
        # Windows (MSVC)
        target_compile_options(${target_name} PRIVATE /openmp)
        if(CMAKE_BUILD_TYPE STREQUAL "Debug")
            message(STATUS "Applying MSVC debug flags for ${target_name}")
            target_compile_options(${target_name} PRIVATE /Od /Zi)
        else()
            message(STATUS "Applying MSVC release flags for ${target_name}")
            target_compile_options(${target_name} PRIVATE /O2)
        endif()
    else()
        # Linux / macOS
        target_compile_options(${target_name} PRIVATE -fopenmp)
        if(CMAKE_BUILD_TYPE STREQUAL "Debug")
            message(STATUS "Applying debug flags for ${target_name}")
            target_compile_options(${target_name} PRIVATE -O0 -g)
            target_link_options(${target_name} PRIVATE -fopenmp -g)
        else()
            message(STATUS "Applying release flags for ${target_name}")
            target_compile_options(${target_name} PRIVATE -O3)
            target_link_options(${target_name} PRIVATE -fopenmp)
        endif()
    endif()
endfunction()

# ----------------------------
# COMMON_CPP module
# ----------------------------
file(GLOB COMMON_SRC_FILES src/pyvale/commoncpp/*.cpp)

pybind11_add_module(commoncpp MODULE ${COMMON_SRC_FILES})
target_include_directories(commoncpp PRIVATE src/pyvale/commoncpp ${TIFF_INCLUDE_DIR})
target_link_libraries(commoncpp PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen ${TIFF_LIBRARIES})
target_compile_definitions(commoncpp PRIVATE
    PYVALE_GIT_COMMIT="${PYVALE_GIT_COMMIT}"
    PYVALE_GIT_BRANCH="${PYVALE_GIT_BRANCH}"
    PYVALE_GIT_CLEAN=${PYVALE_GIT_CLEAN})
apply_compile_flags(commoncpp)
install(TARGETS commoncpp LIBRARY DESTINATION pyvale/commoncpp)

# ----------------------------
# DIC module
# ----------------------------
file(GLOB DIC_SRC_FILES src/pyvale/dic/cpp/*.cpp)

pybind11_add_module(diccpp MODULE ${DIC_SRC_FILES} ${COMMON_SRC_FILES})
target_include_directories(diccpp PRIVATE src/pyvale/commoncpp src/pyvale/dic ${TIFF_INCLUDE_DIR})
target_link_libraries(diccpp PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen ${TIFF_LIBRARIES})
apply_compile_flags(diccpp)
install(TARGETS diccpp LIBRARY DESTINATION pyvale/dic)

# ----------------------------
# DIC Calibration
# ----------------------------
file(GLOB CALIB_SRC_FILES src/pyvale/calib/cpp/*.cpp)

pybind11_add_module(calibcpp MODULE ${CALIB_SRC_FILES} ${COMMON_SRC_FILES})
target_include_directories(calibcpp PRIVATE src/pyvale/commoncpp src/pyvale/calib ${TIFF_INCLUDE_DIR})
target_link_libraries(calibcpp PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen ${TIFF_LIBRARIES})
apply_compile_flags(calibcpp)
install(TARGETS calibcpp LIBRARY DESTINATION pyvale/calib)

# ----------------------------
# STRAIN module
# ----------------------------
file(GLOB STRAIN_SRC_FILES src/pyvale/strain/cpp/*.cpp)

pybind11_add_module(strain_cpp MODULE ${STRAIN_SRC_FILES} ${COMMON_SRC_FILES})
target_include_directories(strain_cpp PRIVATE src/pyvale/commoncpp src/pyvale/strain ${TIFF_INCLUDE_DIR})
target_link_libraries(strain_cpp PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen ${TIFF_LIBRARIES})
apply_compile_flags(strain_cpp)
install(TARGETS strain_cpp LIBRARY DESTINATION pyvale/strain)

# ----------------------------
# FEEBEE (RAYTRACER) module
# ----------------------------
file(GLOB RAYTRACER_SRC_FILES src/pyvale/feebee/cpp/*.cpp)
file(GLOB SOBOL_SRC_FILES src/pyvale/feebee/cpp/sobol/*.cpp)

nanobind_add_module(rtmaincpp MODULE ${RAYTRACER_SRC_FILES} ${SOBOL_SRC_FILES} src/pyvale/commoncpp/util.cpp)
target_include_directories(rtmaincpp PRIVATE src/pyvale/commoncpp src/pyvale/feebee)
if(DEFINED ENV{VALGRIND_INCLUDE_DIR})
    target_include_directories(rtmaincpp SYSTEM PRIVATE "$ENV{VALGRIND_INCLUDE_DIR}")
    if(WIN32 OR APPLE)
        target_compile_definitions(rtmaincpp PRIVATE NVALGRIND)
    endif()
endif()
target_link_libraries(rtmaincpp PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen)
apply_compile_flags(rtmaincpp)
install(TARGETS rtmaincpp LIBRARY DESTINATION pyvale/feebee)

# Validation Cython module
# ----------------------------
# The source uses Cython's pure-Python syntax, so the .py file remains an
# importable fallback in source checkouts. Packaged builds install this compiled
# extension with the same module name.
execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import numpy; print(numpy.get_include())"
    OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)

set(MAVM_CYTHON_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/pyvale/validation/cython/mavm.py)
set(MAVM_CYTHON_GENERATED ${CMAKE_CURRENT_BINARY_DIR}/mavm_cython.c)

add_custom_command(
    OUTPUT ${MAVM_CYTHON_GENERATED}
    COMMAND ${Python_EXECUTABLE} -m cython -3 -o ${MAVM_CYTHON_GENERATED}
            ${MAVM_CYTHON_SOURCE}
    DEPENDS ${MAVM_CYTHON_SOURCE}
    COMMENT "Generating C source for pyvale.validation.cython.mavm"
    VERBATIM
)

Python_add_library(mavm MODULE WITH_SOABI ${MAVM_CYTHON_GENERATED})
target_include_directories(mavm PRIVATE ${NUMPY_INCLUDE_DIR})
install(
    TARGETS mavm
    LIBRARY DESTINATION pyvale/validation/cython
    RUNTIME DESTINATION pyvale/validation/cython
)
