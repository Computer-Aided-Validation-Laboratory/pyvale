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
# Default build type for single-config generators
# ----------------------------
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

# ----------------------------
# Dependencies
# ----------------------------
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(TIFF REQUIRED)

# ----------------------------
# Eigen3
# ----------------------------
find_package(Eigen3 3.4 QUIET)
if(NOT Eigen3_FOUND)
    message(STATUS "Eigen3 not found, fetching with FetchContent")
    include(FetchContent)

    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
    )
    FetchContent_MakeAvailable(eigen)
endif()

# All four pybind11 modules compile the common C++ sources.
add_library(pyvale_common_deps INTERFACE)
target_include_directories(pyvale_common_deps INTERFACE src/pyvale/commoncpp)
target_link_libraries(pyvale_common_deps INTERFACE OpenMP::OpenMP_CXX TIFF::TIFF)

# ----------------------------
# COMMON_CPP module
# ----------------------------
file(GLOB COMMON_SRC_FILES src/pyvale/commoncpp/*.cpp)

pybind11_add_module(commoncpp MODULE ${COMMON_SRC_FILES})
target_link_libraries(commoncpp PRIVATE pyvale_common_deps)
target_compile_definitions(commoncpp PRIVATE
    PYVALE_GIT_COMMIT="${PYVALE_GIT_COMMIT}"
    PYVALE_GIT_BRANCH="${PYVALE_GIT_BRANCH}"
    PYVALE_GIT_CLEAN=${PYVALE_GIT_CLEAN})
install(TARGETS commoncpp LIBRARY DESTINATION pyvale/commoncpp)

# ----------------------------
# DIC module
# ----------------------------
file(GLOB DIC_SRC_FILES src/pyvale/dic/cpp/*.cpp)

pybind11_add_module(diccpp MODULE ${DIC_SRC_FILES} ${COMMON_SRC_FILES})
target_include_directories(diccpp PRIVATE src/pyvale/dic)
target_link_libraries(diccpp PRIVATE pyvale_common_deps Eigen3::Eigen)
install(TARGETS diccpp LIBRARY DESTINATION pyvale/dic)

# ----------------------------
# DIC Calibration
# ----------------------------
file(GLOB CALIB_SRC_FILES src/pyvale/calib/cpp/*.cpp)

pybind11_add_module(calibcpp MODULE ${CALIB_SRC_FILES} ${COMMON_SRC_FILES})
target_include_directories(calibcpp PRIVATE src/pyvale/calib)
target_link_libraries(calibcpp PRIVATE pyvale_common_deps Eigen3::Eigen)
install(TARGETS calibcpp LIBRARY DESTINATION pyvale/calib)

# ----------------------------
# STRAIN module
# ----------------------------
file(GLOB STRAIN_SRC_FILES src/pyvale/strain/cpp/*.cpp)

pybind11_add_module(strain_cpp MODULE ${STRAIN_SRC_FILES} ${COMMON_SRC_FILES})
target_include_directories(strain_cpp PRIVATE src/pyvale/strain)
target_link_libraries(strain_cpp PRIVATE pyvale_common_deps Eigen3::Eigen)
install(TARGETS strain_cpp LIBRARY DESTINATION pyvale/strain)

# ----------------------------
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
