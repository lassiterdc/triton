# Builds EPA SWMM 5.2.4 twice from the same upstream commit, with the same compiler and
# flags: once untouched (swmm524_unpatched) and once with node_volume_capture.patch applied
# (swmm524_capture). The patched build is the calibration engine of DR-2; the unpatched build
# is the pristine control AC-F4-1 compares it against. See README.md.
#
#   cmake -S test/stock_capture -B <build> [-DSWMM524_GIT_URL=<path or url>]
#   cmake --build <build>
#
# Libraries land in <build>/unpatched/build/src/solver and <build>/capture/build/src/solver,
# each with its runswmm under src/run.

cmake_minimum_required(VERSION 3.13)
project(stock_capture LANGUAGES C)

include(ExternalProject)
find_package(Git REQUIRED)

# The upstream repository and the commit its v5.2.4 tag names. The commit, not the tag, is what
# gets fetched, so a moved or re-created tag cannot change what is built.
set(SWMM524_GIT_URL "https://github.com/USEPA/Stormwater-Management-Model.git"
    CACHE STRING "Where to fetch EPA SWMM from (a URL or a local clone)")
set(SWMM524_GIT_COMMIT "7952ca837988b1c32f791812eccc9fd64547e093"
    CACHE STRING "The commit the v5.2.4 tag names")
set(CAPTURE_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/node_volume_capture.patch")

# One argument list for both builds: the only difference between them is the patch step.
set(SWMM524_CMAKE_ARGS
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_C_FLAGS=${CMAKE_C_FLAGS}
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DBUILD_TESTS=OFF
)

ExternalProject_Add(swmm524_unpatched
    GIT_REPOSITORY    ${SWMM524_GIT_URL}
    GIT_TAG           ${SWMM524_GIT_COMMIT}
    GIT_SHALLOW       FALSE
    PREFIX            ${CMAKE_BINARY_DIR}/unpatched
    SOURCE_DIR        ${CMAKE_BINARY_DIR}/unpatched/source
    BINARY_DIR        ${CMAKE_BINARY_DIR}/unpatched/build
    CMAKE_ARGS        ${SWMM524_CMAKE_ARGS}
    INSTALL_COMMAND   ""
    UPDATE_COMMAND    ""
)

ExternalProject_Add(swmm524_capture
    GIT_REPOSITORY    ${SWMM524_GIT_URL}
    GIT_TAG           ${SWMM524_GIT_COMMIT}
    GIT_SHALLOW       FALSE
    PREFIX            ${CMAKE_BINARY_DIR}/capture
    SOURCE_DIR        ${CMAKE_BINARY_DIR}/capture/source
    BINARY_DIR        ${CMAKE_BINARY_DIR}/capture/build
    PATCH_COMMAND     ${GIT_EXECUTABLE} apply --whitespace=nowarn ${CAPTURE_PATCH}
    CMAKE_ARGS        ${SWMM524_CMAKE_ARGS}
    INSTALL_COMMAND   ""
    UPDATE_COMMAND    ""
)
