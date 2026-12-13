# The open-loop driver (DR-6): links the fork's SWMM library and feeds it one recorded
# exchange series and driven-outfall stage series, with no TRITON host, MPI or Kokkos.
# Its oracle is test/test_review_f3_openloop.py, which builds the same source against the
# SWMM library of this tree on its own.

add_executable(openloop_driver openloop_driver.c)

target_include_directories(openloop_driver PRIVATE
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include)

target_link_libraries(openloop_driver PRIVATE swmm5 m)
