# Tier-1 unit tests: no solver run, no cluster, no SWMM call.
#
# They include swmm_triton.h directly, so they are built only in a coupled
# (TRITON_ENABLE_SWMM=ON) configuration -- the header is entirely inside
# #ifdef TRITON_SWMM and compiles to nothing otherwise.

add_executable(test_exchange_log_header test_exchange_log_header.cpp)

target_include_directories(test_exchange_log_header PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_exchange_log_header PRIVATE kokkos swmm5)

# One CTest node id per property, so a result is accounted by name rather than
# by a pass/fail total that cannot say which property it contains.
set(TRITON_EXCHANGE_LOG_HEADER_TESTS
  T9_magic_v2_differs_from_retained_v1
  T10_header_write_layout
  T11_header_roundtrip_ok
  T1_stored_width_disagreement_is_refused
  T12_node_count_mismatch_refused
  T13_short_header_is_bad_magic
  T14_validation_order_magic_then_nodes_then_width
  T2_v1_legacy_file_lands_on_bad_magic
  T15_v1_third_field_is_record_bytes_not_a_width
  T16_v2_file_is_not_mistaken_for_legacy)

foreach(_t IN LISTS TRITON_EXCHANGE_LOG_HEADER_TESTS)
  add_test(NAME UNIT-EXCHANGE-LOG-${_t}
           COMMAND test_exchange_log_header ${_t})
endforeach()

# The coupled-node list and rim rule: parse, the startup comparison with the
# engine, the token-keep rim rule, and the stop's report echo. Same build
# arrangement as above.
add_executable(test_coupled_list test_coupled_list.cpp)

target_include_directories(test_coupled_list PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_coupled_list PRIVATE kokkos swmm5)

set(TRITON_COUPLED_LIST_TESTS
  P1_standard_input_gives_todays_list
  P2_header_layouts
  P3_order_follows_junctions
  P4_flow_test_is_swmms
  P5_names_case_insensitive
  P6_tokenizer
  C1_valid_list_passes
  C2_out_of_order_refused
  C3_entry_without_flow_refused
  C4_compensating_pair_refused
  C5_unequal_counts_refused
  C6_unknown_name_refused
  E1_error_line_matcher
  E2_echo_over_a_report
  R1_rim_rule
  U1_us_flow_units_mean_feet
  U2_engine_length_in_metres
  U3_us_rim_never_keeps_the_token)

foreach(_t IN LISTS TRITON_COUPLED_LIST_TESTS)
  add_test(NAME UNIT-COUPLED-LIST-${_t}
           COMMAND test_coupled_list ${_t})
endforeach()

# Section headers matched by SWMM's keyword prefix (one property, one node).
# Same build arrangement.
add_executable(test_coupled_list_review test_coupled_list_review.cpp)

target_include_directories(test_coupled_list_review PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_coupled_list_review PRIVATE kokkos swmm5)

add_test(NAME UNIT-COUPLED-LIST-RV1_section_headers_by_swmm_keyword_prefix
         COMMAND test_coupled_list_review)

# How the coupling nodes are declared: the declaration resolver, the list file's
# format and the repeat refusal. Same build arrangement as above.
add_executable(test_coupling_declaration test_coupling_declaration.cpp)

target_include_directories(test_coupling_declaration PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_coupling_declaration PRIVATE kokkos swmm5)

set(TRITON_COUPLING_DECLARATION_TESTS
  D1_list_is_exactly_the_list
  D2_all_junctions_is_exactly_the_junctions
  D3_legacy_is_exactly_the_flow_set
  D4_list_file_format
  D5_repeated_name_after_case_fold)

foreach(_t IN LISTS TRITON_COUPLING_DECLARATION_TESTS)
  add_test(NAME UNIT-COUPLING-DECLARATION-${_t}
           COMMAND test_coupling_declaration ${_t})
endforeach()

# Coupling nodes that share a TRITON cell: the per-cell exchange, its one-node
# identity with the single-node kernel, the limiter, and the cell index.
add_executable(test_coupled_cells test_coupled_cells.cpp)

target_include_directories(test_coupled_cells PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_coupled_cells PRIVATE kokkos swmm5)

set(TRITON_COUPLED_CELLS_TESTS
  K1_one_node_cell_is_the_single_node_kernel
  K2_nodes_share_one_surface
  K3_limiter_drains_to_exactly_zero
  K4_filling_cell_sums_inflows
  K5_cell_index_groups_by_cell)

foreach(_t IN LISTS TRITON_COUPLED_CELLS_TESTS)
  add_test(NAME UNIT-COUPLED-CELLS-${_t}
           COMMAND test_coupled_cells ${_t})
endforeach()

# A second test file for the same per-cell exchange: a cell holding several
# coupling nodes that drains to a depth in [0, EPS12) must still conserve water.
add_executable(test_coupled_cells_review test_coupled_cells_review.cpp)

target_include_directories(test_coupled_cells_review PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_coupled_cells_review PRIVATE kokkos swmm5)

add_test(NAME UNIT-COUPLED-CELLS-REVIEW-RV2_several_node_limiter_conserves_at_the_band_edge
         COMMAND test_coupled_cells_review)

# The coupling interval and lag (swmm_coupling_interval, swmm_coupling_lag): the
# bookkeeping that decides when SWMM steps and when its depths reach the surface.
# Same build arrangement as above.
add_executable(test_coupling_interval test_coupling_interval.cpp)

target_include_directories(test_coupling_interval PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_coupling_interval PRIVATE kokkos swmm5)

# I10 reads the solver source to check the test-only switch T-D2 is wired.
target_compile_definitions(test_coupling_interval PRIVATE
  TRITON_H_PATH="${CMAKE_SOURCE_DIR}/src/triton.h")

set(TRITON_COUPLING_INTERVAL_TESTS
  I1_defaults_are_inactive
  I2_interval_mean_is_dt_weighted
  I3_one_step_interval_passes_q_unchanged
  I4_step_due_every_n_or_on_drain
  I5_lag_applies_depths_from_the_second_step_after
  I6_drain_applies_freshest_depths_under_lag
  I7_drain_leaves_nothing_carried
  I8_held_depths_between_steps
  I9_cfg_range
  I10_t_d2_switch_is_wired)

foreach(_t IN LISTS TRITON_COUPLING_INTERVAL_TESTS)
  add_test(NAME UNIT-COUPLING-INTERVAL-${_t}
           COMMAND test_coupling_interval ${_t})
endforeach()

# The T1 SWMM-step capture writer (swmm_diag_steps, swmm_diag_node_path3_per_step,
# swmm_diag_links): the byte layout of every T1 record, the link selection, and the
# positioner of the capture files cut at every byte offset of a final record (a fixed-size
# binary file, the variable-block T1a file and an interval csv). Same build arrangement.
add_executable(test_step_diag_log test_step_diag_log.cpp)

target_include_directories(test_step_diag_log PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_step_diag_log PRIVATE kokkos swmm5)

# B1 reads the solver source to check the SWMM_SOLVE and SWMM_LOG brackets.
target_compile_definitions(test_step_diag_log PRIVATE
  TRITON_H_PATH="${CMAKE_SOURCE_DIR}/src/triton.h")

set(TRITON_STEP_DIAG_LOG_TESTS
  S1_step_record_layout
  S2_interval_sums_and_reset
  S3_other_record_layouts
  H1_headers_and_magics
  L1_link_selection
  P1_fixed_record_file_cut_at_every_offset
  P2_variable_block_file_cut_at_every_offset
  P3_interval_csv_cut_at_every_offset
  W1_resumed_file_equals_clean_file
  F1_flow_units_convert_to_cfs
  B1_swmm_step_and_log_call_sites_are_bracketed
  B2_close_row_writes_the_t1b_tail)

foreach(_t IN LISTS TRITON_STEP_DIAG_LOG_TESTS)
  add_test(NAME UNIT-STEP-DIAG-LOG-${_t}
           COMMAND test_step_diag_log ${_t})
endforeach()

# The 2a.2 reviewer test: a garbage count field of a T1a-shaped record is an incomplete
# record and never an allocation (diag_log.h counted_block_record_reader).
add_executable(test_step_diag_log_review test_step_diag_log_review.cpp)

target_include_directories(test_step_diag_log_review PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_step_diag_log_review PRIVATE kokkos swmm5)

foreach(_t
    R1_garbage_count_is_an_incomplete_record_not_an_allocation
    R2_position_keeps_the_records_before_a_garbage_count
    R3_whole_blocks_are_still_read)
  add_test(NAME UNIT-STEP-DIAG-LOG-REVIEW-${_t}
           COMMAND test_step_diag_log_review ${_t})
endforeach()

# The 2a.1 reviewer test: the SWMM step-capture getters driven through the public swmm5.h
# API on a generated dynamic-wave network. It links the swmm5 target alone and was
# committed with chunk 2a.1 without a registration.
add_executable(test_swmm_step_capture_review test_swmm_step_capture_review.cpp)

target_include_directories(test_swmm_step_capture_review PRIVATE
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include)

target_link_libraries(test_swmm_step_capture_review PRIVATE swmm5)

set(TRITON_SWMM_STEP_CAPTURE_REVIEW_CASES
  contracts_outside_a_solve
  argument_and_capacity_refusals
  no_solve_step_reads_zero
  domain_sums_equal_serial_sum_of_per_node_values
  capture_is_thread_count_independent
  ordinals_follow_non_outfall_order
  model_reaches_every_branch)

foreach(_t IN LISTS TRITON_SWMM_STEP_CAPTURE_REVIEW_CASES)
  add_test(NAME UNIT-SWMM-STEP-CAPTURE-REVIEW-${_t}
           COMMAND test_swmm_step_capture_review ${_t})
endforeach()

# The T3 drain, read from src/triton.h: a source-structure test with no solver link.
add_executable(test_coupling_interval_review test_coupling_interval_review.cpp)

set(TRITON_COUPLING_INTERVAL_REVIEW_TESTS
  R1_default_drain_depends_on_run_end
  R2_default_drain_depends_on_print_interval
  R3_no_drain_build_keeps_only_the_run_end
  R4_one_drain_boolean_feeds_step_and_settle)

foreach(_t IN LISTS TRITON_COUPLING_INTERVAL_REVIEW_TESTS)
  add_test(NAME UNIT-COUPLING-INTERVAL-REVIEW-${_t}
           COMMAND test_coupling_interval_review ${CMAKE_SOURCE_DIR}/src/triton.h ${_t})
endforeach()

# A coupled cfg whose SWMM model couples no node must stop at startup with
# "couples no node" rather than finish as a surface-only run. One triton.exe launch
# under the simulation tests' run command, held to a hard 5 s budget. Registered
# only for the SERIAL backend, the one its runtime is measured on.
if("${BACKEND}" STREQUAL "SERIAL")
  add_test(NAME UNIT-ZERO-NODE-REFUSAL
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_zero_node_refusal.py
                   --run-command "${RUN_COMMAND}"
                   --exe $<TARGET_FILE:${TRITON_EXECUTABLE}>)
  set_tests_properties(UNIT-ZERO-NODE-REFUSAL PROPERTIES TIMEOUT 5 RUN_SERIAL TRUE)
endif()

# A snapshot resume of a coupled model that routes water quality must equal the
# uninterrupted run in every quality output: one clean run and two resumes from
# its checkpoint 2 (the snapshot route, and the exchange replay as the control),
# compared byte for byte in swmm/*.out and by section in the .rpt. Registered
# only for the SERIAL backend, like UNIT-ZERO-NODE-REFUSAL.
if("${BACKEND}" STREQUAL "SERIAL")
  add_test(NAME UNIT-QUALITY-RESUME
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_quality_resume.py
                   --run-command "${RUN_COMMAND}"
                   --exe $<TARGET_FILE:${TRITON_EXECUTABLE}>)
  set_tests_properties(UNIT-QUALITY-RESUME PROPERTIES TIMEOUT 120)
endif()

# Chunk 2b.1: the T6 tie-break of diagnostics::min_dt_loc (interior wins over a ghost twin).
add_executable(test_dt_tiebreak test_dt_tiebreak.cpp)
target_include_directories(test_dt_tiebreak PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test_dt_tiebreak PRIVATE kokkos)
foreach(_t IN ITEMS T1_interior_wins_over_ghost_twin T2_west_ghost_twin T3_smaller_index_among_interior
                    T4_strict_ghost_minimum_reports_the_ghost)
  add_test(NAME UNIT-DT-TIEBREAK-${_t} COMMAND test_dt_tiebreak ${_t})
endforeach()

# Chunk 2b.1 reviewer test: source-structure properties of the surface captures (rule 6).
# Needs no link line; it reads src/diagnostics.h and src/kernels.h beside the triton.h path.
add_executable(test_surface_diag_review test_surface_diag_review.cpp)
set(TRITON_SURFACE_DIAG_REVIEW_TESTS
  S1_capture_code_never_writes_through_a_solver_pointer
  S2_collectives_are_not_under_a_rank_dependent_condition
  S3_capture_calls_sit_only_at_rule_6_positions
  S4_every_diag_bracket_opens_with_no_other_category_open
  S5_print_instant_row_precedes_the_flush_and_the_cfg
  S6_t6_collective_follows_the_min_allreduce
  S7_close_row_writes_pending_rows_before_closing_the_files)
foreach(_t IN LISTS TRITON_SURFACE_DIAG_REVIEW_TESTS)
  add_test(NAME UNIT-SURFACE-DIAG-REVIEW-${_t}
           COMMAND test_surface_diag_review ${CMAKE_SOURCE_DIR}/src/triton.h ${_t})
endforeach()

# Chunk 2b.1 repair: the timer-call order of super_timer start() and stop() (Other residual).
add_executable(test_supertimer_order test_supertimer_order.cpp)
foreach(_t IN ITEMS T1_start_reads_the_clock_before_the_lookup T2_stop_looks_up_once_before_the_clock
                    T3_control_old_start_is_flagged T4_control_old_stop_is_flagged)
  add_test(NAME UNIT-SUPERTIMER-ORDER-${_t}
           COMMAND test_supertimer_order ${CMAKE_SOURCE_DIR}/src/supertimer.h ${_t})
endforeach()

# Package 1f: the per-node manhole table (swmm_manhole_table): the table reader and its
# refusals, the assignment of both columns by case-folded name in coupling order, the
# bit-identity of a constant-equal table with the constant fill loop, and the loader's
# exit status, message and rank-0 warning (run in a forked child). One node id per
# property. Same build arrangement as the tests above.
add_executable(test_manhole_table test_manhole_table.cpp)

target_include_directories(test_manhole_table PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_manhole_table PRIVATE kokkos swmm5)

set(TRITON_MANHOLE_TABLE_TESTS
  P1_table_with_comments_blank_lines_and_mixed_case_parses
  F1_a_line_that_is_not_a_name_and_two_numbers_is_refused_with_its_line
  F2_a_diameter_not_finite_or_not_above_zero_is_refused_with_its_line
  F3_a_loss_coefficient_not_finite_or_negative_is_refused_with_its_line
  F4_a_name_repeated_after_the_case_fold_is_refused_with_its_line
  F5_a_name_that_is_no_coupling_node_is_refused_with_its_line
  F6_a_coupling_node_with_no_row_is_reported
  A1_assignment_of_both_columns_follows_the_case_folded_name_in_coupling_order
  A2_a_table_equal_to_both_constants_is_bit_identical_to_the_constant_loop
  L1_every_refusal_stops_the_run_naming_the_file_and_the_line
  W1_rank_0_warns_how_many_diameters_exceed_dx_and_the_largest)

foreach(_t IN LISTS TRITON_MANHOLE_TABLE_TESTS)
  add_test(NAME UNIT-MANHOLE-TABLE-${_t}
           COMMAND test_manhole_table ${_t})
endforeach()

# Package 1j: the driven-stage open-water outfalls (swmm_driven_outfalls): the list and its
# refusals, the stage rule at hextra, the one-way backflow against the one-node manhole kernel,
# the outfall_stage.bin layout and its resume positioning cut at every byte offset, and the
# source-structure check that every call site of the feature sits under driven_active().
# Same build arrangement as the tests above; G1 and G2 read src/.
add_executable(test_driven_outfall test_driven_outfall.cpp)

target_include_directories(test_driven_outfall PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_driven_outfall PRIVATE kokkos swmm5)

target_compile_definitions(test_driven_outfall PRIVATE
  TRITON_H_PATH="${CMAKE_SOURCE_DIR}/src/triton.h")

set(TRITON_DRIVEN_OUTFALL_TESTS
  L1_list_file_format
  L2_outfall_types_read_as_swmm_reads_them
  L3_every_refusal_names_the_node
  L4_link_sign_follows_the_inp_orientation
  L5_strip_owner_is_the_row_stripe_rule
  S1_stage_rule_at_hextra
  S2_unit_conversions
  B1_backflow_removes_the_requested_depth
  B2_backflow_below_hextra_zeroes_the_momentum
  B3_backflow_near_zero_takes_what_the_cell_had
  B4_backflow_is_the_one_node_kernel_for_the_same_flow
  B5_launcher_applies_each_cell_and_skips_a_zero_request
  R1_header_and_record_layout
  R2_positioning_by_count_cut_at_every_offset
  R3_positioning_refuses_a_foreign_file
  G1_every_call_site_is_guarded_by_driven_active
  G2_the_manhole_path_is_not_edited)

foreach(_t IN LISTS TRITON_DRIVEN_OUTFALL_TESTS)
  add_test(NAME UNIT-DRIVEN-OUTFALL-${_t}
           COMMAND test_driven_outfall ${_t})
endforeach()

# Package 1j: the engine surface the driven outfalls stand on, driven through swmm5.h on
# generated dynamic-wave models: the existing setter writes a FIXED outfall's stage in the
# model's unit, leaves a junction alone, reverses the link flow above the crown, gives the
# free-outfall flow below the invert, and a reversed conduit keeps the .inp orientation.
# Links the swmm5 target alone, like the 2a.1 reviewer test above.
add_executable(test_outfall_stage_api test_outfall_stage_api.cpp)

target_include_directories(test_outfall_stage_api PRIVATE
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include)

target_link_libraries(test_outfall_stage_api PRIVATE swmm5)

set(TRITON_OUTFALL_STAGE_API_CASES
  setter_writes_the_fixed_stage_in_model_units
  setter_leaves_a_junction_untouched
  stage_above_the_crown_reverses_the_link_flow
  stage_below_the_invert_is_the_free_outfall
  reversed_conduit_keeps_the_inp_orientation)

foreach(_t IN LISTS TRITON_OUTFALL_STAGE_API_CASES)
  add_test(NAME UNIT-OUTFALL-STAGE-API-${_t}
           COMMAND test_outfall_stage_api ${_t})
endforeach()

add_executable(test_manhole_table_review test_manhole_table_review.cpp)

target_include_directories(test_manhole_table_review PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_manhole_table_review PRIVATE kokkos swmm5)

set(TRITON_MANHOLE_TABLE_REVIEW_TESTS
  R1_values_travel_with_their_node_to_the_owning_rank
  R2_empty_key_and_constant_equal_table_are_byte_identical
  R3_crlf_and_missing_final_newline
  R4_token_consumption
  R5_every_rank_exits_on_a_refusal
  R6_constant_warning_unchanged_and_absent_under_a_table)

foreach(_t IN LISTS TRITON_MANHOLE_TABLE_REVIEW_TESTS)
  add_test(NAME UNIT-MANHOLE-TABLE-REVIEW-${_t}
           COMMAND test_manhole_table_review ${_t})
endforeach()

# Package 1j reviewer test (adopted from the 1j.1 reviewer round): the position table of the
# coupling blocks and the agreement of the backflow volume between kernel, record and cell.
add_executable(test_driven_outfall_review test_driven_outfall_review.cpp)
target_include_directories(test_driven_outfall_review PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)
target_link_libraries(test_driven_outfall_review PRIVATE kokkos swmm5)
target_compile_definitions(test_driven_outfall_review PRIVATE TRITON_H_PATH="${CMAKE_SOURCE_DIR}/src/triton.h")
foreach(_t IN ITEMS RV1_feature_calls_follow_the_position_table_in_both_blocks RV2_backflow_volume_agrees_between_kernel_record_and_cell)
  add_test(NAME UNIT-DRIVEN-OUTFALL-REVIEW-${_t} COMMAND test_driven_outfall_review ${_t})
endforeach()

# Package 1m: the per-node exemption of the DEM-rim loop (swmm_dem_rim_exempt_nodes): a
# source-structure test of src/triton.h and src/config_utils.h with no link line. The rim
# loop is entered only with a DEM, MPI and Kokkos, so the properties are read from the
# source: the skip precedes the loop's own refusal, an absent key reaches no new statement,
# every refusal exits, no collective sits in the key block, and the rim line counts one node
# fewer. Each property is also run on a copy broken on purpose and must fail there.
add_executable(test_dem_rim_exemption test_dem_rim_exemption.cpp)

foreach(_t
    K1_key_is_read_with_an_empty_default
    E1_a_listed_node_is_skipped_before_the_refusal
    E2_an_absent_key_reaches_no_new_statement
    R1_every_refusal_exits_and_the_inert_key_is_named
    M1_no_collective_in_the_key_block
    L1_the_rim_line_counts_one_node_fewer)
  add_test(NAME UNIT-DEM-RIM-EXEMPTION-${_t}
           COMMAND test_dem_rim_exemption ${CMAKE_SOURCE_DIR}/src/triton.h
                   ${CMAKE_SOURCE_DIR}/src/config_utils.h ${_t})
endforeach()
add_executable(test_dem_rim_exemption_review test_dem_rim_exemption_review.cpp)

foreach(_t
    F1_case_fold_on_both_sides
    O1_refusal_order_and_the_coupling_refusal_exits
    S1_set_include_inside_the_swmm_guard
    Z1_the_skip_assigns_no_running_total)
  add_test(NAME UNIT-DEM-RIM-EXEMPTION-REVIEW-${_t}
           COMMAND test_dem_rim_exemption_review ${CMAKE_SOURCE_DIR}/src/triton.h ${_t})
endforeach()

# Chunk 1a.2 (A2, DR-5, AC-A2-3): the end-of-step exchange cell solution alone,
# against hand-worked values: one and several junctions, a dry cell, A = 0, S = 0,
# a level exactly at the rim, the limiter, and the other inflow P worked out over two
# steps of different length. Same build arrangement as the tests above.
add_executable(test_exchange_end_of_step test_exchange_end_of_step.cpp)

target_include_directories(test_exchange_end_of_step PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver/include
  ${CMAKE_SOURCE_DIR}/external/swmm/src/solver)

target_link_libraries(test_exchange_end_of_step PRIVATE kokkos swmm5)

set(TRITON_EXCHANGE_END_OF_STEP_TESTS
  E1_one_junction_hand_worked
  E2_several_junctions_share_one_surface
  E3_dry_cell
  E4_A_zero
  E5_level_exactly_at_rim
  E6_limiter_drains_to_zero
  E7_P_over_two_steps_different_length)

foreach(_t IN LISTS TRITON_EXCHANGE_END_OF_STEP_TESTS)
  add_test(NAME UNIT-exchange_end_of_step-${_t}
           COMMAND test_exchange_end_of_step ${_t})
endforeach()
