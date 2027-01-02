---
type: workflow
title: Preparing configuration, rasters, and forcing
description: Prepare a cfg and compatible grid/forcing inputs using the actual parser, path, unit-conversion, coordinate-mapping, and boundary contracts rather than assuming comprehensive startup validation.
tags: [configuration, inputs, rasters, forcing]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-aa1ee9798c4a664b9278054e
    resource: repo://doc/configuration_reference.rst
  - id: openwiki-source-34648547d88511ebf4f3016d
    resource: repo://src/config_utils.h
  - id: openwiki-source-f7749a16559cdcc937155ed0
    resource: repo://src/dem_utils.h
  - id: openwiki-source-6e0be7200d0fd23df741e948
    resource: repo://src/diag_log.h
  - id: openwiki-source-31bb4be3ac28853eaf5bca8e
    resource: repo://src/extbc.h
  - id: openwiki-source-bdbe4d036fb8d6bb3ba39aff
    resource: repo://src/inflow.h
  - id: openwiki-source-c0337859aaa213a6523dbbc6
    resource: repo://src/kernels.h
  - id: openwiki-source-cef92bf761507f540f5c5b62
    resource: repo://src/matrix.h
  - id: openwiki-source-fbe082bc4fe57162918ea012
    resource: repo://src/output.h
  - id: openwiki-source-8c8851b95d1dd205c6313010
    resource: repo://src/string_utils.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-bf72216494b5e09a47393d71
    resource: repo://test/allatoona.cfg
  - id: openwiki-source-6961ff65795652b927a9b6c4
    resource: repo://test/circular_dambreak.cfg
  - id: openwiki-source-af9f40867bb6be2ed0afa556
    resource: repo://test/coupled_case_substep/swmm/hydraulics.inp
  - id: openwiki-source-47ce21353e1f2c4629fd35a5
    resource: repo://test/coupled_resume_suite.sh
  - id: openwiki-source-a10179da0c454e427bfbac09
    resource: repo://test/diagnostics_neutrality_suite.sh
  - id: openwiki-source-058de92abed64f71f18b7b08
    resource: repo://test/exchange_hold_capture_suite.sh
  - id: openwiki-source-6e9b08714fd32f7ba56cec6f
    resource: repo://test/neutrality_compare.py
  - id: openwiki-source-74660e0531d6a7e9a3a972d3
    resource: repo://test/openloop/openloop_driver.c
  - id: openwiki-source-bdbd350f7b09dfbcb292e92a
    resource: repo://test/paraboloid.cfg
  - id: openwiki-source-441d62ebd8201cfbd330c293
    resource: repo://test/substep_source_check.py
  - id: openwiki-source-a81b5da715651a08b32f849b
    resource: repo://test/test_review_area_mean_second.py
  - id: openwiki-source-f7ab6cb71d4d132453b63fe8
    resource: repo://test/test_review_f2_stock_ponding.py
  - id: openwiki-source-dabb28f368ed3b144d31e1fc
    resource: repo://test/test_review_m4_switches.py
  - id: openwiki-source-957ffda5c3fe8c8b497e2b14
    resource: repo://test/test_review_m7_repair_switches.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# Preparing configuration, rasters, and forcing

## Preparation workflow

Choose a sample cfg matching the intended forcing, then prepare its referenced inputs in the launch directory's path layout. The Allatoona test cfg combines point hydrographs, a roughness raster, runoff zones, and external boundaries. Paraboloid uses initial H/QX/QY rasters and observations without hydrologic forcing; circular dambreak supplies initial depth with empty initial discharge paths. These are concrete examples, not schemas or validation guarantees.

For coupled input examples, [`test/coupled_case/TRITONSWMM.cfg`](../../test/coupled_case/TRITONSWMM.cfg) combines an external boundary and point inflow with the SWMM model; the [outfall fixture cfg](../../test/coupled_case_outfall/TRITONSWMM.cfg) separately declares its coupling nodes. The neutrality driver adds the driven-outfall option in selected arms; it is not enabled by that fixture cfg alone.

For a new case:

1. Establish a projected, meter-based DEM grid and aligned ancillary rasters.
2. Select raster encoding (`input_format`) separately from distribution (`input_option`).
3. Set roughness and initial surface state; preserve the distinction between initialization files and a checkpoint restart.
4. Match source/zone counts and coordinate order to forcing columns; prepare times and rates in the reader's input units.
5. Add observations and explicit edge segments only where needed.
6. Choose simulation end time, print settings, and a complete output set suitable for any intended restart.

Evidence: [Allatoona cfg](../../test/allatoona.cfg), [paraboloid cfg](../../test/paraboloid.cfg), [dambreak cfg](../../test/circular_dambreak.cfg), [setup guidance](../../doc/simulation_setup.rst).

## Cfg syntax, duplicates, and defaults

`ConfigUtils::parse_cfg` trims each whole line, ignores empty lines and lines starting with `#`, splits on `=`, removes a surrounding pair of double quotes from the first value token, and inserts the pair into a `std::map`. **The first occurrence of a duplicate key wins** because insertion does not overwrite an existing key. Appending a changed setting to a cfg that already has it is not an override mechanism.

This is not an INI, YAML, or general quoted-string parser:

- Individual key/value tokens are not trimmed by `StringUtils::split`; use `key=value`, not spaces around the equals sign.
- Inline `#` handling tests the preceding character rather than tracking quoted-string state; do not assume an arbitrary quoted `#` is protected.
- Extra `=` tokens are concatenated without restoring separators. Avoid equals signs inside values.
- Malformed lines are indexed before a complete token-count check. The parser is not a safe diagnostic layer for arbitrary malformed input.

`args` returns an empty string for a missing key; `argsd` returns its explicit fallback. Many numeric settings use `atoi`/`atof`, so an absent or malformed value is not automatically reported as a missing required setting. Unknown keys remain unused rather than being checked against a schema. Names and format selectors are case-sensitive except where conversion is explicit: `print_option` is lowercased, but `max_value_print_option` is not.

Selected real defaults include `checkpoint_id=0`, `it_count=0`, `it_print=10000`, empty optional paths, `input_folder=input`, `output_folder=output`, and observation print interval falling back to the raster print interval. Empty/missing `input_option` becomes `SEQ` for legacy cfgs. SWMM-specific keys are parsed only in a coupled build; snapshot policy and DEM-rim booleans default off, while `swmm_coupling_nodes` defaults empty. Use [SWMM coupling](../integrations/swmm-coupling.md) for that separate input contract.

Evidence: [missing-key defaults](../../src/config_utils.h#L459-L475), [typed cfg population](../../src/config_utils.h#L709-L798), [legacy distribution default](../../src/config_utils.h#L851-L853), [untrimmed split](../../src/string_utils.h#L197-L213).

## Paths: input filenames are not relative to the cfg

The selected cfg is opened as a supplied filename. DEM, roughness, forcing, source/observation, and boundary-list filenames are passed directly to file readers. Relative values therefore depend on the process working directory, not the cfg's parent directory and not an automatic `input_folder` prefix. Type-1 boundary files are an exception: the boundary parser prepends `extbc_dir` to their filename.

Output/checkpoint paths use an executable-derived project root. `get_root_dir` makes the invocation path absolute when needed, then strips two path components without symlink resolution. Several output and SWMM paths concatenate that root and `output_folder`; keep this layout separate from ordinary working-directory input paths. The configuration documentation's global-folder language is not evidence that every path is rebased uniformly.

The test cfgs deliberately use paths such as `../input/...`, matching their configured working directory. A cfg copied elsewhere does not carry its own path base with it. See [checkpoint and resume](checkpoint-and-resume.md) before moving output trees.

Evidence: [coordinate reader and boundary parsing](../../src/config_utils.h#L467-L644), [project root](../../src/config_utils.h#L833-L853).

## Raster encoding and distribution

| Setting | Actual reader behavior |
|---|---|
| `input_format=ASC` | Selects text readers. Other values follow binary branches; this is not general support for additional format names. |
| `input_option=SEQ` | Reads a global DEM header and rank-zero global raster data, then partitions/scatters it. |
| `input_option=PAR` | Reads the global header from `header_filename` as ASCII regardless of raster encoding, then reads rank-suffixed raster pieces. |

A sequential ASCII DEM has the conventional six-line header ordered as ncols, nrows, lower-left x, lower-left y, cell size, and NODATA, followed by rows of elevation. The header loader selects fields by **line position**, taking each line's final space-separated token; it does not validate the header labels as a schema. Binary DEM header values are read as the configured template value type in the same ordered slots.

ASCII roughness, runoff, and initial-condition rasters are headerless. The ordinary binary matrix reader expects its own row/column header before values; the full binary DEM path instead skips the DEM header width. Binary inputs therefore depend on the configured numeric representation; they are not interchangeable with arbitrary GIS binaries. GeoTIFF is an output integration, not an input branch here.

PAR paths append the padded rank and fixed extension: `{dem_prefix}_{rank}.dem`, `{roughness_prefix}_{rank}.mann`, `{runoff_prefix}_{rank}.rmap`, and `{initial_field_prefix}_{rank}.out`. Supply prefixes rather than already-suffixed filenames. Rank input pieces exclude ghost cells; initialization adds those and exchanges data. Dynamic restarts can read the regular pieces before redistribution to saved row counts.

Evidence: [DEM header parsing](../../src/dem_utils.h#L162-L294), [global reads](../../src/triton.h#L717-L847), [PAR DEM/roughness](../../src/triton.h#L905-L994), [PAR initial and runoff reads](../../src/triton.h#L1018-L1121), [binary readers](../../src/matrix.h#L1197-L1255).

### Grid and validation limits

Match grid dimensions, resolution, origin, alignment, and physical units before launching. This is a setup obligation, not a comprehensive startup validator. Headerless ASCII reads check matrix dimensions; binary matrices check their stored dimensions. Header-skipping DEM reads allocate the expected shape and read directly. None of these readers establishes CRS or geospatial alignment for ancillary grids.

ASCII data split on literal spaces, with an explicit too-many-columns diagnostic suggesting repeated separators. Values containing a decimal point use `atof`; other tokens use `atoi`. Use ordinary decimal notation and single-space-separated rows, not arbitrary whitespace or bare exponent-only numeric formatting. Binary reads do not uniformly verify complete payload reads.

The DEM's NODATA value is retained as metadata, but the shown matrix path loads elevation values literally rather than building a masked grid. Prepare valid terrain instead of expecting a NODATA mask to exclude cells. No raster reprojection occurs in this input path.

Evidence: [ASCII and binary matrix readers](../../src/matrix.h#L1049-L1255), [DEM metadata](../../src/dem_utils.h#L149-L158), [DEM loading](../../src/triton.h#L717-L762).

## Roughness and initial state

A nonempty `n_infile` supplies spatial Manning coefficients; otherwise the solver fills a constant `const_mann` raster. It adds ghosts, copies edge roughness, and squares coefficients for the numerical friction path. Supply Manning n, not pre-squared values.

Optional `h_infile`, `qx_infile`, and `qy_infile` initialize depth and the two unit-discharge components. They do not represent velocities despite `u`/`v` appearing in output selectors and internal variable names. Empty initial fields are zero-filled for a clean start. A positive checkpoint ID instead replaces this state from saved binary outputs and ghost rings, with historical maximum depth handled by its own output option. Initial-condition files alone are not a complete coupled resume.

Evidence: [roughness and initial readers](../../src/triton.h#L764-L834), [clean-state fallback](../../src/triton.h#L1764-L1792), [checkpoint state replacement](../../src/triton.h#L1182-L1192), [source depth/volume use](../../src/kernels.h#L891-L921).

## Point hydrographs and coordinates

Point forcing uses `num_sources`, `hydrograph_filename`, and `src_loc_file`. Hydrograph rows are comma-separated time followed by source discharge columns, with `%` starting the ignored remainder. Startup converts time from hours to seconds but leaves point discharge unchanged; the intended discharge unit is cubic meters per second. The source-location reader consumes comma-separated x,y pairs in the same order as those columns, skipping `%` comment lines.

Coordinates use the DEM's lower-left origin and cell size. The concrete mapping is `col = ceil((x-xll)/dx + 1e-16)-1` and `row = ceil(nrows-(y-yll)/dx + 1e-16)-1`, followed by rank-row and ghost-padding offsets. Rows thus run from the top of the grid, unlike y coordinates increasing upward. Use interior cell coordinates rather than assuming arbitrary outer-edge points map into the domain. Out-of-domain source cells terminate startup.

The local source table retains original source-column indices after row-strip ownership assignment. At runtime the selected hydrograph interval is linearly interpolated at `simtime`, then adds `Q*dt/dx²` to the owning surface cell's depth. Count consistency, strictly ordered/nonduplicate timestamps, and usable time coverage are preparation requirements; the shown parser does not provide a full table-schema validation pass. Avoid coincident point sources unless their shared-cell update behavior has been separately established.

Evidence: [tabular reader and conversion](../../src/inflow.h#L175-L295), [source location parser](../../src/config_utils.h#L295-L355), [source ownership and bounds](../../src/triton.h#L1270-L1375), [coordinate formulas](../../src/triton.h#L2142-L2151), [interval selection](../../src/triton.h#L2513-L2533), [source kernel](../../src/kernels.h#L891-L921).

## Distributed runoff is interval-indexed, not the point interpolation path

`num_runoffs`, `runoff_filename`, and `runoff_map` define zone forcing. The runoff series uses hours and mm/hour on input; startup converts times to seconds and intensities to meters/second. Interior runoff-map values index zone columns starting at zero. The host table is laid out by zone then time, and the kernel directly uses `zone_id * number_of_times + current_row` before adding intensity times dt to depth.

Unlike point hydrographs, runoff uses the selected row's intensity, not linear interpolation. The simulation advances its runoff index when passing the next timestamp and holds the last row after the end. Prepare adequate temporal sampling and valid IDs in `[0, num_runoffs)`; the kernel shown has no range guard for map IDs. Streamflow and runoff may both be enabled, so avoid counting the same water twice.

Evidence: [conversion](../../src/triton.h#L700-L708), [zone table construction](../../src/triton.h#L1846-L1902), [runtime interval selection](../../src/triton.h#L2495-L2510), [runoff kernel indexing](../../src/kernels.h#L943-L975), [zone/unit guidance](../../doc/configuration_reference.rst#L294-L365).

## Observation mapping

`time_series_flag` enables parsing `observation_loc_file` using the same x,y reader. Observation cells use the same coordinate formulas and row-strip ownership mapping as sources; `print_observation` controls their output interval. A critical validation difference: the shown out-of-bounds observation branch prints an error but does **not** exit there, unlike the source branch. Check observation locations before launching rather than treating the message as a guaranteed clean refusal.

Evidence: [observation parse gate](../../src/config_utils.h#L713-L718), [observation mapping](../../src/triton.h#L1537-L1598), [interval default](../../src/config_utils.h#L697-L701).

## Global edges and explicit external boundaries

`open_boundaries=0` initializes exterior DEM ghosts as walls; a true setting copies boundary terrain/state. Explicit boundary segments are applied after the general open-boundary copy and can replace behavior on selected edges.

`num_extbc` controls how many rows of the comma-separated boundary declaration are consumed. Each row supplies type,x1,y1,x2,y2 and a type-dependent value. Nonzero types require the extra field; type 1 joins it to `extbc_dir` and reads a time-level table. Endpoint coordinates are mapped into cells, checked for edge membership/alignment by `ExtBC`, expanded into a straight edge segment, then assigned to rank-local cell lists. This is not arbitrary interior polyline rasterization.

| Type | Input and numerical meaning |
|---|---|
| 0 | No external parameter file; copy adjacent interior H/QX/QY into ghosts, including corner handling. |
| 1 | Time in hours and **water-surface level**, not discharge or depth. Times become seconds; the kernel interpolates at the timestep midpoint and computes nonnegative depth as level minus DEM elevation. |
| 2 | Scalar normal-slope parameter used with local depth and squared Manning coefficient to determine boundary velocity/discharge. |
| 3 | Scalar Froude number; boundary velocity scales as Froude times `sqrt(g*h)`. |

Do not infer complete numeric/range validation from these types. The endpoint checker enforces specific upper-bound, perimeter and alignment conditions, not a full geospatial schema; unsupported type codes and malformed/undersized tables are not a validated extension mechanism. Use ordered time series extending safely beyond the simulated midpoint times rather than relying on every equality endpoint case.

Evidence: [declaration parser](../../src/config_utils.h#L440-L553), [boundary object and endpoint checks](../../src/extbc.h#L138-L292), [hours conversion](../../src/extbc.h#L329-L337), [rank setup](../../src/triton.h#L1618-L1688), [application order](../../src/triton.h#L2919-L2937), [type behavior](../../src/kernels.h#L1169-L1262).

## Coupled model and optional captures

Omit `inp_filename` for a surface-only run, even in a SWMM-enabled build. A supplied model must couple at least one junction. `swmm_coupling_nodes` defaults to legacy selection from `[INFLOWS]` FLOW entries; use `ALL_JUNCTIONS` or a list file to select explicitly. SWMM `[COORDINATES]` must already match the DEM coordinate system regardless of SWMM flow units. Name-list files have no header, one name per line, and ignore blanks and whole-line `;` comments; names are matched case-insensitively.

| Key | Default and accepted input |
|---|---|
| `swmm_manhole_table` | Empty uses global `manhole_diameter` and `manhole_loss`. Otherwise use a headerless whitespace-separated `node diameter_m loss` table, one row per coupling node, no unknown or duplicate names. Diameter must be finite and positive; loss finite and nonnegative. Blank lines and whole-line `;` comments are ignored. |
| `swmm_node_rim_from_dem`, `swmm_dem_rim_exempt_nodes` | DEM rims are off and the exemption path is empty by default. With DEM rims on, an optional list of coupling nodes keeps their SWMM rims. A nonempty list with no model or DEM rims off is refused, as are repeated or non-coupled names. An empty list exempts nobody. |
| `swmm_driven_outfalls` | Empty or an empty list disables driving. A nonempty list requires a coupled model and distinct `FIXED` outfalls with coordinates and exactly one connected link each. Each outfall needs an in-domain cell not shared with a coupling node or another driven outfall; outfalls are not themselves coupling junctions. |
| `swmm_coupling_interval`, `swmm_coupling_lag` | Defaults `1`, `0`. Parsed integer interval must be at least `1`; lag must be `0` or `1`. The interval counts TRITON steps per SWMM step, lag `1` defers new depths by one TRITON step, and print and run boundaries drain pending work. |
| `swmm_substep` | Default `0`; parsed integer must be `0` or `1`. At `1`, SWMM may subdivide the time span handed to it according to its routing step limit. It does not change the TRITON surface step or the number of surface steps collected by `swmm_coupling_interval`. The [substep fixture](../../test/coupled_case_substep/swmm/hydraulics.inp) sets `ROUTING_STEP 0.25` and `VARIABLE_STEP 0.75` to exercise subdivision. Keep the flag unchanged on either resume route. |
| `swmm_node_area_mean` | Default `0`; parsed integer must be `0` or `1`. At `1`, eligible SWMM junction depth updates use the mean of the beginning-of-step and current trial areas. It can be used with end-of-step exchange on a clean start. Keep this key unchanged on snapshot or replay resume: the exchange header does not check it. |
| `swmm_exchange_end_of_step` | Default `0`; parsed integer must be `0` or `1`. At `1`, TRITON solves exchange using the end-of-step surface depth. Requires interval `1`, lag `0`, `swmm_substep=0`, and no exchange-hold capture. A positive `checkpoint_id` is refused before any checkpoint file is read. |
| `swmm_book_surface_flood` | Default `0`; parsed integer must be `0` or `1`. At `1`, SWMM accounts for coupled sewer-to-surface exchange as flooding rather than external outflow. This is a reporting/accounting option, not a change to the exchanged flow. |
| `swmm_stock_ponding` | Default `0` retains the fork's permissive ponding rule. At `1`, dynamic-wave routing uses stock SWMM's eligibility rule: ponding requires `ALLOW_PONDING` and positive ponded area for the node. Parsed integer must be `0` or `1`. Unlike flood booking, this option can change depths and overflow. |
| `swmm_diag_steps`, `swmm_diag_node_path3_per_step`, `swmm_diag_links` | Off by default. The first two are numeric toggles for SWMM step/interval capture and per-step node capture respectively. For link flow use `ALL` or a nonempty list of distinct valid link names; lists preserve file order. |
| `swmm_diag_exchange_hold` | Default `0`. Only a parsed value of `1` with a supplied SWMM model enables the pre-exchange depth capture. It requires `swmm_coupling_interval=1`, `swmm_coupling_lag=0`, and a clean start (no positive `checkpoint_id`). It does not require `swmm_diag_steps`. |
| `swmm_diag_substeps`, `swmm_diag_substep_nodes` | Default `0` and empty. Capture accepts parsed integer `0` or `1`; `1` requires `swmm_substep=1`. Leave the node selector empty for substep records only. Use `ALL` for all non-outfall nodes or a nonempty list file of distinct non-outfall node names, in file order, for the additional node stream. A nonempty selector requires capture on. |
| `swmm_diag_node_volume` | Default `0`. Any nonzero parsed integer enables print-interval volume terms and branch counts for all non-outfall nodes in SWMM node-index order, with no selector or substep prerequisite. Volume-exact routing selects DNV4 (end carry and maximum carry level); otherwise either ponding repair selects DNV3 (agreement maximum and count), and the default format is DNV2. Crown-area removal alone leaves DNV2. |
| `swmm_diag_node_trace` | Empty disables DNT1. Otherwise give a path to a nonempty list of distinct non-outfall node names. Matching is case-insensitive; records and the `.nodes` sidecar follow list order. Unknown names, outfalls, and repeats are refused. There is no `ALL` selector or substep prerequisite. |
| `swmm_diag_conduit_attribution` | Default `0`. Any nonzero parsed integer enables DCA1 for all conduits, in engine getter order, with one record per print interval and a `.links` sidecar. Refused if the model has no conduits. No node/link selector or substep prerequisite. |
| `swmm_diag_conduit_momentum` | Default `0`; parsed integer must be `0` or `1`. At `1`, writes DCM1 and a `.links` sidecar for the engine's conduits at print intervals; a model with no conduits is refused. This capture does not require either SLOT hydraulic switch. |
| `diag_domain_balance`, `diag_wet_cells`, `diag_dt_limiter` | Off by default, available with or without SWMM coupling. A nonzero value enables its capture; the timestep-limiter stream has no records for fixed timesteps. |

In a SWMM-enabled build, startup validates end-of-step exchange, interval and lag, sub-stepping, averaged area, surface-flood booking, stock ponding, the hydraulic test switches, the volume-exact/full-area/momentum settings, and substep-capture dependencies before checking `inp_filename`. These checks operate on converted integers (`atoi` is not strict token validation); use literal `0` or `1` for binary switches. With a model and exchange-hold capture enabled, startup aborts on the first incompatible setting (interval, lag, then checkpoint), unless the earlier end-of-step incompatibility already refused startup. The hold file has one record per TRITON step and is not positioned on resume. Ordinary `swmm_diag_steps` capture does not impose these restrictions.

With a model, initialization applies the routing switches after installing the coupling-node slots and before any step or restore. Rank zero declares enabled step, substep, node-volume, node-trace, conduit-attribution and conduit-momentum captures before clean start or resume; it resolves capture lists against the opened model at declaration.

### Experimental hydraulic switches

These are not capture options. All default to `0` (off) and accept parsed `0` or `1`, except `swmm_test_ponded_implicit`, which also accepts `2`.

| Key | Effect when enabled |
|---|---|
| `swmm_test_ponded_state_consistent` | Uses the effective area from manhole diameter ($\pi d^2/4$) for forced-ponded storage/depth consistency. Requires a positive diameter at every coupling node and is incompatible with `swmm_stock_ponding=1`. |
| `swmm_test_store_drop_booked` | Books the ponded store drop as overflow on the non-flooded branch, subject to the engine's small-flow threshold. |
| `swmm_test_min_surfarea_off` | Skips the `MIN_SURFAREA` floor where the computed surface area is positive. |
| `swmm_test_relaxation_converged` | Removes under-relaxation from the normal-branch depth update. |
| `swmm_test_ponded_relaxed` | On a flooded effective-area node, blends the previous trial depth and the storage-law depth equally after the first trial. |
| `swmm_test_ponded_implicit` | Uses an implicit depth step for held effective-area nodes. Both `1` and `2` are accepted; the M7 chain oracle distinguishes them and expects value `2` not to qualify in its filled phase. Acceptance is not qualification. |
| `swmm_test_crown_area_off` | Removes the crown-area blend from the surcharge denominator just above the crown, leaving `sumdqdh`. This switch can be used without the effective-area law. |
| `swmm_node_volume_exact` | Uses the volume-exact node update: conduit-end storage changes, narrow SLOT storage, the shaft storage law and retained carry. Requires `SURCHARGE_METHOD SLOT`; the engine refuses a Type1 pump drawing from any non-storage inlet node. |
| `swmm_slot_full_area_flow` | Limits the area used for full-pipe momentum to full pipe area. Requires `SURCHARGE_METHOD SLOT` but does not require the volume-exact switch. |

Relaxed and implicit ponding each require `swmm_test_ponded_state_consistent=1` and cannot be enabled together. The effective-area law in turn requires `swmm_stock_ponding=0` and a positive manhole diameter at every coupling node. Invalid values or incompatible switch settings abort startup; the value and combination checks run even in a SWMM-enabled build with no model.

`swmm_node_volume_exact=1` conflicts specifically with `swmm_stock_ponding`, `swmm_test_ponded_state_consistent`, `swmm_test_store_drop_booked`, `swmm_test_ponded_relaxed`, and `swmm_test_ponded_implicit` when nonzero. This is not a blanket ban on other `swmm_test_*` switches. Cfg values and these conflicts are checked before opening a model; surcharge method and pump topology are checked by SWMM after opening it. The open-loop driver's `--node-volume-parts` component mask and `--test-slot-width` override are not coupled cfg keys.

Keep the hydraulic switches, ponding, flood booking, and manhole inputs unchanged across a restart. The exchange header enforces the substep flag, not all settings reapplied from cfg. With node-volume capture enabled, a change between DNV2, DNV3 and DNV4 prevents positioning the existing stream for continuation.

See [SWMM coupling](../integrations/swmm-coupling.md) for the exchange mechanism and [outputs and diagnostics](outputs-and-diagnostics.md) for artifact names and formats. Preserve model inputs, name ordering, and enabled streams when [resuming a checkpoint](checkpoint-and-resume.md).

Evidence: [defaults](../../src/config_utils.h#L759-L790), [early end-of-step validation](../../src/triton.h#L475-L493), [coupling validation](../../src/triton.h#L557-L738), [volume-exact conflict list](../../src/swmm_triton.h#L899-L911), [engine switch installation and refusal diagnostics](../../src/swmm_triton.h#L3275-L3347), [area selection near the rim](../../test/test_review_area_mean_second.py#L2-L12), [capture header check](../../src/diag_log.h#L157-L169).

## Timing and verification boundary

Simulation control uses seconds after input conversion. `sim_duration` is the ending simulation time, not an extra duration added to `sim_start_time`; checkpoint restarts retain that distinction. `time_increment_fixed`, `time_step`, `courant`, and `hextra` affect the solver and wet/dry path; see [shallow-water numerics](../concepts/shallow-water-numerics.md). Output naming, selected fields, and print intervals are covered by [outputs and diagnostics](outputs-and-diagnostics.md).

`test_print_step_shared` is a surface timestep experiment, not a SWMM or diagnostic prerequisite. It defaults to `0`, accepts only parsed `0` or `1`, and is refused at `1` with fixed stepping. After selecting the adaptive global step `dt`, the solver takes half the time remaining to the next print instant only when `dt < remaining < 2*dt`; the usual clipping still applies. It recomputes the next adaptive step normally rather than reserving a second half. With `diag_dt_limiter` on, the file records the final step actually taken. Keep the switch unchanged across a restart to preserve the timestep policy.

Evidence: [shared-step default](../../src/config_utils.h#L770-L773), [startup refusal](../../src/triton.h#L533-L545), [adaptive split and clip](../../src/triton.h#L3049-L3062), [limiter write](../../src/triton.h#L2694-L2716).

Evidence: [time keys](../../src/config_utils.h#L786-L790), [time initialization](../../src/triton.h#L465-L473), [forcing conversion](../../src/triton.h#L1075-L1101), [run-loop condition](../../src/triton.h#L2689-L2693).

No cfg execution or raster-payload validation was performed during page generation. Large sample rasters and excluded `*.out` files were not opened. Source readers establish the behavior described here; documentation recommendations do not imply startup checks absent from those readers.

- [Quickstart](../quickstart.md)
- [Shallow-water numerics](../concepts/shallow-water-numerics.md)
- [SWMM coupling](../integrations/swmm-coupling.md)
- [Checkpoint and resume](checkpoint-and-resume.md)
- [Outputs and diagnostics](outputs-and-diagnostics.md)
