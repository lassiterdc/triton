---
type: workflow
title: Output artifacts and runtime diagnostics
description: Trace TRITON raster and observation writers, resumable diagnostic captures, and the per-rank performance accounting contract.
tags: [outputs, diagnostics, rasters, timing, checkpoints]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-99a4d4e1b6f34174c1134d7f
    resource: repo://src/constants.h
  - id: openwiki-source-6e0be7200d0fd23df741e948
    resource: repo://src/diag_log.h
  - id: openwiki-source-067140bd70e4154485e1c918
    resource: repo://src/diagnostics.h
  - id: openwiki-source-d364d949938a433276255c32
    resource: repo://src/main.cpp
  - id: openwiki-source-fbe082bc4fe57162918ea012
    resource: repo://src/output.h
  - id: openwiki-source-a90f44df34a566dc244e7ddf
    resource: repo://src/supertimer.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-47ce21353e1f2c4629fd35a5
    resource: repo://test/coupled_resume_suite.sh
  - id: openwiki-source-a10179da0c454e427bfbac09
    resource: repo://test/diagnostics_neutrality_suite.sh
  - id: openwiki-source-6e9b08714fd32f7ba56cec6f
    resource: repo://test/neutrality_compare.py
  - id: openwiki-source-74660e0531d6a7e9a3a972d3
    resource: repo://test/openloop/openloop_driver.c
  - id: openwiki-source-c8264fcd41cacbe9ffe1c639
    resource: repo://test/paraboloid_ens1.cfg
  - id: openwiki-source-e986da68a11185a1505484bb
    resource: repo://test/review_1b1_booking.py
  - id: openwiki-source-2ff5c82977367a514db8da9b
    resource: repo://test/stock_capture/README.md
  - id: openwiki-source-d93509fefb71bbf0edfea14c
    resource: repo://test/test_neutrality_perf_diff.py
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
  - id: openwiki-source-1a96a0f8d6f29ed85c23ad2d
    resource: repo://test/test_review_f1_node_volume.py
  - id: openwiki-source-eec9b3d4836e8ca45af7d058
    resource: repo://test/test_review_m1_node_trace.py
  - id: openwiki-source-c6edff1e573ed2d8c4ea2a5e
    resource: repo://test/test_review_m2_volume_v2.py
  - id: openwiki-source-957ffda5c3fe8c8b497e2b14
    resource: repo://test/test_review_m7_repair_switches.py
  - id: openwiki-source-2347caa5241455688d40a7a1
    resource: repo://test/test_review_node_area_mean.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# Output artifacts and runtime diagnostics

`Triton::triton::simulate` schedules output and host transfers; `Output::output<T>` owns artifact layout and writing. Raster/checkpoint cadence, observation cadence, and console cadence are separate. A successful visualization write is not by itself proof that a complete restart set exists; use [Checkpoint and resume](checkpoint-and-resume.md) for the durability and restore contract.

## Select fields, format and layout

`print_option` is inspected for individual characters: `h` selects `H` (water depth), `u` selects `QX`, and `v` selects `QY`. These discharge fields are not velocity rasters despite the `huv` spelling. `max_value_print_option` containing `h` additionally selects `MH`, the maximum-depth array.

| `output_format` | Files for each selected field |
|---|---|
| `ASC` | Binary restart raster in `bin/` followed by plain numeric ASCII in `asc/` |
| `BIN` | Binary raster in `bin/` |
| `GTIFF` | GeoTIFF in `gtiff/` plus a companion binary restart raster in `bin/`; compiled only with `TRITON_GDAL` |

`output_option=SEQ` uses gathered output; the dispatcher's other branch uses per-rank output. Configure the documented `SEQ` or `PAR` values rather than relying on that fallback. For sequential ASCII, the immediately preceding binary writer fills the gather buffer that ASCII subsequently consumes.

- **SEQ:** binary/GeoTIFF writers gather strips to member rank zero; the resulting raster omits exterior ghost cells. Sequential ASCII uses the same assembled interior and writes fixed-point values with six decimal places, without a GIS header.
- **PAR:** each rank writes a local interior binary/ASCII raster. Binary files begin with row and column counts stored as `T`, followed by row-major interior values of type `T`; these are not integer headers or a portable interchange encoding.
- **GeoTIFF:** bands are `Float32` even when the model uses double precision. Projection is passed through GDAL's `SetFromUserInput`; the sequential geotransform uses the DEM lower-left origin, cell size and total interior height to obtain the upper-left corner.

GeoTIFF output is therefore not a replacement for full-precision checkpoint binaries. The source's GDAL error paths report missing drivers, dataset creation failures and row-write failures, but do not provide an all-rank transactional output protocol.

## Root, naming and mosaics

Raster, observation, cfg and performance writers generally form their root by concatenating `project_dir + "/" + output_folder`. Use relative output folders consistently with the [Configuration and inputs](configuration-and-inputs.md) contract; the run-log helper's absolute-path support does not imply that all writers use that helper.

`get_mat_path` appends an extension to `outfile_pattern` and calls `snprintf` with, in order, root directory, format subdirectory, variable name, print/checkpoint ID, and rank. The usual `%s/%s/%s_%02d_%02d` thus produces names such as `bin/H_12_00.out`. The ID is a checkpoint index, not elapsed seconds. Even a gathered raster carries rank zero's suffix. Formatting uses a fixed 256-byte buffer; avoid long or incompatible custom patterns.

For `PAR + GTIFF`, an `MPI_Allgather` obtains local interior row counts. Each rank derives its tile's vertical position from the rows at and below its rank, writes its TIFF, and enters a barrier. Rank zero then writes `gtiff/{field}_{id:02d}.vrt`, stacking relative tile references in rank order. The VRT contains metadata and references, not copied raster data. Keep tiles beside it.

**Naming constraint:** VRT tile references are hard-coded as `{field}_{id:02d}_{rank:02d}.tif`; they do not use `outfile_pattern`. A custom tile naming pattern can therefore leave broken VRT references.

**Indexing caution from source inspection:** the sequential GeoTIFF loop reads gathered cells at `(i + ghost_padding, j + ghost_padding)`, but the parallel loop reads `arr.get_address_at(i,j)` starting at zero although its dimensions exclude the ghost ring. Do not infer GIS tile/interior equivalence solely from the intended layout; this page records writer behavior, not a runtime geospatial validation.

## Scheduling and observation series

The raster branch runs when `simtime >= print_interval * (print_id + 1)`, increments the ID and transfers H/QX/QY (and selected MAXH) to host before writing. In variable-step mode, `compute_global_dt` clips a step at the next raster boundary. There is no unconditional final raster write after the loop, so a finish time between print boundaries does not automatically gain a final checkpoint.

When `time_series_flag` is enabled:

1. `simulate` initializes observation metadata and writes an initial sample at its starting simulation time.
2. After each step, it checks `simtime - last_print_obs_time >= print_observation`; on a match it advances the observation clock by one interval and records the current state/time. This is an `if`, not an interpolation or catch-up loop.
3. It unconditionally writes one final observation sample after the simulation loop. This can repeat the final timestamp when a scheduled observation already wrote it.

Observation extraction transfers only the selected observation arrays. The writer gathers values with `ENSIFY_COMM_WORLD`, reorders them using the observation-index mapping, and rank zero appends comma-separated rows to `series/H_at_Xsec.txt`, `QX_at_Xsec.txt` and/or `QY_at_Xsec.txt`. Clean starts write headers (`Time(s)` and numbered point columns); nonzero checkpoint starts do not recreate headers. Appending on resume is not history trimming, so preserve/manage existing series deliberately.

## Checkpoint metadata and boundary state

Every `write_output` call writes a per-rank `bin/GR_{id}_{rank}.out` using the configured pattern, independently of `SEQ/PAR`. It stores local dimensions as `T`, then H/QX/QY triples for every cell on the ghost ring. These values supplement interior rasters: the resume path restores the ring before the first flux evaluation. A write-open failure warns that resume will fail; read failures, incompatible dimensions and detected truncation stop the run.

Rank zero then writes `cfg/config_{id}.cfg` and a `cid` file in the process working directory. The cfg writer starts with the original cfg text and replaces matching `sim_start_time=`, `checkpoint_id=`, `time_step=` and `it_count=` lines. Time and step values use `max_digits10` precision; it does not synthesize absent keys. The passed `time_step` value is the loop's `average_dt` accumulator, not a separately recomputed universal restart timestep.

For dynamic decomposition with multiple ranks, the checkpoint branch writes `domain_decomposition/domain_decomposition{id}.txt` with `%Rank,Rows,Cols` and interior strip dimensions before any next rebalance. In coupled runs, rank zero flushes exchange history before raster/cfg publication, then writes the SWMM snapshot after `write_output`, inside the I/O timer. These files have distinct failure/publication rules; `cid` alone is not a transaction marker for all of them. See [Checkpoint and resume](checkpoint-and-resume.md) and [SWMM coupling](../integrations/swmm-coupling.md).

## Three diagnostic surfaces

| Surface | Content and lifecycle |
|---|---|
| `std::cerr` | Initialization/progress, checkpoint and observation notices, warnings/errors, `Simulation starts`/`Simulation ends`; periodic progress uses `it_count % it_print` on rank zero |
| `{output_root}/log.out` | Rank-zero run header created after model initialization, then a timing line appended after `simulate` returns |
| Performance text files | Per-rank timer columns and an arithmetic `Average` row, written by rank zero |

The run header records hostname, Linux CPU model when available, Kokkos-selected CUDA/HIP device name (otherwise `none`), task/thread counts, compile-time backend labels and Git version. Its total-GPU field assumes one GPU per task for GPU builds; it is not an independent inventory of unique physical devices. The log path helper normalizes trailing slashes, accepts an absolute `output_folder`, and recursively creates parent directories; the main raster writers do not share that path construction.

`log.out` is not a capture of console diagnostics and is overwritten when the header is created. Its line labeled `TRITON total wall time [s]` receives `model.get_simulation_time()`, i.e. the `SIMULATION_TIME` accumulator, not the `TOTAL_TIME` accumulator. For ensemble stream redirection and its concurrency limits, see [Ensemble runs](ensemble-runs.md).

## Optional diagnostic captures

Captures are off by default. Surface captures work in all builds: ranks collect local data, and member rank zero writes the files to the output root. With coupled nodes, rank zero also writes SWMM captures from a callback within each solved routing substep, from reads after each completed adapter call to `swmm_step`, and from interval sums at print time. With batched coupling the after-call readers do not run on surface steps that do not call SWMM. The separate exchange-hold stream records inputs to the exchange on each unbatched surface step.

| Configuration | Files and cadence |
|---|---|
| `diag_dt_limiter=1` | `dt_limiter.bin`, one record per variable TRITON step: end time, applied dt, winner rank, global row/column, reason, depth and celerity. Reason `0` is the raw minimum, `1` is a print-boundary clip, `2` is the dry-grid fallback. Fixed stepping writes no records. |
| `diag_domain_balance=1` | `edge_flux.bin` buffers one record per TRITON step and writes at the print boundary: end time and W/E/S/N flows in m³/s. `domain_balance.csv` reports interval volumes in m³, positive into the domain; residual is storage change minus net inputs. With driven outfalls, signed backflow enters that sum; the unserved deficit is reported separately. |
| `diag_wet_cells=1` | `wet_cells.csv`, one row per rank per print interval: print ID, end time, rank, mean sampled wet count and count at print. Wet means interior depth greater than `hextra`. |
| `swmm_diag_steps=1` | `swmm_step_diag.bin`, one record per completed SWMM call, with the layout below. `swmm_node_path3.bin` writes per-node positive and negative path-3 volume sums (ft³) and nonconvergence counts at print time. |
| `swmm_diag_exchange_hold=1` | `swmm/exchange_hold.bin` (`EHC1`), one record per TRITON step. Clean-start only, with coupling interval `1`, lag `0`, and start-of-step exchange. |
| `swmm_diag_node_path3_per_step=1` | `swmm_node_path3_step.bin`, end time, SWMM call duration and signed per-node path-3 volume (ft³) at each completed call. Independent of `swmm_diag_steps`. |
| `swmm_diag_links=ALL` or a one-name-per-line list | `swmm_link_flow_diag.bin`, end time followed by flows in cfs, signed by link direction, at each completed SWMM call. `ALL` uses engine link order; a list uses its requested order. |
| `swmm_diag_substeps=1` with `swmm_substep=1` | `swmm_substep_diag.bin` (`DSS1`), one record per solved routing substep, stamped with the end of that substep on the SWMM routing clock. |
| `swmm_diag_substep_nodes=ALL` or a one-name-per-line list, with substep capture enabled | `swmm_substep_node_p3.bin` (`DSN1`), one record per completed SWMM call, aggregating the selected non-outfall nodes' path-3 volumes across its substeps. |
| Nonzero `swmm_diag_node_volume` | `swmm_node_volume.bin` (`DNV2`, `DNV3` or `DNV4`), eleven volume terms and three branch counts summed over each print interval for every non-outfall node. DNV3 adds agreement columns; DNV4 instead adds carried-water columns. No substep prerequisite. |
| `swmm_diag_node_trace=<list>` | `swmm_node_trace.bin` (`DNT1`), one last-trial record per solved SWMM routing step, including individual substeps, for the selected non-outfall nodes. |
| `swmm_diag_conduit_attribution=1` | `swmm_conduit_attribution.bin` (`DCA1`), one attribution and storage record per print interval for all conduits. |
| `swmm_diag_conduit_momentum=1` | `swmm_conduit_momentum.bin` (`DCM1`), one record per print interval for the conduits in `swmm_conduit_momentum.links`. |

Binary captures managed by `diag_log::capture_file` start with four little-endian int32 fields (`magic`, version `1`, value width `8`, item count). Times and floating values are float64 regardless of model precision; the leading end time is the resume stamp. `EHC1` has its own header and no resume support. CSV headers start with `%`. `swmm_node_diag.nodes` maps non-outfall ordinals in engine order for the `swmm_diag_steps` and `swmm_diag_node_path3_per_step` artifacts; `swmm_link_flow_diag.links` maps columns to selected link names. Use the sidecars from the same run.

`swmm_step_diag.bin` has a variable record length. Choose the prefix from the header **magic**, not the version (both use version `1` and item count `0`):

| Mode | Magic | Prefix before ordinals |
|---|---|---|
| Default, `swmm_substep=0` | `DSP1` (`0x44535031`) | 48 bytes: `f64 end_time_s, f64 dt_s, i32 trials, i32 n_nonconv, f64 path3_pos, f64 path3_neg, f64 link_volume` |
| `swmm_substep=1` | `DSP2` (`0x44535032`) | 64 bytes: the same fields, followed by `i32 n_substeps, i32 n_nonconv_substeps, f64 swmm_clock_s` |

In both layouts, `n_nonconv` at byte offset 20 counts the trailing int32 node ordinals. In DSP2 that list identifies nodes that failed to converge in any substep, while `n_nonconv_substeps` counts routing substeps, not nodes. Trials and path-3 volumes cover the whole call. `end_time_s` is the end of the surface step triggering the call (`simtime + global_dt`); `dt_s` is the duration handed to SWMM (potentially several surface steps), not the substep duration. DSP2 separately records SWMM's routing clock in seconds, which the substep regression checks against the surface stamp on its unbatched fixture. That regression also compares the `.out` reporting period count and checks that the `.rpt` Average Time Step is below the mean journal step duration.

### Substep, node and conduit records

In these layouts `n` is the item count in the header. Fields are in file order, without structure padding.

| Magic | Bytes per record | Record body and order |
|---|---:|---|
| `DSS1` | `48 + 8*n` | `f64 clock_s, f64 h_s, i32 trials, i32 n_nonconv, f64 p3_pos, f64 p3_neg, i32 n_surcharged, i32 n_pond_clamped, f64[n] driven_link_vol_m3`. `h_s` is the substep duration. Path-3 sums are in ft³ over non-outfall nodes. The driven link volumes are positive into the outfall, in `outfall_stage.nodes` order; `n=0` without driven outfalls. |
| `DSN1` | `8 + 24*n` | `f64 end_time_s` on the triggering surface clock, then `f64[3*n]` in node-major triples: normal, surcharged, flooded path-3 volumes in ft³, grouped by each substep's final depth-update branch. `swmm_substep_node_p3.nodes` gives column order: SWMM index order for `ALL`, list order otherwise. |
| `DNV2` | `8 + 100*n` | `f64 t_end`, eleven `f64[n]` columns in ft³: `dv`, `dvol`, `dlink`, `vin`, `vout`, `q_lost`, `d_drop`, `c_floor`, `gind_link`, `gind_lateral`, `gind_exchange`; then three `i32[n]` count columns: normal, surcharged, flooded. All columns follow non-outfall SWMM node-index order. |
| `DNV3` | `8 + 112*n` | The complete DNV2 record, then `f64[n] agreement_max` (ft³) and `i32[n] steps_over`, in the same node order. |
| `DNV4` | `8 + 116*n` | The complete DNV2 record, then `f64[n] carry_end` (ft³) and `f64[n] carry_level_max` (ft), in the same node order. No DNV3 agreement columns. |
| `DNT1` | `24 + 152*n` | `f64 t_end, f64 dt, i32 trials, i32 reserved`; then one block per node in `swmm_node_trace.nodes` list order: `i32 branch, i32 flags, f64[18]` last-trial values. Time and duration are in seconds on SWMM's routing clock. |
| `DCA1` | `16 + 72*n` | `f64 t_end, i32 n_steps, i32 reserved`; then nine `f64[n]` columns in ft³: `v_start`, `v_end`, `h1_start`, `h1_end`, `h2_start`, `h2_end`, `attrib_end1`, `attrib_end2`, `abs_q_dt`. Columns follow `swmm_conduit_attribution.links`; `n_steps` counts routing steps, not adapter calls. |
| `DCM1` | `16 + 48*n` | `f64 t_end, i32 n_steps, i32 reserved` (zero); then six `f64[n]` columns: `full_time`, `head_diff_time`, `flow_sq_time`, `q_start`, `q_end`, `max_miss`. Columns follow `swmm_conduit_momentum.links`. |

**DNV2 and DNV3.** The first five volumes are net inflow, node storage change, link-attributed storage change, and gross inflow/outflow. `q_lost` is flooding volume actually booked as system outflow; `d_drop` is store released by the non-flooded branch and `c_floor` is volume created by the flooded branch. The `gind_*` columns separately integrate unsigned link throughput, lateral flow excluding exchange, and applied exchange. The closure residual is `dv - dvol - dlink - q_lost`; `vin + vout = gind_link + gind_lateral + gind_exchange` is the independent gross-throughput identity checked by M2.

Select the layout by header magic, not version: DNV2 is `0x444E5632`, DNV3 is `0x444E5633`, and DNV4 is `0x444E5634`; all use version `1` and value width `8`. Without the volume-exact update, the coupled writer and fork open-loop driver choose DNV3 when either relaxed or implicit ponding is on and DNV2 otherwise. Crown-area removal alone does not select DNV3. `agreement_max` is the interval maximum of the absolute gap between stored volume and effective area times ponded depth on accepted routing steps. `steps_over` counts those steps whose gap strictly exceeds `0.003 m³`. If the engine reports no dynamic-wave solution, the DNV3 agreement reader contributes zeros, not the previous call's values. Each interval write resets the sums, maximum and count. Legacy DNV1 differs in magic and stride (`8 + 52*n`).

**DNV4.** With node-volume capture enabled, `swmm_node_volume_exact=1` selects DNV4 in the coupled writer; this update is incompatible with relaxed or implicit ponding. The open-loop driver selects DNV4 for nonzero volume-exact parts. `carry_end` is the carried volume after the last contributing call, and `carry_level_max` is the largest carried-water level over the routing steps in the interval (carried volume divided by node surface area). Here `dvol` is the change in shaft water and `dlink` is the change in pipe water charged to the node, so `dv - dvol - dlink` measures the change in carried water. Compare it with the difference between interval-end carry and the carry at the start of that interval, not with the absolute end carry.

Use the dedicated `swmm_node_volume.nodes` sidecar for all three layouts; it follows non-outfall SWMM index order and is written even when `swmm_diag_steps` is off. For resume, keep the model and hydraulic settings unchanged. The writer validates the existing header and walks records at the configured stride; it refuses a different magic rather than converting the stream. Host diagnostic accumulators start empty after the checkpoint; that does not reset the engine's hydraulic carried-water state.

**DNT1.** Branch codes `0/1/2` mean normal/surcharged/flooded. Flag bits `0–7` are `canPond`, `isPonded`, `converged`, `clamp_ponded_drop`, `clamp_crown`, `clamp_newly_ponded`, `clamp_zero`, and `floor_created`. The 18 doubles, in order, are `dV`, `oldVolume`, `newVolume`, `yOld`, `yLast`, `yNew_before_clamps`, `yNew`, `surfArea_S`, `newSurfArea`, `ownArea`, `overflow`, `q_lost`, `q_link_in`, `q_link_out`, `q_lateral`, `q_exchange_applied`, `d_link_volume`, `head_increment`. The engine reports volumes in ft³, depths and head increments in ft, areas in ft², and flows in cfs. The host writes no DNT1 record when the engine reports no routing step.

With `swmm_node_area_mean=0` or absent, DNT1 keeps its existing last-trial area values. When enabled and the averaged-area rule applies, `surfArea_S` is the mean of the beginning-of-step and current-trial areas after applying the minimum-area floor to each, and `newSurfArea` is the mean of the two raw areas. The latter does not indicate a different array or field order: both modes use the same DNT1 magic, version and record stride, with no mode marker in the file. Use the run cfg to interpret these fields. Neutrality case N21 checks byte equality of the default trace against the baseline and explicit zero, and a changed trace with the key on.

**DCA1.** `v_*` are link-storage snapshots and `h1_*`/`h2_*` are geometric half-volume snapshots at each end, not depths. Subtract start from end to derive changes. The end-attribution sums integrate end-node depth change times the conduit-contributed area and barrel count; M2 compares the sum over attached conduit ends with node `dlink`. `abs_q_dt` integrates absolute conduit flow. The writer clears the attribution sums at print while carrying the end snapshot into the next interval within the same process. Capture-file positioning itself does not seed the host snapshot. With the volume-exact update, the coupled writer seeds it from the live engine after a clean start or after snapshot restore or prefix replay. The fork driver does the same after startup or optional snapshot load when any volume-exact part is on. Without this seeding the first interval in a process starts from the zero-initialized host snapshot.

**DCM1.** `full_time` is time with both conduit ends full (s); `head_diff_time` and `flow_sq_time` integrate signed head difference (ft·s) and signed \(q|q|\) (cfs²·s) over that time. `q_start` and `q_end` are the first and last contributing flow snapshots (cfs per barrel). `max_miss` is the maximum absolute full-pipe momentum residual (ft): head difference minus friction and the flow-change term. The writer sums the first three columns, takes the first start and last end, and maximizes `max_miss`. Its `n_steps` increments once per contributing `swmm_step` call for which the engine returns momentum data, not once per internal substep. The interval accumulator resets at write and starts empty on resume.

The [fork open-loop driver](../testing/swmm-open-loop-and-calibration.md) writes both node sidecars beside its `.out` and closes the node-volume interval and any enabled DCA1/DCM1 streams at each exchange record unless `--print-interval` is positive. The separate stock EPA SWMM 5.2.4 calibration patch provides per-step volume, branch-count, and path-3 getters for its harness; it does not implement the coupled or fork driver's DNV3 agreement stream. The fork open-loop driver alone writes DEA1 (applied exchange by call and directional volume by window); DEA1 is not a coupled artifact and does not use the common 16-byte header.

`swmm_diag_node_volume`, `swmm_diag_conduit_attribution`, and `swmm_diag_conduit_momentum` select capture, not hydraulic equations. `swmm_node_volume_exact` and `swmm_slot_full_area_flow` select hydraulic behavior independently of capture; DNV4 reports the volume-exact update but does not enable it.

### Pre-exchange depth records

`swmm/exchange_hold.bin` sits beside the exchange-replay journal but is diagnostic only: nothing in the solver or restart path consumes it. Rank zero opens it on a clean coupled start and appends a record beside each journal record, before the SWMM call. Startup rejects this capture for a coupling interval other than `1`, nonzero lag, or a positive checkpoint ID. It also rejects it with `swmm_exchange_end_of_step=1`: the capture describes inputs to the start-of-step law, which that mode replaces. These restrictions do not apply to `swmm_diag_steps` alone.

- Header: five little-endian int32 fields `{magic=0x45484331 (EHC1), version=1, value_width=8, n_nodes, n_outfalls}`, followed by `int32[n_nodes]` global raster cell indices (`row * ncols + col`, zero-based without ghosts). Nodes sharing a cell have the same index.
- Record: `f64 end_time_s, f64 dt_s, f64[n_nodes] hold_m, f64[n_nodes] new_depth_m, f64[n_nodes] scale, f64[n_outfalls] outfall_hold_m`. The stride is `8*(2 + 3*n_nodes + n_outfalls)` bytes. The stamp is `simtime + global_dt` on the TRITON clock; the samples are from **before** the exchange or stage application they describe.
- Node arrays follow the exchange journal's coupling-slot order, not rank-gather order. `hold_m` is surface depth before the manhole exchange, `new_depth_m` is the SWMM node depth read by that exchange (not the result of the upcoming SWMM call), and `scale` is the shared-cell outflow multiplier, recorded as `1` for a lone node. The driven outfall array follows `outfall_stage.nodes` order and contains the surface depths used to form the imposed stages; it is empty without driven outfalls.

### Flush, resume and tail

Clean start truncates enabled captures. Resume requires compatible existing streams; it keeps complete records through the checkpoint (1 µs tolerance), discards later or partial records, and reopens for append. `EHC1` flushes with the exchange journal but cannot resume. The substep callback does not write during prefix replay because the capture file is closed. Checkpoint interval writes precede capture flush and cfg publication; positioning, append or flush failures abort. Interval writes, capture flush and close are charged to `DIAG`, not checkpoint `IO`. At normal close the host emits pending surface intervals and pending SWMM path-3, node-volume, DCA1 and DCM1 intervals at the final time. Path-3, node-volume and DCA1 tails require a contributing SWMM call since the last print; DCM1 requires a call that returned momentum data. This tail does not publish a raster or checkpoint. DNT1 has no interval accumulator.

### SWMM report and replay artifacts

The optional captures are not restart inputs. `swmm/<input-stem>_exchange_replay.bin` records one input record per adapter call: `dt` in seconds, then a vector of signed exchange rates in cfs in coupling-node order, all in the model's `value_t` width. It has no per-record absolute timestamp. Default `SWM2` stores three int32 fields (magic, node count, value width); `swmm_substep=1` selects `SWM3`, which adds an int32 flags word with bit 0 set but does not change the record shape. Resume rejects a substep mismatch. Driven coupling also needs `outfall_stage.bin` to recover stages and held backflow; this stream is not enabled by the optional capture switches.

`swmm_book_surface_flood=1` changes SWMM accounting, not the signed exchange journal. Positive exchange is booked to External Inflow and negative exchange (sewer to surface) to Flooding Loss. For coupled nodes the return contributes to Node Flooding Summary volume, flooded hours and peak rate. A node's separate FLOW inflow can change gross External Inflow and thus the printed Continuity Error (%) without changing net flow. For the SI regression fixture, the booked surface-return contribution in million litres is `sum(-q * dt for q < 0) * 0.028316846592 / 1000`. The booking comparison checks that contribution against the report at printed precision, and compares dates and node/link series within `.out`, not all `.out` bytes or identical continuity percentages.

## Interpret performance accounting

`SuperTimer` uses `gettimeofday`, accumulates elapsed microseconds on `stop`, and converts its default units to seconds. `start` establishes another interval without clearing accumulated time; `restart` clears that category. The values below describe instrumentation boundaries, not benchmark results.

At raster checkpoints, `WRITE_PERFORMANCE` enables a GPU synchronization and member barrier, stops simulation/total timers, writes `performance/performance{id}.txt`, and restarts those timers. End of simulation synchronizes again and writes root `performance.txt` with `print_id=-1`. Checkpoint timing reports are cumulative, not per-checkpoint deltas; their own writes are outside the stopped simulation/total intervals. The final timing report also precedes SWMM end/report cleanup.

The 17 columns, in file order, are `%Rank` followed by the 16 time fields below (seconds, printed to four significant digits).

| Column | Accounting meaning |
|---|---|
| `Compute` | Bracketed surface kernels, dt work, and relevant host/device transfers; surface work is synchronized before entering the coupling timer |
| `MPI` | TRITON's bracketed timestep reduction/halo communication, separate from coupling collectives |
| `IO` | Bracketed observation/checkpoint writes, including exchange-history flush and SWMM snapshot at checkpoints |
| `Resize` | Dynamic repartition/rebalance bracket |
| `SWMM` | Parent bracket for coupled exchange, collectives and rank-zero solve/remapping/log append |
| `SWMM_XFER` | Local coupled host/device transfers and exchange kernel; only ranks with local nodes execute it |
| `SWMM_MPI` | Gather plus scatter brackets, excluding the rank-zero solve between them |
| `SWMM_STEP` | Rank-zero remaps, exchange-history append and `swmm_step`; an upper bound on solver-only time |
| `SWMM_OTHER` | Residual `SWMM - SWMM_XFER - SWMM_MPI - SWMM_STEP` |
| `SWMM_SOLVE` | `swmm_step` call, including the inline `DSS1` callback when enabled, nested inside rank zero's `SWMM_STEP` |
| `SWMM_LOG` | Exchange-replay append and optional exchange-hold append, inside `SWMM_STEP`, not overlapping `SWMM_SOLVE` |
| `DIAG` | Top-level regular capture work outside the solver call: reductions, after-call reads and writes, interval writes, flush and close; does not include exchange-hold work inside the coupling brackets |
| `Other` | Residual `Simulation - Compute - MPI - IO - Resize - SWMM - DIAG` |
| `Simulation` | Simulation accumulator, including work not charged to a child category |
| `Init` | Residual `Total - Simulation` |
| `Total` | Accumulator started in the model constructor |

`DIAG` substitutes for the surrounding `Compute` or `IO` bracket at host capture sites, or runs between timed categories. SWMM getters and after-call writes run after `SWMM` closes for the step. The `DSS1` callback writes inside `swmm_step`, so its cost stays in `SWMM_SOLVE` and consequently in `SWMM_STEP` and `SWMM`, not in `DIAG`. The exchange-replay flush and SWMM snapshot stay in `IO`. Do not add SWMM children to their parent again. `Average` is the arithmetic mean across ranks, not the critical path: read rank zero for `SWMM_STEP`, `SWMM_SOLVE` and `SWMM_LOG`, and inspect individual rows for capture skew. Residuals are calculated by subtraction, not independently measured or clamped.

Exchange-hold device copies and rank gathers stay in `SWMM_XFER` and `SWMM_MPI`, respectively. The hold append stays in `SWMM_LOG`; its checkpoint flush follows the exchange journal in `IO`.

Section G of the coupled resume suite checks the exact header, nonnegative `SWMM_OTHER`, child containment, a positive rank-zero solve control, and zero `DIAG` with captures off. Closure identities check the printed file within rounding tolerance; they cannot prove a bracket was placed correctly or that enabling captures leaves other timers unchanged. The [diagnostics neutrality checks](../testing/diagnostics-neutrality.md) compare capture-on rank rows against repeated capture-off runs; for `MPI`, the comparator allows extra wait up to the rank's `DIAG` gap from the busiest rank in addition to the baseline band.

## Source anchors

- `src/output.h:318-719`: initialization, field/format dispatch, checkpoint cfg and cid.
- `src/output.h:723-1098`: ASCII/binary and ghost-ring layouts.
- `src/output.h:1101-1438`: GeoTIFF geometry, VRT construction and filename formatter.
- `src/output.h:384-520`, `src/output.h:1440-1565`: observation mapping/appends and cfg rewriting.
- `src/output.h:1570-1768`, `src/output.h:1799-1994`: performance reports, partition metadata and run logs.
- [Print and checkpoint ordering](../../src/triton.h#L2769-L2871), [tail and close](../../src/triton.h#L2923-L2955), [variable-step clipping](../../src/triton.h#L3096-L3099).
- [Capture header validation](../../src/diag_log.h#L161-L190), [node-volume layout and interval state](../../src/swmm_triton.h#L1267-L1435), [node-volume declaration and capture](../../src/swmm_triton.h#L3936-L4015), [conduit capture and attribution seeding](../../src/swmm_triton.h#L4071-L4157).
- [Batched timers](../../src/triton.h#L3293-L3375), [unbatched timers](../../src/triton.h#L3409-L3592), [`test/neutrality_compare.py`](../../test/neutrality_compare.py#L461-L470): call sites, scopes, and DSP2 decoding.
- [F1 volume reader](../../test/test_review_f1_node_volume.py#L93-L151), [M2 volume and conduit oracle](../../test/test_review_m2_volume_v2.py#L12-L57), [M1 trace oracle](../../test/test_review_m1_node_trace.py#L10-L40), [volume sidecar check](../../test/test_review_f5_node_volume_sidecar.py#L36-L49).
- [Averaged-area trace oracle](../../test/test_review_node_area_mean.py#L276-L314), [N21 neutrality](../../test/diagnostics_neutrality_suite.sh#L1725-L1755): area-field semantics and trace comparison.
- [Fork open-loop interval writer](../../test/openloop/openloop_driver.c#L654-L694), [DNV3 getter/driver oracle](../../test/test_review_m7_repair_switches.py#L573-L617), [DNV4 and DCM1 readers](../../test/test_node_volume_exact.py#L173-L204), [stock calibration capture](../../test/stock_capture/README.md#L26-L46).
- [EHC1 header](../../src/swmm_triton.h#L3360-L3374), [gather and append](../../src/triton.h#L3472-L3519), [startup guards](../../src/triton.h#L475-L493) and [restart restrictions](../../src/triton.h#L689-L715).
- `src/swmm_triton.h:71-100,156-171,2407-2410,2519-2575`, `test/neutrality_compare.py:589-666`, `test/review_1b1_booking.py:267-315`: replay format, booking handoff and report checks.
- `src/triton.h:2966-3103`, `src/supertimer.h:269-300`, `test/coupled_resume_suite.sh:297-369`, `test/neutrality_compare.py:351-405`: timer scopes, printed accounting and capture-on/off comparison.
