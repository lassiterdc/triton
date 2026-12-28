---
type: architecture
title: Simulation ownership and lifecycle
description: End-to-end control flow from MPI and Kokkos startup through model initialization, timestep execution, checkpoint publication, and SWMM shutdown.
tags: [architecture, lifecycle, simulation, state]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-28T15:45:35.607Z
sources:
  - id: openwiki-source-d44494ef3e497fea81240ef8
    resource: repo://CMakeLists.txt
  - id: openwiki-source-d364d949938a433276255c32
    resource: repo://src/main.cpp
  - id: openwiki-source-fbe082bc4fe57162918ea012
    resource: repo://src/output.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
generated: { by: "omp", at: "2026-12-28T15:45:35.607Z" }
---

# Simulation ownership and lifecycle

The executable is a thin process driver around `Triton::triton<value_t>`. The model owns configuration, raster state, partition metadata, forcing, timers, execution-space buffers, and output orchestration. Numerical kernels and I/O helpers implement work requested by that owner rather than driving independent simulation loops.

## Process and library lifetimes

CMake builds `triton.exe` from `src/main.cpp` and links Kokkos; optional configurations add yaml-cpp, GDAL, or bundled SWMM. The driver includes the model and supporting header implementations into this executable.

`main` initializes MPI, optionally splits ensemble communicators, and initializes Kokkos. It obtains rank/size from `ENSIFY_COMM_WORLD`, constructs the model with ordinary or ensemble-provided arguments, calls `initialize`, writes the run-log header, calls `simulate`, and records total simulation time. The model leaves scope before Kokkos finalization. Ensemble cleanup follows Kokkos cleanup, then MPI finalizes.

Sources: [build target and optional integrations](../../CMakeLists.txt#L61-L98), [driver](../../src/main.cpp#L40-L104).

## State ownership

The model stores typed configuration arguments and original configuration text alongside DEM/state matrices, hydrograph/runoff readers, local/global observation metadata, and partition descriptors. The public surface is construction, initialization, simulation, and the getters used by the driver; orchestration helpers and state are private.

Host pointer tables alias matrix-owned H/QX/QY/Manning/DEM/MAXH arrays as well as separately allocated auxiliary arrays. Device pointer tables hold separately allocated execution-space storage. The destructor deletes host auxiliaries, not matrix-owned data, and frees entries from the device tables. This distinction matters when changing the buffer layout: table membership alone does not imply that host storage is independently owned.

Sources: [model interface and ownership](../../src/triton.h#L37-L164), [host table](../../src/triton.h#L2210-L2258), [destruction](../../src/triton.h#L2410-L2459).

## Initialization dependency chain

1. Read configuration and set `simtime` from `sim_start_time`. An explicit nonnumeric configuration argument replaces the default path; a positive checkpoint selector chooses the generated checkpoint configuration instead.
   In a coupled build, the `swmm_exchange_end_of_step` check runs immediately after configuration, even without `inp_filename`. The flag accepts 0 or 1. When enabled, it rejects an interval above 1, nonzero lag or substep mode, a positive checkpoint ID, and `swmm_diag_exchange_hold=1`.
2. Load forcing series. Hydrograph times become seconds; runoff additionally converts hourly rates and millimetres to SI rate units.
3. Read DEM geometry, then load sequential rasters when selected. Establish the static partition or restore saved dynamic partition dimensions.
4. Map sources, observations, and external boundaries to the partition. Distribute sequential input or read parallel input, then prepare runoff arrays.
5. Validate `test_print_step_shared` in both build variants: only 0 and 1 are accepted, and fixed timesteps require 0. In a coupled build, validate interval, lag, `swmm_substep`, `swmm_book_surface_flood`, `swmm_stock_ponding`, all seven `swmm_test_*` switches, and substep capture settings even without `inp_filename`. The relaxed and implicit ponding repairs each require ponded-state consistency and cannot be combined; ponded-state consistency itself excludes stock ponding. Start SWMM only when `inp_filename` is nonempty; otherwise rank zero warns and the run continues surface-only. The adapter installs coupling-node slots before applying the substep, booking, ponding, and test-switch settings, all before any live step, replay, or snapshot restore. On coupled resume, rank zero restores or replays SWMM according to the restart policy, and all ranks participate in scattering the restored node depths.
   Pre-exchange depth capture (`swmm_diag_exchange_hold=1`) has a separate check gated on a nonempty `inp_filename`: it requires interval 1, lag 0, and no positive checkpoint ID. Validation precedes SWMM startup. After ownership is established, every rank prepares its capture buffers if there are globally coupled nodes; on a clean start rank zero opens `exchange_hold.bin` alongside the exchange history.
6. Allocate host auxiliaries, construct pointer tables, and create/copy device arrays. Optional DEM-derived node rims are checked collectively before the per-rank SWMM buffers are appended and copied.

The geometry and partition therefore precede both spatial input mapping and coupling ownership; the host DEM precedes DEM-derived rim calculation. Resume state must reach the coupling buffers before the first post-resume exchange.

Sources: [initialization order and early refusal](../../src/triton.h#L467-L530), [end-of-step constraints](../../src/swmm_triton.h#L793-L820), [flag validation and engine start](../../src/triton.h#L531-L739), [ponding constraints](../../src/swmm_triton.h#L900-L907), [engine setup](../../src/swmm_triton.h#L3141-L3188), [restore and depth scatter](../../src/triton.h#L773-L834).

## Simulation setup and timestep loop

`simulate` starts its timer, derives a small dry-domain fallback timestep from forcing/output intervals, synchronizes ranks, and initializes output metadata. If observations are enabled it writes an initial sample. On checkpoint resume it then loads the persisted ghost ring and recopies H/QX/QY to device before the first flux calculation; this preserves boundary state that cannot be reconstructed from checkpoint interiors alone.

After ghost restoration, enabled surface captures open or position their files and seed stored volume from the starting surface state. Rank zero declares enabled SWMM step, substep, node-volume, conduit-attribution, and node-trace captures before restore or replay, so both coupled resume routes can position their files. The substep callback does not append while those files are closed during replay.

The loop continues while `simtime < sim_duration`. Each iteration increments counters; adaptive mode computes local and global timesteps, while fixed mode keeps the configured timestep. `compute_new_state` advances the state, then the loop advances simulation time and handles progress reporting, observation intervals, and raster checkpoints.

Within `compute_new_state`, ordering is:

1. X flux, Y flux, then cell update.
2. Runoff and point-source forcing when present.
3. Open-boundary mirroring and explicit external boundary conditions.
4. Coupled surface/sewer exchange on each surface step. The default path calls SWMM each time. Interval mode accumulates exchange and drains when due, at print boundaries, or at the end of the run. Enabled substep captures write from inside the rank-zero engine call, before the depth scatter. Separate rank-zero SWMM step captures follow the coupling collectives and are emitted only for steps that called SWMM.
5. Wet/dry enforcement, followed by multi-rank halo exchange and cross-halo enforcement.

`swmm_exchange_end_of_step=1` changes the exchange law, not step 4's position. With the flag off, the exchange uses the held sewer depth; with it on, the surface kernel solves for the cell's end-of-step depth before the rank-zero SWMM call. The call returns the depth and coefficients for the next exchange. Both paths still run before wet/dry enforcement.

This is an ordering contract, not a set of interchangeable callbacks. In particular, post-exchange depths must pass through wet/dry enforcement. Detailed numerical laws and communication layouts belong on the linked pages below.

Sources: [setup and loop](../../src/triton.h#L2598-L2740), [SWMM capture declaration](../../src/triton.h#L754-L772), [substep callback](../../src/swmm_triton.h#L3765-L3785), [interval schedule](../../src/triton.h#L3270-L3364), [exchange law selection](../../src/triton.h#L3413-L3468), [solve through wet/dry](../../src/triton.h#L3499-L3595).

**Ensemble boundary caveat:** most model communication uses `ENSIFY_COMM_WORLD`, but `compute_init_dt` explicitly reduces over `MPI_COMM_WORLD` when the member size exceeds one. Do not infer complete ensemble-communicator isolation from the macro's existence.

Source: [fallback reduction](../../src/triton.h#L2953-L2977).

## Checkpoint publication and optional rebalance

At a raster output boundary the model copies H/QX/QY and requested maximum depth to host and synchronizes. It writes enabled SWMM node path-3, node-volume, and conduit-attribution interval records and surface diagnostic rows before flushing exchange history and open capture files. A failed capture flush aborts before the new checkpoint configuration is written. `out.write_output` dispatches raster output, writes the ghost ring, and on rank zero writes checkpoint configuration plus `cid`. Rank zero then requests the SWMM snapshot for a coupled run. This is an ordered sequence of artifacts, not one atomic transaction.

`exchange_hold.bin` is not closed with the registered diagnostic files: rank zero flushes it through `flush_exchange_log` before checkpoint publication, and closes it with the exchange history during SWMM finalization. Model destruction later releases the rank-local capture device arrays.

Performance reporting follows synchronization. Dynamic multi-rank runs save the active partition and may then rebalance at the configured checkpoint cadence; the final simulation time does not trigger a new partition. Restart protocols and their refusal/fallback rules are described separately.

Sources: [checkpoint and rebalance sequence](../../src/triton.h#L2739-L2871), [SWMM finalizer](../../src/swmm_triton.h#L3319-L3327), [output publication tail](../../src/output.h#L706-L719).

## Shutdown and failure boundaries

After the loop, enabled observations receive a final sample. Every rank participates in any pending surface interval reductions; rank zero writes enabled SWMM tails. The SWMM node path-3, node-volume, and conduit-attribution writers skip the tail if no SWMM step is pending in that interval. Registered captures flush and close before device/rank synchronization, final timing, and `Simulation ends`. Only after that message does coupled finalization run. The global coupling count controls whether `end_swmm` is called; inside it rank zero closes exchange history, ends SWMM, writes its report, and closes the engine. A `Simulation ends` line alone therefore precedes sewer-report finalization.

The driver subsequently records simulation timing and destroys the model before shutting down Kokkos/MPI. There is no enclosing recovery loop in `main`; initialization failures do not become a partially successful simulation. A rejected coupled snapshot restore explicitly uses `MPI_Abort` from the rank-zero path so peers do not hang at the next collective.

Sources: [normal shutdown order](../../src/triton.h#L2890-L2946), [SWMM finalizer](../../src/swmm_triton.h#L3319-L3327), [restore abort](../../src/triton.h#L788-L796), [driver lifetime](../../src/main.cpp#L87-L104).

## Continue by responsibility

- [MPI and device execution](parallel-execution.md): strip ownership, transfers, collective guards, and repartitioning limitations.
- [Shallow-water numerics](../concepts/shallow-water-numerics.md): flux and update equations.
- [SWMM coupling](../integrations/swmm-coupling.md): node mapping and exchange behavior.
- [Checkpoint and resume](../workflows/checkpoint-and-resume.md): artifact protocol and state restoration.
- [Configuration and inputs](../workflows/configuration-and-inputs.md): file resolution and forcing contracts.
- [Outputs and diagnostics](../workflows/outputs-and-diagnostics.md): capture formats and runtime controls.
