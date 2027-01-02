---
type: architecture
title: MPI decomposition and device execution
description: How TRITON distributes raster rows, stages device state, exchanges halos, and rebuilds partitions, including coupled-run collective constraints.
tags: [mpi, parallelism, gpu, decomposition]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-99a4d4e1b6f34174c1134d7f
    resource: repo://src/constants.h
  - id: openwiki-source-067140bd70e4154485e1c918
    resource: repo://src/diagnostics.h
  - id: openwiki-source-8ca55e77f7850d2615133c5b
    resource: repo://src/Ensify.h
  - id: openwiki-source-f2da30b3e71ec16ecb6b6fd2
    resource: repo://src/kokkos_utils.h
  - id: openwiki-source-dc493dccd92de1bd10eaf41e
    resource: repo://src/mpi_utils.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-441d62ebd8201cfbd330c293
    resource: repo://test/substep_source_check.py
  - id: openwiki-source-c0c9e3840da0f06d67f05b32
    resource: repo://test/test_swmm_guard_predicate_closure.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# MPI decomposition and device execution

`Triton::triton<T>` owns partition metadata, host/device buffers, and the order of communication and kernels. MPI distributes horizontal row strips; device execution parallelizes work inside each strip. These are separate layers, not alternative execution modes.

## Partition geometry and initial distribution

`MpiUtils::create_local_dims` assigns each rank `globalrows / size` real rows, gives the remainder to the earliest ranks, and retains the full raster width. Each strip adds `GHOST_CELL_PADDING` on both sides of both dimensions; the constant is one cell. `partition_data_t::part_dims` stores padded dimensions.

For sequential input, `partition_matrix_files` scatters DEM, Manning data, and applicable state/map rasters from rank zero. `scatter_exchange` copies rank zero's strip locally and sends overlapping padded row ranges to the other ranks. Its source offset advances by the preceding strip's real-row count, so neighboring strips share their boundary context. The integer variant handles runoff IDs. With one rank, the model uses the loaded matrices directly.

Sources: [partition geometry and scatter](../../src/mpi_utils.h#L40-L88), [overlapping scatter](../../src/mpi_utils.h#L188-L275), [initial distribution](../../src/triton.h#L1783-L1846), [padding constant](../../src/constants.h#L64-L66).

## Memory and device dispatch

`create_host_vectors` constructs indexed pointer tables over state matrices and auxiliary allocations. `create_device_vectors` builds separate execution-space allocations, copies initial state and forcing metadata, and synchronizes before returning. The halo allocation holds `12 * cols * GHOST_CELL_PADDING` values for bundled depth and both discharge components.

The active `gpu*` implementation in `kokkos_utils.h` uses Kokkos allocation, unmanaged byte views with `deep_copy`, and `Kokkos::fence`; the name `gpuMemcpyAsync` does not by itself promise asynchronous copies. `parallel_for` normally calls Kokkos. Defining `TRITON_HIP_LAUNCHER` or `TRITON_CUDA_LAUNCHER` instead selects the explicit kernel launcher with the corresponding compile-time launch width. `gputils.h` separately provides HIP/CUDA macro aliases; it should not be confused with the Kokkos wrapper actually included by `triton.h`.

Sources: [buffer ownership](../../src/triton.h#L2085-L2215), [initial transfers](../../src/triton.h#L2280-L2315), [dispatch and memory wrapper](../../src/kokkos_utils.h#L18-L83), [runtime aliases](../../src/gputils.h#L16-L49), [includes](../../src/triton.h#L22-L27).

## Step synchronization and halo exchange

With adaptive timesteps, each rank computes a local stable timestep. Multi-rank runs reduce it using `MPI_Allreduce(MPI_MIN)` on `ENSIFY_COMM_WORLD`. After the dry-step fallback, `test_print_step_shared=1` takes half the time remaining to the next print instant if that interval lies strictly between one and two candidate steps. Every rank uses the same reduced step and print schedule. The ordinary clamp still caps overshoot at the print instant. Fixed-step runs bypass both operations. After the local hydrodynamic update and any sewer exchange, `wet_dry` runs before the halo stage.

For multiple ranks, `halo_copy_from_gpu` packs boundary values. With `gpu_direct_flag`, the code fences and passes the device halo pointer directly to MPI. Otherwise it copies the bundle to host, exchanges there, and copies it back. Both paths unpack into state arrays and run `wet_dry_qy_halo` to enforce the cross-strip Y-momentum constraint. GPU-direct operation therefore requires an MPI installation capable of handling that execution-space pointer; the flag is a branch selection, not a capability probe.

`MpiUtils::exchange` uses nonblocking sends/receives followed by waits, first towards the next rank and then towards the previous rank. Edge ranks omit nonexistent neighbors. `USE_HALO` interprets the compact bundle differently from full-matrix exchange.

Sources: [step loop](../../src/triton.h#L2619-L2644), [global timestep](../../src/triton.h#L2945-L2993), [halo schedule](../../src/triton.h#L3471-L3509), [neighbor communication](../../src/mpi_utils.h#L125-L185).

## Coupled participation: global versus local guards

Both SWMM step paths use the global coupled-node count. Every rank in `ENSIFY_COMM_WORLD` enters the adapter's exchange gather and depth scatter for each coupled `swmm_step` call, including ranks with no local manholes. Only manhole device transfers and the exchange kernel require a positive local count: zero-node ranks have no corresponding pointer-table entries. The default path uses model-owned exchange and depth vectors directly; interval mode uses its own mean-flow and staged-depth buffers.

In interval mode, all ranks accumulate the same step count and elapsed time, including those with no exchange values. They therefore agree when the interval is due or must drain at a print boundary or the end of the run. Rank zero reorders the gathered flows, logs the step, advances SWMM, and prepares redistributed depths. With `swmm_substep=1`, internal routing substeps stay within that rank-zero call: the hydraulic exchange still has one flow gather and one depth scatter. Checkpoint flush and snapshot operations on rank zero likewise use the global count.

With `swmm_exchange_end_of_step=1`, rank zero retrieves SWMM's $A$ and $S$ in engine slot order at initialization and after each solve, and aborts if the engine returns the wrong count. It reorders depth, $A$, and $S$ through the same slot-to-rank mapping. All ranks enter the extra $A$ and $S$ scatters, even when their receive count is zero. Only manhole owners allocate the $A$, $S$, and $P$ device buffers. They compute $P$ on the host from depth and exchange history, copy the coefficients and depth to the device for the cell solve, then copy exchange flow back and retain it with the step length for the next calculation. $P$ is not scattered.

Sources: [initial coefficients and scatter](../../src/swmm_triton.h#L3156-L3175), [initial scatter](../../src/swmm_triton.h#L3270-L3284), [local buffers](../../src/triton.h#L941-L1006), [local step transfers](../../src/triton.h#L3413-L3441), [coefficient retrieval and redistribution](../../src/triton.h#L3526-L3562).

On the default path, `swmm_diag_exchange_hold=1` adds three diagnostic gathers before the solve: pre-exchange surface depth, the SWMM node depth used by the kernel, and the outflow scale. Only ranks with local manholes allocate and copy the capture's device arrays. All ranks enter the three gathers with the same counts and displacements as the flow gather, including zero-node ranks with a send count of zero. Rank zero logs the capture before calling `swmm_step`.

Sources: [local allocation](../../src/triton.h#L941-L1013), [capture transfers and gathers](../../src/triton.h#L3457-L3491), [pre-solve write](../../src/triton.h#L3505-L3518). The [capture suite](../../test/exchange_hold_capture_suite.sh#L9-L25) includes a two-rank fixture where rank zero owns no manholes.

With driven outfalls, the owners sample surface stage before manhole exchange. For each adapter call all ranks reduce the stages to rank zero after the flow gather and before the solve. A broadcast after the depth scatter distributes requested backflow; owners apply the held rate before wet/dry on every surface step, including steps without a SWMM solve.

Surface diagnostics follow the same participation discipline: the optional timestep-limiter collective follows the solver's timestep reduction, and surface balance and wet-cell reductions run at print boundaries under shared configuration, not local manhole ownership.

SWMM diagnostics have three distinct write points. With substep capture enabled, rank zero registers an engine callback that can append records inside `swmm_step`, before the depth scatter and any backflow broadcast. It does not add an MPI collective, and it does not append while the capture file is closed during replay. Rank zero writes the separate T1 per-step records only after the last coupling collective on a step that advanced SWMM. The same post-collective hook writes enabled node traces and accumulates enabled conduit attribution and momentum without adding a collective. Rank zero writes T1b node path-3, per-node volume, conduit attribution, and conduit momentum interval records at the print boundary before capture flush and checkpoint configuration output. These write points do not depend on whether rank zero owns a local manhole.

`ENSIFY_COMM_WORLD` is the ensemble member communicator in ensemble builds and `MPI_COMM_WORLD` otherwise. The per-step collectives described here use the member communicator. Do not assume every startup call does: the initial dry-step minimum and SWMM ownership setup still use `MPI_COMM_WORLD`.

Sources: [interval schedule](../../src/triton.h#L3080-L3196), [default coupling](../../src/triton.h#L3237-L3364), [diagnostic collectives](../../src/diagnostics.h#L539-L649), [communicator macro](../../src/Ensify.h#L116-L120), [initial timestep](../../src/triton.h#L2718-L2742), [ownership setup](../../src/swmm_triton.h#L2158-L2182), [engine substep source check](../../test/substep_source_check.py#L45-L83).

Diagnostic timing: [rank-zero capture setup](../../src/triton.h#L773-L797), [substep callback and replay guard](../../src/swmm_triton.h#L3906-L3926), [interval step capture](../../src/triton.h#L3372-L3401), [default step capture](../../src/triton.h#L3585-L3618), [print-boundary writes and flush](../../src/triton.h#L2784-L2861).

## Dynamic repartitioning and resume

At configured checkpoint intervals, multi-rank `dynamic` runs may call `new_domain_decomposition`, except at the final simulation time. The controller gathers accumulated `BALANCING_MPI_TIME`, compares each rank with the mean using a five-percent imbalance threshold, and adjusts row counts gradually. It enforces at least two real rows per strip and rejects a proposed total exceeding the raster height.

When a change is selected, the model frees auxiliary/device buffers, remaps sources, observations and boundaries, redistributes rasters, and rebuilds host/device vectors and output metadata. Sequential input reuses root-owned static rasters; parallel input gathers those rasters first. H, QX, QY and MAXH are gathered using the old output layout and scattered using the new partition.

**Coupled limitation:** this rebuild does not rerun SWMM node ownership processing or reappend/reallocate the conditional coupling buffers. Direct coupling-vector access keeps collectives independent of optional host-table slots, but does not make dynamic coupled repartitioning a validated combination. A nonempty driven-outfall list explicitly aborts at initialization with `domain_decomposition=dynamic` and more than one rank: the flat cell indices would go stale at repartition.

Before any post-checkpoint repartition, the current partition is written. On a dynamic multi-rank resume, rank zero reads the saved real-row counts, broadcasts them, and reconstructs padded dimensions before input distribution. Parallel input also retains a regular auxiliary partition for loading before conversion.

Sources: [checkpoint trigger](../../src/triton.h#L2860-L2871), [rebuild and balancing](../../src/triton.h#L3862-L3968), [driven-outfall refusal](../../src/triton.h#L3678-L3687).

## Focused verification and boundaries

`test/test_swmm_guard_predicate_closure.py` checks the distinction between global model operations and local buffer access: rank-zero combined predicates agree, MPI/coupling calls are excluded from local-count blocks, and indexed SWMM buffer uses require a local guard. It is a source-style/brace-walk check, not a runtime MPI or GPU correctness proof; its documented limitations include block comments, string braces and preprocessing.

Source: [guard-check contract](../../test/test_swmm_guard_predicate_closure.py#L3-L103).

Continue with [simulation lifecycle](simulation-lifecycle.md), [shallow-water numerics](../concepts/shallow-water-numerics.md), [SWMM coupling](../integrations/swmm-coupling.md), [build/backends](../operations/build-and-backends.md), [checkpoint/resume](../workflows/checkpoint-and-resume.md), or [ensemble runs](../workflows/ensemble-runs.md).
