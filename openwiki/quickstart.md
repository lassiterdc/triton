---
type: quickstart
title: Quickstart and task routing
description: Build and launch the surface-model sample, find its outputs, and choose the right guides for SWMM coupling, diagnostic captures, restart, ensembles, and verification.
tags: [quickstart, navigation, build, simulation]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-ed77bc20b48d193bace3dde6
    resource: repo://.gitmodules
  - id: openwiki-source-a79e6b9a2f1425d8d8ab6675
    resource: repo://cmake/machine.cmake
  - id: openwiki-source-3c65b3aef9a0f2e2814d30bb
    resource: repo://cmake/machines/Linux/default_SERIAL.sh
  - id: openwiki-source-8a69e9dd86720528c61788e4
    resource: repo://cmake/util.cmake
  - id: openwiki-source-d44494ef3e497fea81240ef8
    resource: repo://CMakeLists.txt
  - id: openwiki-source-af7fe2cb8aeceee6c5cdf227
    resource: repo://external/CMakeLists.txt
  - id: openwiki-source-b52bbcc67304215b8765334d
    resource: repo://input/paraboloid/paraboloid.cfg
  - id: openwiki-source-34648547d88511ebf4f3016d
    resource: repo://src/config_utils.h
  - id: openwiki-source-8ca55e77f7850d2615133c5b
    resource: repo://src/Ensify.h
  - id: openwiki-source-d364d949938a433276255c32
    resource: repo://src/main.cpp
  - id: openwiki-source-fbe082bc4fe57162918ea012
    resource: repo://src/output.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-6cc0aa4b43097c9204bc0e4d
    resource: repo://test/build_venue.py
  - id: openwiki-source-4b8e7dce368774e92d99ea30
    resource: repo://test/CMakeLists.txt
  - id: openwiki-source-a10179da0c454e427bfbac09
    resource: repo://test/diagnostics_neutrality_suite.sh
  - id: openwiki-source-058de92abed64f71f18b7b08
    resource: repo://test/exchange_hold_capture_suite.sh
  - id: openwiki-source-8abeb234843fc26ccaf10aa6
    resource: repo://test/openloop/build_openloop.sh
  - id: openwiki-source-1adc494107ee6d8144c823dd
    resource: repo://test/openloop/CMakeLists.txt
  - id: openwiki-source-74660e0531d6a7e9a3a972d3
    resource: repo://test/openloop/openloop_driver.c
  - id: openwiki-source-bdbd350f7b09dfbcb292e92a
    resource: repo://test/paraboloid.cfg
  - id: openwiki-source-2ff5c82977367a514db8da9b
    resource: repo://test/stock_capture/README.md
  - id: openwiki-source-27937ca87e917135161ec558
    resource: repo://test/test_known_answer_pressurized.py
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
  - id: openwiki-source-f7ab6cb71d4d132453b63fe8
    resource: repo://test/test_review_f2_stock_ponding.py
  - id: openwiki-source-b77c4c1d9caf3490a270d766
    resource: repo://test/test_review_f3_openloop.py
  - id: openwiki-source-7854ec20a28418076ba4d440
    resource: repo://test/test_review_f5_openloop_capture.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# Quickstart and task routing

Start with a surface-only paraboloid case, then select the workflow matching your inputs or coupled model. CMake builds `triton.exe`; the root Makefile is not the solver build entrypoint. The executable initializes MPI and Kokkos, constructs one model per communicator, initializes it, runs the simulation, and finalizes the libraries.

This guide's commands are established by current build/wrapper source. They were **not executed during this wiki-generation session**; wiki submission/finalization is documentation validation, not a solver build or numerical verification result.

## Prerequisites

- CMake 3.16 or newer, a C++17-capable toolchain with MPI headers/libraries and an MPI launcher, and Python 3. The root CMake project requires the Python interpreter during configuration.
- Populated `external/kokkos` submodule. `external/yaml-cpp` is additionally needed for ensemble builds; both are declared in `.gitmodules`.
- A compiler/backend profile appropriate to the host. Profiles configure the compiler, flags, launcher and Kokkos settings before CMake's `project` step. Optional GDAL discovery enables GeoTIFF; the basic ASCII/binary sample does not require it.

See [Build configuration, backends, and deployment](operations/build-and-backends.md) for machine detection, GPU architectures, manual configuration, dependencies, containers and documentation builds. Do not copy an accelerator profile without matching the target environment.

## Build and run a Linux CPU example

From the repository root, the following explicitly chooses the checked-in generic Linux SERIAL profile rather than relying on host autodetection. SERIAL selects the local Kokkos backend; it does not remove MPI from the program.

```bash
cmake -S . -B build-quickstart \
  -DMACHINE="$PWD/cmake/machines/Linux/default_SERIAL.sh" \
  -DBUILD_TESTS=ON
cd build-quickstart
./triton_build.sh
./triton_run.sh ./input/paraboloid/paraboloid.cfg "mpirun -n 1"
```

This profile uses `mpic++`, Kokkos `NATIVE` architecture, and a default launcher of `mpirun -n 8`. The example overrides only the run wrapper's launcher with one rank. The generated build helper sources the copied `triton_env.sh` and builds with the detected physical-core count; CMake creates the build-tree `input` symlink to the source samples.

Run wrappers **from their build directory**. They source a relative environment filename and launch `./triton.exe`. The first argument to `triton_run.sh` is the cfg, and the optional second argument is the whole MPI command string. With no arguments, the wrapper selects `./input/paraboloid/paraboloid.cfg` and the configured launcher. README text describing Allatoona as the wrapper default is not the wrapper implementation.

The sample cfg references its DEM, observation locations and initial H/QX/QY through `input/paraboloid/` paths. It uses no source hydrographs or runoff, constant zero Manning coefficient, variable timesteps, static decomposition, sequential ASCII output and `print_option=huv`. Its ending simulation time is `13.4571` seconds; raster and observation intervals are `1.121425` and `4.4857` seconds. These are sample configuration values, not measured runtime.

**Do not substitute `test/paraboloid.cfg` into this launch without checking paths.** CTest runs that separate cfg from `build/test`, where its `../input/` references and `output_paraboloid` destination are intentional. Input filenames are not automatically rebased to the cfg's directory.

## Find results and diagnose the first run

The input sample omits `output_folder`, whose parser default is `output`. For the build-directory launch above, inspect:

| Artifact | What it represents |
|---|---|
| `output/asc/` | Selected H, QX and QY numeric ASCII rasters |
| `output/bin/` | Companion binary rasters and per-rank ghost-ring checkpoint side files |
| `output/series/` | Observation time series |
| `output/cfg/config_{id}.cfg` | Rewritten cfg at a raster checkpoint |
| `output/log.out` | Rank-zero machine/build header and appended simulation timing line; not a copy of stderr |
| `output/performance/`, `output/performance.txt` | Checkpoint and final per-rank timer accounting |
| `cid` in the launch directory | Most recently written checkpoint ID; not a transaction marker for an entire restart set |

Console diagnostics include `Simulation starts`, output notices, periodic progress controlled by `it_print`, and `Simulation ends`. Keep stderr when diagnosing failures. Selected `u` and `v` output characters mean QX/QY discharge components, not automatically calculated velocity maps.

Read [Output artifacts and runtime diagnostics](workflows/outputs-and-diagnostics.md) before interpreting filenames, GTIFF mosaics or timers, and [Checkpoint artifacts and coupled resume](workflows/checkpoint-and-resume.md) before restarting. Preserve binary companions and boundary state even when the desired presentation format is ASCII or GeoTIFF.

## Run focused regression checks

The build command above enables `BUILD_TESTS`, which generates `triton_ctest.sh`. From the same build directory:

```bash
./triton_ctest.sh --output-on-failure -R '^BIT4BIT-PARABOLOID$'
```

The comparator's required CTest fixtures schedule clean output, its simulation and then comparison. Those simulations use the configured `RUN_COMMAND`, **not** the one-rank override supplied to the earlier run wrapper; this profile's default is eight ranks. Configure the launcher for the test environment as described in the build guide.

The `BIT4BIT` name is not a guarantee of bitwise equality; consult [Regression, coupling, and resume verification](testing/regression-and-resume.md) for oracle limits, empty-output hazards, coupled-only tests and external benchmark requirements. No tests are claimed to have passed by this guide.

To verify the pre-exchange depth capture on the actual coupled host, build with both `BUILD_TESTS=ON` and `TRITON_ENABLE_SWMM=ON`, then run `./triton_ctest.sh --output-on-failure -R '^EXCHANGE-HOLD-CAPTURE$'` from that build directory. This test runs a generated fixture at one and two ranks. See [regression prerequisites](testing/regression-and-resume.md) for the MPI launcher and [pre-exchange depth records](workflows/outputs-and-diagnostics.md#pre-exchange-depth-records) for the file format.

For coupled differential checks, use the separate [diagnostics neutrality suite](testing/diagnostics-neutrality.md#provision-comparable-runs) in a provisioned cluster allocation. On an authorized build machine, run `HHEMT_COMPILE_VENUE=toolchain bash test/diagnostics_neutrality_suite.sh --baseline-sha <sha> --test-sha <sha>` with the required modules and MPI launcher. The suite refuses to build without the opt-in and uses the same Kokkos source tree for both revisions. To focus on routing substeps and surface-flood booking, add `--cases N16,N17 --no-gpu`; see the [case-specific verification guide](testing/diagnostics-neutrality.md#sub-stepping-and-surface-flood-booking).

For driven-outfall substep exchange and routing continuity, select `--cases N18,N19 --no-gpu` with the same two SHA arguments. N18 checks requested exchange against summed substep link volumes and compares path-3 captures; N19 checks the substep continuity bound on the variant without driven outfalls. See [Driven-outfall exchange and continuity bounds](testing/diagnostics-neutrality.md#driven-outfall-exchange-and-continuity-bounds).

For coupled verification of the ponding, full-pipe and shared-step experiments, use `--cases N20 --no-gpu` with the same SHA arguments. [N20](testing/diagnostics-neutrality.md#n20-ponding-full-pipe-and-shared-print-steps) checks default-off parity with and without reference captures, reads applied timesteps from `dt_limiter.bin`, checks that each repair switch changes the intended fixture result, and verifies invalid cfg refusals. Read `N20/part1` through `N20/part4` in `results.txt`. These checks are separate from the surface smoke test.

Use `--cases N21,N22 --no-gpu` for [averaged-area and end-of-step switch checks](testing/diagnostics-neutrality.md#n21n23-coupling-switch-neutrality). N21 checks default trace neutrality and an enabled difference; N22 checks default hydraulic and restart-file neutrality and startup refusals, not successful end-of-step checkpoint continuation.

Use `--cases N23 --no-gpu` with the same SHA arguments for [default-off SLOT and momentum-capture checks](testing/diagnostics-neutrality.md#n21n23-coupling-switch-neutrality). N23 compares absent and explicit-zero settings against the baseline at one rank and `--np-big`, and checks invalid settings and EXTRAN refusals. It does not verify enabled SLOT hydraulics.

Use [SWMM-only verification](testing/swmm-open-loop-and-calibration.md) to isolate engine behavior: replay fixed exchange/stage histories with `openloop_driver`, check the fork's node-volume and ponding behavior, or qualify a separately built stock calibration engine. The top-level CMake project exposes `openloop_driver` in a SWMM-enabled test build, but the driver links to `swmm5` directly and the standalone F3/F5 reviews build it without MPI, Kokkos or the TRITON host. None of these tools is required for the surface smoke test.

To verify the enabled SLOT switches, use the standalone [volume-exact qualification](../test/test_node_volume_exact.py#L2-L25): `HHEMT_COMPILE_VENUE=toolchain python test/test_node_volume_exact.py`. It checks closed-chain and hanging-outlet balance, reconstructs the momentum residual, and compares post-restart records against an uninterrupted run. The [known-answer pressurized tests](../test/test_known_answer_pressurized.py#L2-L30) cover full-pipe head loss, two-shaft oscillation, and fill-and-drain continuity with both SLOT switches enabled. These are engine tests, not coupled TRITON restart tests.

For a standalone fork build with provenance, run `HHEMT_COMPILE_VENUE=toolchain bash test/openloop/build_openloop.sh /abs/path/to/build` on an authorized toolchain machine from a clean checkout, with the destination outside the tree or Git-ignored. Use CMake, Git, and an OpenMP-capable C compiler. The script builds the engine and driver without a TRITON host build, refuses a missing venue opt-in or dirty tree, and writes `openloop_build_receipt.json` with the commit and both binary SHA-256 hashes. Python reviews that use the same venue guard skip under pytest or exit 2 as direct scripts without opt-in. See [Build the fork-linked driver and record provenance](testing/swmm-open-loop-and-calibration.md#build-the-fork-linked-driver-and-record-provenance).

## Choose the next task

| Task | Read next |
|---|---|
| Select compiler, backend, machine profile, GDAL or container build | [Build configuration, backends, and deployment](operations/build-and-backends.md) |
| Trace startup, state ownership, timestep orchestration or shutdown | [Simulation ownership and lifecycle](architecture/simulation-lifecycle.md) |
| Understand row-strip partitioning, host/device state, halos or load balancing | [MPI decomposition and device execution](architecture/parallel-execution.md) |
| Inspect flux ordering, friction, wet/dry enforcement, timestep or forcing equations | [Shallow-water timestep and forcing](concepts/shallow-water-numerics.md) |
| Prepare a cfg, rasters, hydrographs, runoff zones or external boundaries | [Preparing configuration, rasters, and forcing](workflows/configuration-and-inputs.md) |
| Interpret output formats, series, checkpoint IDs, run logs or performance columns | [Output artifacts and runtime diagnostics](workflows/outputs-and-diagnostics.md) |
| Enable surface or SWMM diagnostic captures, decode their records, or interpret `DIAG` | [Optional diagnostic captures](workflows/outputs-and-diagnostics.md#optional-diagnostic-captures) |
| Launch multiple members in one MPI job | [Ensemble execution with Ensify](workflows/ensemble-runs.md) |
| Declare coupled junctions or understand shared-cell exchange | [Surface-sewer coupling contract](integrations/swmm-coupling.md) |
| Choose `swmm_coupling_interval` and `swmm_coupling_lag`; understand when they drain | [Gather, step, scatter, enforce](integrations/swmm-coupling.md#gather-step-scatter-enforce) |
| Enable `swmm_substep` or `swmm_book_surface_flood` (both default off) | [Engine routing substeps, flood accounting, and ponding](integrations/swmm-coupling.md#engine-routing-substeps-flood-accounting-and-ponding) |
| Opt into `swmm_node_area_mean` or `swmm_exchange_end_of_step`; check compatible cfg settings and restart limits | [Coupled model and optional captures](workflows/configuration-and-inputs.md#coupled-model-and-optional-captures), [averaged junction area](integrations/swmm-coupling.md#averaged-junction-area), and [end-of-step exchange](integrations/swmm-coupling.md#end-of-step-exchange) |
| Select stock ponding instead of the fork default (`swmm_stock_ponding=1`, default `0`) | [Coupled model and optional captures](workflows/configuration-and-inputs.md#coupled-model-and-optional-captures) |
| Test ponded storage, store-drop booking, minimum area, depth relaxation, implicit ponding or crown-area removal | [Experimental hydraulic switches](workflows/configuration-and-inputs.md#experimental-hydraulic-switches) |
| Share the last short adaptive step before raster output (`test_print_step_shared=1`) | [Timing and verification boundary](workflows/configuration-and-inputs.md#timing-and-verification-boundary) and [N20](testing/diagnostics-neutrality.md#n20-ponding-full-pipe-and-shared-print-steps) |
| Decode DSP1/DSP2 or interpret booked flooding in the SWMM report | [Optional diagnostic captures](workflows/outputs-and-diagnostics.md#optional-diagnostic-captures) and [SWMM report and replay artifacts](workflows/outputs-and-diagnostics.md#swmm-report-and-replay-artifacts) |
| Decode DSS1 routing substeps or DSN1 node path-3 sums | [Substep, node and conduit records](workflows/outputs-and-diagnostics.md#substep-node-and-conduit-records) |
| Measure per-node volumes and branch counts (`swmm_diag_node_volume=1`): DNV2 by default, DNV3 for relaxed or implicit ponding, DNV4 for volume-exact routing | [Substep, node and conduit records](workflows/outputs-and-diagnostics.md#substep-node-and-conduit-records) |
| Inspect the last routing trial for selected nodes (`swmm_diag_node_trace=<list>`, DNT1) or conduit storage and attribution over print intervals (`swmm_diag_conduit_attribution=1`, DCA1) | [Substep, node and conduit records](workflows/outputs-and-diagnostics.md#substep-node-and-conduit-records) |
| Enable `swmm_node_volume_exact` or `swmm_slot_full_area_flow`; check SLOT requirements and incompatible options | [Experimental hydraulic switches](workflows/configuration-and-inputs.md#experimental-hydraulic-switches) and [Volume-exact storage and full-area momentum](integrations/swmm-coupling.md#volume-exact-storage-and-full-area-momentum) |
| Capture conduit momentum (`swmm_diag_conduit_momentum=1`) and decode DCM1 using its `.links` sidecar | [Substep, node and conduit records](workflows/outputs-and-diagnostics.md#substep-node-and-conduit-records) and [open-loop captures](testing/swmm-open-loop-and-calibration.md#interpret-the-captures) |
| Verify or decode the clean-start `EHC1` exchange-hold capture | [Regression, coupling, and resume verification](testing/regression-and-resume.md) and [Pre-exchange depth records](workflows/outputs-and-diagnostics.md#pre-exchange-depth-records) |
| Set per-node manhole parameters or use DEM rims with node exemptions | [Grid placement, units, and rims](integrations/swmm-coupling.md#grid-placement-units-and-rims) |
| Configure driven fixed-stage outfalls and interpret backflow | [Driven fixed-stage outfalls](integrations/swmm-coupling.md#driven-fixed-stage-outfalls) |
| Preserve a checkpoint and choose coupled snapshot/replay recovery | [Checkpoint artifacts and coupled resume](workflows/checkpoint-and-resume.md) |
| Change SWMM snapshot serialization or investigate binary-output continuity | [SWMM snapshot format and output continuity](architecture/swmm-state-snapshots.md) |
| Choose/run CTest or standalone coupled resume checks | [Regression, coupling, and resume verification](testing/regression-and-resume.md) |
| Compare capture-on and capture-off runs, or verify a hydraulic coupling option | [Diagnostics neutrality and differential verification](testing/diagnostics-neutrality.md) |
| Compare SWMM engine settings on fixed exchange/stage inputs or qualify a stock calibration build | [SWMM open-loop verification and stock calibration](testing/swmm-open-loop-and-calibration.md) |
| Compare the timing of exchange on fixed replay inputs: reorder exchange volumes within print windows without moving durations or stages | [Fix the exchange and stage history](testing/swmm-open-loop-and-calibration.md#fix-the-exchange-and-stage-history) |
| Check applied exchange rates by advancing engine call and directional volumes by print window (DEA1) | [Interpret the captures](testing/swmm-open-loop-and-calibration.md#interpret-the-captures) |
| Extend field discovery, triage inventory differences or verify serializer coverage | [Snapshot inventory and closure checks](testing/snapshot-inventory.md) |

## Optional modes and operational cautions

- `TRITON_ENABLE_SWMM=ON` adds bundled SWMM and links `swmm5`. Start from the [coupling contract](integrations/swmm-coupling.md), not the README's older node-collision/rank-count restrictions.
- `ENSEMBLE_BUILD=ON` adds yaml-cpp and generates `triton_ensrun.sh` **instead of** `triton_run.sh`. The executable then takes a YAML ensemble manifest, which supplies each member's model arguments; consult the [ensemble guide](workflows/ensemble-runs.md) for rank coverage, output separation and coupled-mode limits.
- `TRITON_IGNORE_MACHINE_FILES=ON` skips profile provisioning. Its branch does not create `ENVFILE` even though wrappers source it; use direct build/executable commands in your provisioned environment rather than assuming the wrapper environment exists.
- `triton_clean.sh` removes much more than object files: its generated list includes CMake state, executable, wrappers, sample outputs, logs and the build-tree input link. Preserve results first; do not use it as a harmless refresh command.

## Source anchors

- `CMakeLists.txt:1-19`, `CMakeLists.txt:61-107`, `external/CMakeLists.txt`, `.gitmodules`: prerequisites and optional target wiring.
- `cmake/machine.cmake:25-87`, `cmake/machine.cmake:95-97`, `cmake/machine.cmake:211-224`, `cmake/machines/Linux/default_SERIAL.sh`: profile selection and environment materialization.
- `cmake/util.cmake:23-121`: generated launch/build/test/clean helpers and sample symlink.
- `input/paraboloid/paraboloid.cfg`, `test/paraboloid.cfg`, `test/CMakeLists.txt:1-12`, `test/CMakeLists.txt:65-89`: sample paths and CTest fixtures.
- [Default output folder](../src/config_utils.h#L823), `src/main.cpp:66-104`, `src/output.h:524-719`, [raster output schedule](../src/triton.h#L2769-L2871).
- [Differential suite options and venue guard](../test/diagnostics_neutrality_suite.sh#L54-L96), [shared Kokkos tree](../test/diagnostics_neutrality_suite.sh#L176-L195), [N21–N23 case arms](../test/diagnostics_neutrality_suite.sh#L1729-L1877).
- [Coupling and test-switch defaults](../src/config_utils.h#L772-L797), [substep resume coverage](../test/coupled_resume_suite.sh#L401-L434), [shared-step rule](../src/triton.h#L3086-L3099).
- `CMakeLists.txt:102-107`, `test/CMakeLists.txt:93-110`, `test/exchange_hold_capture_suite.sh:213-237`: coupled CTest and open-loop target registration, and one- and two-rank exchange-hold checks.
- [Standalone receipt build](../test/openloop/build_openloop.sh#L25-L77), [Python review venue guard](../test/build_venue.py#L11-L21), [separate stock calibration builds](../test/stock_capture/README.md#L9-L24).
- [DNV2/DNV3/DNV4 sidecar and format selection](../src/swmm_triton.h#L3936-L3968), [DCM1 sidecar and writer](../src/swmm_triton.h#L4114-L4157).
- [Exchange timing controls](../test/openloop/openloop_driver.c#L941-L976), [window replay](../test/openloop/openloop_driver.c#L1233-L1294), [DEA1 step and window fields](../test/openloop/openloop_driver.c#L606-L638).
