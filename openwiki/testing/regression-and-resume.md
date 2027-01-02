---
type: testing-guide
title: Regression, coupling, and resume verification
description: Build gates, fixture ordering, focused CTest entrypoints, and standalone coupled-resume and capture checks, including their non-vacuity controls.
tags: [testing, ctest, swmm, restart]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-8a69e9dd86720528c61788e4
    resource: repo://cmake/util.cmake
  - id: openwiki-source-d44494ef3e497fea81240ef8
    resource: repo://CMakeLists.txt
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-4b8e7dce368774e92d99ea30
    resource: repo://test/CMakeLists.txt
  - id: openwiki-source-47ce21353e1f2c4629fd35a5
    resource: repo://test/coupled_resume_suite.sh
  - id: openwiki-source-a10179da0c454e427bfbac09
    resource: repo://test/diagnostics_neutrality_suite.sh
  - id: openwiki-source-058de92abed64f71f18b7b08
    resource: repo://test/exchange_hold_capture_suite.sh
  - id: openwiki-source-83cd1e3fd74a62467366891d
    resource: repo://test/inventory/CMakeLists.txt
  - id: openwiki-source-1adc494107ee6d8144c823dd
    resource: repo://test/openloop/CMakeLists.txt
  - id: openwiki-source-87beb579fac0ea88353a3e5e
    resource: repo://test/review_1a1_substep.py
  - id: openwiki-source-e986da68a11185a1505484bb
    resource: repo://test/review_1b1_booking.py
  - id: openwiki-source-0b10da7888a2bce763889ee3
    resource: repo://test/snapshot/CMakeLists.txt
  - id: openwiki-source-cb1ebd39e98464de24c55af6
    resource: repo://test/snapshot/test_quality_snapshot_review.cpp
  - id: openwiki-source-ae0d0317106a831f74289ee5
    resource: repo://test/snapshot/test_state_snapshot.cpp
  - id: openwiki-source-441d62ebd8201cfbd330c293
    resource: repo://test/substep_source_check.py
  - id: openwiki-source-27937ca87e917135161ec558
    resource: repo://test/test_known_answer_pressurized.py
  - id: openwiki-source-5c60efd4e0aaf293b98149a5
    resource: repo://test/test_neutrality_print_steps.py
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
  - id: openwiki-source-607e225e23060f14020ea3aa
    resource: repo://test/test_review_end_of_step_second.py
  - id: openwiki-source-b77c4c1d9caf3490a270d766
    resource: repo://test/test_review_f3_openloop.py
  - id: openwiki-source-8b647cf483ffaf98ad58033c
    resource: repo://test/test_review_f5_node_volume_sidecar.py
  - id: openwiki-source-7854ec20a28418076ba4d440
    resource: repo://test/test_review_f5_openloop_capture.py
  - id: openwiki-source-515a55153a80fb0cc7210f0e
    resource: repo://test/test_review_f6_exchange_hold.py
  - id: openwiki-source-eec9b3d4836e8ca45af7d058
    resource: repo://test/test_review_m1_node_trace.py
  - id: openwiki-source-c6edff1e573ed2d8c4ea2a5e
    resource: repo://test/test_review_m2_volume_v2.py
  - id: openwiki-source-dabb28f368ed3b144d31e1fc
    resource: repo://test/test_review_m4_switches.py
  - id: openwiki-source-00c169c56c46da8a747a8958
    resource: repo://test/test_review_m5_m6_openloop.py
  - id: openwiki-source-957ffda5c3fe8c8b497e2b14
    resource: repo://test/test_review_m7_repair_switches.py
  - id: openwiki-source-fad6b9d85b6055a9a4d1bdd0
    resource: repo://test/test_review_node_volume_exact.py
  - id: openwiki-source-986a9c91f97dd332a83a3e6d
    resource: repo://test/test_review_still_water.py
  - id: openwiki-source-c0c9e3840da0f06d67f05b32
    resource: repo://test/test_swmm_guard_predicate_closure.py
  - id: openwiki-source-067d862a7f99c83abd27847f
    resource: repo://test/test_swmm_return_codes_source.py
  - id: openwiki-source-6337aa163ebc7f020c6d2a25
    resource: repo://test/test_t1_capture_consistency.py
  - id: openwiki-source-c7d7d29065ef3bf66ae5cb6c
    resource: repo://test/unit/CMakeLists.txt
  - id: openwiki-source-c82914037a426374077d0a2b
    resource: repo://test/unit/test_coupled_cells_review.cpp
  - id: openwiki-source-f2899d7a5b9533cb52100dbb
    resource: repo://test/unit/test_exchange_end_of_step.cpp
  - id: openwiki-source-d08c570a9c098cb2385720da
    resource: repo://test/unit/test_quality_resume.py
  - id: openwiki-source-56d2799c89ed33060f1c34bf
    resource: repo://test/unit/test_zero_node_refusal.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# Regression, coupling, and resume verification

## Registration and execution boundary

Configure with `BUILD_TESTS=ON` to enable CTest, add `test/`, and generate `triton_ctest.sh`. That helper sources the build environment and forwards arguments to `ctest`; run it from the build directory. Compilation and usable MPI launch settings remain prerequisites, not consequences of test registration. See [build configuration](../operations/build-and-backends.md).

Within that test tree:

| Gate | Registered coverage |
|---|---|
| Non-ensemble build | PARABOLOID, CIRCULAR-DAMBREAK, ALLATOONA simulations and their `BIT4BIT-*` comparator jobs. |
| `ENSEMBLE_BUILD` | `ENSEMBLE_PARABOLOID` instead of the ordinary simulation/comparator branch. |
| `TRITON_ENABLE_SWMM` | Coupled unit and snapshot targets linked with Kokkos and `swmm5`; snapshot targets explicitly require MPI CXX. Also builds `openloop_driver` and registers the `EXCHANGE-HOLD-CAPTURE` integration test. |
| Coupled build with `BACKEND=SERIAL` | `UNIT-ZERO-NODE-REFUSAL` and `UNIT-QUALITY-RESUME`, which launch the actual solver. |
| Every enabled test build | Inventory subtree and `SOURCE-SWMM-RETURN-CODES`; Python-dependent inventory registrations include source closure checks. |

Evidence: [root test gate](../../CMakeLists.txt#L100-L107), [test tree](../../test/CMakeLists.txt), [unit gates](../../test/unit/CMakeLists.txt#L272-L295), [snapshot dependencies](../../test/snapshot/CMakeLists.txt#L7-L19).

## Surface regressions and ensemble comparison

Each ordinary case has a CTest fixture chain: `CLEAN-OUTPUT-{case}` removes its build/test output directory, the simulation requires that clean fixture and establishes its output fixture, and the comparator requires the simulation fixture. This prevents parallel CTest scheduling from comparing stale outputs or running the comparator before its producer. Simulation commands use configured `RUN_COMMAND` and run in the build's `test` directory.

The comparator is registered with `--ref` and `--test` directories. `test/reference/` is excluded by `.openwikiignore`; its implementation and data were not inspected. **The name `BIT4BIT` is not evidence of bitwise comparison semantics.** This page establishes registration and scheduling only.

The ensemble branch runs `triton_ensrun.sh`, requires both selected member QY rasters to be nonempty using `-s`, then compares those files with `cmp -s`. That is a specific member-output equality assertion, not coverage of every ensemble artifact.

Evidence: [simulation and comparator registration](../../test/CMakeLists.txt#L1-L91), [ignore rules](../../.openwikiignore).

## Coupling unit boundaries

The coupled unit registry separates properties into named CTest nodes:

- `UNIT-EXCHANGE-LOG-*`: V2 header layout and round trip, stored-width/node-count mismatch refusals, short or V1 headers, and validation order.
- `UNIT-COUPLED-LIST-*`: parser layouts, junction ordering, FLOW selection, case-insensitive names, startup list validation, report echo, rim rules, and unit conversion. A review target addresses SWMM keyword-prefix section recognition.
- `UNIT-COUPLING-DECLARATION-*`: explicit list, all-junction, legacy FLOW-derived declarations, list-file syntax, and repeated names after case folding.
- `UNIT-COUPLED-CELLS-*`: one-node identity, shared surface cells, draining/filling and indexing. The review target directly evaluates conservation for a several-node cell at the near-zero limiter band, using both two drains and a drain plus surcharged return.

The conservation review computes surface volume change plus summed SWMM exchange volume and compares its magnitude against `1e-12` times initial surface volume plus absolute moved volume. A separate precondition establishes that its chosen timestep really lands in `[0, EPS12)`. It therefore does not pass merely because an arbitrary fixture missed the limiter edge.

Evidence: [unit registry](../../test/unit/CMakeLists.txt#L7-L144), [conservation assertions](../../test/unit/test_coupled_cells_review.cpp#L41-L125).

Additional CTest groups cover interval weighting, lag and drain rules; T1 record layout and recovery from cuts at every byte of the last record; and SWMM step-capture getter behavior on a generated dynamic-wave model. The registry also covers surface capture placement and timer ordering, manhole tables, the driven-outfall kernel and engine API, and the DEM-rim exemption. Several review targets are source checks rather than solver runs. See [interval and SWMM capture registrations](../../test/unit/CMakeLists.txt#L146-L270) and [surface capture and hydraulic-option registrations](../../test/unit/CMakeLists.txt#L297-L487).

### End-of-step exchange

In a coupled test build, `ctest -R exchange_end_of_step` selects seven `UNIT-exchange_end_of_step-*` cases. They call the cell kernel directly: one-node closed form, multiple nodes sharing one ending surface depth, dry cells, zero area with and without EXTRAN surcharge area, exact-rim branch, shared limiter, and history terms across unequal steps. These cases do not launch the coupled solver. `python3 test/test_review_end_of_step_second.py --no-build` checks that the case-sensitive filter matches the registrations; it does not run CTest. The full reviewer also runs a one-rank hold-capture probe with both keys on. It accepts a refusal naming both keys or a completed capture with a positive held depth; current startup code takes the refusal path before checkpoint reads.

`test/test_review_still_water.py` runs the coupled host (or uses `TRITON_EXE`) to measure residual exchange, volume closure and minimum depth in closed still water, and spill and head in a steady-feed case. It covers SLOT and EXTRAN, fixed and print-shortened steps, with the exchange key off at one rank and on at one and eight ranks. SLOT adds key 2: end-of-step exchange plus `swmm_node_volume_exact=1` and `swmm_slot_full_area_flow=1`, against the same limits at both ranks. Every enabled arm must be within limits. An off-arm still-water result within limits also fails: it no longer demonstrates the known failure. Incomplete or unmeasurable runs and regressions from a stored `within` result fail. Neither this check nor N22's disabled-arm restart-file comparison establishes enabled-mode resume: startup rejects that combination.

`test/test_known_answer_pressurized.py` instead uses SWMM-only open-loop runs to compare full-pipe Manning loss, a two-shaft oscillation period, and fill-and-drain continuity under SLOT and EXTRAN with node-area averaging off (key 0) and on (key 1). SLOT also runs the two volume/full-area switches (key 2). Key 2 must meet both the case limit and the per-node, per-print-interval T3 balance and carry limits. Other outside-limit rows are recorded findings unless they regress from stored `within` results. Failed or unmeasurable runs and output differences between keys 0 and 1 in the storage-only two-shaft case (ignoring report wall-clock lines) also fail the check.

### Zero-node refusal

`UNIT-ZERO-NODE-REFUSAL` writes a temporary DEM, SWMM model without a coupling FLOW declaration, and cfg, then invokes the current executable through a temporary project/bin symlink using the configured launcher. It requires **both** a nonzero return code and `couples no node` in combined output. An unrelated startup error or a warning followed by successful completion cannot satisfy both conditions. CTest sets a five-second timeout and `RUN_SERIAL=TRUE`; registration is SERIAL-backend-only. Temporary artifacts are removed.

Evidence: [refusal runner](../../test/unit/test_zero_node_refusal.py#L122-L153), [registration](../../test/unit/CMakeLists.txt#L272-L282).

### Water-quality resume and non-vacuity

`UNIT-QUALITY-RESUME` creates an isolated fixture, runs an uninterrupted model, and resumes from checkpoint 2 through both the snapshot path and a forced replay control. Each run must return successfully and print `Simulation ends`; each resume must announce its expected route. It byte-compares the uninterrupted SWMM `.out` files against the resumed files and compares the Quality Routing Continuity, Link Pollutant Load Summary, and Outfall Loading Summary report sections.

Controls prevent an equality result from being only a comparison of copied artifacts:

1. The uninterrupted binary output must contain a positive maximum node pollutant concentration.
2. The comparison requires a non-node SWMM binary, node output, a report, and the named report sections.
3. Before each resume, reports and node outputs are removed from the cloned tree; binary modification stamps are recorded.
4. The resume must recreate comparable outputs and rewrite the binary files, in addition to completing and identifying its route.

CTest gives this SERIAL-only integration node a 120-second timeout. This is stronger evidence than snapshot save/load symmetry alone, but covers the generated fixture rather than every possible SWMM model.

Evidence: [comparison and runtime checks](../../test/unit/test_quality_resume.py#L186-L363), [registration](../../test/unit/CMakeLists.txt#L284-L295).

## Pre-exchange depth capture integration

`./triton_ctest.sh -R '^EXCHANGE-HOLD-CAPTURE$'` runs the built coupled TRITON executable on a generated fixture at one and two ranks. The suite needs Bash, Python 3, and a working two-rank launcher (`MPI_LAUNCH`, default `mpirun --oversubscribe -np 2`); CTest supplies a dedicated build-tree work directory, which the suite replaces. Unlike the SERIAL-only tests above, its registration has no backend filter within the SWMM-enabled test tree. See [the hold-capture oracles](diagnostics-neutrality.md#pre-exchange-depth-capture-focused-local-check) for byte comparisons, exchange reconstruction, and startup controls.

The suite compares the one-rank capture-off/on hydraulics and checks that the two-rank capture preserves the one-rank bytes even with no coupling nodes owned by rank zero. Its resume arm enables capture in `off1`'s actual checkpoint-1 cfg and requires refusal before completion or creation of a hold file. This is a startup compatibility check, not capture continuation evidence.

## Snapshot serializer and refusal coverage

The snapshot registry includes named properties for full-precision state round trips, routing fields, output-period counts, inventory/manifest agreement, payload length, and water-quality state. Compatibility tests corrupt only the magic or version, change the running model shape, and distinguish `SNAPSHOT_OK`, `SNAPSHOT_ABSENT`, and `SNAPSHOT_UNREADABLE`. The precision control checks that the probe value would actually change through float conversion and reads the stored width from a real saved file.

Additional registered cases cover `.part`/`.failed`/`.killed` publication and classification, step-back diagnostics, clean-start disposal, failed-write replay policy, output continuity, and missing quality-array refusal. The missing-array test requires nonzero save status, no published snapshot or `.part`, and the expected `.failed` marker. Independent quality review cases exercise storage and routed/route-less outfalls and check that `IgnoreQuality` does not change payload length or restored quality state.

These are coverage descriptions, not test results from this generation session. See [snapshot architecture](../architecture/swmm-state-snapshots.md) and [checkpoint and resume](../workflows/checkpoint-and-resume.md).

Evidence: [snapshot registry](../../test/snapshot/CMakeLists.txt), [precision and shape checks](../../test/snapshot/test_state_snapshot.cpp#L492-L578), [graduated refusals](../../test/snapshot/test_state_snapshot.cpp#L904-L953), [quality-array refusal](../../test/snapshot/test_state_snapshot.cpp#L2929-L2958), [independent review](../../test/snapshot/test_quality_snapshot_review.cpp#L223-L242).

## Source checks and inventory tiers

`SOURCE-SWMM-GUARD-PREDICATE-CLOSURE` checks rank-zero whole-model guards against the global node-count predicate, prohibits MPI and coupling-object method calls inside local-count blocks, requires those blocks to be walkable, and conversely requires SWMM-indexed host/device vectors to be enclosed by local-count guards. Nonempty-population checks and a scan for indexed accesses in other headers protect the check's scope.

`SOURCE-SWMM-RETURN-CODES` lexically checks `swmm_open`, `swmm_start`, and `swmm_step` calls in `triton.h` and `swmm_triton.h` for captured return values after blanking comments/strings. Synthetic capturing/discarding controls and a population floor guard against an empty scan. This does not prove arbitrary semantic error handling; it detects discarded call results in its declared source population.

Inventory registration separates fast Criterion-P and guard-closure checks from slow regeneration and closure-mode mutation checks. `SLOW-SNAPSHOT-INVENTORY-REGENERATION` and `SLOW-SNAPSHOT-INVENTORY-CLOSURE-MODES` carry the `slow` label. Regeneration distinguishes source drift from unresolved triage; see [snapshot inventory](snapshot-inventory.md).

Focused commands from a configured build directory include `./triton_ctest.sh -LE slow`, `./triton_ctest.sh -L slow`, `./triton_ctest.sh -R '^UNIT-QUALITY-RESUME$'`, and `./triton_ctest.sh -R '^SOURCE-SWMM-'`. These are documented entrypoints, not commands executed here.

Evidence: [guard assertions](../../test/test_swmm_guard_predicate_closure.py#L193-L390), [return-code predicate and controls](../../test/test_swmm_return_codes_source.py#L64-L119), [inventory registration](../../test/inventory/CMakeLists.txt).

The substep and booking review scripts are standalone, not CTest entries:

- `python3 test/substep_source_check.py .` checks source predicates for the routing guard and legacy off path, step division and final clock landing, capture guards, and file-format selection. It first checks that deliberately broken source text trips the predicates. No build is required.
- `python3 test/review_1a1_substep.py` and `python3 test/review_1b1_booking.py` build small SWMM-only drivers with GCC and use Git for the baseline engine. They exercise exchanges, reporting, and deliberately changed engine builds without MPI, Kokkos, or a TRITON executable. The booking reviewer also feeds synthetic outputs to the N17 comparator; those checks distinguish an allowed change in printed Continuity Error from missing fields, incorrect booking, and altered node output.

With `BUILD_TESTS=ON` and `TRITON_ENABLE_SWMM`, the test tree also builds `openloop_driver`. That target links `swmm5` and `m`, not the TRITON host, MPI, or Kokkos. The F3 and F5 open-loop reviews are not CTest entries: run `python3 test/test_review_f3_openloop.py` for the recorded series and input-isolation oracle, and `python3 test/test_review_f5_openloop_capture.py` for step and node-volume capture parity and rejection controls. They build against the fork's SWMM library using `cc` and CMake and use synthetic recorder harnesses, not outputs from a coupled TRITON run. See [SWMM open-loop and calibration](swmm-open-loop-and-calibration.md).

- `python3 test/test_review_f5_node_volume_sidecar.py` requires open-loop output and compares the number of nonblank lines in `swmm_node_volume.nodes` with the fourth 32-bit field (item count) in the binary header. Missing and short lists are rejection controls; a matching list is a positive control. The predicate alone reports no defect if the binary is absent, so both output-bearing test legs separately require it. Set `TRITON_CAPTURE_DIR` to an existing capture directory from a real coupled run with `swmm_diag_node_volume=1`; the script checks that artifact without launching TRITON. When unset, the coupled-output leg is skipped even if the script prints an overall pass. This check does not verify the identities or ordering of the names. [Predicate and test legs](../../test/test_review_f5_node_volume_sidecar.py#L36-L91).
- `HHEMT_COMPILE_VENUE=toolchain python3 test/test_review_f6_exchange_hold.py` uses `g++`, `cc`, CMake, Git, and tar, but no MPI, Kokkos, or TRITON host build. It runs the extracted exchange kernel in a small harness, checks the file layout and startup predicates from source, and builds the open-loop driver to check receipt hashes and refusal for both untracked and tracked changes. Those source and harness checks do not replace the coupled CTest run.

### Focused engine and open-loop reviews

These standalone reviews build SWMM and/or the open-loop driver without the MPI/Kokkos TRITON host. They do not establish coupled rank participation, restart ordering, or capture continuity across a TRITON checkpoint. Follow the scripts' Rivanna execution guidance for acceptance evidence.

| Review | Choose it to check |
|---|---|
| [M1 node trace](../../test/test_review_m1_node_trace.py#L750-L870) | `DNT1` layout against engine getters, routing and substep clocks, clamp flags, trace-to-volume sums, and trace on/off neutrality. |
| [M2 volume and conduit attribution](../../test/test_review_m2_volume_v2.py#L20-L59) | `DNV2` term identities, stock-ponding spill, and `DCA1` conduit-end attribution (including barrels and substeps); checks start/end continuity between adjacent open-loop intervals, not a coupled restart. |
| [M4 hydraulic switches](../../test/test_review_m4_switches.py#L384-L471) | Each switch's last-trial trace relation and all-off comparisons against no setters and the preceding build. |
| [M5/M6 open-loop arms](../../test/test_review_m5_m6_openloop.py#L20-L47) | `DEA1` applied exchange, window-local ordering with directional volumes preserved, equal subdivision, and unchanged driven stage series. |
| [M7 repair switches](../../test/test_review_m7_repair_switches.py) | Hand-derived ponded-depth, convergence, relaxation, and crown-band checks; filled and emptying chain controls; open-loop `DNV3` aggregation, `DNV2` compatibility, and flag refusals. |
| [Volume-exact node and conduit review](../../test/test_node_volume_exact.py) | With both SLOT keys enabled, checks closed-chain storage balance (including an above-rim arm), a critical hanging outlet, `DNV4` interval balance and carry, and `DCM1` momentum residuals against a trace reconstruction and planted minor loss. The closed-chain off control must miss the balance limit. |

The volume-exact split run stops open-loop SWMM at 600 s, resumes from its snapshot, and compares nonempty post-split node-volume (`DNV4`), node-trace and conduit-momentum (`DCM1`) records byte for byte and reports without wall-clock lines. A separate [review](../../test/test_review_node_volume_exact.py) checks engine-unit handoff, interval balance over the rim and at a critical end, and that the resumed volume output closes the same post-split print windows. These are engine/driver oracles, not MPI coupled restart or capture tests.

Run `python3 test/test_review_m7_repair_switches.py` on Rivanna. It needs `cc`, CMake, Git, and tar to build SWMM and the open-loop driver at the current and preceding revisions (`4166fd0d` by default, overridable with `M7_PREVIOUS_REV`). The one-node fixture uses a short, nearly frictionless full pipe to a fixed-stage outfall so the hydraulic gain is calculable independently. The five-junction ponded chain reports filled and emptying results for implicit modes 1 and 2; the filled mode-2 arm must read `NOT QUALIFIED`. A separate below-rim start requires mode 1 to match the area-law-only run in last-trial node depth and branch until the first flooded or above-rim step.

The open-loop arm checks the `DNV3` record stride, per-window maximum agreement gap, and summed over-tolerance counts against engine getters. It checks that leaving the ponding switches off retains `DNV2`, including a crown-only run, and compares the all-new-switches-off `.out` and binary captures byte for byte with the preceding revision. Bad flag values and incompatible combinations must be refused by the driver. This does not exercise the coupled configuration, capture writer, or MPI refusal path; those require the actual host.

Run `python3 test/test_neutrality_print_steps.py` separately to test the [N20 part 2 comparator](diagnostics-neutrality.md#n20-ponding-full-pipe-and-shared-print-steps) without building a solver. It generates paired `dt_limiter.bin` streams and checks exit status and individual verdicts and counts for accepted and rejected cases, including tolerance boundaries, incomplete tails, and a non-vacuous switch-off case. Neither this script nor M7 is a CTest entry or an arm of N20; N20 uses coupled solver output.

## Standalone coupled-resume suite

`test/coupled_resume_suite.sh <path-to-triton.exe> [suite-dir]` is not registered in CTest. It copies the checked-in `test/coupled_case/` (DEM, initial depth, inflows and exterior boundary, SWMM model and `swmm/dats/` input), creates the executable symlink under each case's `build/`, and derives checkpoint numbers from the run duration and print interval. The same fixture is used by the [diagnostics neutrality suite](diagnostics-neutrality.md).

MPI legs use `mpirun --allow-run-as-root --oversubscribe`, not CMake's `RUN_COMMAND`; resumes use the checkpoint producer's rank count. The script also uses `timeout`, Python, file-copy/diff tools, and `ldd`/`gomp` detection for its optional OpenMP leg.

| Leg | What is checked |
|---|---|
| A–C | Serial SEQ first, quarter-run and last checkpoints, snapshot and forced replay, chained resumes and keep-two retention collision; eight-rank SEQ and PAR snapshot resumes; optional one-rank OpenMP resume. |
| D–F | Sixteen-rank completion and a nonempty report, **not** a resume; missing `swmm/dats/` must produce nonzero exit, `swmm_open` error 361, and a nonempty report; missing/V1 replay logs and truncated snapshots are checked by diagnostic text. |
| G | Exact 17-column `performance.txt` header; SWMM residual and timer nesting, rank-zero positive solve time, zero `DIAG` with captures off, and per-rank accounting at printed precision. The accounting identity is a format check, not proof of timer attribution. |
| H | Captures-on quarter-run snapshot and forced replay at one rank; snapshot at eight ranks. In addition to comparing hydraulics, the oracle requires all ten clean capture artifacts and byte-compares them to the resumed files. |
| I | Single-rank run on the substep variant with `swmm_substep=1` and step capture enabled. Quarter-run resumes must announce snapshot and forced replay respectively and match the clean hydraulics and `swmm_step_diag.bin` bytes (DSP2). On each route, resuming that checkpoint with `swmm_substep=0` must exit nonzero, log `coupling_flags_mismatch`, and not reach `Simulation ends`. |

The comparator requires `Simulation ends` in the resume log before reading the recursive `bin/` raster tree, exchange replay side-file, and SWMM `.out`. This blocks the simplest copied-tree false pass after startup failure. Unlike the quality test, it does not delete cloned report/node outputs or assert that the binary was rewritten.

Evidence: [fixture and comparators](../../test/coupled_resume_suite.sh#L51-L137), [checkpoint matrix](../../test/coupled_resume_suite.sh#L142-L226), [completion, refusal and timers](../../test/coupled_resume_suite.sh#L228-L370), [capture parity](../../test/coupled_resume_suite.sh#L372-L394), [substep parity and mismatch controls](../../test/coupled_resume_suite.sh#L401-L434).

`test/test_t1_capture_consistency.py SRC EXE NP full|quick` is another standalone entrypoint, called by neutrality case N2. It cross-checks timestamps, aggregate/per-node sums, non-convergence counts, link-flow units and exchange-side-file counts rather than relying on clean/resumed byte equality alone. Full mode adds capture-off, snapshot and replay comparisons plus recovery from partial records. Restart parity asks whether resumed output matches uninterrupted output with the same configuration; neutrality asks whether enabling capture changes the hydraulics.

## Verification status and neighbors

No solver build, CTest run, or standalone suite was executed while authoring this page. Excluded reference data and `*.out` artifacts were not opened. Page submission validates documentation structure and Claims, not the physics or runtime suites.

- [Quickstart](../quickstart.md)
- [Build and backends](../operations/build-and-backends.md)
- [SWMM coupling](../integrations/swmm-coupling.md)
- [Checkpoint and resume](../workflows/checkpoint-and-resume.md)
- [SWMM state snapshots](../architecture/swmm-state-snapshots.md)
- [Snapshot inventory](snapshot-inventory.md)
