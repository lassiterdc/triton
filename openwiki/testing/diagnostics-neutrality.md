---
type: testing workflow
title: Diagnostics neutrality and differential verification
description: Compare matched baseline and candidate builds for hydraulic neutrality, capture integrity, and timer attribution, then check hydraulic options against separate feature-specific oracles.
tags: [testing, diagnostics, neutrality, swmm, mpi]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-34648547d88511ebf4f3016d
    resource: repo://src/config_utils.h
  - id: openwiki-source-4b8e7dce368774e92d99ea30
    resource: repo://test/CMakeLists.txt
  - id: openwiki-source-96962a0a57da6539dc104ebc
    resource: repo://test/coupled_case_driven_outfall/swmm/hydraulics.inp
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
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
  - id: openwiki-source-ee76cd5b04a58226b5c21ad5
    resource: repo://test/test_review_1a2_driven_outfall.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# Diagnostics neutrality and differential verification

## Provision comparable runs

Run `HHEMT_COMPILE_VENUE=toolchain bash test/diagnostics_neutrality_suite.sh --baseline-sha <sha> --test-sha <sha>` on an authorized build machine. Without the opt-in the script exits 2 before creating the work directory or compiling. Supply the modules, Slurm allocation, and Open MPI launcher environment. Use a fresh `--work` directory: build directories can be reused by name if they already contain a marked executable. The script archives both commits, uses the candidate's case inputs and comparison tools, and copies one populated Kokkos tree into both builds. It verifies those copies by hash and records flags, builds, and executable hashes. Use `--kokkos-dir` if the checkout has no populated Kokkos tree. The default CPU flags enable OpenMP; `--cpu-cmake-flags-from` and `--cmake-flags-from` take flags from the first `cmake` line of the respective compile scripts. Baseline and candidate use the same backend flags unless a case deliberately varies them. Serial runs launch directly; multi-rank runs use `mpirun`. The default OpenMP pool size is one except where a case explicitly varies it.

`--cases` is a comma-separated filter on top-level dispatch (default N1–N23). Baseline coverage is attempted even with a filter. N4 is emitted by N1, not dispatched on its own, and N8 can run N1 to obtain its comparison input. Set the larger rank count with `--np-big` (default 8) and split the A100 matrix with `--n6-part small|big|all` to match the allocation. `--build-only` skips solver runs, and without GPU flags or with `--no-gpu`, N6 and the GPU arm of N9 are `SKIP`, not `PASS`.

The summary counts rows in `results.txt` by status; its final exit is 1 if any row is `FAIL`, `ERROR`, or `BLIND`, and 0 otherwise. Zero exit is not proof that skipped arms ran. A must-fail comparison passes only on exit 1; unexpected success is `BLIND`. N9's direct comparison of `-O3` and default C builds records differences as `REPORT` rather than gating on byte equality. Use `build_record.txt` and `logs/` to interpret results.

## Read the oracles separately

- **Hydraulic neutrality:** N1 compares capture-off CPU runs against the baseline; N2 and N3 enable SWMM and surface captures respectively; N6 and N7 exercise backend and threading variants. `neutrality_compare.py compare` requires matching, nonempty sets of `H`, `QX`, `QY`, and `MH` raster filenames and identical file bytes. Coupled comparisons also check the exchange replay file, SWMM `.out`, and the extracted `.rpt` Flow Routing Continuity block, not the entire report. Requested capture files are compared separately. N8 flips a bit in a copied raster and requires rejection, with an unchanged control.
- **Non-vacuity:** the fixed-case coverage arm looks for non-convergence, flooding, a wetted type-1 exterior boundary, nonzero east/north edge flow, and nonzero initial storage. Capture checks reject unexpected or missing files, malformed headers or partial records, and inconsistent counts. They reconcile T1a with the step/node and link streams when enabled and with exchange-side-file records when available. Surface checks include CSV shape and the edge-flux end stamp when requested; the fixed-step limiter stream is expected to contain only its header. N3 independently derives first-interval storage change from depth grids and tests initial seeding and the final partial balance interval.
- **Restart integrity:** N5 compares captures as well as hydraulics against a clean run, verifies the logged snapshot and replay routes, and tests interrupted writes. The kill helper requires an isolated, live process group and waits for the selected checkpoint or capture marker. The flush-before-config case resumes at the most recent published config, not at the uncommitted capture tail. Related arms exercise surface-only captures when coupling is disabled or compiled out; N11 checks that surface capture placement is not inadvertently gated by SWMM.
- **Timer attribution:** compare each candidate rank and timer with capture-off repeats. The tolerance is the largest of the off-run spread, absolute floor, and configured relative floor; only positive MPI drift gets an additional allowance, equal to the largest rank's `DIAG` minus the rank's own `DIAG`. Positive `DIAG` can also be required on specified ranks. N6's skew control tests for time incorrectly charged to `DIAG` before the timestep minimum, and N10's injected busy wait must land in `DIAG`, not `Compute`. The resume suite's section G separately checks the performance schema, SWMM timer nesting, and a per-rank sum against `Simulation`. That sum is a file-integrity check, not attribution evidence: `Other` is the residual.

The capture-off band rows in N2, N3, N6, N7, and N10 are read only when `--work` is on `tmpfs` or `ramfs` (for example, `/dev/shm`) and Slurm reports `OverSubscribe=NO` for the active job (`sbatch --exclusive`). Otherwise those rows are `SKIP` with a reason, repeated in the summary. When a skipped timer row requested positive `DIAG`, a separate `/diag` row still checks column presence and positive `DIAG` on the requested ranks. Other checks are not suppressed by this timer venue rule.

## Options that intentionally change hydraulics

- **N12 — coupling interval:** tests that an unset interval and the default are equivalent, then chooses an interval that leaves pending work at a checkpoint. It checks clean/resumed equality, capture-to-exchange record counts and end-of-run draining after the last print. Builds without the required drains serve as negative controls.
- **N13 — per-node manhole parameters:** a table reproducing the global constants must be neutral and survive snapshot resume. Changing only one node's diameter or loss must change hydraulics, and the first differing exchange record must isolate that node's column. Another node and a synthetic two-column change test the detector. Invalid tables must refuse before stepping, with file and line context where applicable.
- **N14 — driven outfalls:** uses a separate case with below- and above-invert cells on non-root ranks. Listed outfalls must differ from the inactive case; the oracle reconstructs stage from the depth grid and applied backflow at print instants, checks mass-balance residuals and SWMM report totals, and refuses a fixture with no positive wet backflow even when reconstructed stages agree. Invalid outfalls must stop before stepping with the specific diagnostic and without leaving active ranks. Test-only builds include ignored selection, wrong-cell stage, and booked backflow without removing the corresponding surface depth.
- **N15 — DEM-rim exemptions:** with DEM rims enabled, select a node whose DEM and SWMM rims differ and observe that only its column differs at the first exchange divergence. The below-invert variant must be refused without the exemption before a successful exempted run can count as evidence. Test-only builds that ignore the list or exempt all nodes challenge the must-differ and per-node log checks.

For N13–N15, cross-rank-count byte comparisons of the changed hydraulics are interpreted only if the unchanged control agrees across those rank counts. A control that disagrees produces a `REPORT`, not proof about ownership; the same-rank and feature-specific oracles still apply.

## Sub-stepping and surface-flood booking

- **N16 — SWMM sub-stepping:** The CPU single-rank arms use the fixed coupled case with `test/coupled_case_substep/swmm/hydraulics.inp` overlaid (`ROUTING_STEP 0.25`, `VARIABLE_STEP 0.75`), so SWMM can need more than one routing step per TRITON step. The disabled arm must match the baseline byte for byte under the coupled comparator. With `swmm_substep=1`, the oracle instead requires an SWM3 exchange header with flags 1, complete DSP2 records with at least one multi-substep record, and a SWMM clock within tolerance of every TRITON step stamp. The positive `.out` period count must stay unchanged; the report's Average Time Step must be below the mean TRITON step. The comparator must reject a no-op setter and a loop that advances by the full SWMM step limit on each substep.
- **N17 — surface-flood booking:** Runs on/off pairs on one CPU rank: the base case with sub-stepping off and the N16 variant with it on. For each pair, `H`, `QX`, `QY`, `MH`, the exchange file, and SWMM `.out` timestamps and node/link series must be byte-identical. The report's Continuity Error must parse in both arms but need not match. The on-arm Flooding Loss must agree at printed precision with both the summed negative exchange volume ($\sum_{q<0}-q\,dt$) and the Node Flooding Summary total for J1 and J3. The oracle rejects insufficient exchange volume or an off arm already accounting for the exchange. The base-case negative control books the exchange as External Outflow instead and must fail.

## Driven-outfall exchange and continuity bounds

- **N18 — driven outfalls with sub-stepping:** On one CPU rank, drive O1 and O2 with the outfall variant (`ROUTING_STEP 0.25`, `VARIABLE_STEP 0.75`). For each outfall, `driven-check` compares the signed link volumes summed from `swmm_substep_diag.bin` with the signed **requested** exchange $\sum q_\mathrm{out}\,dt$ from `outfall_stage.bin`. It reports the difference between requested and applied backflow as a cap deficit, not a failure: available surface water can limit what TRITON applies. The oracle requires more sub-step records than exchange records and at least one outfall with 0.1 m³ of gross link volume so a vacuous run cannot pass.
- **N18 — cross-stream agreement and controls:** With `swmm_diag_substep_nodes=ALL`, the run-wide net path-3 sum in ft³ must agree across the sub-step capture, `swmm_step_diag.bin`, and `swmm_substep_node_p3.bin`. The exchange and path-3 comparisons use a `1e-9` relative tolerance with a `1e-12` gross-volume allowance for cancellation. Turning off sub-step capture while keeping sub-stepping on must leave the coupled hydraulic outputs byte-identical. A mutant using only the final sub-step's link rate must fail the exchange oracle; enabling sub-step capture without sub-stepping must be refused at startup.
- **N18 and N19 — paired continuity:** Both checks parse the printed Flow Routing Continuity Error and require $|\mathrm{err}_{on}|\le\max(0.5,2|\mathrm{err}_{off}|)$ in percent. Missing or unparseable values fail. N19 applies the same bound to the N16 variant without driven outfalls, so the bound is tested independently of that exchange. These fixtures and synthetic comparator rejection tests do not validate cluster inputs: surcharge and ponding on larger models can exercise residuals the small fixtures do not.

## N20: ponding, full-pipe, and shared print steps

N20 is in the default matrix; use `--cases N20` to select it alone, or add `N8` to exercise the byte comparator's corrupted-raster control. `results.txt` lists individual arms and `N20/part1` through `N20/part4`. A part passes only with all its expected arms passing; build-only marks parts `SKIP`, and failed CPU builds mark them `ERROR`. Comparison arms classify exit 0 as `PASS`, 1 as `FAIL`, and other exits as `ERROR`.

| Part | What it checks |
| --- | --- |
| 1 — switches off | Four CPU comparisons against the baseline: one rank and `--np-big`, each with captures off and with SWMM step and surface diagnostics, node volume, conduit attribution, and node tracing for J1 and J3 enabled. The capture-on arms explicitly include `swmm_node_volume.bin` in the byte comparison. |
| 2 — shared print steps | Two same-revision CPU off/on pairs, one rank and `--np-big`, both with `diag_dt_limiter=1`. `test_print_step_shared=1` splits the remainder into equal steps when it lies between one and two proposed adaptive steps. The oracle checks the step sequence, not hydraulic byte equality. |
| 3 — hydraulic effects | Three one-rank CPU comparisons use a copy of the fixture with `MAX_TRIALS 8`. Under-relaxed and implicit ponded depth each must differ from `swmm_test_ponded_state_consistent=1` alone. Removing old surface area from the surcharge denominator just above the crown must differ from the plain run. The comparator must identify a first differing byte; identical outputs or a failed comparison without that evidence do not pass. |
| 4 — refusals | Eight `--np-big` runs reject out-of-range values for the four switches, either ponding switch without the consistent ponded-state law, both ponding switches together, and shared steps with fixed timesteps. Refusal requires nonzero exit before stepping, the expected diagnostic, no depth rasters, and no rank left running. Implicit mode 2 is valid for testing and keeps the engine's own convergence test; part 3 uses mode 1. |

`neutrality_compare.py print-steps` reads whole `dt_limiter.bin` records and groups them at end times within $10^{-6}$ s of a print instant. It counts but excludes the incomplete tail. Three criteria must all hold:

1. With the switch on, at least one complete interval has two or more steps, and none ends with a step shorter than its predecessor by more than $10^{-9}$ s.
2. With the switch on, at least one interval ends with two steps equal within $10^{-9}$ s, both more than $10^{-6}$ s shorter than the preceding step.
3. With the switch off, at least one interval ends with a step shorter than its predecessor by more than $10^{-9}$ s. Without this control the fixture has not demonstrated the problem the switch addresses.

The comparator exits 1 if a criterion fails and 2 for missing or malformed input or no complete interval in either run. `test/test_neutrality_print_steps.py` exercises the tolerances, single-step intervals, and incomplete tails with synthetic records; it is not a coupled solver run.

## N21–N23: coupling-switch neutrality

- **N21 — `swmm_node_area_mean`:** At one CPU rank and `--np-big`, use the fixed case with `MAX_TRIALS 8` and node tracing for J1–J4. Compare the absent-key run to the baseline, then explicit zero to the absent-key run, requiring byte equality of hydraulics and `swmm_node_trace.bin`. Setting 1 must change both hydraulics and trace bytes; 2 must be refused before stepping.
- **N22 — `swmm_exchange_end_of_step`:** At both CPU rank counts compare each candidate arm (absent, explicit zero, and both this key and `swmm_node_area_mean` zero) to the baseline for hydraulic and restart equality. Separate startup arms refuse value 2 and refuse value 1 with interval 2, lag 1, SWMM sub-stepping, or checkpoint start. N22 does not assert the hydraulic result of a valid value-1 run.
- **N23 — volume-exact storage, full-area flow, and momentum capture:** On the fixed CPU case at one rank and `--np-big`, compare the three keys `swmm_node_volume_exact`, `swmm_slot_full_area_flow`, and `swmm_diag_conduit_momentum` absent and all explicitly zero against a baseline at the same rank count. Each arm separately compares hydraulic outputs and restart files. The hydraulic comparison covers matching nonempty H/QX/QY/MH raster sets, exchange replay and SWMM `.out` bytes, and the extracted Flow Routing Continuity lines. It does not compare the full report, momentum capture, timings, or the entire output tree.

**Restart comparison (N22 and N23).** The shared helper matches nonempty sorted lists of `config_*.cfg` and `*.snapshot` files directly under `cfg` and `swmm`. It compares snapshots byte for byte; for `cfg` files it strips exact `key=0` lines for `swmm_exchange_end_of_step`, `swmm_node_area_mean`, and the three N23 keys from both sides. This checks normalized configuration equality, not raw cfg equality. The nonempty-list check does not by itself require a file from each class, and these arms compare produced artifacts without actually restarting.

**N23 startup refusals.** At `--np-big`, reject value 2 for each key, volume-exact mode with stock ponding, ponded-state consistency, or store-drop booking, and each hydraulic switch enabled on the fixed EXTRAN model. The relaxed and implicit conflict arms also turn on ponded-state consistency; they require a volume-exact incompatibility message, not proof that the message names the individual repair. A passing refusal must exit nonzero without timing out, show the expected message, and leave no `Simulation starts` marker, depth rasters, or running ranks.

N23 does not show that enabled SLOT hydraulics conserve water or that the momentum capture is accurate. The standalone [volume-exact qualification](../../test/test_node_volume_exact.py#L7-L25) supplies separate closed-chain, hanging-outlet, momentum-reconstruction, and split-run oracles; it does not test a coupled TRITON run.

Sources: [N22 arms](../../test/diagnostics_neutrality_suite.sh#L1772-L1809), [restart comparator](../../test/diagnostics_neutrality_suite.sh#L1810-L1832), [N23 arms](../../test/diagnostics_neutrality_suite.sh#L1837-L1877), [refusal oracle](../../test/diagnostics_neutrality_suite.sh#L1201-L1227), [hydraulic comparator](../../test/neutrality_compare.py#L121-L171).

## Pre-exchange depth capture: focused local check

`EXCHANGE-HOLD-CAPTURE` is a separate CTest route, not an N-series case. In a build configured with `BUILD_TESTS=ON` and `TRITON_ENABLE_SWMM=ON`, select it with `ctest --test-dir <build> -R '^EXCHANGE-HOLD-CAPTURE$' --output-on-failure`. It runs one executable on a generated fixture with still ponds, distinct node parameters, two nodes sharing a cell, and a driven outfall. The one-rank off/on pair checks absence/presence of `exchange_hold.bin` and byte equality of the raster tree, SWMM `.out`, exchange replay, and nonempty outfall-stage capture.

- **Record ordering and exchange law:** Check complete records, coupling-node-file order, and matching record counts and timesteps against exchange replay. First-record depths must match the seeded ponds within tolerance, with zero SWMM node depth. Recompute each lone node's exchange using its captured surface and SWMM depths and configured diameter and loss; require scale 1 and nonzero exchange in at least half the lone-node samples. For the shared cell, require the same pre-exchange depth for both nodes, recompute the common limiter and its effect on withdrawals, and require at least one step with scale below 1.
- **MPI ownership and driven backflow:** The two-rank layout places no coupling node on rank 0; its hold capture must still match the one-rank capture byte for byte. Reconstruct applied driven backflow from the captured outfall depth and requested exchange, compare it to `outfall_stage.bin`, and integrate it by print interval against the signed `outfall_backflow_m3` ledger. The fixture must actually remove water from the surface at the outfall.
- **Startup controls:** Capture must be refused with interval 2, lag 1, or resume from checkpoint 1. Each refusal needs a nonzero exit, a diagnostic naming `exchange_hold.bin` and the conflicting key, no hold file, and no completion marker. As a positive control, `swmm_diag_steps=1` without hold capture must complete at interval 2 without writing a hold file.

Related: [SWMM coupling](../integrations/swmm-coupling.md), [regression and resume](regression-and-resume.md), [checkpoint and resume](../workflows/checkpoint-and-resume.md), [outputs and diagnostics](../workflows/outputs-and-diagnostics.md).
