---
type: verification guide
title: SWMM open-loop verification and stock calibration
description: Use fixed exchange and stage histories to isolate changes on the fork's SWMM side, validate the node-volume diagnostics, and qualify a separate stock calibration engine.
tags: [testing, swmm, open-loop, calibration, diagnostics]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T06:14:01.826Z
sources:
  - id: openwiki-source-058de92abed64f71f18b7b08
    resource: repo://test/exchange_hold_capture_suite.sh
  - id: openwiki-source-8abeb234843fc26ccaf10aa6
    resource: repo://test/openloop/build_openloop.sh
  - id: openwiki-source-1adc494107ee6d8144c823dd
    resource: repo://test/openloop/CMakeLists.txt
  - id: openwiki-source-74660e0531d6a7e9a3a972d3
    resource: repo://test/openloop/openloop_driver.c
  - id: openwiki-source-2cf77ecd8fadace96db3f743
    resource: repo://test/stock_capture/CMakeLists.txt
  - id: openwiki-source-2ff5c82977367a514db8da9b
    resource: repo://test/stock_capture/README.md
  - id: openwiki-source-1a96a0f8d6f29ed85c23ad2d
    resource: repo://test/test_review_f1_node_volume.py
  - id: openwiki-source-f7ab6cb71d4d132453b63fe8
    resource: repo://test/test_review_f2_stock_ponding.py
  - id: openwiki-source-b77c4c1d9caf3490a270d766
    resource: repo://test/test_review_f3_openloop.py
  - id: openwiki-source-67f9825d5537f26d6d6a0b98
    resource: repo://test/test_review_f4_stock_capture.py
  - id: openwiki-source-8b647cf483ffaf98ad58033c
    resource: repo://test/test_review_f5_node_volume_sidecar.py
  - id: openwiki-source-7854ec20a28418076ba4d440
    resource: repo://test/test_review_f5_openloop_capture.py
  - id: openwiki-source-515a55153a80fb0cc7210f0e
    resource: repo://test/test_review_f6_exchange_hold.py
generated: { by: "omp", at: "2026-12-16T06:14:01.826Z" }
---

# SWMM open-loop verification and stock calibration

## Choose the experiment

- **What changes in SWMM if one input changes?** Run `openloop_driver` on the same recorded exchange and stage files in each arm. It links the fork's `swmm5` directly, with no TRITON host, Kokkos, or MPI. It starts a model and applies an imposed history; there is no surface feedback. This is not [checkpoint replay](../workflows/checkpoint-and-resume.md), which rebuilds state for continuation and checks the exchange header's coupling flags for compatibility.
- **Does the node-volume capture measure the intended quantities?** Run `python3 test/test_review_f1_node_volume.py` on the fork. Its independent identities check the capture on a small model, not a universal closure tolerance.
- **Can the same capture be used to measure a stock-engine tolerance?** Build the pristine and instrumented stock pair in `test/stock_capture/` and use `test_review_f4_stock_capture.py` to check instrumentation neutrality. The fork's `swmm_stock_ponding` switch changes one hydraulic rule; it does not make the fork a stock calibration engine.

## Build the fork-linked driver and record provenance

From a clean checkout with the vendored SWMM sources populated, run `bash test/openloop/build_openloop.sh /abs/path/to/build`. Keep the output outside the checkout or Git-ignored. The script needs CMake, Git, an OpenMP-capable C compiler, and the shell utilities `nproc` and `sha256sum`; it does not need MPI or a TRITON host build. It builds the fork's SWMM in Release mode under `OUT_DIR/swmm_build` and links `OUT_DIR/openloop_driver` against that build. This is the standalone fork build, not the paired stock build below.

The script removes an old `OUT_DIR/openloop_build_receipt.json` before checking the tree. It refuses tracked or untracked non-ignored changes, and withholds the receipt if the tree becomes dirty or HEAD changes during the build. On success, the receipt records `commit`, `driver_sha256`, and `libswmm5_sha256`. These identify the build inputs and binary artifacts, not the inputs or result of a subsequent driver run.

## Fix the exchange and stage history

Run `openloop_driver` from the standalone build above or the SWMM-enabled test build with `--inp`, `--replay`, `--rpt`, `--out` and `--log`. The exchange input is V2 or V3: each record supplies a duration in seconds and one flow rate in model flow units per coupling slot. The driver widens float32 inputs and also accepts float64. By default the slots must match all non-outfall nodes in SWMM index order; for a subset, pass `--coupled-nodes` in the recorded slot order. For driven outfalls, pass both `--stage` (`outfall_stage.bin`, DOS1) and `--stage-nodes` (`outfall_stage.nodes`). Stage records pair with exchange records by order and must agree on duration within the input-width tolerance. The driver reapplies the recorded stage on every call, converting metres to feet for US models. A head read back after the solve can exceed the imposed stage during critical discharge.

| Arm | Difference from `recorded` |
|---|---|
| `recorded` | None: one engine call per record at its recorded duration. |
| `substep4` | Four engine calls at `dt/4`; each receives the same flow rate and stage. The integrated exchange stays `q × dt`, not `4 × q × dt`. |
| `ponding` | Use stock ponding eligibility (`AllowPonding` and positive ponded area) instead of the fork's forced ponding eligibility. |
| `zeroexch` | Apply zero flow in every exchange slot. |

All arms preserve the V3 sub-step bit as an engine setting; `substep4` changes the driver's number of calls, not that bit. Keep other inputs such as `--book-surface-flood` fixed across an arm comparison. The TSV logs record durations and call counts (`R`), integrated exchange by slot (`E`), stages set and heads read back (`T`), and engine clock in seconds (`C`). The F3 review uses a synthetic recorder for plain and driven fixtures: the recorded arm must reproduce each reference report after wall-clock lines are removed. It also checks that the four-call arm lands on the recorded arm's clock at each record boundary and uses a constant-flow control to reject overcounting. This is not a comparison with a history captured from an actual TRITON host run.

## Interpret the captures

The driver writes four files beside `--out`: `swmm_step_diag.bin`, `swmm_node_diag.nodes`, `swmm_node_volume.bin`, `swmm_node_volume.nodes`. Both sidecars list non-outfall nodes in SWMM index order. The step capture writes one record per exchange record (DSP1, or DSP2 if the V3 sub-step flag is on or the arm is `substep4`). Four calls still produce one record; trials and path-3 volumes sum, non-converged node ordinals form a union, and link storage is sampled from the last call. The time stamp is the stage record's end time when present and cumulative exchange duration otherwise.

The DNV1 node-volume stream sums five volume terms (ft³) and three branch counts per node. `--print-interval` determines when the interval closes; without it each exchange record closes its own interval. An interval with pending steps is written once at end of input. `python3 test/test_review_f5_openloop_capture.py` compares against independent encoders and readers fed by a synthetic engine harness, resolves ordinals through each stream's own sidecar, and checks that shifted intervals, moved ordinals, and swapped names fail. It does not run the coupled host.

`python3 test/test_review_f5_node_volume_sidecar.py` separately checks that the nonblank names in `swmm_node_volume.nodes` match the binary header's item count; missing and short lists are negative controls. By default the output under test is the open-loop driver's. To check the coupled writer, point `TRITON_CAPTURE_DIR` at the directory containing `swmm_node_volume.bin` from a coupled run with `swmm_diag_node_volume=1`; without that variable the coupled leg is skipped.

An open-loop arm consumes fixed exchange and stage histories. It does not measure the TRITON cell depth used to produce them, a shared-cell limiter, or the surface effect of driven backflow. For those, use a clean coupled run with `swmm_diag_exchange_hold=1` and the [focused hold-capture oracle](diagnostics-neutrality.md#pre-exchange-depth-capture-focused-local-check).

## Check identities before calibrating closure

F1 compares each node and interval with independent engine reads at `1e-9` relative or `1e-12` ft³ absolute tolerance for volume identities. It checks `dvol = V_end − V_start`, `dV − dvol = −path3`, link storage `dlink = Δdepth × 50 ft²` for the fixture's single conduit, and gross inflow `vin = NODE_INFLOW × dt`. It also checks nonnegative gross outflow and exactly one normal, surcharged, or flooded branch per step, requiring all three branches at both nodes to prevent a vacuous pass. The capture-on and capture-off fork outputs are compared with the pre-capture fork, and off-state getters must report no data. The local closure residual `dV − dvol − dlink` is **measured**, not graded by those identity tolerances.

`python3 test/test_review_f2_stock_ponding.py` separately checks the ponding switch: an unponded fixture node rises above its rim under the fork default, clamps at the rim and overflows under the stock rule, and gives bit-identical depth and overflow for explicit off versus unset. Its `runswmm --lengthening-report` review checks a separate diagnostic for conduit lengthening without running the simulation.

## Pair the stock calibration builds

`cmake -S test/stock_capture -B <build>` and `cmake --build <build>` build two copies of EPA SWMM 5.2.4 at `7952ca837988b1c32f791812eccc9fd64547e093` by default, using the same compiler, flags and Release configuration. `SWMM524_GIT_URL` can point at a local clone. `swmm524_unpatched` is the pristine control; `swmm524_capture` applies the record-only patch to four solver files. Its node-volume getter contract matches the fork's, but it does not add fork sub-stepping or force ponding.

The F4 oracle checks version `52004`, the paired build inputs and changed-file scope, then compares patched and pristine `.out` and `.rpt` through the library and `runswmm`; it strips analysis begin/end and elapsed-time lines from reports. It checks the API with capture on and off and uses deliberate output corruption to challenge the comparator. Both the unmodified fixture and a ponding-enabled variant are identity arms. The capture identity oracle uses the ponding variant so all branches can be exercised under stock rules.

`python3 test/test_review_f4_stock_capture.py --fixture-only` can pass the repository fixtures without exercising the external cases. For the full comparison, set `F4_SWMM_ONLY_INPUTS="dorian=/abs/dorian.inp,nov2009=/abs/nov2009.inp"`; without those inputs, the default run reports `INCOMPLETE` and exits 3. A fixture pass neither establishes parity on those inputs nor produces a calibrated node-volume tolerance.

Related: [SWMM coupling](../integrations/swmm-coupling.md), [diagnostics neutrality](diagnostics-neutrality.md), [regression and resume](regression-and-resume.md), [outputs and diagnostics](../workflows/outputs-and-diagnostics.md).
