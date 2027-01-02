---
type: verification guide
title: SWMM open-loop verification and stock calibration
description: Use fixed exchange and stage histories to isolate changes on the fork's SWMM side, validate the node-volume diagnostics, and qualify a separate stock calibration engine.
tags: [testing, swmm, open-loop, calibration, diagnostics]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-4b8e7dce368774e92d99ea30
    resource: repo://test/CMakeLists.txt
  - id: openwiki-source-fc9e2efab2c1eee03bbe9fe5
    resource: repo://test/coupled_case_ponded_chain/swmm/hydraulics.inp
  - id: openwiki-source-058de92abed64f71f18b7b08
    resource: repo://test/exchange_hold_capture_suite.sh
  - id: openwiki-source-8abeb234843fc26ccaf10aa6
    resource: repo://test/openloop/build_openloop.sh
  - id: openwiki-source-1adc494107ee6d8144c823dd
    resource: repo://test/openloop/CMakeLists.txt
  - id: openwiki-source-bee413d4bdd6cfafff64c894
    resource: repo://test/openloop/compare_baseline.py
  - id: openwiki-source-74660e0531d6a7e9a3a972d3
    resource: repo://test/openloop/openloop_driver.c
  - id: openwiki-source-2cf77ecd8fadace96db3f743
    resource: repo://test/stock_capture/CMakeLists.txt
  - id: openwiki-source-2ff5c82977367a514db8da9b
    resource: repo://test/stock_capture/README.md
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
  - id: openwiki-source-a81b5da715651a08b32f849b
    resource: repo://test/test_review_area_mean_second.py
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
  - id: openwiki-source-00c169c56c46da8a747a8958
    resource: repo://test/test_review_m5_m6_openloop.py
  - id: openwiki-source-957ffda5c3fe8c8b497e2b14
    resource: repo://test/test_review_m7_repair_switches.py
  - id: openwiki-source-fad6b9d85b6055a9a4d1bdd0
    resource: repo://test/test_review_node_volume_exact.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# SWMM open-loop verification and stock calibration

## Choose the experiment

- **What changes in SWMM if one input changes?** Run `openloop_driver` on the same recorded exchange and stage files in each arm. It links the fork's `swmm5` directly, with no TRITON host, Kokkos, or MPI. It starts a model and applies an imposed history; there is no surface feedback. This is not [checkpoint replay](../workflows/checkpoint-and-resume.md), which rebuilds state for continuation and checks the exchange header's coupling flags for compatibility.
- **Does the node-volume capture measure the intended quantities?** Run `python3 test/test_review_f1_node_volume.py` on the fork. Its independent identities check the capture on a small model, not a universal closure tolerance.
- **Can the same capture be used to measure a stock-engine tolerance?** Build the pristine and instrumented stock pair in `test/stock_capture/` and use `test_review_f4_stock_capture.py` to check instrumentation neutrality. The fork's `swmm_stock_ponding` switch changes one hydraulic rule; it does not make the fork a stock calibration engine.

## Build the fork-linked driver and record provenance

From a clean checkout with the vendored SWMM sources populated, run `HHEMT_COMPILE_VENUE=toolchain bash test/openloop/build_openloop.sh /abs/path/to/build` on an authorized toolchain machine. Keep the output outside the checkout or Git-ignored. The script needs CMake, Git, an OpenMP-capable C compiler, and the shell utilities `nproc` and `sha256sum`; it does not need MPI or a TRITON host build. It builds the fork's SWMM in Release mode under `OUT_DIR/swmm_build` and links `OUT_DIR/openloop_driver` against that build. The `openloop_driver` target in the coupled CTest tree also links the fork but does not issue a receipt. Neither route builds the stock pair below.

The script removes an old `OUT_DIR/openloop_build_receipt.json` before checking the venue or the tree; absent or different venue opt-in exits 2 before compilation. It refuses tracked or untracked non-ignored changes, and withholds the receipt if the tree becomes dirty or HEAD changes during the build. On success, the receipt records `commit`, `driver_sha256`, and `libswmm5_sha256`. These identify the build inputs and binary artifacts, not the inputs or result of a subsequent driver run.

On the toolchain venue, `python3 test/openloop/compare_baseline.py --baseline <sha>` builds the two detached commits in clean clones: the requested baseline and current `HEAD`, not the working tree. It uses synthetic plain and driven histories for the four named arms, compares output file sets and bytes after removing report wall-clock lines, and requires a changed-byte `.out` control to be detected.

## Fix the exchange and stage history

Run `openloop_driver` from the standalone build above or the SWMM-enabled test build with `--inp`, `--replay`, `--rpt`, `--out` and `--log`. The exchange input is V2 or V3: each record supplies a duration in seconds and one engine flow rate (ft³/s regardless of `.inp` flow units) per coupling slot. The driver widens float32 inputs and also accepts float64. By default the slots must match all non-outfall nodes in SWMM index order; for a subset, pass `--coupled-nodes` in the recorded slot order. For driven outfalls, pass both `--stage` (`outfall_stage.bin`, DOS1) and `--stage-nodes` (`outfall_stage.nodes`). Stage records pair with exchange records by order and must agree on duration within the input-width tolerance. The driver reapplies the recorded stage on every call, converting metres to feet for US models. A head read back after the solve can exceed the imposed stage during critical discharge.

When supplied, the coupling list must be in strictly increasing SWMM node-index order.

After reading the exchange header, the driver opens and starts SWMM, registers the coupling slots, and applies the header's sub-step bit and command-line switches before the first exchange. Each call reapplies stage with `swmm_setValue` and passes prescribed rates and duration to `swmm_step`. Nonzero engine status fails the run. A call that reports the end without advancing is not folded into the captures; the TSV footer records the count of completed records and whether the engine ended first. The driver ends, reports, and closes the model after the loop.

| Arm | Difference from `recorded` |
|---|---|
| `recorded` | None: one engine call per record at its recorded duration. |
| `substep4` | Alias for `--substeps 4`: four calls at `dt/4` with the same flow rate and stage; integrated exchange remains `q × dt`. |
| `ponding` | Use stock ponding eligibility (`AllowPonding` and positive ponded area) instead of the fork's forced ponding eligibility. |
| `zeroexch` | Apply zero flow in every exchange slot. |

`--substeps N` splits each record into `N` equal calls, independent of the V3 sub-step bit passed to SWMM. A conflicting `--arm substep4 --substeps N` is refused. Keep other inputs such as `--book-surface-flood` fixed across arms. The TSV logs durations and call counts (`R`), integrated exchange by slot (`E`), stages set and heads read back (`T`), and engine clock in seconds (`C`). F3 checks report reproduction, clock landing, and exchange integration on synthetic plain and driven fixtures, not a captured TRITON run.

With a positive `--print-interval`, select at most one of `--exchange-circshift K`, `--exchange-reverse`, `--exchange-frontload`, or `--exchange-backload`. The driver permutes each slot independently within each print window, including the final partial one. Frontload moves positive (into-sewer) volumes first and backload moves them last, preserving order within each group. Durations and driven stages stay in their original positions. The driver moves `q × dt` and divides by the destination duration, retaining the original rate exactly when durations match. This preserves each window's into-sewer and to-surface totals up to rounding; a zero shift leaves rates unchanged. M5/M6 checks mixed durations and both signs, the final partial window, unchanged stages, refusal cases, and the equivalence of `N=1` to recorded and `N=4` to `substep4`.

The fork driver accepts `--test-ponded-relaxed` and `--test-crown-area-off` as 0 or 1, and `--test-ponded-implicit` as 0, 1, or 2. Relaxed and implicit modes are mutually exclusive and require `--test-ponded-state-consistent 1`. That law requires a positive `--manhole-diameter` in metres and is refused with `--arm ponding`; the driver assigns the resulting area to each coupling node. It validates and applies the switches before the first replay step.

`--node-area-mean` accepts 0 or 1 (default 0) and calls `swmm_setNodeAreaMean`. The open-loop review `test/test_review_area_mean_second.py` sweeps inflows in a two-trial SLOT fixture near the rim. It checks trace records that distinguish the mean of start and present-trial area from present area alone; a candidate next estimate above the rim is not a reason to switch to present area. It does not test the TRITON exchange kernel or coupled resume.

For SLOT experiments, `--node-volume-exact 1` selects all four volume-store components (mask 15); `--node-volume-parts N` selects a test-only bitmask from 0 to 15 instead. Do not combine a mask with the enabled full toggle. `--slot-full-area-flow 1` is separate. The driver applies `--test-slot-width R` before initializing the store components, which read the slot area, then applies the full-area flow switch. A positive `R < 1` substitutes a constant fraction of maximum pipe width above the crown cutoff; zero leaves the slot law unchanged. The component mask and width override have no TRITON cfg keys.

### Split an engine-only run at a print boundary

Pair `--save-snapshot F --stop-record N` to write engine state after N exchange records. For the second segment, use the same history, print interval and hydraulic options with `--load-snapshot F --skip-records N` and separate output paths. Choose N at a closed print window: the skip loop reads whole windows, advancing the input clock and capture print index without feeding the skipped records. A snapshot restores the engine, not an open capture interval, and the second segment writes its own records. The 600 s closed-chain oracle compares post-split DNV4, DNT1 and DCM1 bytes and normalized reports; it does not exercise MPI, surface state, or the host's checkpoint routes.

## Interpret the captures

The driver writes `swmm_step_diag.bin`, `swmm_node_diag.nodes`, `swmm_node_volume.bin`, and `swmm_node_volume.nodes` beside `--out`. Both sidecars list non-outfall nodes in SWMM index order. DSP1/DSP2 writes one record per exchange record even when split across calls; DSP2 is selected by the V3 sub-step bit or `N > 1`. Trials and path-3 volumes sum, non-converged node ordinals form a union, and link storage is sampled from the last call. The record stamp is the stage record's end time when present and cumulative exchange duration otherwise.

DNV2 sums eleven volume columns (ft³: five base quantities and six additional terms) and three branch-count columns per node. Either ponding repair selects DNV3; the crown-area switch alone leaves DNV2. DNV3 appends a float64 maximum agreement gap in ft³ and an int32 summed over-tolerance step count per node, increasing the record size from `8 + 100n` to `8 + 112n` bytes. The driver takes the maximum and sum respectively over advancing calls and resets both after each flush.

Any nonzero node-volume component mask selects DNV4 instead: it adds end-of-window carry (ft³) and maximum carry level (ft), making `8 + 116n` bytes per record. The first is the last sample; the second is a maximum over the window.

The first completed exchange record to reach the next print instant closes the interval; without `--print-interval` every completed record closes one. On close the driver flushes only if a step is pending, using the last completed exchange record's end stamp. F5 compares DSP and DNV2 captures with independent encoders and readers fed by a synthetic engine harness, resolves ordinals through each stream's own sidecar, and checks that shifted intervals, moved ordinals, and swapped names fail. It does not run the coupled host.

`--node-trace FILE` adds DNT1 (`swmm_node_trace.bin` and `.nodes`) for selected non-outfall nodes, one record per engine routing step. `--conduit-attribution 1` adds DCA1 (`swmm_conduit_attribution.bin` and `.links`) with conduit start/end snapshots and summed attribution on the node-volume interval cadence, regardless of node-volume format.

`--conduit-momentum 1` adds DCM1 (`swmm_conduit_momentum.bin` and `.links`) on that same interval cadence. It records full-flow time, time integrals of head difference and signed squared flow, first/last flow per barrel, and the largest full-step momentum residual. The driver skips non-routing steps in its momentum fold.

Every arm writes DEA1 (`swmm_exchange_applied.bin`): a 24-byte header with slot, step, and window counts; one timestamped vector of applied rates per advancing engine call; then one row per node-volume window with separate sums of `max(q,0) × dt` and `max(-q,0) × dt` in ft³. The final header counts are written at close. DEA1 follows coupling-slot order, not the all-non-outfall node-volume sidecar; it writes no name list of its own.

`python3 test/test_review_f5_node_volume_sidecar.py` separately checks that the nonblank names in `swmm_node_volume.nodes` match the binary header's item count; missing and short lists are negative controls. By default the output under test is the open-loop driver's. To check the coupled writer, point `TRITON_CAPTURE_DIR` at the directory containing `swmm_node_volume.bin` from a coupled run with `swmm_diag_node_volume=1`; without that variable the coupled leg is skipped.

An open-loop arm consumes fixed exchange and stage histories. It does not measure the TRITON cell depth used to produce them, a shared-cell limiter, or the surface effect of driven backflow. For those, use a clean coupled run with `swmm_diag_exchange_hold=1` and the [focused hold-capture oracle](diagnostics-neutrality.md#pre-exchange-depth-capture-focused-local-check).

## Check identities before calibrating closure

F1 compares each node and interval with independent engine reads at `1e-9` relative or `1e-12` ft³ absolute tolerance for volume identities. It checks `dvol = V_end − V_start`, `dV − dvol = −path3`, link storage `dlink = Δdepth × 50 ft²` for the fixture's single conduit, and gross inflow `vin = NODE_INFLOW × dt`. It also checks nonnegative gross outflow and exactly one normal, surcharged, or flooded branch per step, requiring all three branches at both nodes to prevent a vacuous pass. The capture-on and capture-off fork outputs are compared with the pre-capture fork, and off-state getters must report no data. The local closure residual `dV − dvol − dlink` is **measured**, not graded by those identity tolerances.

`python3 test/test_review_f2_stock_ponding.py` separately checks the ponding switch: an unponded fixture node rises above its rim under the fork default, clamps at the rim and overflows under the stock rule, and gives bit-identical depth and overflow for explicit off versus unset. Its `runswmm --lengthening-report` review checks a separate diagnostic for conduit lengthening without running the simulation.

`python3 test/test_review_m7_repair_switches.py` exercises the repair modes on Rivanna. Its five-junction ponded chain uses zero exchange and an outfall stage series that fills the stores in the first 600 s, then drains and refills them. The review requires implicit mode 2 to be `NOT QUALIFIED` in the filled phase; it reports, rather than presupposes, the mode-1 verdict. It checks both implicit modes' DNV3 stride, agreement gap and count against getter values aggregated over the same 60 s windows. With the new switches off, the driver must match revision `4166fd0d` (or `M7_PREVIOUS_REV`) for the `.out`, step and node-volume binaries and the report body, both with and without the consistent ponded-state law. These are fork tests, not stock calibration evidence.

## Pair the stock calibration builds

`cmake -S test/stock_capture -B <build>` and `cmake --build <build>` build two copies of EPA SWMM 5.2.4 at `7952ca837988b1c32f791812eccc9fd64547e093` by default, using the same compiler, flags and Release configuration. `SWMM524_GIT_URL` can point at a local clone. `swmm524_unpatched` is the pristine control; `swmm524_capture` applies the record-only patch to four solver files. The patch exposes the five base node-volume terms and three branch counts through stock-engine getters. It does not produce the fork driver's eleven-column DNV2 stream, add fork sub-stepping, or force ponding.

The stock patch exposes getters for the base quantities; it does not write the fork's DNV2 or DNV3 stream or provide the DNV3 agreement fields. Use the paired stock build and its own harness for calibration rather than treating a fork format or the `ponding` arm as a stock reference.

The F4 oracle checks version `52004`, the paired build inputs and changed-file scope, then compares patched and pristine `.out` and `.rpt` through the library and `runswmm`; it strips analysis begin/end and elapsed-time lines from reports. It checks the API with capture on and off and uses deliberate output corruption to challenge the comparator. Both the unmodified fixture and a ponding-enabled variant are identity arms. The capture identity oracle uses the ponding variant so all branches can be exercised under stock rules.

On the toolchain venue, `python3 test/test_review_f4_stock_capture.py --fixture-only` lets the fixture checks return zero when the external identity arm is incomplete; it still prints `INCOMPLETE`, not full acceptance. The default run looks for the external SWMM-only inputs on Rivanna project storage; override with `F4_SWMM_ONLY_INPUTS="dorian=/abs/dorian.inp,nov2009=/abs/nov2009.inp"` and provide the FILE series those inputs reference. Missing inputs yield exit 3 unless `--fixture-only` was given and no other checks failed. A fixture pass neither establishes parity on those inputs nor produces a calibrated node-volume tolerance. Even the full F4 comparison checks instrumentation neutrality in stock SWMM, not agreement with the fork or a coupled run.

Related: [SWMM coupling](../integrations/swmm-coupling.md), [diagnostics neutrality](diagnostics-neutrality.md), [regression and resume](regression-and-resume.md), [outputs and diagnostics](../workflows/outputs-and-diagnostics.md).
