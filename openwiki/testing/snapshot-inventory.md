---
type: verification-design
title: Snapshot inventory and closure checks
description: How source-derived report and routing inventories, explicit triage, serializer manifests, and mutation controls jointly guard coupled snapshot completeness.
tags: [testing, swmm, snapshots, inventory]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-83cd1e3fd74a62467366891d
    resource: repo://test/inventory/CMakeLists.txt
  - id: openwiki-source-d6984c93d926b9621612c12d
    resource: repo://test/inventory/regenerate_snapshot_inventory.py
  - id: openwiki-source-00d2b7de9aba3fcc5bd415f0
    resource: repo://test/inventory/snapshot_inventory.txt
  - id: openwiki-source-0b10da7888a2bce763889ee3
    resource: repo://test/snapshot/CMakeLists.txt
  - id: openwiki-source-ae0d0317106a831f74289ee5
    resource: repo://test/snapshot/test_state_snapshot.cpp
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
  - id: openwiki-source-a03b101ec860088174ea1000
    resource: repo://test/test_snapshot_inventory_closure_modes.py
  - id: openwiki-source-5a3e33c1d6c6fc2379101a5b
    resource: repo://test/test_snapshot_inventory_criterion_p.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# Snapshot inventory and closure checks

## Responsibility and independent checks

`test/inventory/regenerate_snapshot_inventory.py` produces the committed `snapshot_inventory.txt`. The generator owns source discovery, classification, deterministic text emission, and a check-only verdict. Its explicit admission/exclusion tables carry review decisions; the generated inventory is not a file to edit by hand.

Two independent relationships matter:

1. **Source to inventory:** regeneration/check detects an inventory that no longer represents the generator's operation over the current solver source, and rejects current artifacts with open triage.
2. **Inventory to serializer:** `UNIT-SNAPSHOT-T6_manifest_covers_committed_inventory` builds the serializer's actual manifest and checks required and refused names against that committed record.

Agreement in the second relationship cannot establish the first: serializer and record can agree while both omit a new source quantity. Conversely, a current record does not prove the serializer implements its admissions.

Evidence: [generator entrypoint](../../test/inventory/regenerate_snapshot_inventory.py#L2439-L2667), [manifest test](../../test/snapshot/test_state_snapshot.cpp#L582-L761).

## Criterion R: report reachability and declared extent

Criterion R asks which quantities a report-writing path reads. The operation seeds `stats_report`, `statsrpt_writeReport`, and `massbal_report`, closes calls at function granularity within the declared report-bearing units, and fails if a seed is missing. It records calls that cross that boundary rather than implying those callees were analyzed.

For selected serialized objects, struct bodies define field extent. Field extraction handles comma-separated declarators rather than retaining only the last name. References reached directly or through propagated pointer-parameter bindings determine the `read_by_report_path` annotation. A separate discovery pass scans declared global scalars for report-path references absent from both scalar admission and exclusion tables.

The emitted R section is a **coverage/extent record**, not just a filtered list of `yes` fields: it lists all declared fields of the selected objects, with `yes`/`no` read annotations, followed by scalar rows. T6 requires every R row, including `no` rows, in the manifest. This distinction matters when interpreting a row such as an accumulator captured for completeness despite no direct report-path match.

Output ordering is stable through sorted object/function/boundary iteration and declaration-order fields. This is deterministic text construction, not a claim that regeneration was executed here.

Evidence: [field extraction](../../test/inventory/regenerate_snapshot_inventory.py#L1457-L1496), [report closure, aliases, discovery, and emission](../../test/inventory/regenerate_snapshot_inventory.py#L2451-L2591), [committed R format](../../test/inventory/snapshot_inventory.txt#L1-L34), [R membership in T6](../../test/snapshot/test_state_snapshot.cpp#L660-L730).

## Criterion P: state live at a step boundary

Report state alone cannot describe everything needed to continue routing. Criterion P asks whether a step beginning at the `swmm_step` boundary reads a quantity before overwriting it. Its routing discovery roots are `routing_execute`, `routeFlow`, `flowrout_execute`, and `dynwave_execute`; the call closure is not restricted to a fixed translation-unit list.

The candidate bases differ deliberately:

- Struct-field candidates come from the routing closure in contributing units.
- Scalar candidates come from the wider `swmm_step` event stream and are inserted **before** validation. A clock read outside the routing-root closure can therefore still become a candidate.

A mutable-state prefilter determines which reached units contribute declarations: non-const file-scope statics, defined globals, or writes through globals qualify. It does not remove those units' callees from the walk. A committed exclusion declaration is compared with freshly computed verdicts; changes produce explicit prefilter diagnostics.

Per-unit visibility limits static-name events to the owning translation unit while globals stay visible across units. The emitted scope census identifies duplicated static names or static/global shadowing because a bare-name row would otherwise conflate distinct C objects. Struct-member validation removes lexical matches that do not name real members where that extent is available.

Evidence: [unrestricted closure](../../test/inventory/regenerate_snapshot_inventory.py#L1781-L1826), [candidate construction and scope](../../test/inventory/regenerate_snapshot_inventory.py#L2051-L2286).

### Why kill order is load-bearing

The event stream inlines callees at textual call positions from `swmm_step`, with recursion guarded along the current path. `kill_pass` classifies a candidate as killed only when its first decisive event is a pure write in a declared prologue function. A read wins if it occurs first; `+=`, increments, and other read-modify-writes count as reads. Pure writes outside the prologue do not establish a kill, since they may be conditional.

The Criterion-P regression explicitly compares this ordered pass with an intentionally unsound flat-write-set pass. `Node.inflow`, `Node.outflow`, and `Node.newLatFlow` must remain live under the ordered operation and be killed by the flat control. Other checks cover early `Node.overflow`, routing clocks/sentinels, prologue order, field-parser extent, scalar-row shape, and scalar serializer coverage.

The declared prologue order is also compared with the order the stream reaches its functions; order violations and unreached functions become visible in generated text.

Evidence: [events and kill pass](../../test/inventory/regenerate_snapshot_inventory.py#L1829-L1980), [emitted prologue diagnostics](../../test/inventory/regenerate_snapshot_inventory.py#L2219-L2239), [ordered/flat controls](../../test/test_snapshot_inventory_criterion_p.py#L139-L235), [scalar checks](../../test/test_snapshot_inventory_criterion_p.py#L362-L458).

## Triage and stream-position axis

Live P rows consult `ADMITTED_ROUTING_STATE`, then explicit field exclusions, then whole-object exclusion rules; remaining candidates become `UNTRIAGED`. Killed rows are emitted separately. Reasons distinguish persisted state from configuration re-read from the model and derived/reinitialized quantities. Whole-object rules still emit each discovered member, so they do not hide changes to the generated record's extent.

The committed inventory classifies `Outfall.fixedStage` as live but excluded: the generator's rationale is that the `.inp` supplies the configured value, while driven outfalls receive a staging value on each routing step. The TRITON replay path walks the stage stream with the exchange stream and applies the logged stage before the replayed SWMM step. Excluding the field from the snapshot is therefore not permission to discard the stage stream.

The record also marks `DiagPath3`, `DiagStepRan`, and the test-only `DiagTestP3Neg`/`DiagTestP3Pos` as live but excluded. The generator describes them as capture-only step scratch: the flag is reset each step and gates reads of the per-step values; the heap pointer cannot be carried between processes. These are explicit triage decisions, not kills inferred by the ordered scanner.

The substep switch (`CoupledSubstep` and its dynamic-wave copy `SubstepDiagOn`) and `BookSurfaceFlood` are also explicitly excluded. Their inventory rationale is configuration, not serialized state: initialization reapplies the cfg after `swmm_open`. The exchange header checks substep compatibility separately; booking does not change the replay format.

The substep capture sums, counts and per-node flags are excluded as scratch reset for the current `swmm_step` and consumed by capture getters. `LastCritNode`, `LastCritLink`, and `LastCritSet` are used to credit the step-limiting element within the same step. The booking-specific `CouplingFloodRate` array is populated and consumed within routing. A `LIVE / EXCLUDED` row records explicit triage of a candidate, not an instruction to add a snapshot payload field.

The two ponding switches have different configuration owners: `AllowPonding` comes from the SWMM `.inp`; `StockPonding` comes from `swmm_stock_ponding` and TRITON reapplies it before replay or restore. The triage calls for the same stock-ponding setting on resume. Likewise `SubCap.on` and `VolCap.on` are capture configuration, while their remaining rows describe scratch: sub-step flags and records are overwritten or consumed within the current solve, and node-volume trial fields are overwritten while totals and branch counts reset at step entry. These exclusions do not decide whether TRITON-side capture files or in-progress output intervals can be discarded.

The same configuration exclusion applies to the M4 test switches, the relaxed and implicit ponding switches, and the full-pipe crown-area switch: the host reapplies them before stepping, replay, or restore. `EffArea` is reconstructed from manhole diameters, not a retained heap address. In contrast, `Xnode.storeUnmet` is trial-local: the inventory records that `setNodeDepth` writes it each trial and `findNodeDepths` reads it immediately. `VolCap.trialTerms` and `trialAgree` are also overwritten per trial; its term sums and agreement maximum/count reset per step. Conduit attribution and node trace similarly separate rebuilt selection and enablement from step accumulators and trial scratch.

Volume-exact routing adds a separate admission: `NodeStore.carry` is the prior step's unstored node water, and `NodeStore.pipe` holds the previous conduit-end volumes used to compute the next change. Only those live values belong in the payload when the update is on. `NodeStore.parts`, `NarrowSlot`, and `FullAreaFlow` are rebuilt configuration. Trial carry, trial net volume, charge and working pipe arrays are overwritten before reuse within the routing step. `carryMax` and the momentum capture's `MomCap.v` and `nSteps` reset at each `swmm_step`; `MomCap.on`, `n`, and `linkOf` are capture configuration or model-derived mapping.

Criterion P also marks these five entries `LIVE / EXCLUDED`, for different reasons:

| Quantity | Why it is not in the engine snapshot |
|---|---|
| `NodeAreaMean` | Configuration from `swmm_node_area_mean`, reapplied after opening SWMM and before stepping, replay, or restore. Keep the original setting on resume. |
| `FirstSurfArea` | Same-step scratch: the first routing trial writes its surface area and the trials in that step consume it. |
| `ExchangeEndOfStep` | Configuration from `swmm_exchange_end_of_step`, reapplied at startup. The enabled mode refuses checkpoint starts. |
| `CouplingPrevExchange` | Actual cross-step history: the prior routing step's exchange per node is used by the enabled mode's replacement logic. With the mode off it is not read; with it on, checkpoint starts are refused. |
| `LastAreaUsed` | Area used by the last trial, rewritten on every trial and exported after a step only in the enabled end-of-step mode. It is not a resume input because that mode cannot start from a checkpoint. |

The pointer addresses are not transferable. More importantly, the exclusion of `CouplingPrevExchange` relies on the host restriction, not on its contents being same-step scratch. Adding end-of-step restart support would require revisiting that history and the host's retained level change, exchange, and step length.

Evidence: [inventory decisions](../../test/inventory/regenerate_snapshot_inventory.py#L1097-L1132), [committed inventory](../../test/inventory/snapshot_inventory.txt), [startup setters](../../src/swmm_triton.h#L3141-L3157), [checkpoint refusal](../../src/swmm_triton.h#L796-L820) and [host validation](../../src/triton.h#L474-L493).

The host declares enabled SubCap and VolCap captures from cfg before choosing a restore or replay route. Rank 0 regenerates `swmm_node_volume.nodes` from the opened model's non-outfall names after checking their count against the binary width. It is model metadata, not a serialized engine field or capture cursor. TRITON folds step totals, component terms and branch counts into a separate print-interval diagnostic. Either ponding repair selects `DNV3` instead of `DNV2`: the record adds the maximum agreement gap and summed over-tolerance count per node, 12 additional bytes per node. The crown-area switch alone does not select `DNV3`. Volume-exact routing selects `DNV4` instead, adding end-of-interval carry and the maximum carry expressed as a level (16 additional bytes per node over DNV2). These are host capture fields, not a list of engine snapshot fields.

`exchange_hold.bin` is different: it is a TRITON-side per-step stream, not an engine snapshot field or a resume-positioned diagnostic. Coupled startup rejects enabling it on resume, with an interval other than 1, with nonzero lag, or with end-of-step exchange. Its records pair with individual exchanges from a clean start.

Evidence: [host switch setup](../../src/swmm_triton.h#L3275-L3347), [admissions](../../test/inventory/regenerate_snapshot_inventory.py#L304-L309), [scratch triage](../../test/inventory/regenerate_snapshot_inventory.py#L1379-L1501), [hold-capture startup guard](../../src/triton.h#L689-L715), [node-volume declaration and folding](../../src/swmm_triton.h#L3936-L4007), [record layout](../../src/swmm_triton.h#L1275-L1291).

Tracked driven-outfall links are registered again at startup when sub-stepping is enabled. The host reads their just-completed step volumes for exchange, and the sub-step callback can also record their contributions. This is not merely an optional capture: the exchange uses the accumulated volume even without the callback. Neither the generator's explicit tables nor the committed inventory show a tracked-link entry by name; the host calls establish how it uses the data, not how the pruned engine initializes, resets, or serializes it.

Evidence: [host ponding and tracked-link setup](../../src/swmm_triton.h#L2632-L2648), [sub-step callback](../../src/swmm_triton.h#L3570-L3585), [stage triage](../../test/inventory/regenerate_snapshot_inventory.py#L520-L524), [scalar triage](../../test/inventory/regenerate_snapshot_inventory.py#L1037-L1156), [sub-step and node-volume triage](../../test/inventory/regenerate_snapshot_inventory.py#L1157-L1309), [capture rows](../../test/inventory/snapshot_inventory.txt#L631-L689).

Stream positions have a separate type-keyed `TFILE-TRIAGE` table. Its enumerator scans both global `TFile` declarations and `TFile` members in object types, rather than assuming all streams are globals. These are handle decisions, not `Object.field` payload entries. In particular, the committed `Fout` row admits continuity without storing a raw file offset: the recorded design derives output position from restored `Nperiods` and output-layout information. That row does not add a stream-position field to the snapshot payload.

Evidence: [triage emission](../../test/inventory/regenerate_snapshot_inventory.py#L2288-L2332), [type-keyed enumeration](../../test/inventory/regenerate_snapshot_inventory.py#L2350-L2376), [committed handle decisions](../../test/inventory/snapshot_inventory.txt#L701-L719).

## Serializer manifest contract

T6 calls `snapshot_buildManifest` without an open model and requires a nonempty manifest. It checks names, not bytes written by a snapshot round trip. The tracked serializer uses one traversal for manifest, value count, write and read. With volume-exact routing enabled that traversal names `NodeStore.carry` per node and `NodeStore.pipe1` and `NodeStore.pipe2` per conduit; with it off those entries are omitted. Load compares the stored manifest against the current one. This mechanism was inspected at tracked HEAD because the serializer source was absent from the worktree.

T6 treats the inventory's sections distinctly:

- Every R row and each `ADMITTED` P row belongs to the required set.
- Other P rows belong to the refused set; they are forbidden only when neither criterion requires the same key.
- Stream-handle rows are skipped.
- R scalar rows (`name`, `-`) and P scalar rows (`-`, `name`) normalize differently to the same `Name.value` form.

The test reports missing and overcaptured names and requires nonempty R, admitted-P, and refused-P populations. This guards against a parser that finds nothing and passes set comparisons vacuously. It is not a global equality assertion over arbitrary manifest names: its negative arm specifically checks known refused keys.

That T6 comparison is not coverage of the conditional names: the test requests a manifest without enabling the volume-exact mode, and the inventory's `NodeStore.pipe` key is not the two names the enabled serializer emits. The open-loop split-run test checks restoration through post-split capture/report equality instead; it does not verify inventory-to-manifest naming.

Evidence: [manifest invocation and section-aware reconciliation](../../test/snapshot/test_state_snapshot.cpp#L592-L761).

## Check mode, regeneration, and failure meanings

The generator requires `--solver-dir`; `--inventory` overrides the default file beside the script. Adding `--check` computes output without writing it.

| Result | Meaning | Correct maintenance action |
|---|---|---|
| `EXIT_DRIFT` / 1 | Missing inventory or generated text differs; a unified diff is printed for differences. | Regenerate without `--check`, review source/record changes, and reconcile serializer coverage. |
| `EXIT_UNTRIAGED` / 3 | Text matches, but report scalar, routing, stream, or scalar-scope decisions remain open. | Resolve the named decision tables or row-key ambiguity, then regenerate and check again. |
| `EXIT_OK` / 0 | Text matches and the emitted open-decision axes are closed. | Continue other independent checks; this is not a complete runtime-resume proof. |

Drift is evaluated first when both conditions hold. Open counts are read from generated summaries, and a missing required counter is treated as an open decision rather than silently as empty. Writing a regenerated artifact by itself is not acceptance: non-check mode writes and returns success without requiring triage closure.

Evidence: [verdict constants and open-axis parsing](../../test/inventory/regenerate_snapshot_inventory.py#L2381-L2436), [CLI and verdict implementation](../../test/inventory/regenerate_snapshot_inventory.py#L2439-L2449), [check and write paths](../../test/inventory/regenerate_snapshot_inventory.py#L2599-L2663).

## Test tiers and guard-of-the-guard

Under `BUILD_TESTS`, the inventory CMake file registers fast `SOURCE-SNAPSHOT-INVENTORY-CRITERION-P` and `SOURCE-SWMM-GUARD-PREDICATE-CLOSURE` checks, plus slow-labeled regeneration and closure-mode mutation checks. From a configured build, `ctest -LE slow` excludes that slow tier and `ctest -L slow` selects it. The manifest test belongs to the coupled snapshot target and receives the committed inventory path through `TRITON_SNAPSHOT_INVENTORY`.

Closure-mode tests stage throwaway copies, mutate the operation or source, and require the expected diagnostic or missing sentinel row. They cover lost triage, weakened object rules/prefiltering, added state, reordered prologue, parser truncation, scalar-basis ordering, and comment contamination. Separate differential cases regenerate first to isolate verdict behavior: current-but-open must return the open-decision code, current-and-closed must succeed, and deliberately drifted text must return drift. A red result for an unrelated reason does not satisfy the named controls.

Comments refer to an upstream-bump process document; this page does not establish that document's existence or prescribe an upstream contribution workflow. The verified repository entrypoints here are the generator, CTest registrations, and test scripts themselves.

## Limits and verification status

This is a regex/brace/event parser over source conventions, **not a C compiler or path-sensitive formal analyzer**. Report closure is explicitly bounded; routing closure can follow several same-named definitions, while event streaming selects a body by name and follows textual call order rather than evaluating branches. Changes in declarations, macros, aliasing, or call structure require checking the instrument as well as its output.

The generator needs the solver tree, not just the committed rows. Neither regeneration nor runtime tests were run for this update.

- [SWMM state snapshots](../architecture/swmm-state-snapshots.md)
- [Regression and resume verification](regression-and-resume.md)
- [Checkpoint and resume](../workflows/checkpoint-and-resume.md)
