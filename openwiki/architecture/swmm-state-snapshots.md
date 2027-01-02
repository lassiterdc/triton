---
type: architecture
title: SWMM snapshots and output continuity
description: How the coupled adapter restores engine state, positions binary output and separate journals, and decides whether a checkpoint can resume.
tags: [swmm, snapshots, serialization, restart, output]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-6e0be7200d0fd23df741e948
    resource: repo://src/diag_log.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-47ce21353e1f2c4629fd35a5
    resource: repo://test/coupled_resume_suite.sh
  - id: openwiki-source-00d2b7de9aba3fcc5bd415f0
    resource: repo://test/inventory/snapshot_inventory.txt
  - id: openwiki-source-cb1ebd39e98464de24c55af6
    resource: repo://test/snapshot/test_quality_snapshot_review.cpp
  - id: openwiki-source-ae0d0317106a831f74289ee5
    resource: repo://test/snapshot/test_state_snapshot.cpp
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# SWMM snapshots and output continuity

The coupled adapter keeps three restart concerns separate: the engine snapshot, the SWMM binary output prefix, and the journals used for exchange replay and diagnostics. Loading the engine state does not by itself make the other artifacts ready for the live segment.

**Evidence boundary:** the SWMM engine sources are absent from the working tree. The adapter and checked-in inventory establish the handoff and state classification below. The conditional serializer was checked against Git `HEAD`; the output-open and truncation internals are not described here.

## Saving and selecting a checkpoint

The rank-zero adapter calls `output_flush()` before `snapshot_save()` so the snapshot's period count refers to output already passed to the file stream. The snapshot filename includes the checkpoint ID; a request for an older checkpoint does not use a newer engine state. A save failure warns without ending the live run. After a successful save the adapter attempts to prune the file two IDs behind, unless `swmm_snapshot_keep_all` is enabled.

A published snapshot takes precedence over same-checkpoint markers. Without one, `.part`, `.killed`, and `.failed` are not ordinary absence: the adapter renames `.part` to `.killed` if possible and keeps recognizing interrupted writes on later attempts. A `.failed` marker takes precedence over interrupted-write markers and normally stops; `swmm_snapshot_failed_replay=1` opts into full replay for that failure class only. A cut-off write instead reports an earlier published checkpoint when one exists.

Sources: [save and retention](../../src/swmm_triton.h#L4860-L4910), [restore and marker classification](../../src/swmm_triton.h#L4914-L5116).

## Restore handoff and refusal

The adapter distinguishes the engine loader's `SNAPSHOT_ABSENT` result from any other load failure. Absence allows replay; an unusable snapshot stops. On a successful load the adapter exports coupled depths to TRITON, positions the exchange history without stepping SWMM again, and asks `output_positionForResume()` to position `.out` from the restored period count (`Nperiods`). If output positioning fails, it reports `OutputMismatch` and refuses replay: replaying the prefix now would double-apply it to restored state.

`swmm_exchange_end_of_step=1` does not suppress the snapshot write on a clean-start run. It does reject a positive checkpoint ID before either restore route: restarting that law would require the previous depth change, exchange and step length, and the last $A$ and $S$ coefficients. A snapshot produced with the flag enabled is not evidence that the mode can be resumed.

Sources: [binary-output handoff](../../src/swmm_triton.h#L5118-L5145), [resume decision and initial depth scatter](../../src/triton.h#L798-L858), [checkpoint refusal](../../src/swmm_triton.h#L793-L820), [snapshot write call](../../src/triton.h#L2861-L2869).

## Journals are not engine snapshot fields

The adapter reapplies `swmm_substep`, `swmm_book_surface_flood`, and `swmm_stock_ponding` on each engine open, before stepping, replaying, or restoring. The maintained inventory classifies all three as configuration rather than serialized state. The exchange journal still uses `SWM2` with substepping off and `SWM3` with a substep flag word when it is on. Both resume routes validate that flag and refuse a mismatch with `coupling_flags_mismatch`. Neither booking nor ponding mode is encoded in that header. Keep `swmm_stock_ponding` unchanged on restart: the adapter reapplies it from the configuration but does not validate it against the exchange prefix. `DSP2`, the substep-mode step capture format, is an adapter journal format, not an engine snapshot version.

`swmm_node_area_mean` is also configuration, not serialized state. The adapter reapplies it on engine open before either resume route. Keep it unchanged across restart: the exchange-header check covers the substep flag, not the area setting.

The adapter also reapplies all seven `swmm_test_*` switches at engine open and supplies effective ponded areas derived from manhole diameters. The ponded-state consistency switch requires a positive diameter at every coupling node. This setup runs before either resume route; it is not reconstructed by walking the exchange history. The inventory classifies the relaxed, implicit, and crown-area repairs as configuration, not resume state.

`swmm_node_volume_exact` and `swmm_slot_full_area_flow` are also reapplied at engine open. With volume-exact mode on, the snapshot includes each node's carried water and both previous water volumes for each conduit, which the next routing step needs to account for storage changes. With the mode off, those fields are absent. The serializer names those fields only in the enabled manifest, so a snapshot and a restore process with different settings fail the manifest check. Use the same settings for both snapshot and replay resumes; the exchange header is not a general check of hydraulic options.

Sources: [engine setters and effective areas](../../src/swmm_triton.h#L3275-L3348), [configuration and routing state inventory](../../test/inventory/snapshot_inventory.txt#L602-L610), [full-area flow classification](../../test/inventory/snapshot_inventory.txt#L371), [exchange-header validation](../../src/swmm_triton.h#L4611-L4617).

Substep capture, its optional node capture, and the node-volume capture join the adapter's declared capture files before either restore route. A clean start opens them alongside a fresh exchange journal. Both resume routes validate and position exchange history, then keep complete capture records through checkpoint time and reopen for append. The substep callback skips writes while the files are closed during prefix replay; the replay steps do not populate the adapter's live node-volume interval sums. These journal operations are separate from `.out` positioning.

The `.nodes` files for substep-node and node-volume capture identify the columns in the binary records. The adapter writes them while declaring the captures from the model and selection; the binary journals, not those name lists, are positioned at the checkpoint.

`DNV2`, `DNV3`, and `DNV4` are layouts of `swmm_node_volume.bin`, not versions of the engine's SNS1 snapshot. `DNV3` is selected for either ponding repair and adds the maximum storage/depth disagreement and the count of accepted routing steps above the agreement threshold per non-outfall node. `DNV4` is selected for volume-exact mode and adds carried water at the interval end and the maximum carried-water level. Otherwise the adapter uses `DNV2`. Engine agreement and carry-maximum diagnostics reset each `swmm_step`; they are not the carried hydraulic state. The adapter's interval sums reset at each write.

Sources: [node-volume layouts and interval scope](../../src/swmm_triton.h#L1270-L1296), [format selection](../../src/swmm_triton.h#L3948-L3968), [step-local agreement fields](../../test/inventory/snapshot_inventory.txt#L694-L695), [incompatible snapshot version fixture](../../test/snapshot/test_state_snapshot.cpp#L930-L942).

Node trace (`DNT1`), conduit attribution (`DCA1`), and conduit momentum (`DCM1`) join the shared journal positioning. On snapshot restore the exchange walk does not step SWMM; on replay it steps SWMM without the live host hook that appends trace records and folds the conduit captures. Trace records use engine routing-clock timestamps and conduit records use print-interval end timestamps. Momentum's engine step values and adapter interval accumulator are separate from snapshot state.

The attribution writer keeps the previous conduit volume and both end depths across interval writes during a live run, but it does not recover them from the journal on resume. With volume-exact mode on it instead seeds the first interval from the current engine state after initialization, snapshot restore, or replay. With the mode off a new process still starts with a zero attribution endpoint, so the first resumed interval can differ from the uninterrupted interval even when the prefix is retained.

When driven outfalls are active, the adapter retains exactly as many complete `outfall_stage.bin` records as the validated exchange history and refuses a mismatch. It reconstructs held backflow from the last retained record's signed outfall flows. Initialization broadcasts those rates to the ranks so they can use them before the first new SWMM step.

`exchange_hold.bin` is different: it opens with fresh exchange history and has no resume-positioning path. With a SWMM input file, requesting hold capture on a positive checkpoint ID aborts before engine startup; the existing file is not continued by the resumed run.

Sources: [capture declaration order](../../src/triton.h#L773-L797), [clean start](../../src/swmm_triton.h#L3484-L3505), [substep callback guard](../../src/swmm_triton.h#L3906-L3926), [journal positioning](../../src/swmm_triton.h#L4760-L4788), [conduit interval state](../../src/swmm_triton.h#L1503-L1564), [attribution seed](../../src/triton.h#L836-L839), [momentum field inventory](../../test/inventory/snapshot_inventory.txt#L568-L572), [hold resume refusal](../../src/triton.h#L712-L739).

## Evidence and test boundaries

Focused snapshot fixtures use clobber-before-restore bit comparisons and check short-output refusal and final trailer length. A separate quality fixture checks routed and route-less cases and emission under both `IgnoreQuality` settings. These assertions document expected behavior; they do not replace verification of the missing engine implementations. The coupled resume suite separately compares rasters, exchange history, and `hydraulics.out` against uninterrupted runs. Its diagnostic cases also require and byte-compare the enabled captures.

The substep case checks both restart routes with `swmm_substep=1`, including byte equality of the `DSP2` capture, and requires both routes to reject a restart of that checkpoint with `swmm_substep=0`.

The volume-exact split-run test stops the standalone SWMM open-loop driver at 600 s, reloads a snapshot, and compares the post-resume node-volume, node-trace, and conduit-momentum records byte for byte with an uninterrupted run. It also compares reports after removing timing lines. This verifies the engine snapshot through that driver, not TRITON's coupled MPI restart or its journal positioning.

Sources: [state round trip](../../test/snapshot/test_state_snapshot.cpp#L183-L287), [output fixtures](../../test/snapshot/test_state_snapshot.cpp#L837-L857), [quality fixture](../../test/snapshot/test_quality_snapshot_review.cpp#L202-L244), [coupled comparisons](../../test/coupled_resume_suite.sh#L105-L139), [capture and substep resume cases](../../test/coupled_resume_suite.sh#L374-L434), [volume-exact split-run test](../../test/test_node_volume_exact.py#L427-L444).

See [checkpoint and resume](../workflows/checkpoint-and-resume.md) for recovery, [snapshot inventory](../testing/snapshot-inventory.md) for field coverage, and [regression and resume testing](../testing/regression-and-resume.md) for end-to-end checks.
