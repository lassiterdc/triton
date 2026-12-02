---
type: architecture
title: SWMM snapshots and output continuity
description: How the coupled adapter restores engine state, positions binary output and separate journals, and decides whether a checkpoint can resume.
tags: [swmm, snapshots, serialization, restart, output]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-02T17:26:41.427Z
sources:
  - id: openwiki-source-6e0be7200d0fd23df741e948
    resource: repo://src/diag_log.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-47ce21353e1f2c4629fd35a5
    resource: repo://test/coupled_resume_suite.sh
  - id: openwiki-source-cb1ebd39e98464de24c55af6
    resource: repo://test/snapshot/test_quality_snapshot_review.cpp
  - id: openwiki-source-ae0d0317106a831f74289ee5
    resource: repo://test/snapshot/test_state_snapshot.cpp
generated: { by: "omp", at: "2026-12-02T17:26:41.427Z" }
---

# SWMM snapshots and output continuity

The coupled adapter keeps three restart concerns separate: the engine snapshot, the SWMM binary output prefix, and the journals used for exchange replay and diagnostics. Loading the engine state does not by itself make the other artifacts ready for the live segment.

**Evidence boundary:** the engine implementations `external/swmm/src/solver/snapshot.c` and `external/swmm/src/solver/output.c` are absent from this checkout. The adapter and fixtures establish the handoff and expected outcomes below, not the current on-disk engine layout, serializer traversal, or output-open and truncation algorithms.

## Saving and selecting a checkpoint

The rank-zero adapter calls `output_flush()` before `snapshot_save()` so the snapshot's period count refers to output already passed to the file stream. The snapshot filename includes the checkpoint ID; a request for an older checkpoint does not use a newer engine state. A save failure warns without ending the live run. After a successful save the adapter attempts to prune the file two IDs behind, unless `swmm_snapshot_keep_all` is enabled.

A published snapshot takes precedence over same-checkpoint markers. Without one, `.part`, `.killed`, and `.failed` are not ordinary absence: the adapter renames `.part` to `.killed` if possible and keeps recognizing interrupted writes on later attempts. A `.failed` marker takes precedence over interrupted-write markers and normally stops; `swmm_snapshot_failed_replay=1` opts into full replay for that failure class only. A cut-off write instead reports an earlier published checkpoint when one exists.

Sources: [save and retention](../../src/swmm_triton.h#L3325-L3404), [marker classification](../../src/swmm_triton.h#L3415-L3576).

## Restore handoff and refusal

The adapter distinguishes the engine loader's `SNAPSHOT_ABSENT` result from any other load failure. Absence allows replay; an unusable snapshot stops. On a successful load the adapter exports coupled depths to TRITON, positions the exchange history without stepping SWMM again, and asks `output_positionForResume()` to position `.out` from the restored period count (`Nperiods`). If output positioning fails, it reports `OutputMismatch` and refuses replay: replaying the prefix now would double-apply it to restored state.

Sources: [load result and binary-output handoff](../../src/swmm_triton.h#L3580-L3647), [driver resume decision and initial depth scatter](../../src/triton.h#L550-L615).

## Journals are not engine snapshot fields

Both resume routes position declared SWMM diagnostic capture files at checkpoint time after validating and positioning exchange history. These files resume by retaining complete records through the checkpoint and appending; that operation is separate from `.out` positioning.

When driven outfalls are active, the adapter retains exactly as many complete `outfall_stage.bin` records as the validated exchange history and refuses a mismatch. It reconstructs held backflow from the last retained record's signed outfall flows. Initialization broadcasts those rates to the ranks so they can use them before the first new SWMM step.

Sources: [capture and outfall positioning](../../src/swmm_triton.h#L3263-L3315), [held-rate broadcast](../../src/triton.h#L3386-L3394), [capture log contract](../../src/diag_log.h#L18-L28).

## Evidence and test boundaries

Focused snapshot fixtures use clobber-before-restore bit comparisons and check short-output refusal and final trailer length. A separate quality fixture checks routed and route-less cases and emission under both `IgnoreQuality` settings. These assertions document expected behavior; they do not replace verification of the missing engine implementations. The coupled resume suite separately compares rasters, exchange history, and `hydraulics.out` against uninterrupted runs. Its diagnostic cases also require and byte-compare the enabled captures.

Sources: [state round trip](../../test/snapshot/test_state_snapshot.cpp#L183-L287), [output fixtures](../../test/snapshot/test_state_snapshot.cpp#L837-L857), [quality fixture](../../test/snapshot/test_quality_snapshot_review.cpp#L202-L244), [coupled comparisons](../../test/coupled_resume_suite.sh#L105-L136), [capture resume cases](../../test/coupled_resume_suite.sh#L374-L394).

See [checkpoint and resume](../workflows/checkpoint-and-resume.md) for recovery, [snapshot inventory](../testing/snapshot-inventory.md) for field coverage, and [regression and resume testing](../testing/regression-and-resume.md) for end-to-end checks.
