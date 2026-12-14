---
type: architecture
title: SWMM snapshots and output continuity
description: How the coupled adapter restores engine state, positions binary output and separate journals, and decides whether a checkpoint can resume.
tags: [swmm, snapshots, serialization, restart, output]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:48:26.725Z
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
generated: { by: "omp", at: "2026-12-14T05:48:26.725Z" }
---

# SWMM snapshots and output continuity

The coupled adapter keeps three restart concerns separate: the engine snapshot, the SWMM binary output prefix, and the journals used for exchange replay and diagnostics. Loading the engine state does not by itself make the other artifacts ready for the live segment.

**Evidence boundary:** the engine implementations `external/swmm/src/solver/snapshot.c` and `external/swmm/src/solver/output.c` are absent from this checkout. The adapter and fixtures establish the handoff and expected outcomes below, not the current on-disk engine layout, serializer traversal, or output-open and truncation algorithms.

## Saving and selecting a checkpoint

The rank-zero adapter calls `output_flush()` before `snapshot_save()` so the snapshot's period count refers to output already passed to the file stream. The snapshot filename includes the checkpoint ID; a request for an older checkpoint does not use a newer engine state. A save failure warns without ending the live run. After a successful save the adapter attempts to prune the file two IDs behind, unless `swmm_snapshot_keep_all` is enabled.

A published snapshot takes precedence over same-checkpoint markers. Without one, `.part`, `.killed`, and `.failed` are not ordinary absence: the adapter renames `.part` to `.killed` if possible and keeps recognizing interrupted writes on later attempts. A `.failed` marker takes precedence over interrupted-write markers and normally stops; `swmm_snapshot_failed_replay=1` opts into full replay for that failure class only. A cut-off write instead reports an earlier published checkpoint when one exists.

Sources: [save and retention](../../src/swmm_triton.h#L3850-L3899), [marker classification](../../src/swmm_triton.h#L3904-L4074).

## Restore handoff and refusal

The adapter distinguishes the engine loader's `SNAPSHOT_ABSENT` result from any other load failure. Absence allows replay; an unusable snapshot stops. On a successful load the adapter exports coupled depths to TRITON, positions the exchange history without stepping SWMM again, and asks `output_positionForResume()` to position `.out` from the restored period count (`Nperiods`). If output positioning fails, it reports `OutputMismatch` and refuses replay: replaying the prefix now would double-apply it to restored state.

Sources: [load result and binary-output handoff](../../src/swmm_triton.h#L4076-L4135), [driver resume decision and initial depth scatter](../../src/triton.h#L616-L671).

## Journals are not engine snapshot fields

The adapter reapplies `swmm_substep`, `swmm_book_surface_flood`, and `swmm_stock_ponding` on each engine open, before stepping, replaying, or restoring. The maintained inventory classifies all three as configuration rather than serialized state. The exchange journal still uses `SWM2` with substepping off and `SWM3` with a substep flag word when it is on. Both resume routes validate that flag and refuse a mismatch with `coupling_flags_mismatch`. Neither booking nor ponding mode is encoded in that header. Keep `swmm_stock_ponding` unchanged on restart: the adapter reapplies it from the configuration but does not validate it against the exchange prefix. `DSP2`, the substep-mode step capture format, is an adapter journal format, not an engine snapshot version.

Sources: [engine setters](../../src/swmm_triton.h#L2623-L2636), [booking and substep classifications](../../test/inventory/snapshot_inventory.txt#L332-L336), [ponding classification](../../test/inventory/snapshot_inventory.txt#L451), [exchange header](../../src/swmm_triton.h#L76-L171), [mode refusal](../../src/swmm_triton.h#L3601-L3652), [step capture layout](../../src/swmm_triton.h#L950-L981).

Substep capture, its optional node capture, and the node-volume capture join the adapter's declared capture files before either restore route. A clean start opens them alongside a fresh exchange journal. Both resume routes validate and position exchange history, then keep complete capture records through checkpoint time and reopen for append. The substep callback skips writes while the files are closed during prefix replay; the replay steps do not populate the adapter's live node-volume interval sums. These journal operations are separate from `.out` positioning.

When driven outfalls are active, the adapter retains exactly as many complete `outfall_stage.bin` records as the validated exchange history and refuses a mismatch. It reconstructs held backflow from the last retained record's signed outfall flows. Initialization broadcasts those rates to the ranks so they can use them before the first new SWMM step.

Sources: [capture declaration order](../../src/triton.h#L603-L630), [clean start](../../src/swmm_triton.h#L2759-L2772), [substep capture and replay guard](../../src/swmm_triton.h#L3053-L3123), [node-volume buffer setup and live fold](../../src/swmm_triton.h#L3133-L3162), [capture and outfall positioning](../../src/swmm_triton.h#L3772-L3808), [held-rate broadcast](../../src/triton.h#L3459-L3460), [capture log contract](../../src/diag_log.h#L18-L28).

## Evidence and test boundaries

Focused snapshot fixtures use clobber-before-restore bit comparisons and check short-output refusal and final trailer length. A separate quality fixture checks routed and route-less cases and emission under both `IgnoreQuality` settings. These assertions document expected behavior; they do not replace verification of the missing engine implementations. The coupled resume suite separately compares rasters, exchange history, and `hydraulics.out` against uninterrupted runs. Its diagnostic cases also require and byte-compare the enabled captures.

The substep case checks both restart routes with `swmm_substep=1`, including byte equality of the `DSP2` capture, and requires both routes to reject a restart of that checkpoint with `swmm_substep=0`.

Sources: [state round trip](../../test/snapshot/test_state_snapshot.cpp#L183-L287), [output fixtures](../../test/snapshot/test_state_snapshot.cpp#L837-L857), [quality fixture](../../test/snapshot/test_quality_snapshot_review.cpp#L202-L244), [coupled comparisons](../../test/coupled_resume_suite.sh#L105-L139), [capture and substep resume cases](../../test/coupled_resume_suite.sh#L374-L434).

See [checkpoint and resume](../workflows/checkpoint-and-resume.md) for recovery, [snapshot inventory](../testing/snapshot-inventory.md) for field coverage, and [regression and resume testing](../testing/regression-and-resume.md) for end-to-end checks.
