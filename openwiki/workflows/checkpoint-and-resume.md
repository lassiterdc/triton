---
type: workflow
title: Checkpoint artifacts and coupled resume
description: Select and preserve a surface or coupled checkpoint, understand snapshot-versus-replay routing, and interpret interrupted-write, retention, and clean-start policies.
tags: [checkpoint, restart, swmm, operations]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-34648547d88511ebf4f3016d
    resource: repo://src/config_utils.h
  - id: openwiki-source-6e0be7200d0fd23df741e948
    resource: repo://src/diag_log.h
  - id: openwiki-source-fbe082bc4fe57162918ea012
    resource: repo://src/output.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-47ce21353e1f2c4629fd35a5
    resource: repo://test/coupled_resume_suite.sh
  - id: openwiki-source-a10179da0c454e427bfbac09
    resource: repo://test/diagnostics_neutrality_suite.sh
  - id: openwiki-source-058de92abed64f71f18b7b08
    resource: repo://test/exchange_hold_capture_suite.sh
  - id: openwiki-source-d6984c93d926b9621612c12d
    resource: repo://test/inventory/regenerate_snapshot_inventory.py
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
  - id: openwiki-source-d08c570a9c098cb2385720da
    resource: repo://test/unit/test_quality_resume.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# Checkpoint artifacts and coupled resume

## Operator entrypoint and prerequisites

Pass the saved `cfg/config_{checkpoint}.cfg` as the executable's configuration argument, as the integration tests do. The saved cfg carries `checkpoint_id`, `sim_start_time`, `time_step`, and `it_count` updates when those keys exist in the original cfg. The writer replaces matching existing lines rather than constructing a complete schema or adding every absent key; use a restart-capable original cfg with explicit checkpoint/time fields. A nonzero start time alone is not the checkpoint restore trigger: loaders and coupled restore branch on `checkpoint_id > 0`.

Preserve the original inputs, build precision, coupling declaration/order, output layout, and rank decomposition. The executable derives `project_dir` by making its invocation path absolute and stripping two path components; it does not resolve symlinks. Output and SWMM paths in these checkpoint paths concatenate `project_dir` with `output_folder`. A standalone copy therefore needs the same coherent project layout, or the temporary project/bin symlink arrangement used by the tests, plus a relative output folder. Do not assume an absolute output folder is honored consistently by these paths.

For a copied output tree, update its saved cfg's `output_folder` to the copy before launch. Resume trims journals and any enabled capture files in place, then opens them for append; archive an untouched tree separately if the original must remain evidence. The quality test and standalone suite both clone outputs before changing this key.

Evidence: [configuration selection](../../src/triton.h#L784-L803), [saved cfg writer](../../src/output.h#L1503-L1564), [root derivation](../../src/config_utils.h#L712-L750), [coupled paths](../../src/swmm_triton.h#L2118-L2165), [copy-and-resume test](../../test/unit/test_quality_resume.py#L324-L356).

## Preserve the checkpoint set, not just its cfg

| Artifact | Resume role |
|---|---|
| `cfg/config_{id}.cfg` | Selects checkpoint/time and retains the run's remaining settings. |
| Binary `H`, `QX`, `QY` rasters | Restores surface depth and unit discharge; loaders use fixed checkpoint/rank filename conventions. |
| Binary `MH` rasters when maximum-depth output is enabled | Restores the historical `MAXH` accumulator. Without that option, the accumulator is initialized from restored depth instead. |
| Per-rank binary `GR` side-files | Restores the exact H/QX/QY ghost ring, including runs whose ordinary rasters use SEQ output. |
| `domain_decomposition/domain_decomposition{id}.txt` for multi-rank dynamic decomposition | Restores rank row counts before partitioning. |
| `swmm/{model}_exchange_replay.bin` for a coupled run | Stores the full exchange prefix and remains required even on the snapshot route. |
| `swmm/{model}_state_cp{id}.snapshot` when retained | Restores SWMM state directly, avoiding repeated SWMM stepping over the prefix. |
| Existing SWMM binary output | Carries the pre-checkpoint output periods for snapshot-based output continuity. |
| `outfall_stage.bin` at the output root when driven outfalls are active | Required on both routes; paired by record count with the exchange journal. The corresponding `.nodes` name sidecar is regenerated. |
| Enabled resume-positioned SWMM and surface capture streams at the output root | Optional for hydraulics, but a resume that leaves a capture enabled requires its stream and compatible header for continuation. This does not include `exchange_hold.bin`. |

Raster emission is controlled by `print_option`: `h`, `u`, and `v` select H, QX, and QY. The checkpoint readers still load all three. Omitting a selected field can therefore leave a cfg that is not a complete restart set. `max_value_print_option` must match the preserved MH state. ASC and GDAL-enabled GTIFF output also emit binary companions for selected fields; those text/image products do not replace the binary checkpoint state.

Use the conventional `outfile_pattern` compatible with the fixed raster readers. The writer formats `root/subdir/field/checkpoint/rank` arguments through that pattern, whereas loaders explicitly construct names such as `H_01_00.out`. An arbitrary output naming pattern is not proven restart-compatible.

Evidence: [sequential reads](../../src/triton.h#L1002-L1052), [parallel reads and MAXH fallback](../../src/triton.h#L1836-L1928), [output selection](../../src/output.h#L525-L704), [formatter](../../src/output.h#L1423-L1437).

## Rank decomposition and the ghost ring

SEQ rasters are restored globally and scattered; PAR rasters are read by rank with local dimensions. Dynamic multi-rank restart first reads the saved partition table on rank zero and broadcasts row counts. That parser indexes the supplied row array by saved rank IDs without establishing a complete rank-count compatibility check. Preserve the writing rank count and partition rather than relying on a migration/refusal guarantee.

Ghost rings make the same-rank/layout requirement relevant even for SEQ rasters. `GR` paths include the current rank; the payload records local rows and columns followed by boundary H/QX/QY values. Missing files, mismatched dimensions, or a truncated final read are fatal. Before the first resumed flux evaluation, the solver replaces reconstructed ghosts with these persisted values and pushes H/QX/QY back to the device. The source explains why reconstructing ghosts from interior checkpoint values is insufficient: boundary state may precede later wet/dry momentum changes.

Dynamic partition metadata is written for the checkpoint before a subsequent rebalance. A checkpoint thus records the decomposition that wrote its state, not the next decomposition after balancing. See [parallel execution](../architecture/parallel-execution.md).

Evidence: [partition restore](../../src/triton.h#L466-L477), [partition parser](../../src/config_utils.h#L801-L833), [ghost I/O](../../src/output.h#L796-L882), [ghost device restore](../../src/triton.h#L2448-L2465), [partition publication order](../../src/triton.h#L2671-L2680).

## Checkpoint publication order

The interval coupling path drains on print and run boundaries: it steps SWMM for pending exchange, clears the interval accumulator and applies the freshest depths without waiting out the normal lag. The checkpoint therefore does not need to serialize an in-flight interval or pending depth promotion.

At a print boundary, rank zero writes enabled SWMM path-3, node-volume (DNV2/3/4), conduit-attribution (DCA1) and conduit-momentum (DCM1) interval rows at the checkpoint time. Surface interval rows are also written before checkpoint flushes. Rank zero flushes the exchange log, the active driven-stage companion, and `swmm/exchange_hold.bin` if open. The registered diagnostics, including node trace (DNT1) when enabled, flush before `out.write_output` independently of SWMM enablement. Journal and capture append or flush failures abort rather than publishing another cfg over a known incomplete stream.

`out.write_output` writes selected rasters and each rank's ghost ring, then rank zero writes the saved cfg and current-directory `cid`. SWMM snapshot writing follows; it flushes SWMM binary output before saving so the restored output-period count refers to flushed output bytes. Snapshot save failure warns and lets the live simulation continue; surviving artifacts determine the next resume policy. These are stream flushes and ordered writes, not a transaction or documented `fsync` guarantee. A cfg alone proves neither snapshot publication nor a complete restart set.

Evidence: [checkpoint ordering](../../src/triton.h#L2784-L2869), [cfg publication](../../src/output.h#L704-L720), [exchange and companion flushes](../../src/swmm_triton.h#L3559-L3581), [snapshot writer](../../src/swmm_triton.h#L4856-L4894).

## Coupled restore: snapshot first, exchange history always

Rank zero initializes SWMM, then attempts the selected snapshot for a positive checkpoint ID. A successful snapshot load exports coupled node depths, scans the exchange log without replaying SWMM steps, trims to the checkpoint prefix, and positions SWMM binary output using the restored period count. Output-position failure cannot safely fall back on top of restored accumulators and is refused.

An absent snapshot takes exchange replay: each stored `(dt, exchange_q[])` record is passed through `swmm_step` to rebuild SWMM to the checkpoint. This cost grows with the prefix. Both paths still scan the exchange series; snapshot restore avoids SWMM stepping, not every operation proportional to history length.

The exchange log uses **SWM2** when `swmm_substep=0`: three 32-bit fields for magic, node count, and stored `value_t` width. **SWM3** adds a fourth 32-bit field, `coupling_flags`, whose bit 0 records `swmm_substep=1`. SWM2 reads as flags zero; both versions store the same `(dt, exchange_q[])` record layout. Validation checks completeness and magic first (legacy V1 is refused), then node count, width, unknown flags, and agreement with the running substep setting.

Keep `swmm_substep` unchanged on resume. Snapshot and replay both use the same header validation and refuse a changed setting with `coupling_flags_mismatch`; forcing replay is not a bypass. After validation, the records must cover the checkpoint time within the positioning tolerance. The accepted prefix is retained and any later or partial tail is removed before append. Missing files or incomplete history stop the operation. This is not a fingerprint of every model setting or of same-count coupling node identity/order.

Keep `swmm_stock_ponding`, `swmm_book_surface_flood`, hydraulic `swmm_test_*` switches (including the relaxed, implicit, and crown-area repairs), and their manhole geometry inputs unchanged. Keep `test_print_step_shared` unchanged to preserve the surface step schedule. TRITON reapplies the SWMM settings on model startup before either restore path; the exchange header enforces the engine sub-step flag, not these choices. A change can affect the replayed prefix or the live segment without producing `coupling_flags_mismatch`. Even when two configurations select the same capture format, that does not establish hydraulic compatibility.

Keep `swmm_node_area_mean` at the value used to write the checkpoint. Startup reapplies it before either restore route, but the exchange header does not check it. Changing it can change the replayed SWMM history or the live continuation without a header mismatch.

Keep `swmm_node_volume_exact` and `swmm_slot_full_area_flow` unchanged. The host reapplies both before either route. With the volume-exact update on, the engine snapshot includes carried node water and prior conduit-end volumes; when off it omits them. A changed volume-exact setting changes the snapshot manifest, and a present incompatible snapshot refuses rather than falling back. The exchange header does not encode either setting; a forced replay under a different setting can rebuild a different state.

`swmm_exchange_end_of_step=1` refuses startup with a positive `checkpoint_id` before reading checkpoint files. The end-of-step law needs the previous level change, exchange, step length, and the last `A` and `S`, which the restart does not restore. Disabling the key to pass startup changes the exchange law; it is not a supported continuation of that mode.

When driven outfalls are active, both routes require compatible `outfall_stage.bin` and read one stage record per exchange record in the checkpoint prefix. A missing or incompatible stage journal or a short paired prefix refuses resume. Replay applies each recorded stage before the corresponding `swmm_step`; snapshot resume does not re-step. Both routes trim the stage file to the kept exchange count and use the final record's signed outfall discharge to restore the requested backflow rate held until SWMM steps again.

Rank zero declares enabled SWMM captures before choosing clean start, snapshot restore, or replay. Alongside the sub-step streams, preserve enabled `swmm_node_volume.bin`, `swmm_node_trace.bin` (DNT1), `swmm_conduit_attribution.bin` (DCA1), and `swmm_conduit_momentum.bin` (DCM1). Startup regenerates their name sidecars; for `swmm_node_volume.nodes`, it refuses a non-outfall name count different from the binary item count. Keep the same model and selection/order: header validation does not compare names. The sub-step callback cannot append during history replay because the stream is still closed. Both routes position the declared captures by timestamp after validating the exchange prefix; surface captures are positioned independently of coupling and seed storage from the restored surface.

The binary positioner checks magic, format version, stored value width, and item count before walking complete records at the declared stride. Node volume expects DNV4 (`8 + 116n` bytes per record) with volume-exact enabled, DNV3 (`8 + 112n`) under either ponding repair, and DNV2 (`8 + 100n`) otherwise. DNV4 adds end carry and maximum carry level per node, DNV3 adds agreement gap and count. The header value width remains unchanged; DNV1 or any wrong magic is refused, not converted. DCM1 has `16 + 48m` bytes per record for `m` conduits.

Partial records and records newer than the checkpoint are discarded; missing or incompatible files and positioning failures are fatal while the capture is enabled. A valid stream ending before the checkpoint is not itself refused: some captures legitimately emit no record there. Positioning preserves the file prefix; it does not reload host interval accumulators. With volume-exact routing on, the host seeds DCA1's previous conduit snapshot from the engine after clean-start or resume routing. Without it, DCA1 starts with a zero previous snapshot; positioning alone does not recover it.

The hold capture is flushed at checkpoints but has no resume positioning path. For a coupled run using `swmm_diag_exchange_hold=1`, startup requires interval 1, lag 0, and a clean start. To resume a checkpoint with this diagnostic previously enabled, set the key to `0` in the saved cfg; the resumed leg will not extend the hold stream. This refusal does not apply to step diagnostics alone.

After either successful route, rank zero reorders global node depths and every rank participates in `MPI_Scatterv`, including ranks owning no coupled node. This happens before device state construction. It prevents the first resumed exchange from using initialization's zero-depth sewer values. Whole-model restore guards use the global count, not rank zero's local count.

Evidence: [early startup guard](../../src/triton.h#L475-L493), [checkpoint refusal](../../src/swmm_triton.h#L793-L820), [engine settings](../../src/swmm_triton.h#L3150-L3188), [restore routing and declarations](../../src/triton.h#L754-L808), [exchange header](../../src/swmm_triton.h#L77-L172), [capture reopen](../../src/diag_log.h#L383-L399).

## Snapshot decision table

All snapshot policy keys below default to false in configuration parsing. Decisions apply to the selected checkpoint; the executable does not silently load a different checkpoint cfg.

| Observed state or policy | Executable behavior | Operator action |
|---|---|---|
| Snapshot exists and loads; output positioning succeeds | Continue with `path=snapshot`. A same-ID published file takes precedence over failure markers. | Confirm completion and expected artifacts. |
| Snapshot absent with no live write marker | Full replay, with classified missing reason. | Preserve a covering exchange side-file and compatible inputs. |
| `swmm_snapshot_disable=1` | Empty snapshot stem disables writing/restoring and yields replay with reason `absent`; snapshot cleanup is also skipped. | Accept replay cost explicitly; this is not diagnosis or repair of an earlier failure. |
| Snapshot present but unreadable/incompatible | Refuse; no automatic replay. | Inspect the named disagreement and use a coherent clean run rather than relabeling the file as absent. |
| Snapshot loads but SWMM output cannot carry continuation | Refuse with output mismatch. | Restore the matching output set or clean-start; replaying over already-restored state would double-apply history. |
| No published snapshot; `.failed` survives | Default stop even if an earlier snapshot exists. | Inspect/clear the write failure cause; the marker may hold a refusal line or failed snapshot bytes. |
| Same `.failed`, plus `swmm_snapshot_failed_replay=1` | Full replay with `reason=write-failed`; marker remains. | Explicit opt-in only; it does not fix a full disk or structural model defect. |
| No published snapshot; `.part` or `.killed` survives | Rename `.part` toward `.killed`, refuse this launch, identify the highest earlier published snapshot if any. | Relaunch its saved cfg; if none exists, clean-start. The failed-write replay opt-in does not bypass this interrupted-write branch. |

A `.failed` marker takes precedence over interrupted-write markers when no published snapshot exists. Machine-readable refusal lines distinguish `path=step-back`, `path=stop`, and `path=clean-start`, with checkpoint/target fields. These are instructions to orchestration or the operator: the refusing invocation aborts instead of automatically restarting from the target. A subsequent successful earlier-snapshot launch may emit `path=step-back-taken` naming a higher live marker.

Evidence: [policy defaults](../../src/config_utils.h#L660-L663), [restore classifier](../../src/swmm_triton.h#L3903-L4111), [orchestrator abort](../../src/triton.h#L616-L639).

## Retention and clean-start behavior

After a successful snapshot save at N, default pruning attempts to remove N-2, retaining the current and immediately previous snapshots in a normal contiguous series. `swmm_snapshot_keep_all=1` skips this pruning; it is separate from clean-start retention. Missing-snapshot labels are based on directory shape: no published series gives `pre-snapshot-checkpoint`, a higher snapshot gives `retention-collision`, otherwise `absent`. These labels are classifications, not proof of a historical cause.

On a clean start, enabled snapshot machinery disposes of the earlier run's published snapshots and live markers before opening a fresh exchange log. Default policy removes published snapshots and interrupted markers but preserves `.failed` evidence by renaming it. `swmm_snapshot_keep_previous=1` instead renames all recognized artifacts to `.prev{k}`, choosing one suffix above every existing such suffix in the directory. Retained names are excluded from active snapshot/marker parsing.

Failure to dispose of a published snapshot refuses the clean start because a later resume could otherwise load stale state. Marker disposal failure warns and continues because markers are not loaded as snapshots. This cleanup is not an archive policy for all rasters, cfgs, reports, or exchange logs; preserve an entire desired run separately.

Evidence: [pruning](../../src/swmm_triton.h#L3891-L3900), [disposal](../../src/swmm_triton.h#L3427-L3540), [missing classification](../../src/swmm_triton.h#L4160-L4190), [clean-start hook](../../src/triton.h#L641-L651).

## Verification and related pages

The standalone resume suite documents same-rank replay/snapshot legs and compares binary rasters, replay series, and SWMM binary output only after a completion marker. The quality integration adds regenerated-output and active-pollutant controls. Neither means arbitrary output suppression, rank changes, model edits, or a partially copied tree guarantees exact replay. No simulation was executed while generating this page, and no excluded binary output was opened.

[N22](../../test/diagnostics_neutrality_suite.sh#L1768-L1832) compares default-mode hydraulics, saved cfgs and snapshots and expects positive-checkpoint startup to refuse end-of-step exchange. [N23](../../test/diagnostics_neutrality_suite.sh#L1834-L1877) checks absent and explicit-zero settings for volume-exact, full-area flow, and momentum capture against the baseline, reusing N22's restart-file comparator with explicit off lines filtered from cfgs. N23 does not test continuation with the new keys enabled. The volume-exact split-run oracle is [open-loop SWMM](../testing/swmm-open-loop-and-calibration.md#split-an-engine-only-run-at-a-print-boundary), not an enabled-mode coupled checkpoint test.

- [SWMM state snapshots](../architecture/swmm-state-snapshots.md) — serializer layout and compatibility internals.
- [SWMM coupling](../integrations/swmm-coupling.md) — node mapping and live exchange.
- [Parallel execution](../architecture/parallel-execution.md)
- [Regression and resume verification](../testing/regression-and-resume.md)
- [Outputs and diagnostics](outputs-and-diagnostics.md)
