# stock_capture: the stock-engine calibration build

The per-node tolerance of the verification's node-volume grade (design decision DR-2) has to be
calibrated on an engine that behaves like stock EPA SWMM while carrying the per-node volume
capture of DR-1 (`swmm_node_volume.bin`, written by the fork's `setNodeDepth`). No fork run
qualifies for that by itself: equal report snapshots do not establish an equal time integral.
This directory builds the engine that does.

| File | What it is |
|---|---|
| `CMakeLists.txt` | Builds EPA SWMM 5.2.4 twice from the commit its `v5.2.4` tag names (`7952ca83`): `swmm524_unpatched` and `swmm524_capture`. Same compiler, same flags, same build type; the patch step is the only difference. |
| `node_volume_capture.patch` | The DR-1 capture as a record-only patch against stock 5.2.4. Touches `src/solver/dynwave.c`, `funcs.h`, `include/swmm5.h` and `swmm5.c`, and adds no file. |
| `../test_review_f4_stock_capture.py` | AC-F4-1: the patched build changes no state, judged against the unpatched one. |

## Build

```
cmake -S test/stock_capture -B <build> [-DSWMM524_GIT_URL=<url or local clone>]
cmake --build <build> -j
```

Libraries and `runswmm` land in `<build>/unpatched/build/` and `<build>/capture/build/`
(`src/solver/libswmm5.so`, `src/run/runswmm`). The sources are fetched by commit, so a moved tag
cannot change what is built. A local clone of upstream as `SWMM524_GIT_URL` needs no network.

## What the patch adds

It is the stock-SWMM form of the fork's capture, with the same names and the same meanings, so a
harness written against one reads the other:

* `swmm_setNodeVolumeCapture(on)`: call after `swmm_open`, before `swmm_start`. Off by default.
* `swmm_getNonOutfallNodeCount()`.
* `swmm_getNodeVolumeStep(out, capacity)`: per non-outfall node, in SWMM node-index order, five
  volumes (ft3) of the `swmm_step` that just returned: summed net inflow `dV`, node volume
  change, link-attributed storage, gross inflow, gross outflow. Returns the node count, or -1
  with nothing written when the capture is off.
* `swmm_getNodeVolumeBranches(out, capacity)`: three step counts per node: normal, surcharged,
  flooded.
* `swmm_getNodeStepDiagnostics(out, capacity)`: the signed path-3 volume per node, which AC-F1-1's
  identity V2 compares against `dV - volume change`.

Local closure is `dV - volume change - link-attributed storage`, in the solver's own allocation
(`Xnode[].newSurfArea` includes each attached link's half area). `setNodeDepth` records a trial's
values, `dynwave_execute` folds the last trial of the routing step into the step's sums, and
`swmm_step` zeroes them first. No routing statement reads any of it. The two differences from the
fork's capture: stock has no sub-stepping to fold, and the patch does not force `canPond`.

## Test

```
python test/test_review_f4_stock_capture.py                 # the full AC-F4-1 on Rivanna
F4_SWMM_ONLY_INPUTS="dorian=/abs/dorian.inp,nov2009=/abs/nov2009.inp" \
    python test/test_review_f4_stock_capture.py             # the full AC-F4-1 on other inputs
python test/test_review_f4_stock_capture.py --fixture-only  # fixture arms only, and says so
```

It checks that both builds are the tagged commit and differ in exactly the four patched files,
that they share compiler, flags and build type, and that both report version 52004. Then, for each
input, that the patched build's `.out` and `.rpt` (without the begin, end and elapsed-time
lines) are byte-identical to the unpatched build's with the capture on and with it off, through
the library API and through `runswmm`. On the fixture it runs AC-F1-1's comparison and controls
over the patched build's capture, with every branch forced at every node, and checks that two
deliberately altered output files are reported.

The oracle arm runs a copy of the fixture input with `ALLOW_PONDING YES` and `PondedArea 100`
on both junctions: the fork forces `canPond=1`, stock ponds only where those are set, and without
them a flooded node clamps at its rim so the oracle's flooded-above-rim check cannot hold. The
unmodified fixture input is an identity arm as well.

The SWMM-only Dorian and Nov 2009 inputs are produced by hhemt on the cluster and are not in this
repository. A durable copy, with the FILE series each input names, is on Rivanna project storage at
`/project/quinnlab/dcl3nd/triton_test_inputs/f4_swmm_only/` (about 4 MB) and is used by default.
Where it is absent and `F4_SWMM_ONLY_INPUTS` is not set, the command exits 3.
