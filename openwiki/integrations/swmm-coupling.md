---
type: integration
title: Surface-sewer coupling contract
description: Coupling-node selection, shared-cell exchange, SWMM routing and ponding modes, and how driven fixed-stage outfalls request surface backflow.
tags: [swmm, coupling, hydraulics, mpi, conservation]
verified:
  - by: openwiki/0.9.0
    at: 2027-01-02T06:59:16.202Z
sources:
  - id: openwiki-source-d44494ef3e497fea81240ef8
    resource: repo://CMakeLists.txt
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
  - id: openwiki-source-34648547d88511ebf4f3016d
    resource: repo://src/config_utils.h
  - id: openwiki-source-c26b636827b23cd5791d2bcb
    resource: repo://src/swmm_triton.h
  - id: openwiki-source-5e2a25d978c214969fec8491
    resource: repo://src/triton.h
  - id: openwiki-source-47ce21353e1f2c4629fd35a5
    resource: repo://test/coupled_resume_suite.sh
  - id: openwiki-source-058de92abed64f71f18b7b08
    resource: repo://test/exchange_hold_capture_suite.sh
  - id: openwiki-source-00d2b7de9aba3fcc5bd415f0
    resource: repo://test/inventory/snapshot_inventory.txt
  - id: openwiki-source-74660e0531d6a7e9a3a972d3
    resource: repo://test/openloop/openloop_driver.c
  - id: openwiki-source-e986da68a11185a1505484bb
    resource: repo://test/review_1b1_booking.py
  - id: openwiki-source-441d62ebd8201cfbd330c293
    resource: repo://test/substep_source_check.py
  - id: openwiki-source-5ca1c57f312bf46b02bafd33
    resource: repo://test/test_node_volume_exact.py
  - id: openwiki-source-a81b5da715651a08b32f849b
    resource: repo://test/test_review_area_mean_second.py
  - id: openwiki-source-f7ab6cb71d4d132453b63fe8
    resource: repo://test/test_review_f2_stock_ponding.py
  - id: openwiki-source-dabb28f368ed3b144d31e1fc
    resource: repo://test/test_review_m4_switches.py
  - id: openwiki-source-957ffda5c3fe8c8b497e2b14
    resource: repo://test/test_review_m7_repair_switches.py
  - id: openwiki-source-2347caa5241455688d40a7a1
    resource: repo://test/test_review_node_area_mean.py
  - id: openwiki-source-fad6b9d85b6055a9a4d1bdd0
    resource: repo://test/test_review_node_volume_exact.py
  - id: openwiki-source-c82914037a426374077d0a2b
    resource: repo://test/unit/test_coupled_cells_review.cpp
  - id: openwiki-source-58de73433e28ad47e92e203c
    resource: repo://test/unit/test_coupled_cells.cpp
  - id: openwiki-source-1bcf56ac81551ab2c8834323
    resource: repo://test/unit/test_coupled_list.cpp
  - id: openwiki-source-bff32be1ce50d69defd849cb
    resource: repo://test/unit/test_coupling_declaration.cpp
  - id: openwiki-source-f2899d7a5b9533cb52100dbb
    resource: repo://test/unit/test_exchange_end_of_step.cpp
  - id: openwiki-source-56d2799c89ed33060f1c34bf
    resource: repo://test/unit/test_zero_node_refusal.py
generated: { by: "omp", at: "2027-01-02T06:59:16.202Z" }
---

# Surface-sewer coupling contract

TRITON computes surface/sewer exchange on the ranks owning the coupled cells; rank zero owns the SWMM engine. The interface is positional: every flow slot and returned depth must refer to the same ordered coupled node. Node selection, spatial mapping, unit conversion, and collective participation are therefore correctness contracts, not optional input conveniences.

## Build and activation

`TRITON_ENABLE_SWMM=ON` defines `TRITON_SWMM`, adds bundled solver include paths, and links `swmm5`. Runtime coupling uses `inp_filename`, `manhole_diameter`, `manhole_loss`, `swmm_coupling_nodes`, and optional `swmm_node_rim_from_dem`; snapshot controls belong to the restart workflow.

A coupled binary with an empty `inp_filename` explicitly runs surface-only and warns on rank zero. In contrast, an `.inp` that resolves to **no coupling node** is rejected after SWMM input/start validation. It must not masquerade as a successful coupled run that never advances the sewer. The startup refusal names the declaration used and directs surface-only callers to omit `inp_filename`.

Sources: [build switch/linking](../../CMakeLists.txt#L61-L98), [surface-only branch](../../src/triton.h#L740-L757), [zero-node refusal](../../src/swmm_triton.h#L3239-L3259).

## Declaring the coupled node set

The `swmm_coupling_nodes` branches are exclusive:

| Value | Selected nodes |
|---|---|
| Path to a list | Exactly the named nodes, reordered into `[JUNCTIONS]` order; not the union with `[INFLOWS]` |
| Exact string `ALL_JUNCTIONS` | Every parsed junction in file order |
| Missing or empty | Legacy derivation from qualifying `[INFLOWS]` FLOW lines, deduplicated case-insensitively and ordered by junction position |

List files contain one name per line, no header. Surrounding whitespace is removed; blank lines and lines beginning with `;` are skipped. Remaining line content is the name, so this is not the `.inp` tokenizer and inline list comments are not stripped. Repeated names after case folding are rejected with both line positions. A nonempty value other than the exact keyword is treated as a filename.

The `.inp` reader strips from the first semicolon, splits whitespace with quoted-token handling, and recognizes case-insensitive section prefixes such as `[JUNC`, `[COORDINATE`, `[INFLOW`, and `[POLLUT`. It reads repeated sections rather than stopping at blank lines. Legacy classification first gathers pollutant names; a constituent matching a pollutant is not FLOW even if named `FLOW`. Otherwise a case-insensitive `FLOW` prefix qualifies, including `FLOWRATE`.

Sources: [tokenizer and section reader](../../src/swmm_triton.h#L188-L281), [resolution and list format](../../src/swmm_triton.h#L283-L396), [runtime declaration selection](../../src/swmm_triton.h#L1916-L1954).

## Engine validation and slot ownership

Rank zero resolves every selected name against the started engine and refuses unknown nodes or anything other than JUNCTION. Engine indices must strictly increase. Legacy mode additionally verifies each selected node has a FLOW inflow and that the selected count equals the engine's FLOW set. Declared modes intentionally disable those FLOW-membership/count restrictions: a declared junction need not have an external FLOW series.

The adapter calls `routing_setCouplingNodes` with the validated engine index order before stepping, replaying, or restoring, and aborts if registration fails. It documents ordinary external FLOW at a declared node as additive, not a change to the declared set. The snapshot handoff uses `routing_exportInflowNodeDepths` to fill the same coupled slots. `routing.c` is absent from this checkout; these are adapter/API contracts, not a verification of the engine's injection or export implementation.

Sources: [slot activation](../../src/swmm_triton.h#L3266-L3273), [depth export handoff](../../src/swmm_triton.h#L5118-L5129).

## Grid placement, units, and rims

Coordinates are used as read and must already share the DEM coordinate system; SWMM flow-unit selection does not transform map coordinates. Declared nodes missing a `[COORDINATES]` entry are refused; the legacy branch retains its older missing-coordinate behavior. Cell indices use the implemented `ceil(... + 1e-16) - 1` rules, with the Y calculation reversing from lower-left coordinates into raster rows. Out-of-domain positions are rejected. Partition row counts determine the owning rank, and ghost offsets determine the local flattened cell index.

The exchange kernel uses metres, seconds, and cubic metres per second internally. It books SWMM exchange as `-flow / FT3_TO_M3_FACTOR` in cubic feet per second, positive into the sewer. The adapter consumes the returned depths as metres; the exchange kernel compares them directly with metre-valued surface and rim depths. Engine elevation/full-depth getters for CFS, GPM and MGD models are converted from feet with `0.3048`; SI getter lengths are unchanged. Coordinates do not undergo this conversion.

Default exchange rim depth comes from the engine's full depth, so a crown-raised junction is not incorrectly coupled at its raw input depth. For SI models, the parsed depth token is retained when it agrees within the implemented relative tolerance, preserving benign last-bit behavior. US models always use converted engine depth. With `swmm_node_rim_from_dem=1`, the model replaces the exchange rim depth with DEM elevation minus engine invert; nonfinite/NODATA cells or cells at/below invert are collectively rejected. This changes the exchange-side rim array, not the engine getter contract.

`swmm_dem_rim_exempt_nodes` uses the same name-list syntax. Each listed coupled node keeps its original full-depth-based rim and skips DEM validity and invert checks for that rim. Empty lists do nothing. Duplicates, noncoupled names, and a nonempty list without the DEM-rim route are refused.

With no `swmm_manhole_table`, `manhole_diameter` and `manhole_loss` apply to every selected node. A table replaces both constants for all nodes: one whitespace-separated `node diameter_m loss` row per selected node, with case-insensitive names, no header, and only blank or semicolon-leading lines skipped. Diameter must be finite and positive; loss finite and nonnegative. Duplicate, unknown, and missing rows are refused rather than filled from constants. Diameters above the cell size warn in either mode. The values follow their nodes to the owning ranks.

Sources: [coordinate lookup](../../src/swmm_triton.h#L2677-L2724), [grid ownership](../../src/swmm_triton.h#L2797-L2866), [cell-index formulas](../../src/swmm_triton.h#L4990-L4999), [table validation](../../src/swmm_triton.h#L409-L561).

## Default exchange law and shared-cell limits

Let surface depth be `h`, sewer depth be `d`, and exchange rim depth be `r`. The helper's signed `flow` is positive **into the surface**:

- Wet surface with `d <= r`: negative weir-type drainage using manhole perimeter.
- Wet surface with `r < d <= r + h`: negative orifice drainage from surface to sewer.
- `d > r + h`: positive orifice return from sewer to surface.

Every exchange becomes a cell-depth increment `flow * dt / cell_area`; the booked SWMM rate reverses sign and converts volume units.

Several nodes may occupy one surface cell. `build_coupled_cell_index` groups them, and the device kernel launches one thread per **cell**, avoiding competing writes. Every node in a shared cell evaluates its raw flow against the same pre-exchange depth. If their net exchange would make depth negative, only surface-draining flows are scaled together, using the prior cell water plus same-step sewer returns; incoming flows are not rationed. Scaling is clamped to `[0,1]`, depth becomes zero on that negative-depth branch, and momentum is zeroed below `hextra`. Each node retains its own booked exchange.

A single-node cell takes the preserved single-node arithmetic path. Its tiny-depth clamp uses `EPS12` inside the `hextra` branch and books the exact removed cell volume. The several-node branch instead activates volume limiting only below zero; do not infer identical near-zero arithmetic between these paths.

With `swmm_diag_exchange_hold=1`, the kernel also records the pre-exchange surface depth and the held SWMM depth it actually read. Shared-cell nodes report the common pre-exchange surface depth and limiter scale; the scale multiplies draining flows only. For a single-node cell the reported scale is `1`, even when its separate `EPS12` clamp changes the booked rate. These are diagnostic outputs, not inputs to `swmm_step` or changes to the hydraulic state. The [capture suite](../../test/exchange_hold_capture_suite.sh#L367-L409) recomputes booked flows from the captured depths and checks both branches.

Sources: [flow cases, limiter and launch](../../src/swmm_triton.h#L5049-L5179), [capture and solve calls](../../src/triton.h#L3443-L3518).

## End-of-step exchange

`swmm_exchange_end_of_step=1` replaces the start-depth law with a shared end-depth solve, without moving exchange after `swmm_step`. The default is `0`; only `0` and `1` are accepted. A coupled build rejects the enabled option with coupling interval above `1`, nonzero lag or substepping, a positive checkpoint ID, or `swmm_diag_exchange_hold=1`.

Each junction receives $A$ (m², area used by the preceding SWMM step) and $S$ (m²/s, pipe response). Rank zero retrieves these coefficients in engine slot order, with initial $A$ equal to SWMM's minimum surface area and initial $S=0$. It also reads initial junction depth and converts it to metres. At startup and after each live solve, rank zero maps $A$, $S$, and depth back to the rank-packed layout and scatters them. A getter count mismatch aborts. Ranks with no local nodes still enter the scatters; only owners copy $A$, $S$, depth, and their locally computed $P$ to the device.

$P$ estimates other junction inflow (m³/s). It starts at zero; subsequent steps use the last level change $\Delta y$, actual step length $\Delta t_0$, and booked exchange $q_0$ converted back to m³/s: $P=\Delta y(A/\Delta t_0-S/2)-q_0$ for $A>0$, otherwise $-q_0$. At a candidate shared depth $h_1$, each junction's predicted sewer level is $y+R(q+P)$. The cell bisects its volume residual; if the balance would require a negative depth, it scales only withdrawals. It writes the depth from the same volume sum it books as per-node rates in ft³/s, positive into SWMM. See [surface numerics](../concepts/shallow-water-numerics.md) for the weir/orifice branches and the limiter.

Sources: [startup refusals](../../src/triton.h#L471-L493), [variant guards](../../src/swmm_triton.h#L793-L820), [initial coefficients and depth](../../src/swmm_triton.h#L3156-L3175), [initial redistribution](../../src/swmm_triton.h#L3270-L3284), [local history](../../src/swmm_triton.h#L2360-L2399), [device transfers](../../src/triton.h#L3413-L3441), [live retrieval and scatter](../../src/triton.h#L3526-L3562), [cell residual and booking](../../src/swmm_triton.h#L5181-L5298).

The [cell unit cases](../../test/unit/test_exchange_end_of_step.cpp#L120-L346) test shared depth, available water, and unequal step lengths. The [coupled review](../../test/test_review_end_of_step_second.py#L31-L73) checks CTest selection and, with one rank, guards against a successful run reporting bogus hold depths. Neither establishes multi-rank equality.

## Gather, step, scatter, enforce

On each surface step, node-owning ranks transfer held sewer depths to device, compute exchange, and return per-node rates to host. Whenever SWMM steps, every rank participates in gather and scatter, including ranks with no local manholes. Rank zero reorders the rates, logs the step, calls checked `swmm_step`, and repacks depths for scatter. Global count guards the collective region; local count guards manhole buffers. Coupling precedes `wet_dry`, halo exchange, and cross-halo enforcement.

`swmm_coupling_interval` defaults to `1` and must be at least `1`; `swmm_coupling_lag` defaults to `0` and accepts `0` or `1`. The default pair uses the direct per-step path. Otherwise every rank accumulates step count and time, and each local node accumulates exchanged volume. SWMM receives `sum(dt)` and `sum(q*dt)/sum(dt)` at the configured count, at every raster print boundary, and at the last step by default. A one-step interval passes its rate unchanged. The replay journal records those actual solve inputs.

Lag `0` makes scattered depths available to the next surface step; lag `1` delays them by one more surface step. A forced drain applies the newest depths immediately and clears the lag, so a checkpoint does not need to serialize pending depth or partial exchange accumulation. See [checkpoint and resume](../workflows/checkpoint-and-resume.md) and [snapshot architecture](../architecture/swmm-state-snapshots.md).

**Combination limits:** live collectives use `ENSIFY_COMM_WORLD`, but startup count/index gathers use `MPI_COMM_WORLD`. Dynamic repartition rebuilds generic arrays without rebuilding manhole ownership or coupling buffers; see [parallel execution](../architecture/parallel-execution.md).

Sources: [interval path](../../src/triton.h#L3233-L3364), [direct path and halo ordering](../../src/triton.h#L3377-L3634), [startup communicator](../../src/swmm_triton.h#L2892-L2911).

## Engine routing substeps, flood accounting, and ponding

`swmm_substep`, `swmm_book_surface_flood`, and `swmm_stock_ponding` each default to `0` and accept `0` or `1`. A coupled build validates them before checking `inp_filename`; a started engine receives the settings on rank zero after coupling-slot registration, before any step, replay, or restore.

`swmm_substep=1` changes work **inside** `swmm_step` when routing is active. The engine source check requires one routing-limit calculation for the adapter-supplied duration, a split into `ceil(duration / limit)` slices when the limit requires it, and a final slice adjusted to the target routing time. TRITON still gathers one exchange vector and scatters one depth vector per adapter call; the number of engine slices does not change the coupling interval or add surface evaluations. With the switch off, the engine takes the direct routing path using the supplied duration.

`swmm_book_surface_flood=1` separates the exchange by direction in SWMM accounting: positive exchange is external inflow to the sewer, and negative exchange (sewer return to the surface) contributes to Flooding Loss. The coupled node's flooding summary uses that return for volume, hours, and peak rate. Ordinary external FLOW at that node remains additive in the solve; booking it separately can change gross External Inflow and the printed Continuity Error (%) without changing net volume or hydraulic results.

The engine-only booking review checks equal exported depths and `.out` node/link series, Flooding Loss against summed negative exchange, and invariant net `External Inflow − External Outflow − Flooding Loss`. Its cases include ponding and internal substeps, with and without ordinary FLOW at coupled nodes across the fixture set. They do not establish end-to-end behavior with adapter interval/lag or driven outfalls.

`swmm_stock_ponding` changes hydraulics, not just accounting. The fork default forces nodes to be eligible for ponding, allowing depth above the rim even without a configured ponded area. Setting `1` restores the stock eligibility rule: ponding requires `ALLOW_PONDING` and a positive ponded area at that node. The engine-only no-area fixture checks that depth can exceed the rim in the default mode, that stock mode caps it and reports overflow at the pulsed junction, and that explicitly setting zero matches the default. Keep the setting unchanged on resume; see [snapshot architecture](../architecture/swmm-state-snapshots.md).

Sources: [defaults](../../src/config_utils.h#L772-L781), [validation](../../src/triton.h#L576-L653), [engine handoff](../../src/swmm_triton.h#L3266-L3281), [substep source check](../../test/substep_source_check.py#L45-L83), [booking review checks](../../test/review_1b1_booking.py#L238-L316), [ponding fixture](../../test/test_review_f2_stock_ponding.py#L9-L21), [ponding assertions](../../test/test_review_f2_stock_ponding.py#L165-L181).

### Averaged junction area

`swmm_node_area_mean` is a separate SWMM dynamic-wave setting, not a surface exchange law. It defaults to `0`, accepts `0` or `1`, and is validated before SWMM startup. The host applies it after slot registration. Keep the setting unchanged on restart; it is rebuilt from configuration.

The engine-only trace fixtures specify the enabled rule for a normal part-full junction: average area evaluated at the step-start level and at the present trial level, with the `MinSurfArea` floor applied to each term for the head update and no floor for the traced raw mean. The current trial's eligibility does not depend on where its next estimate lands; the near-rim review targets this distinction. The ponded and full-pipe EXTRAN fixtures expect no trace change. These are test contracts, not a live inspection of `dynwave.c`, which is absent from this checkout.

Sources: [default](../../src/config_utils.h#L775), [host guard](../../src/triton.h#L589-L600), [engine handoff](../../src/swmm_triton.h#L3266-L3281), [inventory](../../test/inventory/snapshot_inventory.txt#L421), [engine-only trace rules](../../test/test_review_node_area_mean.py#L290-L342), [unchanged branches](../../test/test_review_node_area_mean.py#L368-L384), [near-rim review](../../test/test_review_area_mean_second.py#L6-L12).

### Experimental hydraulic switches

The seven `swmm_test_*` switches default to `0` and change dynamic-wave hydraulics, not just capture. A coupled build validates them before checking `inp_filename`: all are binary except `swmm_test_ponded_implicit`, which accepts `0`, `1`, or `2`. After slot registration, the adapter sends the switches and supplies each positive-diameter coupled node's effective area, `A_eff = πd²/4` in m², using that node's configured manhole diameter. `swmm_test_ponded_state_consistent=1` requires a positive diameter at every coupling node and excludes `swmm_stock_ponding=1`. The relaxed and implicit repairs both require `swmm_test_ponded_state_consistent=1` and cannot be enabled together. Keep the switch values unchanged on resume.

The engine-only M4 fixture specifies the switch effects through assertions on last-trial trace values:

| Switch | Relation asserted by the fixture |
|---|---|
| `swmm_test_ponded_state_consistent` | Changes in flooded depth times effective area equal changes in stored volume; ponded non-surcharged records use effective area to step. |
| `swmm_test_store_drop_booked` | A non-flooded record with ponded storage books the positive store drop divided by the routing step duration as overflow, subject to the small-flow cutoff. Reported flood volume rises in the fixture. |
| `swmm_test_min_surfarea_off` | Uses a positive link surface area as-is and retains the minimum-area rule otherwise. |
| `swmm_test_relaxation_converged` | On normal records with multiple trials, uses the unrelaxed pre-clamp depth estimate instead of blending it with the last trial's depth. |

The fixture exercises the switches individually and compares the all-off arm with not setting the switches, including trace, `.out`, and report comparisons. These are test assertions, not verification of the pruned engine implementation or of end-to-end coupled behavior. The node trace and conduit attribution switches instead read or record diagnostics; see [outputs and diagnostics](../workflows/outputs-and-diagnostics.md).

Sources: [parsed defaults](../../src/config_utils.h#L791-L797), [validation and incompatibilities](../../src/triton.h#L653-L695), [ponding combination checks](../../src/swmm_triton.h#L916-L923), [slot, switch, and effective-area handoff](../../src/swmm_triton.h#L3266-L3348), [M4 trace relations](../../test/test_review_m4_switches.py#L289-L365), [M4 single-switch and all-off comparisons](../../test/test_review_m4_switches.py#L384-L464).

The engine-only M7 fixture specifies the three repair switches:

| Switch | Hydraulic behavior covered by the fixture |
|---|---|
| `swmm_test_ponded_relaxed=1` | After the first trial, the flooded depth is halfway between the previous trial depth and the effective-area law depth (`rim + stored volume / A_eff`). |
| `swmm_test_ponded_implicit=1` | For held ponded nodes in the full-pipe case, the implicit correction uses the storage residual and both effective area and pipe response. The fixture covers existing store, entry across the rim, and an empty store; it checks that a converged held record agrees with the store within `A_eff × head tolerance`. |
| `swmm_test_ponded_implicit=2` | Uses the implicit step but retains the engine's ordinary convergence test rather than requiring held-store agreement. This is a test mode: the ponded-chain fixture requires it to fail qualification in the filled phase. |
| `swmm_test_crown_area_off=1` | Removes the old surface-area blend from the surcharge denominator just above the pipe crown, leaving `sumdqdh` in the fixture. It does not require either ponding repair. |

Node-volume capture is separate: when enabled, either ponding repair selects the `DNV3` agreement columns; the crown switch alone leaves `DNV2`. The M7 engine and open-loop checks do not exercise the coupled writer. See [snapshot architecture](../architecture/swmm-state-snapshots.md) for the journal boundary.

Sources: [mode 2 convergence contract](../../src/config_utils.h#L254-L260), [implicit step and held-store convergence](../../test/test_review_m7_repair_switches.py#L316-L379), [crown and relaxed fixtures](../../test/test_review_m7_repair_switches.py#L386-L425), [filled-chain qualification](../../test/test_review_m7_repair_switches.py#L470-L485), [fixture scope](../../test/test_review_m7_repair_switches.py#L29-L34), [coupled capture format selection](../../src/swmm_triton.h#L3948-L3958), [open-loop volume format checks](../../test/test_review_m7_repair_switches.py#L592-L617).

### Volume-exact storage and full-area momentum

`swmm_node_volume_exact` and `swmm_slot_full_area_flow` are independent, opt-in engine settings. Both default to `0`, accept only `0` or `1`, and require `SURCHARGE_METHOD SLOT` when enabled. Volume-exact mode excludes stock ponding, ponded-state consistency, store-drop booking, and either ponding repair. The engine also refuses a Type1 pump drawing from a non-storage node. The host still exchanges the same ordered rates and depths on the existing schedule; these switches change the hydraulic solution inside SWMM, not the surface exchange law.

Volume-exact mode adds shaft storage to the junction balance rather than using the minimum surface area only as a floor. Storage nodes retain their own storage curves. SWMM computes changes in conduit water from the actual end geometry and charges those changes to the end nodes. If only one end has surface area, it receives the entire change. Each trial corrects depth using the volume still unstored after node storage and pipe charges. This branch takes precedence over the averaged junction area rule even when `swmm_node_area_mean=1`. After the solve, the remaining signed volume is carried into the next routing step rather than discarded. Volume-exact mode uses a narrow slot with storage area integrated from the crown cutoff.

Full-area flow instead caps the area used in closed-conduit momentum at the full section area and leaves slot storage intact. It can be enabled without volume-exact mode. `swmm_diag_conduit_momentum` is a separate capture, not a hydraulic switch. The standalone driver also exposes `--node-volume-parts` to isolate the four components and `--test-slot-width` to override slot geometry above the crown cutoff; neither is a coupled configuration key.

The mechanism above was checked against Git `HEAD` at `external/swmm/src/solver/dynwave.c` (`setNodeDepth`, `chargeNodes`, `closeNodeStores`) and `dwflow.c` (momentum area and slot geometry), which are absent from the working tree. [Volume-exact qualification](../../test/test_node_volume_exact.py#L7-L25) and [the review fixtures](../../test/test_review_node_volume_exact.py#L39-L87) use the standalone driver for closed-chain and critical-end balance, momentum, pump refusal, and split-run coverage; those are not coupled MPI tests.

Sources: [defaults](../../src/config_utils.h#L774-L790), [coupled validation](../../src/triton.h#L603-L625), [incompatible settings](../../src/swmm_triton.h#L899-L911), [engine handoff and errors](../../src/swmm_triton.h#L3314-L3328), [routing-state inventory](../../test/inventory/snapshot_inventory.txt#L602-L610), [driver-only controls](../../test/openloop/openloop_driver.c#L52-L61), [momentum capture](../../src/swmm_triton.h#L4114-L4157).

## Driven fixed-stage outfalls

`swmm_driven_outfalls` names `FIXED` SWMM outfalls in a separate list; an absent key or a file listing no names disables the feature. A nonempty list requires at least one coupled junction elsewhere in the model. Each outfall stays an outfall, must have exactly one connected link, and needs its own in-bounds cell with a valid DEM elevation, distinct from all manhole and other driven-outfall cells. Case-folded duplicates and non-`FIXED` nodes are refused. Multi-rank dynamic decomposition is refused because a repartition would invalidate outfall cell indices.

The owner samples `DEM + h` when `h >= hextra`, otherwise the outfall invert. On a SWMM solve step the stages are reduced to rank zero after the manhole-flow gather and passed to the engine in model length units before solving.

With `swmm_substep=1`, rank zero divides each link's tracked signed volume over the routing slices by the **SWMM call duration**. That duration can span several surface steps in interval mode. With substepping off, the adapter reads the instantaneous link rate as before. It corrects for link orientation and converts the rate to m³/s. Positive discharge leaves for open water without adding surface water; negative discharge becomes a positive backflow request.

Rank zero broadcasts the request after the depth scatter. Owners apply the held rate before wet/dry on each surface step, using that surface step's duration and capping removal at the cell's available water. The cap limits surface removal, not the SWMM solve that already ran. The stage journal records each SWMM step; the surface balance distinguishes actual removal from the unmet request. The [driven-outfall review](../../test/test_review_1a2_driven_outfall.py#L129-L152) exercises the diagnostic check with a case that distinguishes a volume-weighted rate from the last substep's rate. See [outputs and diagnostics](../workflows/outputs-and-diagnostics.md) for capture formats.

Sources: [engine link validation](../../src/swmm_triton.h#L3287-L3357), [track registration](../../src/swmm_triton.h#L2638-L2648), [stage and flow adapter](../../src/swmm_triton.h#L3367-L3424), [surface limiter](../../src/swmm_triton.h#L1506-L1539), [interval solve and distribution](../../src/triton.h#L3091-L3151), [stage sampling and backflow application](../../src/triton.h#L3466-L3546).

## Startup and runtime failures

Before `swmm_open`, rank zero rejects input/report/output names exceeding `MAXFNAME`, checking the input as given and its resolved form where applicable. `swmm_open`, `swmm_start`, and live `swmm_step` return codes reach `stop_on_swmm_error`. Nonzero results print the API call, code, and engine message and abort `ENSIFY_COMM_WORLD`, preventing peers from hanging at later collectives.

Startup calls additionally close SWMM to flush its report and echo actual `ERROR {digits}` lines; per-line input errors also include the rejected following input line. A report that cannot be read produces an explicit diagnostic. Step failures do not close mid-routing through this startup-only path. Normal finalization closes exchange history, ends SWMM, writes its report, and closes it on rank zero.

Sources: [path and startup checks](../../src/swmm_triton.h#L2532-L2572), [checked interval step](../../src/triton.h#L3165-L3171), [checked default step](../../src/triton.h#L3333-L3339), [abort behavior and finalization](../../src/swmm_triton.h#L2749-L2788).

## Tests and older README restrictions

The README's claims that coincident nodes cause an error and that coupling should be restricted to one or two MPI ranks are not the current implementation contract. Shared-cell mapping is accepted and tested. The coupled resume suite contains eight-rank SEQ/PAR comparison legs and a sixteen-rank completion/report regression where rank zero owns no manhole. These are executable scenarios, not a universal scaling or backend guarantee, and they were not run as part of writing this page.

Focused tests cover declaration precedence/list parsing, legacy token/section behavior, engine-order checks, rim/unit helpers, shared-cell volume accounting, and startup refusal when no nodes are coupled. The shared-cell review test targets conservation when the would-be depth is a tiny **nonnegative** value below `EPS12`. Its commentary describes an older zeroing condition; the current kernel limits only negative depth. Read the actual condition rather than treating that comment as a current failure report. The review assertion measures surface volume change plus booked sewer volume against a scale-aware tolerance, not full-network mass conservation.

Sources: [older README wording](../../README.md#L137-L142), [declaration assertions](../../test/unit/test_coupling_declaration.cpp#L88-L148), [parser and rim/unit assertions](../../test/unit/test_coupled_list.cpp#L125-L158), [shared-cell assertions](../../test/unit/test_coupled_cells.cpp#L127-L235), [review fixture and residual](../../test/unit/test_coupled_cells_review.cpp#L52-L115), [zero-node runtime fixture](../../test/unit/test_zero_node_refusal.py#L2-L35), [MPI suite](../../test/coupled_resume_suite.sh#L194-L240).

Focused fixtures cover [table parsing and assignment](../../test/unit/test_manhole_table.cpp), [interval state and lag](../../test/unit/test_coupling_interval.cpp), and [driven stage, flow and journal helpers](../../test/unit/test_driven_outfall.cpp). The [DEM-rim exemption test](../../test/unit/test_dem_rim_exemption.cpp) checks source structure; the [driven-outfall case checks](../../test/coupled_case_outfall/outfall_checks.py#L8-L31) compare stages, continuity totals and balance residuals.

Continue with [build/backends](../operations/build-and-backends.md), [input configuration](../workflows/configuration-and-inputs.md), [surface numerics](../concepts/shallow-water-numerics.md), or [regression and resume testing](../testing/regression-and-resume.md).
