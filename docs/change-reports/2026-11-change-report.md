# TRITON-SWMM: coupling diagnostics, a manhole table, a driven-stage open-water outfall and a neutrality suite, change report

This work set out to make the coupled TRITON-SWMM model observable and to add three coupling features, without changing any hydraulic result unless a new key is set. The set is nine code commits, `02e82ce5..db2c4cc`, on top of `02e82ce5`, which is `faba2232` plus one commit that only edits `.gitignore`. `faba2232` is the tip of `triton-swmm` as ORNL holds it. This report is the last commit of the series. The fork is at https://github.com/lassiterdc/triton/tree/main.

## 1. Purpose and authorship

This document accompanies a third set of changes in this fork. The two earlier sets are dated 2026-10-06 and 2026-10-24. Like the earlier two, this set came out of using coupled TRITON-SWMM, configured with `-DTRITON_ENABLE_SWMM=ON`, for surface and sewer flood simulation, by one person who is not a TRITON maintainer. The work diagnoses the cost and behaviour of coupled runs and represents an open-water outfall in a coupled model.

No question here needs answering and no response is expected. The commits hold the code. Beyond the commit messages, the report gives:

- the reasons the set has its shape;
- the commits that can change a result, and by how much where a measurement exists;
- what was verified and what was not;
- what was found in the tree and left in place.

Where the report repeats a commit message, it does so only to give a reader the scope without opening the commits.

Everything here is self-contained. No other file needs to be read. The tooling used is named under the last heading.

---

## 2. At a glance

Eight commits add capability, and S8 adds tests. Two small bug fixes sit inside the first commit. Labels S1 to S9 are used throughout. "Result change" says whether a result produced by `faba2232` changes.

### Bug fixes

- **Two, both inside S1 `55e3f24`.** `write_times` allocated its per-category timer arrays and never freed them, and S1 adds the `delete[]` calls. The timer start and stop calls looked up their category around the clock reads, so lookup time surfaced in the `Other` column of `performance.txt` as an unattributed gap, and S1 reads the clock first. Result change: none.

### New capability

- **S1 `55e3f24`: three timers and the capture-file writer.** The `SWMM_SOLVE`, `SWMM_LOG` and `DIAG` timer categories, and `src/diag_log.h`, the writer that every later capture uses. `performance.txt` grows from 14 to 17 columns. Result change: no hydraulic result changes, and the layout of `performance.txt` does.
- **S2 `e82504c`: `swmm_coupling_interval` and `swmm_coupling_lag`.** SWMM steps once per N TRITON steps, and its depths can reach the surface one step later. Result change: none at the defaults, and any other value changes hydraulics by design.
- **S3 `536fd46`: the step-limiting cell of every step, with `diag_dt_limiter`.** Result change: none.
- **S4 `1c960aa`: open-edge fluxes and the domain mass balance, with `diag_domain_balance`.** Result change: none.
- **S5 `135a583`: per-rank wet-cell counts, with `diag_wet_cells`,** and the unit tests of S3, S4 and S5. Result change: none.
- **S6 `e3a6f4c`: per-step SWMM capture.** The vendored SWMM source stores per-step convergence state and per-node path-3 volumes and exposes them through accessor functions in `swmm5.h`, and TRITON writes them to binary files. Result change: none when the keys are off, which is the default.
- **S7 `053c775`: a per-node manhole diameter and loss coefficient table, with `swmm_manhole_table`.** Result change: none with the key empty, and none for a table that equals the two existing constants. Any other table changes hydraulics by design.
- **S9 `db2c4cc`: a driven-stage open-water outfall, with `swmm_driven_outfalls`, and a per-node DEM-rim exemption, with `swmm_dem_rim_exempt_nodes`.** Result change: none when the keys are absent.

### Test-only

- **S8 `8dd8b9f`: the neutrality suite.** A script that compiles `faba2232` and the tip with the same flags and compares their outputs byte for byte on a fixed coupled case, with its comparator, the case itself and changes to the coupled resume suite. Result change: not applicable.

### Five notes beyond the list

- **Every new behaviour is off by default.** A cfg that does not name a new key behaves as before, and the commit messages state that a run without the keys is byte-identical to `faba2232`. The suite of S8 is the instrument designed to check that claim, and this report records no run of it. Section 6 gives the detail.
- **`performance.txt` changes shape.** It has three more columns, in new positions, so a reader that selects columns by position needs a change. Section 5 gives the header.
- **Per-commit compilation has not been run.** It is a pending check on a university cluster. Section 6 gives the detail.
- **S6 edits the vendored SWMM source.** The edits are `dynwave.c` +193/−1, `swmm5.c` +92/−1, `swmm5.h` +12, and `funcs.h` +11, and they add to what any later update of `external/swmm` has to reconcile.
- **The driven outfall refuses a dynamic partitioning of the domain on more than one rank.** Section 7, item 4, gives the cause.

---

## 3. Base, range and trailers of the set

The nine commits are `02e82ce5..db2c4cc` on the fork. `02e82ce5` is `faba2232` plus `.gitignore` lines for three files that local tooling writes into a checkout. Measured on the fork: `git diff faba2232 02e82ce5` is `.gitignore | 8 ++++++++` and nothing else. Every statistic measured against `02e82ce5` therefore differs from the same statistic measured against `faba2232` only by those eight lines.

`faba2232` is the tip of `triton-swmm` at ORNL. The branch tip was read with `git ls-remote` on 2026-11-25, when the branch pointed at `faba223212408f04b7a3dbf6580adedf4a4e6b13`, the same commit. The set therefore sits on the upstream tip, and no upstream change has landed since the base.

Against `02e82ce5` the nine commits change 64 files: 50 added and 14 modified, +16,094/−89. Against `faba2232` the figure is 65 files, +16,102/−89. Twelve files under `src` and `external` carry +4,186/−22, and 52 files under `test` carry +11,908/−67. Four of the twelve are in the vendored SWMM tree: `dynwave.c` +193/−1, `swmm5.c` +92/−1, `swmm5.h` +12, and `funcs.h` +11.

Each commit carries one or more `Curated-from:` trailers, the form used in the earlier set, naming the commits of the working branch that it folds. Across the nine commits there are 68 trailers naming 68 distinct commits. They are the non-scaffolding commits between `faba2232` and `7ef072f4`, the tip of the fork's `develop` branch, called the working branch in this report. S9 also carries a `Landed-branch:` trailer. The folded commits stay on the working branch, with their own longer messages, for anyone who wants the history behind one change. This report folds no commit and carries no trailer.

Line endings matter if the set is applied as patches. `src/swmm_triton.h`, `src/config_utils.h`, `src/constants.h`, `src/output.h` and `src/supertimer.h` use CRLF throughout. `src/triton.h`, `src/diag_log.h`, `src/diagnostics.h` and the SWMM source files use LF. `git am` has a `--keep-cr` option for the first group.

The tip tree equals the working branch at `7ef072f4`, apart from 41 paths that hold the wiki and editor tooling of that branch. Measured: `git diff db2c4cc 7ef072f4`, excluding `openwiki`, `.omp`, and `.openwikiignore`, is empty.

---

## 4. Contents of the change set

The commits in order, with the effect of each on results stated against `faba2232`. The file and line columns are measured with `git show --shortstat` on each commit.

| # | Commit | Files | Lines | Content | Result change |
|---|---|---|---|---|---|
| S1 | `55e3f24` | 10 | +1,472/−15 | Timers `SWMM_SOLVE`, `SWMM_LOG`, `DIAG`; `diag_log.h`; two bug fixes | None; `performance.txt` gains three columns |
| S2 | `e82504c` | 6 | +1,140 | `swmm_coupling_interval`, `swmm_coupling_lag` | Only when set |
| S3 | `536fd46` | 6 | +502/−1 | `dt_limiter.bin` | None |
| S4 | `1c960aa` | 4 | +505 | `edge_flux.bin`, `domain_balance.csv` | None |
| S5 | `135a583` | 7 | +987/−16 | `wet_cells.csv`; tests of S3, S4 and S5 | None |
| S6 | `e3a6f4c` | 15 | +2,840/−14 | Per-step SWMM capture | None when off |
| S7 | `053c775` | 6 | +1,010/−6 | `swmm_manhole_table` | Only for a table that sets other values |
| S8 | `8dd8b9f` | 16 | +3,115/−58 | Neutrality suite, comparator, fixed coupled case | Test-only |
| S9 | `db2c4cc` | 31 | +4,567/−23 | `swmm_driven_outfalls`, `swmm_dem_rim_exempt_nodes` | None when absent |

### Shape of the set

Each commit is one self-contained change, so a reader can follow a feature and its tests as a unit. The tests of a feature sit in its own commit. The exception is S5, which carries the unit tests of S3, S4, and S5 together, and S8, which carries the neutrality cases for all of them. The nine commits are curated from 68 commits of the working branch. That history includes repairs and merges that a reader of the final code does not need. Each commit has a single message that says what the change does, and the trailers keep the way back to the originals.

The order matters in two places. S1 comes first because every later capture writes through its `diag_log.h` and charges its time to its `DIAG` timer. S8 comes after the captures it checks and before S9, so the neutrality cases N14 and N15 that S9 adds extend a suite that already exists.

The commits that can change a result by design are S2 and S7, when their keys are set, and S9, through the driven outfall when it is listed. Every other commit changes no result, and the suite of S8 is how the fork checks that.

### The capture design in S1 and S3 to S6

Every capture writes through one writer, `diag_log::capture_file`, so the resume rule lives in one place. A capture file starts with a 16-byte header holding a magic number, a version of 1, a value width of 8, and an item count. A clean start truncates the file and writes the header. A resume from checkpoint time t_k truncates the file to its last complete record at or before t_k, so the capture files of a resumed run end up byte-identical to those of an uninterrupted run. The unit tests cut each file at every byte offset of its final record to check that.

All captured work is bracketed by the new `DIAG` timer, a top-level category, so the cost of capturing does not land in `Compute` or `MPI`. The per-rank identity `Compute + MPI + IO + SWMM + Resize + DIAG + Other = Simulation` is a file-integrity check only. It holds by construction of `Other`, so it detects a mis-ordered or malformed file and does not detect capture work charged to the wrong category. The timer differential of the neutrality suite is the check for that.

- **S3** records, for every step, the global row and column of the cell whose step size is the global minimum, with its rank and local index, found by an `MPI_MINLOC` reduction. On a tied minimum the interior cell wins over a ghost-ring twin, and a unit test pins that rule.
- **S4** writes the flux across every open edge for every step into `edge_flux.bin`. For each print interval it writes a balance into `domain_balance.csv`: storage change, boundary terms, the SWMM exchange and a residual. Every term is positive into the domain.
- **S5** writes the count of wet cells per rank at every print instant.
- **S6** writes `swmm_step_diag.bin`, with per coupled SWMM step the trials, the non-converged nodes, the path-3 volume sums and the link volume, and `swmm_node_path3.bin`, with the same volumes per print interval and node. It optionally writes `swmm_node_path3_step.bin` and `swmm_link_flow_diag.bin`, with link flow in cubic feet per second. On the SWMM side, `dynwave.c` stores the per-node path-3 volume, `DiagPath3`, and the convergence state of each step.

### The coupling interval and lag in S2

`swmm_coupling_interval` set to N steps SWMM once per N TRITON steps, with the summed time step and the mean exchange of the N steps. A forced SWMM step at each print instant keeps every checkpoint whole, and an end-of-run drain makes SWMM reach the run end time. `swmm_coupling_lag` set to 1 applies the SWMM depths from the second step after the SWMM step instead of the next one. The defaults of 1 and 0 leave the exchange as it was. Any other value changes hydraulics by design: the surface sees sewer depths later, and the sewer sees surface water in lumps.

### The manhole table in S7

`swmm_manhole_table` names a file with one coupling node per line, giving its name, its diameter in metres, and its loss coefficient. Values are assigned by case-folded node name in `read_inp_file` before `process_swmm_node_locations`, so each value travels with its node to the rank that owns it. With the key empty, the existing constant fill with `manhole_diameter` and `manhole_loss` runs. TRITON fills nothing that the table does not name.

A run stops on every rank and names the file and line for any of these:

- an unreadable file;
- a malformed line;
- a diameter not above zero;
- a negative or non-finite loss coefficient;
- a repeated name;
- a name that is no coupling node;
- a coupling node with no row.

### The driven-stage outfall and the rim exemption in S9

`swmm_driven_outfalls` names fixed-stage SWMM outfalls that stay outfalls and are not coupling nodes. Before each SWMM step TRITON sets the stage of such an outfall to the water-surface elevation of the DEM cell that holds it, `z_cell + h`, or to the invert of the outfall where the cell is drier than `hextra`. Surface water enters the sewer through the outfall one way. The water that the stage pushes in is taken from the cell, and the water that the sewer discharges there leaves the domain. The domain balance of S4 gains two columns: `outfall_backflow_m3` and `outfall_backflow_deficit_m3`, only when the key lists a node. The deficit is the backflow that the cell could not give. The stage series is written to `outfall_stage.bin` with a `.nodes` sidecar.

`swmm_dem_rim_exempt_nodes` names coupling nodes that the `swmm_node_rim_from_dem` loop skips, so a listed node keeps the full depth that SWMM gives as its rim. A nonempty list while `swmm_node_rim_from_dem` is off is refused, because the key has no effect then.

### The neutrality suite in S8

`test/diagnostics_neutrality_suite.sh` compiles the baseline and the tip with the same flags and compares them byte for byte on the fixed coupled case in `test/coupled_case`. The comparison covers the `H`, `QX`, `QY`, and `MH` rasters, the exchange side-file, the SWMM `.out` file, and the flow-routing continuity block of the `.rpt` file. The suite runs cases N1 to N15 with every capture off and on, on one rank and on eight, on CPU and, when a compile recipe is given, on an A100 GPU.

Each case has must-fail mutants for every break that it names. A per-rank timer differential in `test/neutrality_compare.py` bounds the MPI allowance by the DIAG gap between ranks. Two arms are reported `BLIND` and never `PASS`, because the instrument cannot detect their break: the T-R pair in N7 and the T-D2 lag arm in N12. Cases N14 and N15, and their own case directory `test/coupled_case_outfall`, arrived with S9.

---

## 5. New cfg keys, and changes in the coupled resume suite

All keys are read through `argsd`, so an absent key gives the previous behaviour. Eleven keys are new in released configurations, and more keys exist only when a test-only compile definition is on.

| Key | Default | Commit | Effect of setting it |
|---|---|---|---|
| `swmm_coupling_interval` | `1` | S2 | SWMM steps once per N TRITON steps |
| `swmm_coupling_lag` | `0` | S2 | `1` applies the SWMM depths from the second step after the SWMM step |
| `diag_dt_limiter` | `0` | S3 | `1` writes `dt_limiter.bin` |
| `diag_domain_balance` | `0` | S4 | `1` writes `edge_flux.bin` and `domain_balance.csv` |
| `diag_wet_cells` | `0` | S5 | `1` writes `wet_cells.csv` |
| `swmm_diag_steps` | `0` | S6 | `1` writes `swmm_step_diag.bin` and `swmm_node_path3.bin` |
| `swmm_diag_node_path3_per_step` | `0` | S6 | `1` writes `swmm_node_path3_step.bin` |
| `swmm_diag_links` | empty | S6 | A path to a list of link names, or `ALL`; writes `swmm_link_flow_diag.bin` |
| `swmm_manhole_table` | empty | S7 | A path to a table of node name, diameter and loss coefficient |
| `swmm_driven_outfalls` | empty | S9 | A path to a list of fixed outfall names |
| `swmm_dem_rim_exempt_nodes` | empty | S9 | A path to a list of coupling node names; needs `swmm_node_rim_from_dem=1` |

The `swmm_` keys exist only in a coupled configuration. The three `diag_` keys exist in every configuration, because their capture files do. The test-only keys are `diag_test_busywait_us`, `diag_test_skew_us`, `diag_test_pause_id`, `diag_test_pause_s`, and `diag_test_pause_at`. Each is read only when its `TRITON_DIAG_TEST_*` compile definition is set, and no released configuration sets one.

**`performance.txt`.** The header grows from 14 to 17 columns:

`%Rank, Compute, MPI, IO, Resize, SWMM, SWMM_XFER, SWMM_MPI, SWMM_STEP, SWMM_OTHER, SWMM_SOLVE, SWMM_LOG, DIAG, Other, Simulation, Init, Total`

`SWMM_SOLVE` and `SWMM_LOG` are children of `SWMM_STEP`. They are reported beside the SWMM columns and subtracted nowhere. They are measured on rank 0 only, like `SWMM_STEP`, and `DIAG` differs by rank. The `Average` entry of those three columns is therefore not a per-rank value, and a reader of this file should use the rank rows. A comment above the header in the source says that readers select this exact header string, so reordering it breaks them.

**`test/coupled_resume_suite.sh`.** The suite stops reading the `benchmark/` data, which is not in the repository. It takes its case from `test/coupled_case`, the fixed coupled case that S8 adds, so it is self-contained. Its checkpoint numbers are derived from the cfg of the case. The checkpoint count is `sim_duration / print_interval`, the mid-run resume is a quarter of that count, the second hop of the chain is twice the mid-run value, and the last checkpoint is the count.

The suite runs with one Kokkos OpenMP thread per rank, because its MPI section hung on eight ranks without that. The cause was not diagnosed, and oversubscription is suspected. A new section H compares every capture file of a resumed run with the clean run, byte for byte, and the comparison runs on one rank and on eight ranks. Section G expects 17 columns and checks that the new ones are consistent: `SWMM_SOLVE + SWMM_LOG <= SWMM_STEP`, and `DIAG` equal to zero with every capture off. The suite was not run for this report.

---

## 6. Verification, and its limits

State as of 2026-11-25.

### Checks that ran

The working branch at `7ef072f4` was verified against a driven outfall on a real model. The check read model output only. It used a 3.5 m Norfolk model, one flood event, two driven outfalls, 307,009 time steps, and 967 print instants at 120 s. It graded 14 behaviours: 13 verified, 1 not verified, none unchecked. The check verifies the implementation against its own specification and does not validate it against observations. It covered these points:

- The stage is the invert, or at least `hextra` above the ground of the cell, in every one of 614,018 outfall records.
- At every print instant the stage equals the ground of the cell plus the water depth, with a largest relative residual of 1.5e-16. All 1,934 outfall-instants of that run are wet, so the dry-cell branch is graded only on the one-second synthetic arm, at 8 dry instants.
- Every record whose stage departs from the tide by more than 0.5 m is classified, with none left over.
- The backflow that the stage file records equals the backflow that the domain balance books, interval by interval.
- The balance closes to 2.2e-9 m³ at worst.
- The backflow that the surface could not give is never negative and totals 238.7 m³ against 25,677.8 m³ applied.
- A replicate run writes 4,838 byte-identical capture files.
- The requested backflow minus the applied backflow equals the booked deficit to 1.9e-11 m³.
- On a small synthetic model, a driven outfall whose cell stays dry gives output byte-identical to a plain fixed outfall at its invert.
- On the same synthetic model, a wet boundary cell makes the stage follow the imposed level to the last bit.
- A synthetic fill test closes its balance, with a residual of 9.3 m³ against 17.5 m³ allowed and a final stored volume of 387 m³ against the 306.3 m³ of the full pipes. "Full" here means a link volume within 0.1 percent of 306.305 m³, after a four-hour simulated fill. A stricter bound would need about eleven hours of simulated time.
- Raising and lowering the receiving datum by 0.30 m moves the median stage by +0.30004 m and −0.30001 m, and orders the backflow as 66,305 m³, 25,678 m³ and 9,033 m³.
- The cumulative sewer discharge did not order as first expected: 191,322 m³ for the lower datum, 187,062 m³ for the base and 216,541 m³ for the higher. A higher receiving level can raise the total flux through the sewer, including its outflow, so that quantity is recorded as inconclusive and not graded.
- The unit tests of the working branch ran with no failures and with no simulation.

The tip tree of this series equals the tip of the working branch apart from the 41 tooling paths, as Section 3 measures. The verification, made at `7ef072f4`, therefore applies to the tip tree of this series.

### Checks that did not run

- **Per-commit compilation has not been run.** The check that each of the nine commits compiles on its own, with the CPU and GPU backends, on a university cluster has not run yet. Until it does, no commit short of the tip is known to compile.
- **The neutrality suite and the coupled resume suite were not run for this report.** The neutrality suite is the instrument for the claim that every new key is byte-identical when off. This report restates that claim from the commit messages and records no run of the suite. Two of its arms are reported `BLIND`.
- **The unit tests of the series were not compiled or run for this report.** The one record is the unit-test result at the tip of the working branch.

### The ceiling, stated plainly

- **One of the 14 behaviours is not verified.** It compares the totals that SWMM reports for external inflow and outflow with a per-step recompute from the capture files. The two differ by about 2e-5 relative, 16 to 18 m³ out of roughly 930,000. The cause is open. The continuity error of the report is −0.06 percent, about 3,000 times larger than that difference.
- **A sub-second print interval could not be used in the verification.** The tooling that wrote the runoff SWMM input for one arm truncated a sub-second print interval to `00:00:00`, so a first attempt at 0.25 s failed, and that arm prints at 1 s. Its stage check is graded at its 240 print instants, and 499 of its 739 records fall between print instants and are not graded to the last bit.
- **The verification covers one event at one resolution.** It does not show the driven outfall to be right at other resolutions, other events or other outfalls.
- **A median cell difference of about 0.6 m at the 3.5 m model is not attributed to the outfall representation.** The two baseline arms that would show how much of it the representation explains were not run.
- **Result magnitudes come from one real event and one synthetic model.** The effect of `swmm_manhole_table`, `swmm_coupling_interval` and `swmm_coupling_lag` on production results was not sized here.

---

## 7. Found in the upstream tree, not fixed here

Each of these is present at `db2c4cc` and, as far as the code shows, at `faba2232`. None is caused by this set, and none is repaired by it. Items 1 to 5 were first found while preparing the set of 2026-10-24. The file and line of each were checked again at `db2c4cc`, and none was rerun.

1. **A coupled run with an absolute `output_folder` stops at `swmm_open`.** The raster writer function `build_output_path` at `src/output.h:1800` to `1815` accepts an absolute folder unchanged. The function `init_swmm` at `src/swmm_triton.h:2119` and the SWMM output path at the end of `simulate` at `src/triton.h:2684` assemble theirs as `project_dir + "/" + output_folder + "/swmm/"` with no such check. An absolute folder becomes a path such as `{project_dir}//tmp/x/out/swmm/`. The earlier measurement reported `ERROR 305: cannot open report file`, and that measurement was not repeated.
2. **The vendored `runswmm` is a stub.** `swmm_run` at lines 185 to 188 of `swmm5.c` in the vendored SWMM source is `return 0;`, with the original body commented out below it. The executable that the compilation produces therefore writes no `.rpt` and no `.out`, and exits 0.
3. **`BUILD_TESTS` is one CMake cache variable shared with the vendored EPA tree.** The vendored tree declares `option(BUILD_TESTS ...)` at `external/swmm/CMakeLists.txt:44`, with the text "requires Boost", and the test gate of TRITON reads the same name at `CMakeLists.txt:103`. The `external` directory is added at `CMakeLists.txt:71`, before the test block of TRITON, so a coupled configure with `-DBUILD_TESTS=ON` also turns on the Boost-dependent component tests of EPA.
4. **`domain_decomposition=dynamic` does not carry the SWMM coupling across a re-partitioning of the domain.** `new_domain_decomposition()` at `src/triton.h:3517` is called at `src/triton.h:2617`. A comment that S9 adds in `driven_outfall_init` at `src/triton.h:3333` to `3335` states the cause for coupled nodes: their device arrays and positions go stale under a dynamic repartition, because `create_device_vectors` recreates the device vector and nothing adds them again. For that reason S9 refuses `swmm_driven_outfalls` under that setting on more than one rank, at `src/triton.h:3336`. It does not change the behaviour of the coupling that existed before.
5. **`test/reference/compare_runs_simple.py` calls two data sets bit-for-bit identical when every element differs by less than 1e-15.** The docstring at line 71 says "bit-for-bit identical", and the test at line 91 is `abs(a - b) < 1e-15`.

---

## 8. Running the new tests

```bash
mkdir build && cd build
cmake -DBUILD_TESTS=ON -DTRITON_ENABLE_SWMM=ON ..   # coupled: adds the UNIT-* tiers
make -j4
ctest --output-on-failure -j4
```

Notes on running them:

- **Unit tests.** The test executables are registered in `test/unit/CMakeLists.txt`, each as a family of `ctest` nodes named for the test case. The families are `UNIT-COUPLING-INTERVAL-*`, `UNIT-STEP-DIAG-LOG-*`, `UNIT-STEP-DIAG-LOG-REVIEW-*`, `UNIT-SWMM-STEP-CAPTURE-REVIEW-*`, `UNIT-COUPLING-INTERVAL-REVIEW-*`, `UNIT-DT-TIEBREAK-*`, `UNIT-SURFACE-DIAG-REVIEW-*`, `UNIT-SUPERTIMER-ORDER-*`, `UNIT-MANHOLE-TABLE-*`, `UNIT-MANHOLE-TABLE-REVIEW-*`, `UNIT-DRIVEN-OUTFALL-*`, `UNIT-DRIVEN-OUTFALL-REVIEW-*`, `UNIT-OUTFALL-STAGE-API-*`, `UNIT-DEM-RIM-EXEMPTION-*`, and `UNIT-DEM-RIM-EXEMPTION-REVIEW-*`. They link the vendored SWMM tree, and some read the TRITON source, so they need the coupled configure shown here.
- **Boost.** A coupled configure with `BUILD_TESTS=ON` needs Boost headers that CMake can find, as item 3 of Section 7 explains.
- **Scripts outside `ctest`.** The neutrality suite `test/diagnostics_neutrality_suite.sh`, its review scripts `test/test_timer_split_review.sh`, `test/test_neutrality_suite_review.sh` and `test/test_manhole_neutrality_review.sh`, and the Python tests `test/test_neutrality_perf_diff.py`, `test/test_t1_capture_consistency.py` and `test/neutrality_sites_review.py` are not registered with `ctest`. The neutrality suite takes `--baseline-sha` and `--test-sha`, compiles both trees with the same flags, and needs a Kokkos tree and `mpirun`. The A100 arms need a CMake flags file for the GPU compilation, and without one they are reported as skipped and never as passed. The suite compiles twice and runs at one and at eight ranks, so it belongs on a cluster.
- **After any update of `external/swmm`.** S6 adds fields to the SWMM source, and the snapshot inventory files in `test/inventory/` changed with it. The check is the command in the next block.

```bash
python3 test/inventory/regenerate_snapshot_inventory.py --solver-dir external/swmm/src/solver --check
```

---

## 9. Known limits

- **The series has not been compiled commit by commit.** Section 6 states the condition and that it is pending.
- **No result of the neutrality suite is given here,** so "byte-identical when off" is a claim of the commit messages and not a result of this report.
- **The driven outfall refuses `domain_decomposition=dynamic` on more than one rank.** A run that needs both has no route in this set. Section 7, item 4, gives the cause.
- **The coupled exchange with `swmm_coupling_interval` above 1 changes hydraulics.** The surface sees sewer depths later and the sewer sees surface water in lumps. How much depends on the model, and it was not sized here.
- **The set adds to the vendored SWMM tree.** `dynwave.c`, `swmm5.c`, `swmm5.h` and `funcs.h` carry new code marked `//TRITON`, and a later update of `external/swmm` has to reconcile it.
- **`performance.txt` has a new layout.** The three new columns sit before `Other`, so a reader that selects columns by position needs an update.
- **Two neutrality arms are `BLIND`.** The T-R pair in N7 and the T-D2 lag arm in N12 cannot detect their break, and the suite reports them as such.
- **The verification of the driven outfall covers one event at one resolution.** Section 6 gives its ceiling and the open difference in the SWMM totals.

# AI usage disclosure

Claude Sonnet 5.5 composed the commit series from the working branch, and wrote this report from measurements of the fork. A separate session of Claude Sonnet 5.5 reviewed the commit series. The author directed the work and ruled on each design question. Review of this report is recorded outside it.
