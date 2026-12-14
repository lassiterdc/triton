#!/usr/bin/env bash
# Pre-exchange depth capture suite (ctest EXCHANGE-HOLD-CAPTURE).
#
# Drives the coupled solver over a fixture written at run time from test/coupled_case_outfall (its
# cfg, its grid conventions and its hydrograph/source file shapes; the solver's own initialisation
# is not touched) and checks exchange_hold.bin, the capture of swmm_diag_exchange_hold=1, against the
# solver's own exchange law:
#
#   * each coupling node sits in its own flat still pond, at a pairwise-distinct initial depth, with
#     a pairwise-distinct manhole diameter and loss coefficient (swmm_manhole_table), so a permuted,
#     shifted or post-exchange capture breaks the law match below;
#   * two nodes share one cell whose pond is deep enough that their outflows together exceed the
#     cell's water on the first step, so the shared limiter binds;
#   * every coupling node lies in the southern half of the grid, so on a 2-rank run rank 0 owns no
#     coupling node (it owns the driven outfall's cell);
#   * one outfall (O1) is driven (swmm_driven_outfalls) and its pond is deep, so the sewer pushes
#     backflow into the surface and the T2 ledger's outfall_backflow_m3 is nonzero.
#
# Usage:  exchange_hold_capture_suite.sh <path-to-triton.exe> [suite-dir]
#
# Runs:  off1  1 rank, swmm_diag_exchange_hold absent       (the reference of the neutrality comparison)
#        on1   1 rank, swmm_diag_exchange_hold=1
#        on2   2 ranks, swmm_diag_exchange_hold=1
#        ref_int, ref_lag  swmm_diag_exchange_hold=1 with swmm_coupling_interval=2 / swmm_coupling_lag=1
#        ref_res           swmm_diag_exchange_hold=1 resumed from a checkpoint of off1
#
# The still-water tolerance of the first record's hold is STILL_WATER_TOL_M below. The law
# comparisons are made to 1e-9 relative, because the suite recomputes in Python what the solver
# computes in C++ and the two may differ in the last bits of sqrt and of fused multiply-add.
set -u

# one Kokkos OpenMP thread per rank, as the resume suite does
export OMP_NUM_THREADS=1

BIN_ABS=$(readlink -f "$1")
ROOT=$(readlink -f "${2:-$(dirname "$0")/exchange_hold_capture_run}")
REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC="$REPO/test/coupled_case_outfall"
[ -f "$SRC/TRITONSWMM.cfg" ] || { echo "no case at $SRC"; exit 2; }
MPI_LAUNCH=${MPI_LAUNCH:-mpirun --oversubscribe -np 2}
STILL_WATER_TOL_M=1e-6
SIM_DURATION=60
PRINT_INTERVAL=20

PASS=0; FAIL=0; FAILED_CASES=""
say()  { printf '%s\n' "$*"; }
ok()   { PASS=$((PASS+1)); say "PASS  $*"; }
bad()  { FAIL=$((FAIL+1)); FAILED_CASES="$FAILED_CASES
  FAIL  $*"; say "FAIL  $*"; }

rm -rf "$ROOT"
mkdir -p "$ROOT/fixture/swmm"
say "=== exchange hold capture suite: binary=$BIN_ABS root=$ROOT ==="

# ---------- the fixture ----------
python3 - "$ROOT/fixture" <<'PY' || { echo "fixture generation failed"; exit 2; }
import json, math, os, sys

d = sys.argv[1]
NR, NC, DX = 64, 48, 2.0
Z0 = 2.0              # flat ground, m
MAXDEPTH = 1.0        # every junction's maximum depth, m
POND_R = 3            # pond half-width in cells: a 7 x 7 block, so the node's cell is 4 cells from dry ground

# name, row, col, pond depth (m), diameter (m), loss coefficient. All pairwise distinct. S1 and S2 share a cell.
NODES = [
    ("A",  40, 10, 0.30, 0.40, 0.30),
    ("B",  40, 24, 0.45, 0.50, 0.40),
    ("C",  40, 38, 0.60, 0.60, 0.50),
    ("S1", 52, 24, 1.00, 1.80, 0.95),
    ("S2", 52, 24, 1.00, 1.60, 0.90),
]
O1 = ("O1", 12, 24, 0.60)        # the driven outfall: its cell lies in the northern half
J2 = ("J2", 12, 14)
K = ("K", 60, 5)
OUT = ("OUT", 60, 8)


def xy(i, j):
    return (j + 0.5) * DX, (NR - i - 0.5) * DX


assert min(n[1] for n in NODES) >= NR // 2 + 4, "rank 0 of a 2-rank run must own no coupling node"
assert len({n[3] for n in NODES if n[0] != "S2"}) == 4, "pond depths of distinct cells must be distinct"
assert len({n[4] for n in NODES}) == 5 and len({n[5] for n in NODES}) == 5

ponds = [(n[1], n[2], n[3]) for n in NODES] + [(O1[1], O1[2], O1[3])]
dem = ["ncols         %d" % NC, "nrows         %d" % NR, "xllcorner     0.0", "yllcorner     0.0",
       "cellsize      %.1f" % DX, "NODATA_value  -9999"]
for i in range(NR):
    dem.append(" ".join("%.4f" % Z0 for _ in range(NC)))
rows = []
for i in range(NR):
    vals = []
    for j in range(NC):
        h = 0.0
        for pi, pj, ph in ponds:
            if abs(i - pi) <= POND_R and abs(j - pj) <= POND_R:
                h = ph
        vals.append("%.4f" % h)
    rows.append(" ".join(vals))

junc = ["%-5s 1.0000  %.1f  0  0  0" % (n[0], MAXDEPTH) for n in NODES]
junc.append("%-5s 0.5000  %.1f  0  0  0" % (K[0], MAXDEPTH))
junc.append("%-5s 1.0000  %.1f  0  0  0" % (J2[0], MAXDEPTH))
coords = ["%-5s %-7.2f %-7.2f" % ((n[0],) + xy(n[1], n[2])) for n in NODES]
for n in (K, OUT, J2):
    coords.append("%-5s %-7.2f %-7.2f" % ((n[0],) + xy(n[1], n[2])))
coords.append("%-5s %-7.2f %-7.2f" % ((O1[0],) + xy(O1[1], O1[2])))
conduits = ["C%-4s %-5s K     40.0  0.013  0  0  0  0" % (n[0], n[0]) for n in NODES]
conduits.append("CK    K     OUT   40.0  0.013  0  0  0  0")
conduits.append("C2    J2    O1    40.0  0.013  0  0  0  0")
xsect = ["C%-4s CIRCULAR  0.5  0  0  0  1" % n[0] for n in NODES]
xsect.append("CK    CIRCULAR  1.0  0  0  0  1")
xsect.append("C2    CIRCULAR  0.5  0  0  0  1")

inp = """[TITLE]
Pre-exchange depth capture fixture (exchange_hold_capture_suite.sh)

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         HORTON
FLOW_ROUTING         DYNWAVE
LINK_OFFSETS         DEPTH
IGNORE_QUALITY       YES
START_DATE           01/01/2000
START_TIME           00:00:00
REPORT_START_DATE    01/01/2000
REPORT_START_TIME    00:00:00
END_DATE             01/01/2000
END_TIME             01:00:00
REPORT_STEP          00:01:00
WET_STEP             00:00:10
DRY_STEP             00:01:00
ROUTING_STEP         00:00:01

[JUNCTIONS]
;;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea
%s

[OUTFALLS]
;;Name  InvertElev  Type  Stage
OUT     0.0000      FIXED   0.0000
O1      0.7500      FIXED   0.7500

[CONDUITS]
;;Name  From  To  Length  Roughness  InOffset  OutOffset  InitFlow  MaxFlow
%s

[XSECTIONS]
;;Link  Shape     Geom1  Geom2  Geom3  Geom4  Barrels
%s

[REPORT]
INPUT      NO
CONTROLS   NO
NODES ALL
LINKS ALL

[COORDINATES]
;;Node  X      Y
%s
""" % ("\n".join(junc), "\n".join(conduits), "\n".join(xsect), "\n".join(coords))

# A source that discharges nothing, in the corner away from every pond.
sx, sy = xy(5, 5)
files = {
    "elevation.dem": "\n".join(dem) + "\n",
    "init_h.dem": "\n".join(rows) + "\n",
    "inflow.hyg": "% Hydrograph\n% Time(hr) Discharge(cms)\n0,0.0\n1.0,0.0\n",
    "source.src": "%%X-Location,Y-Location\n%.1f,%.1f\n" % (sx, sy),
    "swmm/hydraulics.inp": inp,
    "coupling_nodes.txt": "; coupling nodes, in the model's node order\n" + "".join(n[0] + "\n" for n in NODES),
    "manhole_table.txt": "; node diameter(m) loss\n" + "".join("%s %.4f %.4f\n" % (n[0], n[4], n[5]) for n in NODES),
    "driven_o1.txt": "; driven outfalls\nO1\n",
}
for name, text in files.items():
    with open(os.path.join(d, name), "w", newline="\n") as f:
        f.write(text)

fx = {"dx": DX, "nr": NR, "nc": NC, "max_depth": MAXDEPTH,
      "nodes": [{"name": n[0], "row": n[1], "col": n[2], "pond_m": n[3], "diam": n[4], "loss": n[5]} for n in NODES],
      "outfall": {"name": O1[0], "row": O1[1], "col": O1[2], "pond_m": O1[3]}}
with open(os.path.join(d, "fixture.json"), "w") as f:
    json.dump(fx, f)
PY

# the cfg of the run <out>, from the committed outfall case's cfg: only the keys the fixture needs change
make_cfg() {
  local dest=$1 out=$2; shift 2
  sed -e "s|^output_folder=.*|output_folder=\"$out\"|" \
      -e "s|^sim_duration=.*|sim_duration=$SIM_DURATION|" \
      -e "s|^print_interval=.*|print_interval=$PRINT_INTERVAL|" \
      -e "s|^swmm_coupling_nodes=.*|swmm_coupling_nodes=coupling_nodes.txt|" "$SRC/TRITONSWMM.cfg" > "$dest"
  { echo "swmm_manhole_table=manhole_table.txt"; echo "swmm_driven_outfalls=driven_o1.txt"; echo "diag_domain_balance=1"
    for k in "$@"; do echo "$k"; done; } >> "$dest"
}

# run_case <name> <launcher> [extra cfg keys...]: a fresh directory <root>/<name> holding the fixture, the
# binary behind build/ (TRITON derives project_dir from argv[0]) and the run's cfg; the run's output is <name>/out
run_case() {
  local name=$1 launcher=$2; shift 2
  local dir="$ROOT/$name"
  mkdir -p "$dir/build"
  cp -r "$ROOT/fixture/." "$dir/"
  ln -sf "$BIN_ABS" "$dir/build/triton.exe"
  make_cfg "$dir/case.cfg" out "$@"
  ( cd "$dir" && $launcher ./build/triton.exe case.cfg > run.log 2>&1 )
}

finished() { grep -aq "Simulation ends" "$ROOT/$1/run.log" 2>/dev/null; }

# ---------- runs ----------
run_case off1 "" ;                                              finished off1 || bad "off1 (swmm_diag_exchange_hold absent) did not complete (see $ROOT/off1/run.log)"
run_case on1  "" swmm_diag_exchange_hold=1 ;                            finished on1  || bad "on1 (swmm_diag_exchange_hold=1, 1 rank) did not complete (see $ROOT/on1/run.log)"
run_case on2  "$MPI_LAUNCH" swmm_diag_exchange_hold=1 ;                 finished on2  || bad "on2 (swmm_diag_exchange_hold=1, 2 ranks) did not complete (see $ROOT/on2/run.log)"
run_case ref_int "" swmm_diag_exchange_hold=1 swmm_coupling_interval=2 ; R_INT=$?
run_case ref_lag "" swmm_diag_exchange_hold=1 swmm_coupling_lag=1 ;       R_LAG=$?
# diagnostics only: swmm_diag_steps=1 at coupling interval 2 is not a hold run and is never refused
run_case diag_int "" swmm_diag_steps=1 swmm_coupling_interval=2 ;     finished diag_int || bad "diag_int (swmm_diag_steps=1, interval 2, no hold key) did not complete (see $ROOT/diag_int/run.log)"

# the resume: off1's first checkpoint, with the capture switched on
rm -rf "$ROOT/ref_res" && mkdir -p "$ROOT/ref_res/build"
cp -r "$ROOT/fixture/." "$ROOT/ref_res/" && cp -r "$ROOT/off1/out" "$ROOT/ref_res/out"
ln -sf "$BIN_ABS" "$ROOT/ref_res/build/triton.exe"
if [ -f "$ROOT/ref_res/out/cfg/config_1.cfg" ]; then
  echo "swmm_diag_exchange_hold=1" >> "$ROOT/ref_res/out/cfg/config_1.cfg"
  ( cd "$ROOT/ref_res" && ./build/triton.exe out/cfg/config_1.cfg > run.log 2>&1 ); R_RES=$?
else
  R_RES=99; bad "off1 wrote no checkpoint config_1.cfg to resume from"
fi

# ---------- the capture is off with the key off, and on with it on ----------
[ ! -e "$ROOT/off1/out/swmm/exchange_hold.bin" ] && ok "swmm_diag_exchange_hold absent: no exchange_hold.bin is written" \
  || bad "swmm_diag_exchange_hold absent: exchange_hold.bin exists"
[ -s "$ROOT/on1/out/swmm/exchange_hold.bin" ] && ok "swmm_diag_exchange_hold=1: exchange_hold.bin is written beside the exchange side-file" \
  || bad "swmm_diag_exchange_hold=1: exchange_hold.bin is missing or empty"

# ---------- neutrality: the capture changes no hydraulic state ----------
neutral() {  # neutral <label> <a> <b>
  local label=$1 a="$ROOT/$2/out" b="$ROOT/$3/out" rc=0
  ls "$a"/bin/H* "$a"/bin/QX* "$a"/bin/QY* > /dev/null 2>&1 || { bad "$label: no H, QX and QY rasters to compare (a vacuous comparison)"; return 1; }
  diff -r "$a/bin" "$b/bin" > /dev/null 2>&1 || { bad "$label: bin/ rasters (H, QX, QY, ...) differ"; rc=1; }
  cmp -s "$a/swmm/hydraulics.out" "$b/swmm/hydraulics.out" || { bad "$label: SWMM hydraulics.out differs"; rc=1; }
  cmp -s "$a/swmm/hydraulics_exchange_replay.bin" "$b/swmm/hydraulics_exchange_replay.bin" || { bad "$label: exchange side-file differs"; rc=1; }
  [ -s "$a/outfall_stage.bin" ] && cmp -s "$a/outfall_stage.bin" "$b/outfall_stage.bin" || { bad "$label: outfall_stage.bin differs or is empty"; rc=1; }
  [ $rc -eq 0 ] && ok "$label: H, QX, QY, SWMM .out, exchange side-file and outfall_stage.bin are byte-identical"
}
if finished off1 && finished on1; then neutral "swmm_diag_exchange_hold on vs off (1 rank)" off1 on1; fi

# ---------- the capture against the solver's own law ----------
: > "$ROOT/analysis.log"
if finished on1; then
python3 - "$ROOT" "$STILL_WATER_TOL_M" > "$ROOT/analysis.log" <<'PY'
import csv, json, math, os, struct, sys

root, tol_still = sys.argv[1], float(sys.argv[2])
fx = json.load(open(os.path.join(root, "fixture", "fixture.json")))
DX, MAXD = fx["dx"], fx["max_depth"]
HEXTRA = 0.001
PI_, G, FT3, EPS12 = 3.1415926536, 9.81, 0.028316847, 1e-12     # constants.h
nodes = fx["nodes"]
n = len(nodes)
out = os.path.join(root, "on1", "out")

results = []
def check(name, cond, detail=""):
    results.append(("PASS" if cond else "FAIL", name, "" if cond else detail))

def close(a, b, rel=1e-9, ab=1e-12):
    return abs(a - b) <= ab + rel * max(abs(a), abs(b))

def read_hold(path):
    raw = open(path, "rb").read()
    magic, ver, width, nn, no = struct.unpack_from("<5i", raw, 0)
    cells = list(struct.unpack_from("<%di" % nn, raw, 20))
    off = 20 + 4 * nn
    rec_n = 2 + 3 * nn + no
    body = (len(raw) - off)
    nrec = body // (8 * rec_n)
    recs = [struct.unpack_from("<%dd" % rec_n, raw, off + k * 8 * rec_n) for k in range(nrec)]
    return dict(magic=magic, ver=ver, width=width, n=nn, no=no, cells=cells, recs=recs, ragged=body % (8 * rec_n), raw=raw)

def read_side(path):
    raw = open(path, "rb").read()
    magic, nn, width = struct.unpack_from("<3i", raw, 0)
    rec_n = 1 + nn
    nrec = (len(raw) - 12) // (8 * rec_n)
    return width, nn, [struct.unpack_from("<%dd" % rec_n, raw, 12 + k * 8 * rec_n) for k in range(nrec)]

def read_stage(path, nout):
    raw = open(path, "rb").read()
    rec_n = 2 + 3 * nout
    nrec = (len(raw) - 16) // (8 * rec_n)
    return [struct.unpack_from("<%dd" % rec_n, raw, 16 + k * 8 * rec_n) for k in range(nrec)]

def node_flow(h, nd, md, loss, d):                      # coupled_node_flow, swmm_triton.h
    flow = 0.0
    area = PI_ * 0.25 * d * d
    if h > 0.0 and nd <= md:
        flow = -(2.0 / 3.0) * loss * PI_ * d * math.sqrt(2.0 * G * h) * h
    elif h > 0.0 and nd <= md + h:
        flow = -loss * area * math.sqrt(2.0 * G * (h + md - nd))
    elif nd > md + h:
        flow = loss * area * math.sqrt(2.0 * G * (nd - md - h))
    return flow

def lone_exchange(hold, nd, loss, d, dt):               # exchange_one_coupled_cell, one-node cell
    flow = node_flow(hold, nd, MAXD, loss, d)
    hij = hold + (flow * dt) / (DX * DX)
    if hij < HEXTRA and hij < EPS12:
        flow = -hold * DX * DX / dt
    return -flow / FT3

def backflow_applied(q_back, dt, hij):                  # driven_outfall_backflow_cell, swmm_triton.h
    flow = -q_back
    hold = hij
    hij += (flow * dt) / (DX * DX)
    if hij < HEXTRA and hij < EPS12:
        flow = -hold * DX * DX / dt
    return -flow

hold = read_hold(os.path.join(out, "swmm", "exchange_hold.bin"))
width, side_n, side = read_side(os.path.join(out, "swmm", "hydraulics_exchange_replay.bin"))
recs = hold["recs"]

check("header: magic, version, value width, node and outfall counts",
      (hold["magic"], hold["ver"], hold["width"], hold["n"], hold["no"]) == (0x45484331, 1, 8, n, 1),
      "got %s" % ((hold["magic"], hold["ver"], hold["width"], hold["n"], hold["no"]),))
check("file holds whole records only", hold["ragged"] == 0, "%d stray bytes" % hold["ragged"])
check("exchange side-file stores 8-byte values for the node count", (width, side_n) == (8, n), "got %s" % ((width, side_n),))

# the cell index groups the shared cell's nodes and no others
cells = hold["cells"]
want_cells = [nd["row"] * fx["nc"] + nd["col"] for nd in nodes]
check("header cell_index is each node's row * ncols + col in coupling-node-file order", cells == want_cells,
      "got %s want %s" % (cells, want_cells))
groups = {}
for k, c in enumerate(cells):
    groups.setdefault(c, []).append(k)
shared = [g for g in groups.values() if len(g) > 1]
lone = [g[0] for g in groups.values() if len(g) == 1]
check("the fixture has one shared cell of two nodes and three lone nodes", len(shared) == 1 and len(shared[0]) == 2 and len(lone) == 3,
      "groups %s" % groups)

check("one record per side-file record", len(recs) == len(side) and len(recs) > 0, "%d vs %d" % (len(recs), len(side)))
m = min(len(recs), len(side))
check("each record's dt equals the side-file record's dt", all(recs[k][1] == side[k][0] for k in range(m)))
t = 0.0
mono = True
for k in range(m):
    t += recs[k][1]
    if not close(recs[k][0], t, rel=1e-9, ab=1e-9):
        mono = False
check("simtime_end is the running sum of dt", mono)

# first record: a clean start hands the first exchange new_depth 0, and the ponds are still water
r0 = recs[0]
hold0 = r0[2:2 + n]; nd0 = r0[2 + n:2 + 2 * n]
check("first record: new_depth is 0 at every node", all(v == 0.0 for v in nd0), "got %s" % list(nd0))
bad_nodes = ["%s %.9g vs %.4f" % (nodes[k]["name"], hold0[k], nodes[k]["pond_m"]) for k in range(n)
             if abs(hold0[k] - nodes[k]["pond_m"]) > tol_still]
check("first record: hold equals each node's pond depth within the still-water tolerance %g m" % tol_still, not bad_nodes, "; ".join(bad_nodes))
oh0 = r0[2 + 3 * n]
check("first record: the driven outfall's hold equals its pond depth", abs(oh0 - fx["outfall"]["pond_m"]) <= tol_still, "got %.9g" % oh0)

# lone nodes: exchange_q is the single-node law on the captured hold and new_depth
worst = 0.0; badl = []
for k in lone:
    nd = nodes[k]
    for i in range(m):
        dt = recs[i][1]; h = recs[i][2 + k]; d_ = recs[i][2 + n + k]; s = recs[i][2 + 2 * n + k]
        want = lone_exchange(h, d_, nd["loss"], nd["diam"], dt)
        got = side[i][1 + k]
        if not close(got, want) or s != 1.0:
            badl.append("node %s step %d: exchange_q %.12g want %.12g scale %.6g" % (nd["name"], i, got, want, s))
check("each lone node: exchange_q is the single-node law on its own hold, new_depth, diameter and loss; scale is 1",
      not badl, "; ".join(badl[:5]))
# the law must be exercised, not just agree at zero
moved = sum(1 for k in lone for i in range(m) if side[i][1 + k] != 0.0)
check("lone nodes exchange water in most steps", moved >= 0.5 * len(lone) * m, "%d of %d" % (moved, len(lone) * m))

# the shared cell: scale recomputed from the nodes' flows and the cell's hold
badc = []; min_scale = 1.0
for g in shared:
    for i in range(m):
        dt = recs[i][1]
        hs = [recs[i][2 + k] for k in g]
        if len(set(hs)) != 1:
            badc.append("step %d: nodes of one cell report different holds %s" % (i, hs)); continue
        h = hs[0]
        flows = [node_flow(h, recs[i][2 + n + k], MAXD, nodes[k]["loss"], nodes[k]["diam"]) for k in g]
        in_sum = sum(f for f in flows if f > 0.0)
        out_sum = sum(f for f in flows if not f > 0.0)
        hij = h + ((in_sum + out_sum) * dt) / (DX * DX)
        scale = 1.0
        if hij < 0.0 and out_sum < 0.0:
            scale = (-(h * DX * DX / dt) - in_sum) / out_sum
            scale = min(max(scale, 0.0), 1.0)
        min_scale = min(min_scale, scale)
        for k, f in zip(g, flows):
            if f < 0.0:
                f *= scale
            want = -f / FT3
            got = side[i][1 + k]
            cs = recs[i][2 + 2 * n + k]
            if not close(cs, scale) or not close(got, want):
                badc.append("step %d node %s: scale %.9g want %.9g, exchange_q %.12g want %.12g" % (i, nodes[k]["name"], cs, scale, got, want))
check("shared cell: captured scale equals the scale recomputed from its nodes' flows and hold, and each exchange_q is its own flow times it",
      not badc, "; ".join(badc[:5]))
check("the shared limiter binds (a captured scale below 1 exists)",
      any(recs[i][2 + 2 * n + shared[0][0]] < 1.0 for i in range(m)), "min recomputed scale %.6g" % min_scale)

# the driven outfall's backflow ledger, per print interval, from the captured outfall hold
stage = read_stage(os.path.join(out, "outfall_stage.bin"), 1)
check("one outfall_stage.bin record per capture record", len(stage) == len(recs), "%d vs %d" % (len(stage), len(recs)))
applied = []
badst = []
for i in range(min(len(stage), m)):
    q_out = stage[i][3]
    q_back = -q_out if q_out < 0.0 else 0.0
    a = backflow_applied(q_back, recs[i][1], recs[i][2 + 3 * n]) if q_back > 0.0 else 0.0
    applied.append(a)
    if not close(a, stage[i][4]):
        badst.append("step %d: recomputed %.12g, outfall_stage.bin %.12g" % (i, a, stage[i][4]))
check("outfall_stage.bin's applied backflow equals the recomputation on the captured outfall_hold", not badst, "; ".join(badst[:5]))
rows = []
with open(os.path.join(out, "domain_balance.csv")) as f:
    header = [c.strip().lstrip("%") for c in f.readline().split(",")]
    for line in f:
        if line.strip():
            rows.append([float(c) for c in line.split(",")])
ib = header.index("outfall_backflow_m3")
prev = 0.0; badled = []; total = 0.0; used = 0
for row in rows:
    t_end = row[0]
    s = 0.0
    for i in range(len(applied)):
        if prev + 1e-6 < recs[i][0] <= t_end + 1e-6:
            s += applied[i] * recs[i][1]; used += 1
    total += s
    if not close(row[ib], -s, rel=1e-9, ab=1e-10):
        badled.append("interval ending %.3f: ledger %.12e, recomputed %.12e" % (t_end, row[ib], -s))
    prev = t_end
check("each print interval's outfall_backflow_m3 equals minus the sum of the backflow the cell gave up, step by step", not badled, "; ".join(badled))
check("every step lies in one print interval of the ledger", used == len(applied), "%d of %d" % (used, len(applied)))
check("the ledger is not vacuous: the outfall's cell gave water up", total > 0.0, "total %g" % total)

# the 2-rank capture equals the 1-rank capture
a = open(os.path.join(root, "on1", "out", "swmm", "exchange_hold.bin"), "rb").read()
p2 = os.path.join(root, "on2", "out", "swmm", "exchange_hold.bin")
check("the 2-rank capture (rank 0 owns no coupling node) equals the 1-rank capture byte for byte",
      os.path.exists(p2) and open(p2, "rb").read() == a, "on2 capture missing or different")

for status, name, detail in results:
    print("%s  %s%s" % (status, name, (": " + detail) if detail else ""))
PY
fi
cat "$ROOT/analysis.log"
PASS=$((PASS + $(grep -c '^PASS' "$ROOT/analysis.log")))
NFAIL=$(grep -c '^FAIL' "$ROOT/analysis.log")
FAIL=$((FAIL + NFAIL))
[ $NFAIL -eq 0 ] || FAILED_CASES="$FAILED_CASES
$(grep '^FAIL' "$ROOT/analysis.log" | sed 's/^/  /')"
[ -s "$ROOT/analysis.log" ] || bad "the capture analysis produced no result (on1 did not complete, or the analysis stopped)"

# ---------- refusals ----------
refused() {  # refused <name> <rc> <key> <what>
  local name=$1 rc=$2 key=$3 what=$4 log="$ROOT/$1/run.log"
  if [ "$rc" -ne 0 ] && grep -aq "exchange_hold.bin" "$log" && grep -aq "$key" "$log" && [ ! -e "$ROOT/$name/out/swmm/exchange_hold.bin" ] \
     && ! grep -aq "Simulation ends" "$log"; then
    ok "$what: the solver stops at startup with an error naming exchange_hold.bin and $key"
  else
    bad "$what: expected a startup stop naming exchange_hold.bin and $key (rc=$rc; see $log)"
  fi
}
refused ref_int "$R_INT" swmm_coupling_interval "swmm_diag_exchange_hold=1 with swmm_coupling_interval=2"
refused ref_lag "$R_LAG" swmm_coupling_lag "swmm_diag_exchange_hold=1 with swmm_coupling_lag=1"
refused ref_res "$R_RES" checkpoint_id "swmm_diag_exchange_hold=1 resumed from checkpoint 1"
[ ! -e "$ROOT/diag_int/out/swmm/exchange_hold.bin" ] && ok "swmm_diag_steps=1 at interval 2 without swmm_diag_exchange_hold: not refused, and no exchange_hold.bin" \
  || bad "swmm_diag_steps=1 at interval 2 without swmm_diag_exchange_hold wrote exchange_hold.bin"

say ""
say "=== suite result: $PASS passed, $FAIL failed ==="
[ -n "$FAILED_CASES" ] && say "$FAILED_CASES"
[ $FAIL -eq 0 ]
