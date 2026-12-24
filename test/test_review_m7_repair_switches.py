#!/usr/bin/env python3
"""REVIEW-M7-REPAIR-SWITCHES -- the AC-A5-1 oracle of the ponding and full-pipe repair switches
(swmm_setRepairSwitches: ponded_relaxed, ponded_implicit, crown_area_off), of the two agreement columns
(DNV3) and of the ponded chain case test/coupled_case_ponded_chain.

    python test/test_review_m7_repair_switches.py

Runs on Rivanna only (DR-2): it builds the fork's SWMM library and the open-loop driver from this repository,
and those of 4166fd0d (M7_PREVIOUS_REV overrides it), and steps them. On a machine without cc and cmake it
fails at once, naming that; the run is owed on Rivanna.

The expectations are written here from the design's decisions (DR-1, DR-14, DR-15, DR-17, DR-18, DR-20),
not read from dynwave.c.

One-node model: J1 (invert 4.5 ft, rim 6 ft above it) on one pipe (diameter 1.6 ft, length 4 ft, next to no
friction) to a fixed-stage outfall that keeps the pipe full. A full frictionless pipe has
dqdh = g dt A / L, so H = dt x sumdqdh / 2 is known by hand; records at which J1 is below the pipe crown
are left out. A junction's full volume is 0 in SWMM, so its store S is oldVolume + dV.

A  implicit step: with the pipe at or above 1.25 crown depths a record is flooded exactly when DR-15 holds the
   node (stored water, last depth above the rim, or an entry trial whose own surcharge estimate, worked by hand,
   is above the rim), and every held record obeys DR-15 with that H, above the rim, across it (stopped at the rim
   plus or minus FUDGE, entry trials included) and below it with an empty store.
B  convergence: with value 1 a converged held record agrees within A_eff x head tolerance.
C  crown band: off, the surcharged estimate just above the crown is yLast + 0.6 dQ / sumdqdh; on, it is not.
D  relaxed step: a flooded record's depth is half the last depth and half the law depth.
E  chain case, values 1 and 2, both parts, printed. Value 2: the filled part reads NOT QUALIFIED. Started below
   the rim, value 1 is bitwise equal to the area law alone until the first step with a node above its rim.
F  driver: DNV3 stride and values equal the engine getters; DNV2 with the ponding switches off; byte equality
   with the landing before the switches; refusals.

Not covered here: the coupled solver's cfg keys, its refusals and its record writer need a TRITON host build.

Needs cc, cmake and git; no MPI and no TRITON host build.
"""

import math
import os
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"          # driver and engine runs are compared bit for bit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (build and fixture helpers)
import test_review_m1_node_trace as m1        # noqa: E402  (TSV parser, trace field names)

PREVIOUS_REV = os.environ.get("M7_PREVIOUS_REV", "4166fd0d18255d9111972786749db86e4312a1eb")
MAGIC_DNV2 = 0x444E5632
MAGIC_DNV3 = 0x444E5633
GRAVITY = 32.2                                # SWMM's, ft/s2
M3_PER_FT3 = 0.028316846592
FUDGE = 1e-4
OMEGA = 0.5
DT = 0.5
DIAMETER = 0.61                               # manhole, m
A_EFF = 0.25 * math.pi * (DIAMETER / 0.3048) ** 2
HEAD_TOL_M = 0.001
HEAD_TOL = HEAD_TOL_M / 0.3048                # the engine reads HEAD_TOLERANCE in ft under CFS
LIMIT_M3 = 0.003
HEADER = 4
NV = len(m1.FIELDS)
BRANCH_SURCHARGED, BRANCH_FLOODED = 1, 2

FULL = 6.0                                    # J1 rim above its invert, ft
CROWN = 1.6                                   # pipe diameter = J1 crown depth, ft
LENGTH = 4.0
H = GRAVITY * DT * DT * (math.pi * CROWN ** 2 / 4.0) / (2.0 * LENGTH)
SEEDS = (1150, 674, 893, 1272)                # exchange series that visit all regimes of the implicit step

CHAIN = HERE / "coupled_case_ponded_chain" / "swmm" / "hydraulics.inp"
JUNCTIONS = ["J1", "J2", "J3", "J4", "J5"]
CHAIN_STEPS = 2400                            # 1200 s at 0.5 s
FILLED_END = 600.0


def one_inp(stage, max_trials):
    """The one-node model; `stage` is the outfall's fixed head (elevation, ft)."""
    return """[TITLE]
M7 one held node

[OPTIONS]
FLOW_UNITS           CFS
INFILTRATION         HORTON
FLOW_ROUTING         DYNWAVE
LINK_OFFSETS         DEPTH
IGNORE_QUALITY       YES
ALLOW_PONDING        NO
START_DATE           01/01/2000
START_TIME           00:00:00
REPORT_START_DATE    01/01/2000
REPORT_START_TIME    00:00:00
END_DATE             01/01/2000
END_TIME             00:05:00
REPORT_STEP          00:00:10
WET_STEP             00:00:10
DRY_STEP             00:00:10
ROUTING_STEP         0.5
VARIABLE_STEP        0.0
MAX_TRIALS           %d
HEAD_TOLERANCE       %.17g

[JUNCTIONS]
;;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea
J1      4.5         %g         %.17g      0               0

[OUTFALLS]
;;Name  InvertElev  Type   Stage  Gated
O1      2.7         FIXED  %g     NO

[CONDUITS]
;;Name  From  To  Length  Roughness  InOffset  OutOffset  InitFlow  MaxFlow
C1      J1    O1  %g       0.000001   0         0          0         0

[XSECTIONS]
;;Link  Shape     Geom1  Geom2  Geom3  Geom4  Barrels
C1      CIRCULAR  %g    0      0      0      1

[REPORT]
INPUT      NO
CONTROLS   NO
NODES ALL
LINKS ALL
""" % (max_trials, HEAD_TOL, FULL, stage - 4.5, stage, LENGTH, CROWN)


def held_series(seed):
    r = random.Random(seed)
    q = [0.0] * 4
    while len(q) < 200:
        q += [r.choice([-4, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 4])] * r.randint(1, 6)
    return [(DT, [float(x)]) for x in q[:200]]


def crown_series():
    return [(DT, [0.05 if (i // 7) % 2 == 0 else -0.05]) for i in range(100)]


def chain_series():
    return [(DT, [0.0] * len(JUNCTIONS)) for _ in range(CHAIN_STEPS)]


# ---------------------------------------------------------------------------
# harness: the engine, with the coupling nodes traced and their volume records read
# ---------------------------------------------------------------------------

# m7run <inp> <rpt> <out> <series> <tsv> <consistent> <relaxed> <implicit> <crown> <diam_m> <node,node,...>
HARNESS_C = r"""
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "swmm5.h"
extern int routing_setCouplingNodes(const int *nodeIndex, int n);

static void die(const char *w, int rc)
{
    char m[512]; m[0] = 0; swmm_getError(m, 512);
    fprintf(stderr, "m7run: %s %d %s\n", w, rc, m);
    exit(3);
}

int main(int argc, char **argv)
{
    int node[16], nover[16], n = 0, i, j, s, rec = 0, steps, rc, trials, nnc, stride, total, nj = 0;
    double q[16], depth[16], area[16], agree[16], terms[96], elapsed = 0.0, t = 0.0, dt, pp, pn, lv, *buf = NULL;
    size_t cap = 0, need, linecap = 0;
    char *line = NULL, *tok;
    FILE *out, *ser;

    if (argc < 12) return 2;
    out = fopen(argv[5], "w");
    ser = fopen(argv[4], "r");
    if (!out || !ser) return 2;
    if (swmm_open(argv[1], argv[2], argv[3]) != 0) die("open", 1);
    if (swmm_start(1) != 0) die("start", 1);
    for (tok = strtok(argv[11], ","); tok && n < 16; tok = strtok(NULL, ","))
    {
        node[n] = swmm_getIndex(swmm_NODE, tok);
        area[n] = 0.25 * 3.14159265358979323846 * atof(argv[10]) * atof(argv[10]);
        ++n;
    }
    total = swmm_getCount(swmm_NODE);
    for (i = 0; i < total; ++i) if ((int)swmm_getValue(swmm_NODE_TYPE, i) != swmm_OUTFALL) ++nj;
    if (nj != n) die("the traced list must be every junction", nj);
    if (routing_setCouplingNodes(node, n) != 0) die("slots", 1);
    swmm_setCoupledSubstep(0); swmm_setSurfaceFloodBooking(0); swmm_setStockPonding(0);
    if ((rc = swmm_setTestSwitches(atoi(argv[6]), 0, 0, 0)) != 0) die("test switches", rc);
    if ((rc = swmm_setRepairSwitches(atoi(argv[7]), atoi(argv[8]), atoi(argv[9]))) != 0) die("repair switches", rc);
    if ((rc = swmm_setNodeEffectiveArea(node, area, n)) != 0) die("area", rc);
    if (swmm_setNodeVolumeCapture(1) != 0) die("capture", 1);
    if (swmm_setNodeTrace(node, n) != 0) die("trace", 1);
    stride = HDR + 20 * n;

    while (getline(&line, &linecap, ser) > 0)
    {
        tok = strtok(line, " \t\r\n");
        if (!tok) continue;
        dt = atof(tok);
        for (i = 0; i < n; ++i) q[i] = atof(strtok(NULL, " \t\r\n"));
        if ((rc = swmm_step(&elapsed, q, depth, dt)) != 0) die("step", rc);
        if (elapsed <= 0.0) break;
        t += dt;
        fprintf(out, "S\t%d\t%.17g\t%.17g\n", rec, dt, t);
        swmm_getStepDiagnostics(&trials, &nnc, &pp, &pn, &lv);
        fprintf(out, "G\t%d\t%d\t%d\t\n", rec, trials, nnc);
        steps = swmm_getNodeTraceSteps();
        fprintf(out, "T\t%d\t%d\n", rec, steps);
        need = (size_t)steps * stride;
        if (need > cap) { buf = realloc(buf, need * sizeof(double)); cap = need; }
        if (steps > 0 && swmm_getNodeTrace(buf, (int)need) != steps) die("get trace", 1);
        for (s = 0; s < steps; ++s)
        {
            fprintf(out, "R\t%d\t%d", rec, s);
            for (j = 0; j < stride; ++j) fprintf(out, "\t%.17g", buf[(size_t)s * stride + j]);
            fprintf(out, "\n");
        }
        if (swmm_getNodeVolumeAgreement(agree, nover, n) != n) die("agreement", 1);
        if (swmm_getNodeVolumeTerms(terms, 6 * n) != n) die("terms", 1);
        for (i = 0; i < n; ++i)
            fprintf(out, "A\t%d\t%d\t%.17g\t%d\t%.17g\n", rec, i, agree[i], nover[i], terms[6 * i + 2]);
        ++rec;
    }
    fclose(ser); fclose(out);
    if ((rc = swmm_end()) != 0) die("end", rc);
    if ((rc = swmm_close()) != 0) die("close", rc);
    return 0;
}
""".replace("HDR", str(HEADER))

_B = {}
_RUNS = {}


def require_build():
    missing = [t for t in (f3.CC, f3.CMAKE, "git") if shutil.which(t) is None]
    if missing:
        raise RuntimeError("REVIEW-M7 cannot run here: %s not found. This oracle compiles the fork's SWMM library "
                           "and the open-loop driver and runs them (DR-2); its run is owed on Rivanna."
                           % ", ".join(missing))


def harness():
    if "h" not in _B:
        require_build()
        b = f3.built()
        lib = b["tmp"] / "build" / "src" / "solver"
        src = b["tmp"] / "m7run.c"
        src.write_text(HARNESS_C)
        exe = b["tmp"] / "m7run"
        f3.sh([f3.CC, "-fopenmp", "-O2", "-Wall", "-o", exe, src, "-I", f3.SWMM_INC, "-L", lib, "-lswmm5", "-lm",
               "-Wl,-rpath," + str(lib)])
        _B["h"] = exe
    return _B["h"]


def engine(key, inp_text, rows, nodes, consistent=1, relaxed=0, implicit=0, crown=0):
    """One harness run, memoised on `key`: list of steps, each with its trace records and volume values."""
    if key in _RUNS:
        return _RUNS[key]
    exe = harness()
    d = m1.workdir("m7")
    (d / "swmm").mkdir()
    inp = d / "swmm" / "hydraulics.inp"
    inp.write_text(inp_text)
    (d / "series.txt").write_text(m1.fmt_series(rows))
    f3.sh([exe, inp, d / "o.rpt", d / "o.out", d / "series.txt", d / "run.tsv", consistent, relaxed, implicit, crown,
           "%.17g" % DIAMETER, ",".join(nodes)])
    text = (d / "run.tsv").read_text()
    steps = m1.parse_tsv(text)["steps"]
    for st in steps:
        st["agree"] = [None] * len(nodes)
    for ln in text.splitlines():
        f = ln.split("\t")
        if f[0] == "A":
            steps[int(f[1])]["agree"][int(f[2])] = (float(f[3]), int(f[4]), float(f[5]))
    assert steps, "the engine took no step"
    _RUNS[key] = steps
    return steps


def records(steps, k=0):
    """(dt, trials, node dict) of traced node k for every routing record."""
    out = []
    for st in steps:
        for h in st["routing"]:
            out.append((h[1], int(h[2]), dict(zip(m1.FIELDS, h[HEADER + k * NV: HEADER + (k + 1) * NV]))))
    return out


# ---------------------------------------------------------------------------
# A, B: the implicit step
# ---------------------------------------------------------------------------

def engine_estimate(n):
    """The engine's own surcharge step of J1 by hand: yLast + 0.6 dQ / sumdqdh (J1 is an upstream terminal
    node). Holds from 1.25 crown depths up, where the blend with the last free surface area is over."""
    dq = n["q_in"] - n["q_out"] + n["q_lat"] + n["q_ex"]
    return n["yLast"] + 0.6 * dq / (2.0 * H / DT)


def held_before_trial(n):
    return n["oldVolume"] > 0.0 or n["yLast"] > FULL


def full_pipe(n):
    return n["yLast"] >= 1.25 * CROWN


def hand_step(n):
    """DR-15 by hand: (depth before the rim stop, depth, new volume, regime) of a held record."""
    s = n["oldVolume"] + n["dV"]
    y = n["yLast"] - FULL
    if y > 0.0 or s > 0.0:
        nxt = y + (s - A_EFF * max(0.0, y)) / (A_EFF + H)
        regime = "above" if y > 0.0 else "filling"
    else:
        nxt = y + s / H
        regime = "empty"
    pre = FULL + nxt
    if y > 0.0 and nxt < 0.0:
        nxt, regime = -FUDGE, "across"
    elif y < 0.0 and nxt > 0.0:
        nxt, regime = FUDGE, "across"
    return pre, max(0.0, FULL + nxt), max(0.0, s), regime


def same(a, b):
    """Equal to 1e-8, absolute or relative: a large move below the rim carries the rounding of pi."""
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def test_a_one_held_node_takes_the_hand_worked_implicit_step():
    seen, entries, own_steps = {}, {}, 0
    for seed in SEEDS:
        steps = engine(("held", seed, 2), one_inp(10.0, 2), held_series(seed), ["J1"], implicit=1)
        for i, (dt, _, n) in enumerate(records(steps)):
            if not full_pipe(n):
                continue
            entry = not held_before_trial(n) and engine_estimate(n) > FULL
            where = "seed %d record %d%s: %r" % (seed, i, " (entry trial)" if entry else "", n)
            if not (held_before_trial(n) or entry):
                assert int(n["branch"]) == BRANCH_SURCHARGED, where
                assert same(n["yPre"], engine_estimate(n)), where      # the estimate the entry rule reads
                own_steps += 1
                continue
            pre, new, vol, regime = hand_step(n)
            seen[regime] = seen.get(regime, 0) + 1
            if entry:
                entries[regime] = entries.get(regime, 0) + 1
            assert int(n["branch"]) == BRANCH_FLOODED, where
            assert same(n["yPre"], pre), "estimate %.12g, by hand %.12g; %s" % (n["yPre"], pre, where)
            assert same(n["yNew"], new), "%s: depth %.12g, by hand %.12g; %s" % (regime, n["yNew"], new, where)
            assert abs(n["newVolume"] - vol) < 1e-9, where
            q = max(0.0, (vol - max(0.0, n["oldVolume"])) / dt)
            assert abs(n["overflow"] - (q if q >= FUDGE else 0.0)) < 1e-9, where
    for regime in ("above", "across", "empty"):
        assert seen.get(regime, 0) >= 3, "the series do not exercise '%s': %s" % (regime, seen)
    # an entry trial that would cross the rim stops at it like any other held trial
    assert entries.get("across", 0) >= 3, "too few entry trials stopped at the rim: %s" % entries
    assert own_steps > 20, "%d records below the rim kept the engine's own step" % own_steps


def test_b_a_converged_held_step_agrees_with_the_store():
    checked = 0
    for seed in SEEDS:
        steps = engine(("held", seed, 32), one_inp(10.0, 32), held_series(seed), ["J1"], implicit=1)
        for i, (_, _, n) in enumerate(records(steps)):
            if int(n["branch"]) == BRANCH_FLOODED and m1.bit(n, 2):     # test A: flooded means held here
                gap = abs(n["oldVolume"] + n["dV"] - A_EFF * max(0.0, n["yNew"] - FULL))
                assert gap <= A_EFF * HEAD_TOL * (1 + 1e-9), "seed %d record %d: gap %.9g ft3" % (seed, i, gap)
                checked += 1
    assert checked > 20, "%d converged held records" % checked


# ---------------------------------------------------------------------------
# C: the crown band
# ---------------------------------------------------------------------------

def crown_band(steps):
    """(estimate, estimate with denom = sumdqdh alone) of the surcharged records just above the crown."""
    out = []
    for _, _, n in records(steps):
        if int(n["branch"]) == BRANCH_SURCHARGED and CROWN < n["yLast"] < 1.25 * CROWN:
            dq = n["q_in"] - n["q_out"] + n["q_lat"] + n["q_ex"]
            if abs(dq) > 1e-4:
                out.append((n["yPre"], n["yLast"] + 0.6 * dq / (2.0 * H / DT)))
    return out


def test_c_crown_area_off_leaves_sumdqdh_alone_in_the_denominator():
    # two trials: the last estimate still carries a net flow large enough to tell the two denominators apart
    off = crown_band(engine("crown1", one_inp(6.3, 2), crown_series(), ["J1"], consistent=0, crown=1))
    on = crown_band(engine("crown0", one_inp(6.3, 2), crown_series(), ["J1"], consistent=0, crown=0))
    assert len(off) > 10 and len(on) > 10, (len(off), len(on))
    assert all(abs(a - b) < 1e-8 for a, b in off), [(a, b) for a, b in off if abs(a - b) >= 1e-8][:3]
    assert any(abs(a - b) > 1e-6 for a, b in on), "with the switch off the blend changes nothing"


# ---------------------------------------------------------------------------
# D: the relaxed step
# ---------------------------------------------------------------------------

def flooded_depths(steps):
    """(depth, law depth, last depth) of every flooded record that is not the first trial's."""
    return [(n["yNew"], FULL + n["newVolume"] / A_EFF, n["yLast"]) for _, trials, n in records(steps)
            if int(n["branch"]) == BRANCH_FLOODED and trials >= 2]


def test_d_relaxed_depth_is_half_the_last_and_half_the_law_depth():
    relaxed, plain = [], []
    for seed in SEEDS:
        relaxed += flooded_depths(engine(("relaxed", seed), one_inp(10.0, 8), held_series(seed), ["J1"], relaxed=1))
        plain += flooded_depths(engine(("plain", seed), one_inp(10.0, 8), held_series(seed), ["J1"]))
    assert len(relaxed) > 10 and len(plain) > 10, "flooded records: %d relaxed, %d plain" % (len(relaxed), len(plain))
    for y, law, last in relaxed:
        assert same(y, (1.0 - OMEGA) * last + OMEGA * law), (y, law, last)
    assert any(abs(law - last) > 1e-6 for _, law, last in relaxed), "no record where last and law depth differ"
    assert all(same(y, law) for y, law, _ in plain), "without the switch the depth is the law depth"


# ---------------------------------------------------------------------------
# E: the chain case
# ---------------------------------------------------------------------------

def chain(value):
    return engine(("chain", value), CHAIN.read_text(), chain_series(), JUNCTIONS, implicit=value)


def chain_reading(steps, part):
    """The numbers DR-20 asks for over one part, and its verdict."""
    sel = [st for st in steps if (st["t"] <= FILLED_END + 1e-9) == (part == "filled")]
    gap = max(a[0] for st in sel for a in st["agree"]) * M3_PER_FT3
    over = sum(a[1] for st in sel for a in st["agree"])
    created = sum(a[2] for st in sel for a in st["agree"]) * M3_PER_FT3
    empty = sum(1 for k in range(len(JUNCTIONS)) for st in sel
                if st["t"] > 60.0 and st["routing"][-1][HEADER + k * NV + m1.FIELDS.index("newVolume")] <= 0.0)
    # the two agreement columns alone read 0 after a run has left the number range
    finite = all(math.isfinite(v) for st in sel for h in st["routing"] for v in h[HEADER:]) \
        and all(math.isfinite(v) for st in sel for a in st["agree"] for v in a)
    verdict = "QUALIFIED" if finite and over == 0 and created <= LIMIT_M3 else "NOT QUALIFIED"
    return dict(steps=len(sel), max_gap_m3=gap, steps_over=over, created_m3=created, empty_node_steps=empty,
                verdict=verdict)


def test_e_the_chain_has_the_gains_its_title_states():
    text = CHAIN.read_text()

    def rows(section):
        body = text.split("[%s]" % section, 1)[1].split("\n[", 1)[0]
        return [ln.split() for ln in body.splitlines() if ln.strip() and not ln.startswith(";")]

    dia = {r[0]: float(r[2]) for r in rows("XSECTIONS")}
    area = {j: 0.0 for j in JUNCTIONS}
    for r in rows("CONDUITS"):
        for end in (r[1], r[2]):
            if end in area:
                area[end] += math.pi * dia[r[0]] ** 2 / 4.0 / float(r[3])
    got = [GRAVITY * DT * DT * area[j] / (2.0 * A_EFF) for j in JUNCTIONS]
    for k, want in zip(got, (1.0, 5.5, 8.4, 7.8, 48.0)):
        assert abs(k - want) <= 0.03 * want, got


def test_e_value_2_fails_the_filled_part_and_value_1_is_printed():
    out = {}
    for value in (1, 2):                    # every line is printed before any check on the results
        for part in ("filled", "emptying"):
            out[value, part] = r = chain_reading(chain(value), part)
            print("     chain value %d %-8s %s" % (value, part, r), flush=True)
    store = HEADER + m1.FIELDS.index("newVolume")
    for value in (1, 2):
        filled = [st for st in chain(value) if st["t"] <= FILLED_END]
        for k, name in enumerate(JUNCTIONS):
            assert any(st["routing"][-1][store + k * NV] > 0.0 for st in filled), \
                "value %d: %s never ponded in the filled part" % (value, name)
        for part in ("filled", "emptying"):
            assert out[value, part]["steps"] > 1000, out[value, part]
        assert out[value, "emptying"]["empty_node_steps"] > 0, "no store ran empty in the emptying part"
    assert out[2, "filled"]["verdict"] == "NOT QUALIFIED", out[2, "filled"]


def chain_below_rim():
    """The chain model started 8 ft below the rim (elevation 20 ft): depth 2 ft, outlet stage 12 ft, rising to
    19.5 ft and only then above the rim (DR-20)."""
    text = CHAIN.read_text()
    head, rest = text.split("[JUNCTIONS]", 1)
    junctions, rest = rest.split("[OUTFALLS]", 1)
    rows = [ln.split() for ln in junctions.splitlines() if ln.strip() and not ln.startswith(";")]
    assert [r[0] for r in rows] == JUNCTIONS
    junctions = "".join("\n%s %s %s 2.0 %s %s" % (r[0], r[1], r[2], r[4], r[5]) for r in rows)
    rest, tail = rest.split("[TIMESERIES]", 1)
    stage = "".join("\nSTAGE 01/01/2000 %s %s" % p for p in (
        ("00:00:00", "12.0"), ("00:03:00", "19.5"), ("00:06:00", "19.5"), ("00:07:00", "23.0"),
        ("00:20:00", "23.0")))
    return "%s[JUNCTIONS]%s\n\n[OUTFALLS]%s[TIMESERIES]%s\n\n[REPORT]%s" % (
        head, junctions, rest, stage, tail.split("[REPORT]", 1)[1])


def test_e_the_chain_started_below_the_rim_is_unchanged_until_it_first_rises_above_it():
    runs = [engine(("low", value), chain_below_rim(), chain_series(), JUNCTIONS, implicit=value) for value in (0, 1)]
    branch, depth = m1.FIELDS.index("branch"), m1.FIELDS.index("yNew")
    rim = 10.0
    first = None
    for i, (plain, held_) in enumerate(zip(*runs)):
        last = [st["routing"][-1] for st in (plain, held_)]
        if any(h[HEADER + k * NV + branch] == BRANCH_FLOODED or h[HEADER + k * NV + depth] > rim
               for h in last for k in range(len(JUNCTIONS))):
            first = i
            break
        for k, name in enumerate(JUNCTIONS):
            for field in (depth, branch):
                j = HEADER + k * NV + field
                assert last[0][j] == last[1][j], (plain["t"], name, m1.FIELDS[field], last[0][j], last[1][j])
    assert first is not None, "no node ever rose above its rim"
    assert runs[1][first]["t"] > 360.0, "a node rose above its rim at %g s, with the stage still under it" \
        % runs[1][first]["t"]


# ---------------------------------------------------------------------------
# F: the driver
# ---------------------------------------------------------------------------

def previous_driver():
    """Driver and SWMM library of the landing before the switches, built from PREVIOUS_REV."""
    if "prev" not in _B:
        require_build()
        tmp = f3.built()["tmp"] / "prev"
        tmp.mkdir()
        tar = tmp / "prev.tar"
        f3.sh(["git", "-C", ROOT, "archive", "-o", tar, PREVIOUS_REV, "external/swmm", "test/openloop"])
        f3.sh(["tar", "-xf", tar, "-C", tmp])
        src = tmp / "external" / "swmm"
        f3.sh([f3.CMAKE, "-S", src, "-B", tmp / "build", "-DCMAKE_BUILD_TYPE=Release"])
        f3.sh([f3.CMAKE, "--build", tmp / "build", "-j", os.cpu_count() or 1])
        lib = tmp / "build" / "src" / "solver"
        exe = tmp / "driver_prev"
        f3.sh([f3.CC, "-fopenmp", "-O2", "-Wall", "-o", exe, tmp / "test" / "openloop" / "openloop_driver.c",
               "-I", src / "src" / "solver" / "include", "-L", lib, "-lswmm5", "-lm", "-Wl,-rpath," + str(lib)])
        _B["prev"] = exe
    return _B["prev"]


def drive(tag, extra, prev=False):
    """The driver over the chain case with a zero exchange series and 60 s print windows."""
    if tag in _RUNS:
        return _RUNS[tag]
    require_build()
    exe = previous_driver() if prev else f3.built()["driver"]
    w = m1.workdir("m7drv")
    (w / "swmm").mkdir()
    (w / "swmm" / "hydraulics.inp").write_text(CHAIN.read_text())
    (w / "rep").mkdir()
    m1.write_replay(w / "replay.bin", chain_series(), len(JUNCTIONS))
    f3.write_lines(w / "coupled.txt", JUNCTIONS)
    cmd = [exe, "--inp", w / "swmm" / "hydraulics.inp", "--rpt", w / "o.rpt", "--out", w / "o.out",
           "--replay", w / "replay.bin", "--log", w / "log.tsv", "--report-prefix", str(w / "rep") + "/",
           "--coupled-nodes", w / "coupled.txt", "--print-interval", "60"] + extra
    p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = dict(dir=w, rc=p.returncode, out=p.stdout)
    _RUNS[tag] = res
    return res


LAW = ["--test-ponded-state-consistent", "1", "--manhole-diameter", "%.17g" % DIAMETER]


def node_volume(res):
    """(magic, records) of swmm_node_volume.bin over the five junctions, from the DR-1 layout."""
    assert res["rc"] == 0, res["out"][-2000:]
    raw = (res["dir"] / "swmm_node_volume.bin").read_bytes()
    magic, _, _, n = struct.unpack_from("<4i", raw, 0)
    assert n == len(JUNCTIONS) and magic in (MAGIC_DNV2, MAGIC_DNV3), (hex(magic), n)
    size = 8 + (112 if magic == MAGIC_DNV3 else 100) * n
    assert len(raw) > 16 and (len(raw) - 16) % size == 0, "%d bytes is not 16 + records of %d" % (len(raw), size)
    recs = []
    for off in range(16, len(raw), size):
        r = dict(t=struct.unpack_from("<d", raw, off)[0],
                 c_floor=struct.unpack_from("<%dd" % n, raw, off + 8 + 7 * 8 * n))
        if magic == MAGIC_DNV3:
            r["gap"] = struct.unpack_from("<%dd" % n, raw, off + 8 + 100 * n)
            r["over"] = struct.unpack_from("<%di" % n, raw, off + 8 + 108 * n)
        recs.append(r)
    return magic, recs


def test_f_dnv3_holds_the_interval_maximum_and_count_of_the_engine_getters():
    for value in (1, 2):
        magic, recs = node_volume(drive("imp%d" % value, LAW + ["--test-ponded-implicit", str(value)]))
        assert magic == MAGIC_DNV3 and len(recs) >= 20
        steps, start = chain(value), 0.0
        for r in recs:
            sel = [st for st in steps if start + 1e-6 < st["t"] <= r["t"] + 1e-6]
            start = r["t"]
            for k in range(len(JUNCTIONS)):
                gap = 0.0
                for st in sel:                              # the writer's rule: keep the larger
                    if st["agree"][k][0] > gap:
                        gap = st["agree"][k][0]
                assert r["gap"][k] == gap, (value, r["t"], k, r["gap"][k], gap)
                assert r["over"][k] == sum(st["agree"][k][1] for st in sel), (value, r["t"], k)
                made = sum(st["agree"][k][2] for st in sel)
                assert math.isclose(r["c_floor"][k], made, rel_tol=1e-12, abs_tol=1e-9) or (
                    math.isnan(made) and math.isnan(r["c_floor"][k])), (value, r["t"], k, r["c_floor"][k], made)
    over = node_volume(drive("imp2", LAW + ["--test-ponded-implicit", "2"]))[1]
    assert sum(sum(r["over"]) for r in over) > 0, "value 2 counted no step over"
    assert node_volume(drive("rel", LAW + ["--test-ponded-relaxed", "1"]))[0] == MAGIC_DNV3


def test_f_the_ponding_switches_off_write_dnv2():
    assert node_volume(drive("off_law", LAW))[0] == MAGIC_DNV2
    assert node_volume(drive("crown", ["--test-crown-area-off", "1"]))[0] == MAGIC_DNV2


def test_f_all_new_switches_off_is_byte_equal_to_the_previous_landing():
    for name, extra in (("off", []), ("off_law", LAW)):
        new, old = drive(name, extra), drive("prev_" + name, extra, prev=True)
        assert new["rc"] == 0 and old["rc"] == 0, (new["out"][-800:], old["out"][-800:])
        for f in ("o.out", "swmm_node_volume.bin", "swmm_step_diag.bin"):
            assert (new["dir"] / f).read_bytes() == (old["dir"] / f).read_bytes(), "%s: %s differs" % (name, f)
        assert m1.rpt_body(new["dir"] / "o.rpt") == m1.rpt_body(old["dir"] / "o.rpt"), name


def test_f_driver_refuses_bad_values_and_combinations():
    cases = (("relaxed2", LAW + ["--test-ponded-relaxed", "2"], "are 0 or 1"),
             ("crown2", ["--test-crown-area-off", "2"], "are 0 or 1"),
             ("implicit3", LAW + ["--test-ponded-implicit", "3"], "is 0, 1 or 2"),
             ("relaxed_nolaw", ["--test-ponded-relaxed", "1"], "need --test-ponded-state-consistent 1"),
             ("implicit_nolaw", ["--test-ponded-implicit", "1"], "need --test-ponded-state-consistent 1"),
             ("both", LAW + ["--test-ponded-relaxed", "1", "--test-ponded-implicit", "1"], "cannot both be on"))
    for name, extra, message in cases:
        res = drive("refuse_" + name, extra)
        assert res["rc"] != 0 and message in res["out"], (name, res["rc"], res["out"][-400:])


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:      # an engine or build failure is a failure, not a crash
                fails += 1
                print("FAIL ", name, repr(e)[:800])
    print("PASS REVIEW-M7-REPAIR-SWITCHES" if not fails else "FAIL REVIEW-M7-REPAIR-SWITCHES")
    sys.exit(1 if fails else 0)
