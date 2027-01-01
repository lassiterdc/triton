#!/usr/bin/env python3
"""NODE VOLUME EXACT -- AC-S1-2: the volume-exact node update (swmm_node_volume_exact, with
swmm_slot_full_area_flow) and the conduit momentum record (swmm_diag_conduit_momentum).

    HHEMT_COMPILE_VENUE=toolchain python test/test_node_volume_exact.py

Builds the SWMM library and the open-loop driver (test/openloop/openloop_driver.c) and runs:

  closed_chain     four 1 m pipes and a 50 m2 shaft with no outlet, filled and then drained, at
                   steps of 0.4, 0.2 and 0.1 s. The node error (inflow minus the water really stored,
                   summed over the nodes) is worked out here from a trace of every step: node volumes
                   from the trace, pipe water from the node depths by this file's own geometry. With the
                   keys on it is at most 0.01 percent of the inflow; with them off it is above. A second
                   run with rims the water rises over checks the same law above the rim.
  hanging_outlet   a steep pipe whose outlet is above the next node's floor (a critical end): the
                   steady flow is within 1 percent of Manning at the upstream depth, the node balance
                   closes, and no level moves more than 0.1 m in one step.
  momentum         the largest step miss of the pipe record equals the one worked out here from the
                   trace; a steady pipe with a minor loss the record does not know (a planted wrong
                   head) reports it.
  restart          a run stopped at 600 s and resumed from its snapshot writes the same records after
                   600 s as the run that was not stopped, byte for byte.

The other known-answer cases (steady full pipe, two shafts, fill and drain) run with both keys on in
test/test_known_answer_pressurized.py. Needs cc and cmake; no MPI and no TRITON host build.
"""
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASES = HERE / "pressurized_cases"
XSECT_DAT = ROOT / "external" / "swmm" / "src" / "solver" / "xsect.dat"
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (builds the library and the driver)
import test_review_m1_node_trace as m1        # noqa: E402  (trace decoder and replay writer)

FT = 0.3048
FT3 = FT ** 3
G_FT = 32.2                    # consts.h GRAVITY
PHI = 1.486                    # consts.h PHI
PRINT = 60.0
STOP_AT = 600.0
MAGIC_DNV4 = 0x444E5634
MAGIC_DCM1 = 0x44434D31
SLOT_CUT = 0.985257
NARROW_SLOT = 0.001             # slot width over diameter with swmm_node_volume_exact ...
NARROW_DECAY = 0.03             # ... which it reaches from Sjoberg's width at the cutoff over this share of D
SLOT_TOP = 1.78

# closed_chain: node inverts (m) in node-index order (J1..J4, S5) and the pipes' end nodes
Z = (0.20, 0.15, 0.10, 0.05, 0.0)
PIPES = ((0, 1), (1, 2), (2, 3), (3, 4))
D, L, N_MANNING = 1.0, 50.0, 0.013
SHAFT = 1.167                  # MIN_SURFAREA of the case, m2
KEYS_ON = ("--node-volume-exact", "1", "--slot-full-area-flow", "1")


def limit(case):
    """The case's SLOT limit in pressurized_cases/limits.tsv."""
    for ln in (CASES / "limits.tsv").read_text().splitlines():
        f = ln.split("\t")
        if f[:2] == [case, "SLOT"]:
            return float(f[2])
    raise AssertionError("no limit for %s" % case)


# ---------------------------------------------------------------------------
# geometry worked out here: the engine's circular area table and the two slot rules
# ---------------------------------------------------------------------------

def read_table(name):
    text = XSECT_DAT.read_text()
    m = re.search(r"double %s\[\d+\]\s*=[^{]*\{([^}]*)\}" % name, text)
    return [float(v) for v in m.group(1).replace("\n", " ").split(",") if v.strip()]


A_CIRC = read_table("A_Circ")
R_CIRC = read_table("R_Circ")


def lookup(x, table):
    """xsect.c lookup: linear, quadratic in the first two segments."""
    n = len(table)
    delta = 1.0 / (n - 1)
    i = int(x / delta)
    if i >= n - 1:
        return table[n - 1]
    x0, x1 = i * delta, (i + 1) * delta
    y = table[i] + (x - x0) * (table[i + 1] - table[i]) / delta
    if i < 2:
        y2 = y + (x - x0) * (x - x1) / delta ** 2 * (table[i] / 2 - table[i + 1] + table[i + 2] / 2)
        if y2 > 0:
            y = y2
    return max(y, 0.0)


def slot_width(yn):
    return 0.01 if yn > SLOT_TOP else 0.5423 * math.exp(-yn ** 2.4)


def narrow_integral(yn):
    """Integral of (narrow slot width / D) from the cutoff to yn, the keys on."""
    over = yn - SLOT_CUT
    return NARROW_SLOT * over + (slot_width(SLOT_CUT) - NARROW_SLOT) * NARROW_DECAY * (1.0 - math.exp(-over / NARROW_DECAY))


def pipe_area(y, on, d=D):
    """Flow area (m2) of the circular pipe at depth y (m): the keys on, the slot is narrow
    (narrow_integral) and stores its integral from the cutoff; off, today's height times width above the crown."""
    full = math.pi * d * d / 4
    yn = max(y, 1e-4 * FT) / d           # consts.h FUDGE, 0.0001 ft
    if on:
        if yn >= SLOT_CUT:
            return full * lookup(SLOT_CUT, A_CIRC) + d * d * narrow_integral(yn)
    elif yn >= 1.0:
        return full + (y - d) * slot_width(yn) * d
    return full * lookup(yn, A_CIRC)


# ---------------------------------------------------------------------------
# running the driver
# ---------------------------------------------------------------------------

def inflow(t):
    """The exchange of J1 (m3/s): 0.5 in, off at 900 s; 0.5 out from 1000 s until 1700 s."""
    s = min(1.0, t / 10.0) if t < 900 else max(0.0, 1 - (t - 900) / 10.0)
    r = 0.5 * s
    if t > 1000:
        r = -0.5 * min(1.0, (t - 1000) / 10.0) * (1.0 if t < 1700 else max(0.0, 1 - (t - 1700) / 10.0))
    return r


_DIRS = [0]


def run(case, dt, seconds, nodes, q, extra=(), edit=None, tag="", records=None):
    """One driver run of a case; `q(t)` is the exchange of the first node in the unit swmm_step takes,
    ft3/s whatever the model's FLOW_UNITS. Returns paths and nodes."""
    b = f3.built()
    _DIRS[0] += 1
    d = b["tmp"] / ("nv%d%s" % (_DIRS[0], tag))
    shutil.copytree(str(CASES / case), str(d))
    inp = d / "swmm" / "hydraulics.inp"
    if edit:
        inp.write_text(edit(inp.read_text()))
    n_rec = records if records is not None else int(round(seconds / dt))
    rows = [(dt, [q((s + 1) * dt)] + [0.0] * (len(nodes) - 1)) for s in range(n_rec)]
    m1.write_replay(d / "replay.bin", rows, len(nodes))
    f3.write_lines(d / "traced.txt", nodes)
    out = d / "out"
    out.mkdir()
    (d / "rep").mkdir()
    cmd = [str(b["driver"]), "--inp", str(inp), "--rpt", str(out / "o.rpt"), "--out", str(out / "o.out"),
           "--replay", str(d / "replay.bin"), "--log", str(out / "log.tsv"), "--report-prefix", str(d / "rep") + "/",
           "--node-trace", str(d / "traced.txt"), "--print-interval", "%g" % PRINT] + [str(a) for a in extra]
    p = subprocess.run(cmd, cwd=str(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.returncode == 0, "driver exit %d: %s" % (p.returncode, p.stdout[-800:])
    return dict(dir=d, out=out, nodes=nodes)


def trace(res):
    hdr, recs = m1.decode_dnt1((res["out"] / "swmm_node_trace.bin").read_bytes(), len(res["nodes"]))
    assert hdr == (m1.MAGIC_DNT1, 1, 8, len(res["nodes"])) and recs, "bad node trace: %r" % (hdr,)
    return recs


def node_volume(res):
    """[{t_end, dv, dvol, dlink, carry_end, carry_level_max}] of a DNV4 file (ft3, ft)."""
    data = (res["out"] / "swmm_node_volume.bin").read_bytes()
    magic, _, _, n = struct.unpack_from("<4i", data, 0)
    assert magic == MAGIC_DNV4, "not DNV4: %#x" % magic
    size = 8 + 116 * n
    assert (len(data) - 16) % size == 0
    out = []
    for off in range(16, len(data), size):
        col = lambda j: struct.unpack_from("<%dd" % n, data, off + 8 + 8 * n * j)
        tail = off + 8 + 88 * n + 12 * n
        out.append(dict(t_end=struct.unpack_from("<d", data, off)[0], dv=col(0), dvol=col(1), dlink=col(2),
                        carry_end=struct.unpack_from("<%dd" % n, data, tail),
                        carry_level_max=struct.unpack_from("<%dd" % n, data, tail + 8 * n)))
    return out


def momentum(res):
    """[{t_end, n_steps, full_time, head_diff_time, flow_sq_time, q_start, q_end, max_miss}]."""
    data = (res["out"] / "swmm_conduit_momentum.bin").read_bytes()
    magic, _, _, m = struct.unpack_from("<4i", data, 0)
    assert magic == MAGIC_DCM1, "not DCM1: %#x" % magic
    size = 16 + 48 * m
    assert (len(data) - 16) % size == 0
    names = ("full_time", "head_diff_time", "flow_sq_time", "q_start", "q_end", "max_miss")
    out = []
    for off in range(16, len(data), size):
        rec = dict(zip(("t_end", "n_steps"), struct.unpack_from("<di", data, off)))
        for j, name in enumerate(names):
            rec[name] = struct.unpack_from("<%dd" % m, data, off + 16 + 8 * m * j)
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# measures
# ---------------------------------------------------------------------------

def chain_balance(res, on):
    """(node error m3, inflow m3): per node, the net inflow volumes of the trace minus the change of
    the water in the node and in its halves of its pipes."""
    recs = trace(res)
    n = len(Z)

    def halves(depths):
        h = [0.0] * n
        for a, b in PIPES:
            h[a] += pipe_area(depths[a], on) * L / 2
            h[b] += pipe_area(depths[b], on) * L / 2
        return h

    first = recs[0]["nodes"]
    y0 = [first[k]["yOld"] * FT for k in range(n)]
    start = halves(y0)
    end = halves([recs[-1]["nodes"][k]["yNew"] * FT for k in range(n)])
    err = 0.0
    for k in range(n):
        dv = sum(r["nodes"][k]["dV"] for r in recs) * FT3
        own = (recs[-1]["nodes"][k]["newVolume"] - first[k]["oldVolume"]) * FT3
        err += abs(dv - own - (end[k] - start[k]))
    water_in = sum(max(inflow((s + 1) * r["dt"]), 0.0) * r["dt"] for s, r in enumerate(recs))
    return err, water_in


def check_intervals(recs, volumes):
    """T3, every run with the volume key: per node and print interval, inflow less stored water is at
    most 0.001 m times the surface area (0.001 m3 if larger), and no step carries more than 0.01 m.
    `recs` is the node trace and `volumes` the DNV4 records, both over the same nodes."""
    assert volumes, "no node volume record"
    t0 = 0.0
    for rec in volumes:
        inside = [r for r in recs if t0 + 1e-6 < r["t_end"] <= rec["t_end"] + 1e-6]
        t0 = rec["t_end"]
        for k in range(len(rec["dv"])):
            area = min(r["nodes"][k]["surfArea"] for r in inside) * FT ** 2
            late = (rec["dv"][k] - rec["dvol"][k] - rec["dlink"][k]) * FT3
            assert abs(late) <= max(1e-3 * area, 1e-3), \
                "interval %g node %d: %.4g m3 not stored" % (rec["t_end"], k, late)
            assert rec["carry_level_max"][k] * FT <= 0.01, \
                "interval %g node %d: a step carried %.4g m" % (rec["t_end"], k, rec["carry_level_max"][k] * FT)


def test_geometry_controls():
    # Table T1: today's height times width at 1.78 diameters is 0.0078 D2. With the keys on, one more
    # metre of head well above the crown stores the water of a 0.001 D slot, not of the Sjoberg one.
    assert abs((pipe_area(3.0, True) - pipe_area(2.0, True)) - NARROW_SLOT * D) < 1e-12
    assert abs(0.78 * slot_width(1.78) - 0.0078) < 1e-4
    areas = [pipe_area(y, True) for y in (0.99, 1.29, 1.5, 1.78, 3.0)]
    assert areas == sorted(areas), "the stored area with the keys on never falls: %r" % areas
    assert pipe_area(1.29, False) > pipe_area(1.78, False), "today's area falls above 1.29 diameters"


def chain_run(dt, keys, edit=None, extra=()):
    return run("closed_chain", dt, 1800.0, ["J1", "J2", "J3", "J4", "S5"], lambda t: inflow(t) / FT3,
               extra=list(keys) + list(extra), edit=edit)


def test_closed_chain_balance():
    for dt in (0.4, 0.2, 0.1):
        res = chain_run(dt, KEYS_ON)
        err, water_in = chain_balance(res, True)
        print("closed_chain on  dt=%g node_error=%.6g m3 inflow=%.6g" % (dt, err, water_in))
        assert err <= limit("closed_chain") * water_in, "keys on, dt %g: node error %.6g m3 above 0.01 %% of %.6g" % (dt, err, water_in)
        check_intervals(trace(res), node_volume(res))
    res = chain_run(0.4, ())
    err, water_in = chain_balance(res, False)
    print("closed_chain off dt=0.4 node_error=%.6g m3" % err)
    assert err > limit("closed_chain") * water_in, "the chain no longer shows the failure it exists for: %.6g m3" % err


def test_closed_chain_over_the_rim():
    res = chain_run(0.2, KEYS_ON, edit=lambda t: re.sub(r"(?m)^(J\d\s+\S+\s+)10\.0", r"\g<1>2.0", t))
    assert max(r["nodes"][0]["yNew"] for r in trace(res)) * FT > 2.0, "the water never rose over the rim"
    err, water_in = chain_balance(res, True)
    assert err <= 1e-4 * water_in, "over the rim: node error %.6g m3" % err


def test_hanging_outlet():
    q = 0.5
    res = run("hanging_outlet", 0.4, 900.0, ["J1", "J2"], lambda t: q * min(1.0, t / 60.0) / FT3,
              extra=KEYS_ON)
    recs = trace(res)
    tail = [r for r in recs if r["t_end"] > 600.0]
    y = sum(r["nodes"][0]["yNew"] for r in tail) / len(tail) * FT
    flow = sum(r["nodes"][0]["q_out"] - r["nodes"][0]["q_in"] for r in tail) / len(tail) * FT3
    slope = 2.0 / math.sqrt(100.0 ** 2 - 2.0 ** 2)
    a = math.pi / 4 * lookup(y, A_CIRC)
    r = 0.25 * lookup(y, R_CIRC)
    want = a * r ** (2.0 / 3.0) * math.sqrt(slope) / N_MANNING
    print("hanging_outlet depth=%.4f m flow=%.5f manning=%.5f" % (y, flow, want))
    tol = limit("hanging_outlet")
    assert abs(flow - q) <= tol * q and abs(flow - want) <= tol * want
    jumps = max(abs(n["yNew"] - n["yOld"]) * FT for r in recs for n in r["nodes"])
    assert jumps <= 0.1, "a level moved %.3f m in one step" % jumps
    water_in = sum(q * min(1.0, (s + 1) * 0.4 / 60.0) * 0.4 for s in range(len(recs)))
    vols = node_volume(res)
    err = sum(abs(sum(v["dv"][k] - v["dvol"][k] - v["dlink"][k] for v in vols)) for k in range(2)) * FT3
    assert err <= 1e-4 * water_in, "critical-end charge: node error %.6g m3" % err


def step_misses(recs, print_t):
    """Per pipe and print interval, the largest |head difference - friction - change of flow| (ft) of
    the chain's full steps, from the trace alone."""
    d = D / FT
    length = L / FT
    af, rf = math.pi * d * d / 4, d / 4
    k_fric = G_FT * (N_MANNING / PHI) ** 2
    out, q_old, idx = [[0.0] * 4], [0.0] * 4, 1
    for r in recs:
        flow = 0.0
        for p, (a, b) in enumerate(PIPES):
            flow += r["nodes"][a]["q_out"] - r["nodes"][a]["q_in"]
            na, nb = r["nodes"][a], r["nodes"][b]
            if na["yNew"] >= d and nb["yNew"] >= d:
                dh = (na["yNew"] + Z[a] / FT) - (nb["yNew"] + Z[b] / FT)
                miss = abs(dh - length * (k_fric * flow * abs(flow) / (af * af * rf ** 1.33333)
                                          + (flow - q_old[p]) / (af * r["dt"])) / G_FT)
                out[-1][p] = max(out[-1][p], miss)
            q_old[p] = flow
        if r["t_end"] >= print_t * idx - 1e-6:
            out.append([0.0] * 4)
            idx += 1
    return out


def test_momentum_record():
    res = chain_run(0.4, KEYS_ON, extra=("--conduit-momentum", "1"))
    recs = momentum(res)
    want = step_misses(trace(res), PRINT)
    seen = 0
    for i, rec in enumerate(recs):
        for p in range(4):
            assert abs(rec["max_miss"][p] - want[i][p]) <= 1e-6 + 1e-6 * want[i][p], \
                "interval %d pipe %d: record %.9g, outside %.9g ft" % (i, p, rec["max_miss"][p], want[i][p])
            seen += rec["full_time"][p] > 0
    assert seen, "no pipe was ever full"

    def plant(text):
        return text + "\n[LOSSES]\n;;Link  Kentry  Kexit  Kavg\nC1      0.5     0      0\n"
    for planted in (False, True):
        res = run("steady_full_pipe", 0.36, 1800.0, ["J1"], lambda t: 0.0, edit=(lambda t: (
            plant(t) if planted else t).replace("EXTRAN", "SLOT")), extra=list(KEYS_ON) + ["--conduit-momentum", "1"])
        miss = momentum(res)[-1]["max_miss"][0] * FT
        head = 0.5 * (1.0 / (math.pi / 4)) ** 2 / (2 * 9.81)
        if planted:
            assert abs(miss - head) <= 0.02 * head, "planted loss %.5f m, reported %.5f m" % (head, miss)
        else:
            assert miss <= 1e-3, "the sound pipe misses by %.5f m" % miss


def test_full_box_pipe():
    # DR-4: a full pipe loses the head of the full-pipe Manning formula, also where its slot has not
    # yet made up the area the section lacks at the crown cutoff (1.5 percent of a box).
    def box(text):
        text, count = re.subn(r"(?m)^C1(\s+)CIRCULAR(\s+)1\.0(\s+)0", r"C1\1RECT_CLOSED\g<2>1.0\g<3>1.0", text)
        assert count == 1, "the case names the shape of C1 once"
        return text.replace("EXTRAN", "SLOT")

    res = run("steady_full_pipe", 0.36, 3600.0, ["J1"], lambda t: 0.0, edit=box, extra=KEYS_ON)
    recs = trace(res)
    tail = [r["nodes"][0]["yNew"] * FT for r in recs if r["t_end"] >= recs[-1]["t_end"] - 300.0]
    want = 100.0 * (N_MANNING * 1.0 / (1.0 * 0.25 ** (2.0 / 3.0))) ** 2    # L 100 m, Q 1 m3/s, 1 m x 1 m
    loss = sum(tail) / len(tail) - 3.0                                    # the outfall stage
    print("full_box_pipe head_loss=%.6f m manning=%.6f m" % (loss, want))
    assert min(tail) > 1.0, "the pipe is not full"
    assert abs(loss - want) <= 1e-3 * want, "head loss %.6f m, formula %.6f m" % (loss, want)


def critical_depth(q, d):
    """Critical depth (m) of flow q (m3/s) in a circular pipe of diameter d, by bisection."""
    lo, hi = 1e-3 * d, 0.999 * d
    for _ in range(60):
        y = 0.5 * (lo + hi)
        theta = 2.0 * math.acos(1.0 - 2.0 * y / d)
        area, top = d * d / 8.0 * (theta - math.sin(theta)), d * math.sin(theta / 2.0)
        lo, hi = (y, hi) if q * q * top / (9.81 * area ** 3) > 1.0 else (lo, y)
    return y


def test_surcharged_pipe_to_a_drop():
    # A pipe full at its upstream end that drops off an outlet offset: the downstream end runs at
    # critical depth, so the momentum equation's areas follow depths that the node depths do not give.
    # Steady, the upstream head above that end is friction and the change of momentum along the pipe.
    def drop(text):
        for old, new in ((r"(?m)^(O1\s+)0\.0(\s+FIXED\s+)3\.0", r"\g<1>-5.0\g<2>-4.9"),
                         (r"(?m)^(C1\s+J1\s+O1\s+100\.0\s+0\.013\s+0\s+)0", r"\g<1>5.0"),
                         (r"(?m)^(J1\s+0\.0\s+10\.0\s+)3\.0", r"\g<1>1.5"),
                         (r'(?m)^(J1\s+FLOW\s+""\s+FLOW\s+1\.0\s+1\.0\s+)1\.0', r"\g<1>2.0")):
            text, count = re.subn(old, new, text)
            assert count == 1, "the case matches %s once" % old
        return text.replace("EXTRAN", "SLOT")

    q = 2.0
    res = run("steady_full_pipe", 0.36, 3600.0, ["J1"], lambda t: 0.0, edit=drop, extra=KEYS_ON)
    recs = trace(res)
    tail = [r["nodes"][0]["yNew"] * FT for r in recs if r["t_end"] >= recs[-1]["t_end"] - 300.0]
    full = math.pi / 4.0
    yc = critical_depth(q, 1.0)
    theta = 2.0 * math.acos(1.0 - 2.0 * yc)
    v = q / full
    friction = 100.0 * (N_MANNING * q / (full * 0.25 ** (2.0 / 3.0))) ** 2
    want = yc + friction + v * v * (full - (theta - math.sin(theta)) / 8.0) / (9.81 * full)
    depth = sum(tail) / len(tail)
    print("surcharged_pipe_to_a_drop depth=%.4f m formula=%.4f m spread=%.4f m" % (depth, want, max(tail) - min(tail)))
    assert 0.5 * (want + yc) > 1.0, "the case does not run with its mid depth above the crown"
    assert abs(depth - want) <= 0.02, "upstream depth %.4f m, formula %.4f m" % (depth, want)


def records_after(path, header, size, t):
    data = path.read_bytes()
    return [data[o:o + size] for o in range(header, len(data), size)
            if struct.unpack_from("<d", data, o)[0] > t + 1e-6]


def test_stopped_and_resumed():
    nodes = ["J1", "J2", "J3", "J4", "S5"]
    keys = list(KEYS_ON) + ["--conduit-momentum", "1"]
    full = chain_run(0.4, keys)
    snap = full["dir"].parent / ("nv%d.snapshot" % _DIRS[0])
    k = int(round(STOP_AT / 0.4))
    chain_run(0.4, keys, extra=("--save-snapshot", snap, "--stop-record", k))
    resumed = chain_run(0.4, keys, extra=("--load-snapshot", snap, "--skip-records", k))
    for name, size in (("swmm_node_volume.bin", 8 + 116 * len(nodes)), ("swmm_node_trace.bin", 24 + 152 * len(nodes)),
                       ("swmm_conduit_momentum.bin", 16 + 48 * 4)):
        a = records_after(full["out"] / name, 16, size, STOP_AT)
        b = records_after(resumed["out"] / name, 16, size, STOP_AT)
        assert a and a == b, "%s differs after %g s (%d and %d records)" % (name, STOP_AT, len(a), len(b))

    def report(res):
        return [ln for ln in (res["out"] / "o.rpt").read_text(errors="replace").splitlines()
                if not ln.strip().startswith(("Analysis begun on:", "Analysis ended on:", "Total elapsed time:"))]
    assert report(full) == report(resumed), "the report of the resumed run differs"


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS %s" % t.__name__)
        except (AssertionError, OSError, struct.error) as e:
            failed += 1
            print("FAIL %s: %s" % (t.__name__, e))
    print("NODE VOLUME EXACT: %s" % ("FAIL" if failed else "PASS"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
