#!/usr/bin/env python3
"""The coupled tests of the flood head cap (cfg swmm_flood_head_cap), on test/coupled_case_flood_cap/.

    python test/test_review_flood_head_cap.py

Needs a coupled triton.exe: $TRITON_EXE, else build/triton.exe of this tree, and mpirun.

For EXTRAN and SLOT, coupling intervals 1 and 4, with and without sub-steps, on 1 and 8 ranks:

  still  still water over a full and closed sewer: the exchange of every coupling node, one
         junction alone in its cell and two in one cell, falls below 0.000001 m3/s;
  flood  a flooding and draining case: water is returned; the returned water equals the
         flooding volume the nodes lost over all sub-steps; the surface balance closes; no
         node holds volume above its rim; the fall of the limit leaves created water in the
         node record; and, at interval 1, no head passes the rim plus the depth of the cell
         before the exchange.

Then the refusals: a value other than 0 or 1 and each combination the key is refused beside.
"""
import atexit
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = HERE / "coupled_case_flood_cap"
EXE = Path(os.environ.get("TRITON_EXE", HERE.parent / "build" / "triton.exe")).resolve()

FT = 0.3048
FT3 = 0.028316847
RIM = 1.0
NPS = (1, 8)

_TMP = Path(tempfile.mkdtemp(prefix="fhc", dir=tempfile.gettempdir()))
atexit.register(shutil.rmtree, str(_TMP), True)
_n = [0]


def run(np, variant, surcharge, keys, expect_ok=True):
    """One run in its own copy of the case; returns (directory, exit code, log)."""
    _n[0] += 1
    d = _TMP / ("r%d" % _n[0])
    shutil.copytree(CASE, d)
    inp = d / "swmm" / ("still.inp" if variant == "still" else "hydraulics.inp")
    text = inp.read_text().replace("SURCHARGE_METHOD     EXTRAN", "SURCHARGE_METHOD     " + surcharge)
    (d / "swmm" / "hydraulics.inp").write_text(text)
    cfg = dict(keys)
    if variant == "still":
        cfg.update(h_infile='"init_h_still.dem"', swmm_coupling_nodes="coupling_still.txt", sim_duration=300)
    lines = [ln for ln in (d / "TRITONSWMM.cfg").read_text().splitlines() if ln.split("=")[0] not in cfg]
    lines += ["%s=%s" % kv for kv in cfg.items()]
    (d / "run.cfg").write_text("\n".join(lines) + "\n")
    (d / "build").mkdir()
    (d / "build" / "triton.exe").symlink_to(EXE)
    launch = [] if np == 1 else ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(np)]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    p = subprocess.run(launch + ["./build/triton.exe", "run.cfg"], cwd=str(d), env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, errors="replace", timeout=600)
    if expect_ok:
        assert p.returncode == 0 and "Simulation ends" in p.stdout, "run failed in %s:\n%s" % (d, p.stdout[-3000:])
    return d, p.returncode, p.stdout


def names(path):
    return [s for s in Path(path).read_text().split("\n") if s]


def exchange_records(d):
    raw = (d / "output" / "swmm" / "hydraulics_exchange_replay.bin").read_bytes()
    magic, n, width = struct.unpack_from("<3i", raw, 0)
    assert magic == 0x53574D33 and width == 8, (hex(magic), width)
    assert struct.unpack_from("<i", raw, 12)[0] & 2, "the side-file header does not carry the flood head cap flag"
    size = 8 * (1 + n)
    return [struct.unpack_from("<%dd" % (1 + n), raw, o) for o in range(16, len(raw), size)]


def balance(d):
    rows = (d / "output" / "domain_balance.csv").read_text().splitlines()
    head = [c.strip() for c in rows[0].lstrip("%").split(",")]
    assert "swmm_spill_return_m3" in head, head
    assert head.index("swmm_spill_return_m3") == head.index("swmm_exchange_m3") + 1, head
    return [dict(zip(head, map(float, r.split(",")))) for r in rows[1:]]


def node_volume(d):
    """(node names, {"q_lost"/"c_floor": per node, m3}) summed over every record."""
    nodes = names(d / "output" / "swmm_node_volume.nodes")
    raw = (d / "output" / "swmm_node_volume.bin").read_bytes()
    n = struct.unpack_from("<i", raw, 12)[0]
    assert n == len(nodes)
    size = 8 + 100 * n
    total = {"q_lost": [0.0] * n, "c_floor": [0.0] * n}
    for o in range(16, len(raw), size):
        for key, column in (("q_lost", 5), ("c_floor", 7)):
            vals = struct.unpack_from("<%dd" % n, raw, o + 8 + 8 * n * column)
            total[key] = [a + b * FT3 for a, b in zip(total[key], vals)]
    return nodes, total


def node_trace(d, n):
    """[(t_end, [(newVolume ft3, yNew ft) per traced node])] of swmm_node_trace.bin."""
    raw = (d / "output" / "swmm_node_trace.bin").read_bytes()
    size = 24 + 152 * n
    out = []
    for o in range(16, len(raw), size):
        t = struct.unpack_from("<d", raw, o)[0]
        nodes = []
        for k in range(n):
            vals = struct.unpack_from("<18d", raw, o + 24 + 152 * k + 8)
            nodes.append((vals[2], vals[6]))
        out.append((t, nodes))
    return out


def exchange_hold(d):
    """[(t_end, [hold per coupling node])] of exchange_hold.bin."""
    raw = (d / "output" / "swmm" / "exchange_hold.bin").read_bytes()
    n, m = struct.unpack_from("<2i", raw, 12)
    start = 20 + 4 * n
    size = 8 * (2 + 3 * n + m)
    return [(v[0], v[2:2 + n]) for v in
            (struct.unpack_from("<%dd" % (size // 8), raw, o) for o in range(start, len(raw), size))]


def check_still(np, surcharge, interval, substep):
    d, _, _ = run(np, "still", surcharge, dict(swmm_flood_head_cap=1, swmm_coupling_interval=interval,
                                              swmm_substep=substep, diag_domain_balance=1))
    recs = exchange_records(d)
    assert len(recs) > 40
    nodes = names(d / "coupling_still.txt")
    for k, name in enumerate(nodes):
        worst = max(abs(r[1 + k]) * FT3 for r in recs[-20:])
        assert worst < 1e-6, "still water: node %s exchanges %.3g m3/s (%s)" % (name, worst, d)
    check_closed(d)


def check_closed(d):
    for row in balance(d):
        assert abs(row["residual_m3"]) < 1e-6, "surface balance open by %.3g m3 at t=%g (%s)" % (
            row["residual_m3"], row["t_end"], d)


def check_flood(np, surcharge, interval, substep):
    coupled = names(CASE / "coupling.txt")
    keys = dict(swmm_flood_head_cap=1, swmm_coupling_interval=interval, swmm_substep=substep,
                diag_domain_balance=1, swmm_diag_steps=1, swmm_diag_node_volume=1,
                swmm_diag_node_trace="coupling.txt")
    if interval == 1:
        keys["swmm_diag_exchange_hold"] = 1
    d, _, _ = run(np, "flood", surcharge, keys)
    check_closed(d)

    returned = sum(row["swmm_spill_return_m3"] for row in balance(d))
    nodes, total = node_volume(d)
    lost = sum(total["q_lost"][nodes.index(c)] for c in coupled)
    created = sum(total["c_floor"][nodes.index(c)] for c in coupled)
    assert returned > 1.0, "the case returned only %.3g m3 (%s)" % (returned, d)
    assert abs(returned - lost) <= 1e-8 * lost, "returned %.12g m3, nodes lost %.12g m3 (%s)" % (returned, lost, d)
    assert created > 0.0, "the falling limit left no created water in the node record (%s)" % d

    trace = node_trace(d, len(coupled))
    for t, per_node in trace:
        for name, (volume, _) in zip(coupled, per_node):
            assert volume <= 1e-9, "node %s holds %.3g ft3 above its rim at t=%g (%s)" % (name, volume, t, d)
    if interval != 1:
        return
    hold = exchange_hold(d)
    i = 0
    for t, per_node in trace:
        while i + 1 < len(hold) and hold[i][0] < t - 1e-3:
            i += 1
        for k, (name, (_, y)) in enumerate(zip(coupled, per_node)):
            limit = RIM + hold[i][1][k]
            assert y * FT <= limit + 1e-8, "node %s at t=%g: head %.12g m above the limit %.12g m (%s)" % (
                name, t, y * FT, limit, d)


def check_refusals():
    cases = [
        ({"swmm_flood_head_cap": 2}, ["swmm_flood_head_cap must be 0 or 1, read 2"]),
        ({"swmm_stock_ponding": 1}, ["swmm_stock_ponding=1"]),
        ({"swmm_test_ponded_state_consistent": 1}, ["swmm_test_ponded_state_consistent=1"]),
        ({"swmm_test_store_drop_booked": 1}, ["swmm_test_store_drop_booked=1"]),
        ({"swmm_test_ponded_state_consistent": 1, "swmm_test_ponded_relaxed": 1}, ["swmm_test_ponded_relaxed=1"]),
        ({"swmm_test_ponded_state_consistent": 1, "swmm_test_ponded_implicit": 2}, ["swmm_test_ponded_implicit=2"]),
        ({"swmm_book_surface_flood": 1}, ["swmm_book_surface_flood=1"]),
        ({"swmm_coupling_lag": 1}, ["swmm_coupling_lag=1"]),
    ]
    for np in NPS:
        for extra, needles in cases:
            keys = {"swmm_flood_head_cap": 1}
            keys.update(extra)
            d, rc, log = run(np, "flood", "EXTRAN", keys, expect_ok=False)
            assert rc != 0 and "Simulation ends" not in log, "not refused: %s (%s)" % (keys, d)
            assert not list((d / "output").rglob("*.rpt")), "SWMM was started before the refusal of %s" % keys
            for needle in needles + ["swmm_flood_head_cap"]:
                assert needle in log, "the refusal of %s does not name %r:\n%s" % (keys, needle, log[-2000:])


def main():
    if not EXE.is_file():
        print("no coupled triton.exe at %s (build it, or set TRITON_EXE)" % EXE)
        return 1
    failed = 0
    cases = [(check, np, s, i, sub) for check in (check_still, check_flood) for np in NPS
             for s in ("EXTRAN", "SLOT") for i in (1, 4) for sub in (0, 1)]
    for check, *args in cases + [(check_refusals,)]:
        label = "%s %s" % (check.__name__, args)
        try:
            check(*args)
            print("PASS", label)
        except AssertionError as e:
            failed += 1
            print("FAIL", label, e)
    print("%d failed" % failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
