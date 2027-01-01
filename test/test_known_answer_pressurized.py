#!/usr/bin/env python3
"""KNOWN-ANSWER PRESSURIZED CASES -- DR-4: three small sewer cases with a known answer.

    python test/test_known_answer_pressurized.py

Runs the three cases under test/pressurized_cases/ through the open-loop driver
(test/openloop/openloop_driver.c), with SLOT and EXTRAN and with --node-area-mean 0 and 1, and with
SLOT a third time with swmm_node_volume_exact=1 and swmm_slot_full_area_flow=1 (key 2 below):

  1. steady_full_pipe  Steady flow in a full pipe: the head loss is the Manning formula. The limit
                       is 1 percent.
  2. two_shafts        Water swinging between two storage shafts of 400 m2 joined by a 1 m circular
                       pipe of 20 m length (roughness 0.001): the period is 2*pi*sqrt(L*A/(2*g*A_p))
                       = 143.2 s for both methods. The limit is 2 percent. The damping is reported
                       and has no limit. The key does not act on storage units, so the outputs with
                       the key off and on must be the same bytes.
  3. fill_and_drain    A junction that fills through its crown and drains again: the water created
                       over one full cycle, as a share of the water that went in, is the Flow
                       Routing Continuity error. The limit is 1 percent.

Those limits stand in test/pressurized_cases/limits.tsv. A key-2 row outside its limit fails the
test: the two keys exist to meet them, and so does a key-2 node and print interval outside T3's
balance rule (test_node_volume_exact.check_intervals). Each of the fifteen combinations prints
one row. The stored result table is test/pressurized_cases/results.tsv: a row outside its limit is
stored with the status "outside" and finding=yes; a row that the stored table calls "within" and
the run now puts outside fails the test. A run that does not finish or gives no number also fails,
and so does any byte difference between the key off and key on runs of case 2 (the report compared
without its wall-clock lines). Later solver changes are therefore held to what was reached.

Needs cc and cmake; no MPI and no TRITON host build.
"""
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASES = HERE / "pressurized_cases"
LIMITS = CASES / "limits.tsv"
RESULTS = CASES / "results.tsv"
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (builds the library and the driver)
import test_review_m1_node_trace as m1        # noqa: E402  (trace decoder and replay writer)
import test_node_volume_exact as nv           # noqa: E402  (DNV4 reader and T3's per-interval rule)

DT = 0.36
FT_TO_M = 0.3048
FT3_TO_M3 = 0.028316846592
G = 9.81
WALL_CLOCK = ("Analysis begun on:", "Analysis ended on:", "Total elapsed time:")
CASE_ORDER = ("steady_full_pipe", "two_shafts", "fill_and_drain")
METHODS = ("SLOT", "EXTRAN")
BOTH_KEYS = 2                  # swmm_node_volume_exact=1 and swmm_slot_full_area_flow=1, SLOT only
SPECS = {
    "steady_full_pipe": dict(seconds=3600.0, nodes=["J1"]),
    "two_shafts": dict(seconds=1200.0, nodes=["S1", "S2"]),
    "fill_and_drain": dict(seconds=3600.0, nodes=["J1"]),
}
_STEADY = dict(D=1.0, L=100.0, n=0.013, Q=1.0, stage=3.0)
_SHAFTS = dict(A=400.0, L=20.0, D=1.0)
_FILL = dict(D=1.0)


class NoNumber(Exception):
    """A combination ran but its measure cannot be given (the test fails on it)."""


def keys_of(method):
    return (0, 1, BOTH_KEYS) if method == "SLOT" else (0, 1)


def combinations():
    return [(c, m, k) for c in CASE_ORDER for m in METHODS for k in keys_of(m)]


# ---------------------------------------------------------------------------
# running one combination through the driver
# ---------------------------------------------------------------------------

_RUNS = {}


def run_case(case, method, key):
    """(workdir, outdir, rc, output) of one case/method/key run, memoised."""
    tag = (case, method, key)
    if tag in _RUNS:
        return _RUNS[tag]
    f3.built()                                 # refuses outside the build venue; builds once
    tmp = f3.built()["tmp"]
    d = tmp / ("press_%s_%s_%d" % (case, method, key))
    if d.exists():
        shutil.rmtree(str(d))
    shutil.copytree(str(CASES / case), str(d))
    inp = d / "swmm" / "hydraulics.inp"
    text = inp.read_text()
    if method == "SLOT":
        text, n = re.subn(r"(?m)^SURCHARGE_METHOD\s+\S+", "SURCHARGE_METHOD     SLOT", text)
        assert n == 1, "the case names SURCHARGE_METHOD once"
    inp.write_text(text)

    spec = SPECS[case]
    nodes = spec["nodes"]
    n_rec = max(1, int(math.ceil(spec["seconds"] / DT)))
    rows = [(DT, [0.0] * len(nodes))] * n_rec
    replay = d / "replay.bin"
    m1.write_replay(replay, rows, len(nodes))
    trace_list = d / "traced.txt"
    f3.write_lines(trace_list, nodes)
    out = d / "out"
    out.mkdir()
    (d / "rep").mkdir()
    cmd = [str(f3.built()["driver"]), "--inp", str(inp), "--rpt", str(out / "o.rpt"),
           "--out", str(out / "o.out"), "--replay", str(replay), "--log", str(out / "log.tsv"),
           "--arm", "recorded", "--report-prefix", str(d / "rep") + "/",
           "--node-trace", str(trace_list), "--print-interval", "60"]
    cmd += (["--node-volume-exact", "1", "--slot-full-area-flow", "1"] if key == BOTH_KEYS
            else ["--node-area-mean", str(key)])
    p = subprocess.run(cmd, cwd=str(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = dict(dir=d, out=out, rc=p.returncode, log=p.stdout, nodes=len(nodes))
    _RUNS[tag] = res
    return res


def trace_of(res):
    """The decoded records of swmm_node_trace.bin; raises NoNumber when absent or wrong."""
    if res["rc"] != 0:
        raise NoNumber("driver exit %d: %s" % (res["rc"], res["log"][-400:].strip()))
    path = res["out"] / "swmm_node_trace.bin"
    if not path.exists():
        raise NoNumber("no swmm_node_trace.bin")
    hdr, recs = m1.decode_dnt1(path.read_bytes(), res["nodes"])
    if hdr != (m1.MAGIC_DNT1, 1, 8, res["nodes"]) or recs is None or len(recs) < 10:
        raise NoNumber("swmm_node_trace.bin header or length is wrong: %r, %r" % (hdr, None if recs is None else len(recs)))
    return recs


# ---------------------------------------------------------------------------
# the three measures
# ---------------------------------------------------------------------------

def manning_head_loss(q, D, L, n):
    """Manning friction loss of a full circular pipe (SI): L * (n Q / (A R^(2/3)))^2."""
    area = math.pi * D * D / 4.0
    rh = D / 4.0
    return L * (n * q / (area * rh ** (2.0 / 3.0))) ** 2


def measure_steady(res):
    recs = trace_of(res)
    ts = [r["t_end"] for r in recs]
    dep = [r["nodes"][0]["yNew"] * FT_TO_M for r in recs]
    tail = [d for t, d in zip(ts, dep) if t >= ts[-1] - 300.0]
    if len(tail) < 10:
        raise NoNumber("too few steps enter the measurement window")
    if min(tail) <= _STEADY["D"]:
        raise NoNumber("the pipe is not full over the window: least depth %.4f m" % min(tail))
    loss = sum(tail) / len(tail) - _STEADY["stage"]
    want = manning_head_loss(_STEADY["Q"], _STEADY["D"], _STEADY["L"], _STEADY["n"])
    rel = abs(loss - want) / want
    return rel, dict(head_loss_m=loss, manning_m=want, depth_m=sum(tail) / len(tail),
                     spread_m=max(tail) - min(tail))


def shaft_period(recs):
    ts = [r["t_end"] for r in recs]
    lev = [(r["nodes"][0]["yNew"] - r["nodes"][1]["yNew"]) * FT_TO_M for r in recs]
    crossings = []
    for i in range(len(recs) - 1):
        if lev[i] <= 0.0 < lev[i + 1]:
            f = -lev[i] / (lev[i + 1] - lev[i])
            crossings.append(ts[i] + f * (ts[i + 1] - ts[i]))
    if len(crossings) < 5:
        raise NoNumber("only %d upward zero crossings of the level difference" % len(crossings))
    use = crossings[1:]
    periods = [use[i + 1] - use[i] for i in range(len(use) - 1)]
    if not periods:
        raise NoNumber("no full period between zero crossings")
    period = sum(periods) / len(periods)
    peaks = []
    t_start = crossings[1]
    for i in range(1, len(recs) - 1):
        if ts[i] > t_start and lev[i] > 0.0 and lev[i] >= lev[i - 1] and lev[i] > lev[i + 1]:
            peaks.append(lev[i])
    damp = float("nan")
    if len(peaks) >= 2 and peaks[0] > 0.0 and peaks[-1] > 0.0:
        damp = (peaks[-1] / peaks[0]) ** (1.0 / (len(peaks) - 1))
    return period, damp, len(crossings)


def measure_two_shafts(res):
    recs = trace_of(res)
    period, damp, ncross = shaft_period(recs)
    A, L, D = _SHAFTS["A"], _SHAFTS["L"], _SHAFTS["D"]
    Ap = math.pi * D * D / 4.0
    want = 2.0 * math.pi * math.sqrt(L * A / (2.0 * G * Ap))
    rel = abs(period - want) / want
    return rel, dict(period_s=period, formula_s=want, damping=damp, crossings=ncross)


def continuity_error(rpt_path):
    """The Flow Routing Continuity error (%) of a SWMM report, or NoNumber."""
    lines = Path(rpt_path).read_text(errors="replace").splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "Flow Routing Continuity" in ln:
            start = i
            break
    if start is None:
        raise NoNumber("no Flow Routing Continuity block in %s" % rpt_path)
    for ln in lines[start:start + 40]:
        if "Continuity Error (%)" in ln:
            m = re.search(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$", ln.strip())
            if m:
                return float(m.group(1))
    raise NoNumber("no Continuity Error (%) line in the Flow Routing Continuity block")


def measure_fill(res):
    recs = trace_of(res)
    D = _FILL["D"]
    ts = [r["t_end"] for r in recs]
    dep = [r["nodes"][0]["yNew"] * FT_TO_M for r in recs]
    if max(dep) <= D:
        raise NoNumber("the junction never fills through its crown: peak depth %.4f m" % max(dep))
    if dep[-1] > 0.01:
        raise NoNumber("the junction did not drain in the cycle: final depth %.5f m" % dep[-1])
    water_in = sum(max(r["nodes"][0]["q_lat"], 0.0) * r["dt"] for r in recs) * FT3_TO_M3
    if not (water_in > 0.0):
        raise NoNumber("no water went in")
    pct = continuity_error(res["out"] / "o.rpt")
    return abs(pct) / 100.0, dict(continuity_pct=pct, peak_depth_m=max(dep), final_depth_m=dep[-1],
                                  water_in_m3=water_in)


MEASURES = {
    "steady_full_pipe": measure_steady,
    "two_shafts": measure_two_shafts,
    "fill_and_drain": measure_fill,
}


# ---------------------------------------------------------------------------
# stored result table
# ---------------------------------------------------------------------------

def read_limits():
    out = {}
    for ln in LIMITS.read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.split("\t")
        out[(f[0], f[1])] = float(f[2])
    return out


def read_stored():
    out = {}
    if not RESULTS.exists():
        return out
    for ln in RESULTS.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("case\t"):
            continue
        f = ln.split("\t")
        if len(f) < 7:
            continue
        out[(f[0], f[1], int(f[2]))] = dict(value=f[3], limit=f[4], status=f[5], finding=f[6])
    return out


def write_stored(rows):
    lines = ["case\tmethod\tkey\tvalue\tlimit\tstatus\tfinding"]
    for case, method, key in combinations():
                r = rows[(case, method, key)]
                lines.append("\t".join([case, method, str(key), "%.6g" % r["value"],
                                        "%.6g" % r["limit"], r["status"], r["finding"]]))
    RESULTS.write_text("\n".join(lines) + "\n")


def stored_gate_findings(stored, current):
    """Rows the stored table calls `within` that the current run puts outside."""
    out = []
    for case, method, key in combinations():
                tag = (case, method, key)
                old = stored.get(tag)
                cur = current.get(tag)
                if old and cur and old["status"] == "within" and cur["status"] != "within":
                    out.append("%s %s key=%d: stored within (value %s), now outside (value %.6g, limit %.6g)"
                               % (case, method, key, old["value"], cur["value"], cur["limit"]))
    return out


# ---------------------------------------------------------------------------
# byte equality of two driver runs, the report without its wall-clock lines
# ---------------------------------------------------------------------------

def _norm_rpt(path):
    return [ln for ln in path.read_text(errors="replace").splitlines()
            if not ln.strip().startswith(WALL_CLOCK)]


def dir_differences(a, b):
    fa = {p.relative_to(a) for p in Path(a).rglob("*") if p.is_file()}
    fb = {p.relative_to(b) for p in Path(b).rglob("*") if p.is_file()}
    out = sorted("only in %s: %s" % (x, p) for x, s in (("a", fa - fb), ("b", fb - fa)) for p in s)
    for rel in sorted(fa & fb):
        pa, pb = Path(a) / rel, Path(b) / rel
        same = (_norm_rpt(pa) == _norm_rpt(pb)) if rel.suffix == ".rpt" else (pa.read_bytes() == pb.read_bytes())
        if not same:
            out.append(str(rel))
    return out


def test_stored_gate_control():
    stored = {("two_shafts", "SLOT", 1): dict(value="0.010", limit="0.02", status="within", finding="no")}
    cur = {("two_shafts", "SLOT", 1): dict(value=0.03, limit=0.02, status="outside", finding="yes")}
    assert stored_gate_findings(stored, cur), "the stored-within gate failed to report a regression"
    ok = {("two_shafts", "SLOT", 1): dict(value=0.015, limit=0.02, status="within", finding="no")}
    assert stored_gate_findings(stored, ok) == []
    outside = {("two_shafts", "SLOT", 1): dict(value="0.030", limit="0.02", status="outside", finding="yes")}
    cur_ok = {("two_shafts", "SLOT", 1): dict(value=0.015, limit=0.02, status="within", finding="no")}
    assert stored_gate_findings(outside, cur_ok) == []


def test_measures_are_numbers_on_controls():
    # Manning formula sanity: the steady case's own constants (D=1, L=100, n=0.013, Q=1).
    hf = manning_head_loss(1.0, 1.0, 100.0, 0.013)
    assert 0.17 < hf < 0.18, hf
    # The two-shaft formula is about 143.2 s.
    ap = math.pi * 1.0 * 1.0 / 4.0
    want = 2.0 * math.pi * math.sqrt(20.0 * 400.0 / (2.0 * G * ap))
    assert abs(want - 143.2) < 0.1, want


def main():
    test_stored_gate_control()
    test_measures_are_numbers_on_controls()
    limits = read_limits()
    stored = read_stored()
    current = {}
    failures = []
    details = {}
    print("case\tmethod\tkey\tvalue\tlimit\tstatus\tfinding")

    for case, method, key in combinations():
        try:
            res = run_case(case, method, key)
            value, info = MEASURES[case](res)
            if key == BOTH_KEYS:
                try:
                    nv.check_intervals(trace_of(res), nv.node_volume(res))
                except AssertionError as e:
                    failures.append("%s %s key=%d: %s" % (case, method, key, e))
            if not math.isfinite(value):
                raise NoNumber("measure is not finite: %r" % value)
            limit = limits[(case, method)]
            status = "within" if value <= limit else "outside"
            finding = "yes" if status == "outside" else "no"
            print("%s\t%s\t%d\t%.6g\t%.6g\t%s\t%s" % (case, method, key, value, limit, status, finding))
            if status == "outside":
                print("FINDING: %s %s key=%d misses its limit: %.6g > %.6g (recorded, the landing goes on)"
                      % (case, method, key, value, limit))
            current[(case, method, key)] = dict(value=value, limit=limit, status=status, finding=finding)
            details[(case, method, key)] = info
        except NoNumber as e:
            failures.append("%s %s key=%d: %s" % (case, method, key, e))
            print("%s\t%s\t%d\tnone\t-\tFAIL\tno" % (case, method, key))
        except Exception as e:      # any engine/run error is a failure, not a crash
            failures.append("%s %s key=%d: %r" % (case, method, key, e))
            print("%s\t%s\t%d\tnone\t-\tFAIL\tno" % (case, method, key))

    # Case 2: the key does not act on storage units, so off and on must be the same bytes.
    for method in METHODS:
        r0 = _RUNS.get(("two_shafts", method, 0))
        r1 = _RUNS.get(("two_shafts", method, 1))
        if r0 and r1 and r0["rc"] == 0 and r1["rc"] == 0:
            diff = dir_differences(r0["out"], r1["out"])
            if diff:
                failures.append("two_shafts %s: key off and on differ: %s" % (method, ", ".join(diff[:6])))
            else:
                print("records: two_shafts %s key off and on are byte-equal" % method)

    for case, method, key in combinations():
        info = details.get((case, method, key))
        if info:
            print("info: %s %s key=%d %s" % (case, method, key,
                                             " ".join("%s=%r" % (k, v) for k, v in sorted(info.items()))))

    failures += stored_gate_findings(stored, current)
    failures += ["%s %s with both keys on misses its limit: %.6g > %.6g" % (c, m, r["value"], r["limit"])
                 for (c, m, k), r in current.items() if k == BOTH_KEYS and r["status"] != "within"]
    if failures:
        for f in failures:
            print("FAIL: " + f)
        print("KNOWN-ANSWER PRESSURIZED: FAIL")
        return 1
    if len(current) == len(combinations()):
        write_stored(current)
    print("KNOWN-ANSWER PRESSURIZED: PASS (one row per combination; limits in %s)" % LIMITS.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
