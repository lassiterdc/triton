#!/usr/bin/env python3
"""REVIEW-1A2-DRIVEN-OUTFALL -- the checks of cases N18 and N19 go red on the defects they exist for.

neutrality_compare.py's `driven-check` and `conservation-check` decide N18 and N19 on Rivanna, where a run
takes hours. They are pure readers of capture files and a report, so each is exercised here on a small
synthetic run laid out as the solver writes it (outfall_stage.bin, swmm_substep_diag.bin, a DSP2
swmm_step_diag.bin, swmm_substep_node_p3.bin and a .rpt). A consistent run must pass; each defect the case
is built to catch must fail with its own finding:

  D1  TRITON asked to exchange the last sub-step's rate times the step, not the volume SWMM moved
      (the defect of commit 007bcb9, which the N18 mutant rebuilds);
  D2  a run in which no step holds two sub-steps (nothing could tell the two readings apart);
  D3  a per-sub-step path-3 capture that does not add up to swmm_step_diag.bin or to the node file;
  D4  a continuity error beyond max(0.5, 2 x the swmm_substep=0 run's), or no printed error at all.

The last test pins the N18 source mutant: its regex must match src/swmm_triton.h exactly once (the suite's
mutate() refuses any other count on Rivanna, hours in) and must be the text the suite carries.

Pure Python over the source tree: no build, no MPI, no SWMM. Run with pytest or directly.
"""

import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPARE = HERE / "neutrality_compare.py"

OUTFALLS = ["O1", "O2"]
DT = 1.0
# per SWMM step and outfall: the volume (m3, + into the outfall) of each of the two sub-steps
SUBVOL = {
    "O1": [(0.25, 0.25), (-0.15, -0.05), (0.04, 0.06)],
    "O2": [(0.1, 0.1), (0.1, 0.1), (0.1, 0.1)],
}
# per step: (p3_pos, p3_neg) of each of the two sub-steps (ft3)
SUBP3 = [((3.0, -1.0), (2.0, -4.0)), ((0.5, -0.25), (0.0, -2.0)), ((7.0, 0.0), (1.0, -1.5))]


def step_rec(k):
    """The outfall_stage.bin record of step k as the host writes it when it reads the SWMM-side volume."""
    t = (k + 1) * DT
    q_out = [sum(SUBVOL[o][k]) / DT for o in OUTFALLS]
    q_back = [0.75 * -q if q < 0 else 0.0 for q in q_out]    # the cell gave up three quarters of the request
    return t, q_out, q_back


def write_outfall_stage(d, last_substep_rate=False):
    n = len(OUTFALLS)
    b = struct.pack("<4i", 0x444F5331, 1, 8, n)
    for k in range(3):
        t, q_out, q_back = step_rec(k)
        if last_substep_rate:    # D1: the last sub-step's rate stands for the whole step
            q_out = [SUBVOL[o][k][1] / (DT / 2.0) for o in OUTFALLS]
        b += struct.pack("<dd", t, DT) + struct.pack("<%dd" % n, 0.0, 0.0)
        b += struct.pack("<%dd" % n, *q_out) + struct.pack("<%dd" % n, *q_back)
    (d / "outfall_stage.bin").write_bytes(b)
    (d / "outfall_stage.nodes").write_text("\n".join(OUTFALLS) + "\n")


def write_substep_diag(d, steps=3, subs_per_step=2):
    n = len(OUTFALLS)
    b = struct.pack("<4i", 0x44535331, 1, 8, n)
    for k in range(steps):
        for s in range(subs_per_step):
            clock = k * DT + (s + 1) * DT / subs_per_step
            p3p, p3n = SUBP3[k][s % 2]
            vols = [SUBVOL[o][k][s % 2] for o in OUTFALLS]
            b += struct.pack("<ddiiddii", clock, DT / subs_per_step, 2, 1, p3p, p3n, 0, 0)
            b += struct.pack("<%dd" % n, *vols)
    (d / "swmm_substep_diag.bin").write_bytes(b)


def write_step_diag(d, bias=0.0):
    b = struct.pack("<4i", 0x44535032, 1, 8, 0)
    for k in range(3):
        p3p = sum(x[0] for x in SUBP3[k]) + bias
        p3n = sum(x[1] for x in SUBP3[k])
        b += struct.pack("<ddiidddiid", (k + 1) * DT, DT, 4, 0, p3p, p3n, 0.0, 2, 1, (k + 1) * DT)
    (d / "swmm_step_diag.bin").write_bytes(b)


def write_node_file(d, bias=0.0):
    """One listed node: its cells (normal, surcharged, flooded) per step sum to the step's net path-3."""
    b = struct.pack("<4i", 0x44534E31, 1, 8, 1)
    for k in range(3):
        net = sum(x[0] + x[1] for x in SUBP3[k]) + bias
        b += struct.pack("<d3d", (k + 1) * DT, net * 0.5, net * 0.25, net * 0.25)
    (d / "swmm_substep_node_p3.bin").write_bytes(b)
    (d / "swmm_substep_node_p3.nodes").write_text("J1\n")


def write_rpt(d, err):
    (d / "swmm").mkdir(exist_ok=True)
    lines = ["  ******************", "  Flow Routing Continuity", "  ******************",
             "  External Inflow ..........      1.000     1.000"]
    if err is not None:
        lines.append("  Continuity Error (%%) .....     %s" % err)
    lines += ["", "  ******************", "  Next Section", "  ******************"]
    (d / "swmm" / "hydraulics.rpt").write_text("\n".join(lines) + "\n")


def make_run(root, name, err="-0.003", last_substep_rate=False, subs_per_step=2, node_bias=0.0, step_bias=0.0):
    d = Path(root) / name
    d.mkdir()
    write_outfall_stage(d, last_substep_rate)
    write_substep_diag(d, subs_per_step=subs_per_step)
    write_step_diag(d, step_bias)
    write_node_file(d, node_bias)
    write_rpt(d, err)
    return d


def run_compare(*args):
    r = subprocess.run([sys.executable, "-I", str(COMPARE)] + list(args), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    return r.returncode, r.stdout


def driven(on, off, *extra):
    return run_compare("driven-check", "--out", str(on), "--off", str(off), "--min-volume", "0.1", "--nodes-all", *extra)


def test_consistent_run_passes():
    with tempfile.TemporaryDirectory() as tmp:
        on, off = make_run(tmp, "on"), make_run(tmp, "off", err="-0.003")
        rc, out = driven(on, off)
        assert rc == 0, out
        assert "RESULT PASS driven-check" in out
        assert "cap deficit" in out    # the deficit is reported, never asserted


def test_d1_last_substep_rate_fails():
    with tempfile.TemporaryDirectory() as tmp:
        on, off = make_run(tmp, "on", last_substep_rate=True), make_run(tmp, "off")
        rc, out = driven(on, off)
        assert rc == 1, out
        assert "differs from the volume TRITON was asked to exchange" in out


def test_d2_one_substep_per_step_cannot_tell_the_readings_apart():
    with tempfile.TemporaryDirectory() as tmp:
        on, off = make_run(tmp, "on", subs_per_step=1), make_run(tmp, "off")
        rc, out = driven(on, off)
        assert rc == 1, out
        assert "no step held two sub-steps" in out


def test_d3_path3_capture_must_add_up():
    with tempfile.TemporaryDirectory() as tmp:
        off = make_run(tmp, "off")
        rc, out = driven(make_run(tmp, "bias_step", step_bias=0.5), off)
        assert rc == 1 and "swmm_step_diag.bin" in out, out
        rc, out = driven(make_run(tmp, "bias_node", node_bias=0.5), off)
        assert rc == 1 and "swmm_substep_node_p3.bin" in out, out


def test_d4_conservation_bound():
    with tempfile.TemporaryDirectory() as tmp:
        for on_err, off_err, ok in (("0.3", "0.001", True), ("0.9", "0.001", False),
                                    ("0.55", "0.3", True), ("-0.7", "0.3", False)):
            on, off = make_run(tmp, "on%s" % on_err, err=on_err), make_run(tmp, "off%s" % on_err, err=off_err)
            rc, out = run_compare("conservation-check", "--out", str(on), "--off", str(off))
            assert rc == (0 if ok else 1), (on_err, off_err, out)
        on, off = make_run(tmp, "on_none", err=None), make_run(tmp, "off_none")
        rc, out = run_compare("conservation-check", "--out", str(on), "--off", str(off))
        assert rc == 1 and "missing or unparseable" in out, out


# the regex the suite's N18 mutant applies to src/swmm_triton.h (kept in step with the suite below)
N18_MUTANT = r"coupled_substep != 0 \? driven\.tracked_vol\[i\] / swmm_dt\s+: "


def test_n18_mutant_applies_exactly_once_and_is_the_suite_s():
    host = (ROOT / "src" / "swmm_triton.h").read_text()
    assert len(re.findall(N18_MUTANT, host)) == 1
    mutated = re.sub(N18_MUTANT, "", host)
    assert "const double q_model = swmm_getValue(swmm_LINK_FLOW, driven.link_idx[i]);" in mutated
    suite = (HERE / "diagnostics_neutrality_suite.sh").read_text()
    assert "build_mut n18_m1 src/swmm_triton.h '" + N18_MUTANT + "' ''" in suite


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL ", name, e)
    print("PASS REVIEW-1A2-DRIVEN-OUTFALL" if not fails else "FAIL REVIEW-1A2-DRIVEN-OUTFALL")
    sys.exit(1 if fails else 0)
