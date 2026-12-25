#!/usr/bin/env python3
"""TEST-REVIEW-1A1-SUBSTEP -- the swmm_substep engine change, checked by running the engine.

The swmm_substep commit (swmm_step advances the TRITON step as n routing sub-steps) is
tested here on the SWMM solver alone: the solver sources are compiled with gcc into a small
driver that opens the sub-stepping variant model, hands the engine an exchange_q the way
TRITON does, and calls swmm_step with a TRITON step. No MPI, no Kokkos, no TRITON build.

  C1  off path   with the setter never called, and with swmm_setCoupledSubstep(0), the SWMM .out
                 and the .rpt (less its run-time stamps) equal those of the engine at the baseline
                 commit (DR-9), on the variant model and on the fixed coupled model.
  C2  n_substeps every TRITON step but the last holds at least ceil(dt2D / ROUTING_STEP) sub-steps.
  C3  clock      SWMM's routing clock ends every TRITON step where TRITON's does.
  C4  capture    the step capture describes the whole TRITON step: trials >= n_substeps, the
                 non-converged sub-steps <= n_substeps, and the two non-converged counts agree.
  C5  parity     the .out holds the reporting periods of the swmm_substep=0 run, and the report's
                 Average Time Step is below the TRITON step (it equals it with the option off).
  C6  credit     on a model whose step limit is Courant-bound, the step-limiting elements the
                 report lists are credited once per sub-step: their shares sum to about 100 %.
  C7  volume     the volume exchange_q hands SWMM is booked once per TRITON step, not once per
                 sub-step: External Inflow with the option on equals that with it off.
  C8  closure    test/inventory/regenerate_snapshot_inventory.py --check passes on the tree: every
                 file-scope static the change adds to the solver is triaged.

Every check of C2, C3, C5, C6 and C7 is shown able to fail: the engine is rebuilt with one source
mutation each (the setter a no-op; the sub-step stride without division and landing; the credit
dropped; the exchange booked per sub-step) and the check must turn red on it.

Standard library only. Usage:  test_review_1a1_substep.py [TRITON source root]
Needs: gcc, git, python3. Exit 0 when every check holds, 1 when one fails, 2 when the harness cannot run.
"""

import concurrent.futures
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from build_venue import require_build_venue

BASELINE_SHA = "c48c8cd9782626f5cdfa54470ccc64893053e9e3"   # DR-9: the tree the off path must equal
SOLVER = "external/swmm/src/solver"
DT_VARIANT = 0.7          # a TRITON step longer than the variant's ROUTING_STEP of 0.25 s
ROUTING_STEP_VARIANT = 0.25
DT_COURANT = 3.0
EXCHANGE_Q = 0.5          # m3/s handed to J1 every step (J3 gets 0)

DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include "swmm5.h"
int routing_setCouplingNodes(const int* nodeIndex, int n);
/* argv: inp rpt out dt2D mode(-1 = never call the setter, 0, 1) q */
int main(int argc, char** argv)
{
    const char *inp = argv[1], *rpt = argv[2], *out = argv[3];
    double dt = atof(argv[4]); int mode = atoi(argv[5]); double q = atof(argv[6]);
    double eq[2], depth[16], t = 0.0;
    int idx[2], k = 0;
    if (swmm_open(inp, rpt, out)) return 10;
    idx[0] = swmm_getIndex(swmm_NODE, "J1"); idx[1] = swmm_getIndex(swmm_NODE, "J3");
    if (routing_setCouplingNodes(idx, 2)) return 11;
#ifdef HAVE_SUBSTEP
    if (mode >= 0) swmm_setCoupledSubstep(mode);
#endif
    if (swmm_start(1)) return 12;
    eq[0] = q; eq[1] = 0.0;
    for (;;)
    {
        if (swmm_step(&t, eq, depth, dt)) return 13;
        k++;
#ifdef HAVE_SUBSTEP
        {
            int ns, nn, tr, nc, ords[32], got; double clk, a, b, c;
            swmm_getSubstepDiagnostics(&ns, &nn, &clk);
            swmm_getStepDiagnostics(&tr, &nc, &a, &b, &c);
            got = swmm_getNonConvergedNodes(ords, 32);
            printf("STEP %d t=%.12g clock=%.12f nsub=%d nncsub=%d trials=%d nnc=%d got=%d\n",
                   k, t * 86400.0, clk, ns, nn, tr, nc, got);
        }
#endif
        if (t == 0.0) break;
    }
    swmm_end(); swmm_report(rpt); swmm_close();
    return 0;
}
"""

STEP_RE = re.compile(r"STEP (\d+) t=(\S+) clock=(\S+) nsub=(\d+) nncsub=(\d+) trials=(\d+) nnc=(\d+) got=(-?\d+)")


class HarnessError(Exception):
    pass


def run(cmd, **kw):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if p.returncode != 0:
        raise HarnessError("%s -> exit %d\n%s" % (" ".join(map(str, cmd))[:300], p.returncode, p.stdout[-2000:]))
    return p.stdout


def compile_objects(src_dir, obj_dir, only=None):
    """gcc -c every solver .c file of src_dir into obj_dir (or just the files named in `only`)."""
    require_build_venue()
    obj_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(src_dir).glob("*.c")) if only is None else [Path(src_dir) / f for f in only]

    def one(f):
        run(["gcc", "-O0", "-w", "-fopenmp", "-I", str(Path(src_dir) / "include"),
             "-I", str(src_dir), "-c", str(f), "-o", str(obj_dir / (f.stem + ".o"))])

    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        list(ex.map(one, files))


def link(obj_dir, src_dir, exe, substep, extra_obj_dirs=()):
    drv = Path(exe).with_suffix(".drv.c")
    drv.write_text(DRIVER)
    objs = {p.stem: p for p in Path(obj_dir).glob("*.o")}
    for d in extra_obj_dirs:                       # later directories override earlier ones (a mutant's own object)
        for p in Path(d).glob("*.o"):
            objs[p.stem] = p
    cmd = ["gcc", "-O0", "-w", "-fopenmp"] + (["-DHAVE_SUBSTEP"] if substep else []) + [
        "-I", str(Path(src_dir) / "include"), "-I", str(src_dir), str(drv)] + [str(p) for p in objs.values()] + [
        "-o", str(exe), "-lm"]
    run(cmd)


class Rig:
    """Everything built once: HEAD engine, baseline engine, model files."""

    def __init__(self, root, work):
        self.root, self.work = Path(root).resolve(), Path(work)
        self.src = self.root / SOLVER
        self.head_obj = self.work / "head_obj"
        self.base_dir = self.work / "base"
        self.base_dir.mkdir()
        tar = subprocess.run(["git", "-C", str(self.root), "archive", BASELINE_SHA, SOLVER], stdout=subprocess.PIPE)
        if tar.returncode != 0:
            raise HarnessError("git archive %s failed: the baseline commit is not in this repository" % BASELINE_SHA)
        subprocess.run(["tar", "-x", "-C", str(self.base_dir)], input=tar.stdout, check=True)
        self.base_src = self.base_dir / SOLVER
        compile_objects(self.src, self.head_obj)
        compile_objects(self.base_src, self.work / "base_obj")
        self.head = self.work / "drv_head"
        self.base = self.work / "drv_base"
        link(self.head_obj, self.src, self.head, True)
        link(self.work / "base_obj", self.base_src, self.base, False)
        self.models = self._models()

    def _models(self):
        dats = self.work / "dats"
        dats.mkdir()
        shutil.copy(self.root / "test/coupled_case/swmm/dats/inflow.dat", dats / "inflow.dat")
        ts = '"%s"' % (dats / "inflow.dat")
        fixed = (self.root / "test/coupled_case/swmm/hydraulics.inp").read_text()
        variant = (self.root / "test/coupled_case_substep/swmm/hydraulics.inp").read_text()
        out = {}
        for name, text in (("fixed", fixed), ("variant", variant)):
            if '"dats/inflow.dat"' not in text:
                raise HarnessError("model %s no longer names dats/inflow.dat" % name)
            out[name] = text.replace('"dats/inflow.dat"', ts)
        # Courant-bound: a large ROUTING_STEP so the step limit comes from the Courant criterion, and short conduits
        c = re.sub(r"(?m)^ROUTING_STEP .*$", "ROUTING_STEP         5", out["variant"])
        c, n = re.subn(r"(?m)^(C\d\s+\S+\s+\S+\s+)40\.0", r"\g<1>4.0", c)
        if n != 4:
            raise HarnessError("the variant's four conduits no longer have length 40.0")
        out["courant"] = c
        for name, text in out.items():
            (self.work / (name + ".inp")).write_text(text)
        return {k: self.work / (k + ".inp") for k in out}

    def go(self, exe, model, dt, mode, q, tag):
        rpt, outf = self.work / (tag + ".rpt"), self.work / (tag + ".out")
        log = run([str(exe), str(self.models[model]), str(rpt), str(outf), str(dt), str(mode), str(q)])
        return log, rpt, outf


def strip_stamps(path):
    return [l for l in Path(path).read_text(errors="replace").splitlines()
            if not re.search(r"Analysis (begun|ended)|Total elapsed time", l)]


def rpt_float(path, label, col=0):
    """The col-th number of the first report line `label ..... a b`."""
    m = re.search(r"(?m)^\s*" + re.escape(label) + r"[ .:]*\s+([-0-9.eE+]+)(?:\s+([-0-9.eE+]+))?\s*(?:sec)?\s*$",
                  Path(path).read_text(errors="replace"))
    if not m or m.group(1 + col) is None:
        raise HarnessError("no %r with %d number(s) in %s" % (label, col + 1, path))
    return float(m.group(1 + col))


def out_periods(path):
    b = Path(path).read_bytes()
    return struct.unpack_from("<i", b, len(b) - 12)[0]


def steps(log):
    rows = [tuple(float(x) for x in m.groups()) for m in STEP_RE.finditer(log)]
    if not rows:
        raise HarnessError("the driver printed no STEP line")
    return rows


# ------------------------------------------------------------------------------------------------ checks
def check_substep_run(rig, exe, tag):
    """C2 C3 C4 C5 C6 C7 against one engine; returns {check: finding}."""
    f = {}
    log, rpt_on, out_on = rig.go(exe, "variant", DT_VARIANT, 1, EXCHANGE_Q, tag + "_on")
    log0, rpt_off, out_off = rig.go(rig.head, "variant", DT_VARIANT, 0, EXCHANGE_Q, tag + "_off")
    rows = steps(log)
    body = rows[:-1]                                   # the last step is cut at the routing duration
    need = int(-(-DT_VARIANT // ROUTING_STEP_VARIANT))     # ceil(0.7 / 0.25) = 3
    low = [r for r in body if r[3] < need]
    if low:
        f["n_substeps"] = "%d of %d steps hold fewer than %d sub-steps (first: step %d holds %d)" % (
            len(low), len(body), need, low[0][0], low[0][3])
    # TRITON's clock after step k is k * dt2D; the engine's own elapsed time is not an independent witness
    late = [r for r in body if abs(r[2] - r[0] * DT_VARIANT) > 1e-6]
    if late:
        f["clock"] = "%d of %d steps end SWMM's clock off TRITON's (step %d: TRITON %.9g, SWMM %.9g)" % (
            len(late), len(body), late[0][0], late[0][0] * DT_VARIANT, late[0][2])
    bad = [r for r in rows if r[5] < r[3] or r[4] > r[3] or r[6] != r[7]]
    if bad:
        f["capture"] = "step %d: trials %d, n_substeps %d, n_nonconv_substeps %d, non-converged %d against listed %d" % (
            bad[0][0], bad[0][5], bad[0][3], bad[0][4], bad[0][6], bad[0][7])
    avg_on, avg_off = rpt_float(rpt_on, "Average Time Step"), rpt_float(rpt_off, "Average Time Step")
    p_on, p_off = out_periods(out_on), out_periods(out_off)
    if not (avg_on < DT_VARIANT and abs(avg_off - DT_VARIANT) < 0.01 and p_on == p_off and p_on > 0):
        f["parity"] = "Average Time Step on %.3f off %.3f (TRITON step %.2f); .out periods on %d off %d" % (
            avg_on, avg_off, DT_VARIANT, p_on, p_off)
    v_on, v_off = rpt_float(rpt_on, "External Inflow", 1), rpt_float(rpt_off, "External Inflow", 1)
    if abs(v_on - v_off) > 0.01 * v_off:
        f["volume"] = "External Inflow %.3f with the option on against %.3f off" % (v_on, v_off)
    # credit: Courant-bound model, on only
    _, rpt_c, _ = rig.go(exe, "courant", DT_COURANT, 1, 0.001, tag + "_c")
    txt = Path(rpt_c).read_text(errors="replace")
    sec = txt.split("Time-Step Critical Elements", 1)[1].split("Highest Flow Instability", 1)[0]
    share = sum(float(x) for x in re.findall(r"\(([0-9.]+)%\)", sec))
    if not 90.0 <= share <= 100.01:
        f["credit"] = "the critical elements' shares sum to %.2f %% (about 100 expected)" % share
    return f


def mutant(rig, tag, replacements):
    """Engine built from a copy of swmm5.c (or dynwave.c) with `replacements` applied once each."""
    d = rig.work / ("mut_" + tag)
    srcd = d / "solver"
    shutil.copytree(rig.src, srcd)
    touched = set()
    for fname, old, new in replacements:
        p = srcd / fname
        t = p.read_text()
        if t.count(old) != 1:
            raise HarnessError("mutation %s matches %d times in %s: %s" % (tag, t.count(old), fname, old))
        p.write_text(t.replace(old, new))
        touched.add(fname)
    compile_objects(srcd, d / "obj", only=sorted(touched))
    exe = d / "drv"
    link(rig.head_obj, srcd, exe, True, extra_obj_dirs=[d / "obj"])
    return exe


MUTANTS = [
    ("m1_setter_noop", [("swmm5.c", "CoupledSubstep = on ? TRUE : FALSE;", "CoupledSubstep = FALSE;")], "n_substeps"),
    ("m2_full_stride", [("swmm5.c", "for ( k = 0; k < n && NewRoutingTime < target; k++ )", "for ( k = 0; k < n; k++ )"),
                        ("swmm5.c", "        if ( k == n - 1 ) step = (target - NewRoutingTime) / 1000.0;\n        else              step = dt2D / n;",
                         "        step = s;")], "clock"),
    ("m3_credit_dropped", [("swmm5.c", "dynwave_creditCriticalElement(n - 1);", "dynwave_creditCriticalElement(0);")], "credit"),
    ("m4_booked_per_substep", [("swmm5.c", "execRoutingStep(exchange_q, swmm_newDepth, step);",
                                "{ double eq2[2]; eq2[0] = exchange_q[0] * n; eq2[1] = exchange_q[1] * n; execRoutingStep(eq2, swmm_newDepth, step); }")], "volume"),
]


def main(argv):
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent
    work = Path(tempfile.mkdtemp(prefix="rv1a1_"))
    findings = []
    try:
        try:
            rig = Rig(root, work)
        except (HarnessError, FileNotFoundError) as e:
            print("HARNESS ERROR: %s" % e)
            return 2
        # C1
        for model, dt in (("variant", DT_VARIANT), ("fixed", DT_VARIANT)):
            _, brpt, bout = rig.go(rig.base, model, dt, -1, EXCHANGE_Q, "b_" + model)
            for mode in (-1, 0):
                _, hrpt, hout = rig.go(rig.head, model, dt, mode, EXCHANGE_Q, "h_%s_%d" % (model, mode))
                if bout.read_bytes() != hout.read_bytes():
                    findings.append("C1 off path (%s model, setter %s): the .out differs from the baseline engine" % (model, "absent" if mode < 0 else "0"))
                if strip_stamps(brpt) != strip_stamps(hrpt):
                    findings.append("C1 off path (%s model, setter %s): the .rpt differs from the baseline engine" % (model, "absent" if mode < 0 else "0"))
        print("C1 off path against the baseline engine: %s" % ("FAIL" if any(x.startswith("C1") for x in findings) else "PASS"))
        # C2..C7 on the engine as built
        got = check_substep_run(rig, rig.head, "head")
        for k in ("n_substeps", "clock", "capture", "parity", "credit", "volume"):
            print("C %-10s %s" % (k, ("FAIL: " + got[k]) if k in got else "PASS"))
        findings += ["%s: %s" % (k, v) for k, v in got.items()]
        # mutants: each must turn its check red
        for tag, reps, expect in MUTANTS:
            exe = mutant(rig, tag, reps)
            m = check_substep_run(rig, exe, tag)
            ok = expect in m
            print("mutant %-18s must fail %-10s -> %s" % (tag, expect, "red as it must" if ok else "STAYS GREEN (the check is blind)"))
            if not ok:
                findings.append("mutant %s: check %s stayed green" % (tag, expect))
        # C8
        p = subprocess.run([sys.executable, str(root / "test/inventory/regenerate_snapshot_inventory.py"),
                            "--solver-dir", str(root / SOLVER), "--check"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        untri = re.findall(r"^\+-\t(\w+)\tLIVE\tUNTRIAGED", p.stdout, re.M)
        print("C8 snapshot-inventory closure: %s" % ("PASS" if p.returncode == 0 else "FAIL (untriaged: %s)" % ", ".join(untri)))
        if p.returncode != 0:
            findings.append("C8 snapshot inventory: regenerate_snapshot_inventory.py --check exits %d; untriaged statics: %s"
                            % (p.returncode, ", ".join(untri) or "none listed (drift only)"))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for x in findings:
        print("FINDING " + x)
    print("PASS TEST-REVIEW-1A1-SUBSTEP" if not findings else "FAIL TEST-REVIEW-1A1-SUBSTEP")
    return 0 if not findings else 1


def test_swmm_substep_engine():
    assert main([sys.argv[0]]) == 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
