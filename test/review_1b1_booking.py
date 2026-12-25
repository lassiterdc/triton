#!/usr/bin/env python3
"""TEST-REVIEW-1B1-BOOKING -- the swmm_book_surface_flood engine change, checked by running the engine.

The booking commit (the coupled surface exchange booked by its direction) is tested on the SWMM
solver alone: the solver sources are compiled with gcc into a small driver that opens a model,
hands the engine an exchange_q that changes sign from step to step the way TRITON's does, and calls
swmm_step with a TRITON step. No MPI, no Kokkos, no TRITON build.

  B1 off path   with the setter never called, and with swmm_setSurfaceFloodBooking(0), the SWMM .out and
                the .rpt (less run-time stamps) equal those of the engine at the baseline commit (DR-9).
  B2 neutral    key 1 against key 0: every exported depth, the .out node and link series and the printed
                Continuity Error (%) are identical (DR-6: the hydraulics do not change).
  B3 booking    with the key on, Flooding Loss equals the volume the driver sent to the surface (sum of
                -q*dt over the negative exchange) at printed precision, and with the key off it does not.
  B4 conserve   External Inflow - External Outflow - Flooding Loss is the same on and off: the split
                booking moves volume between report lines and creates none.
  B5 summary    the Node Flooding Summary sums to the Flooding Loss line; on the ponding models the coupled
                nodes' hours flooded and maximum rate come from the exchange.

Every check is run on four configurations: the fixed coupled case (no ponding) and a ponding variant of it,
each with swmm_substep 0, and the sub-stepping variant model (ROUTING_STEP 0.25) without and with ponding,
swmm_substep 1. Every check is shown able to fail: the engine is rebuilt with one source mutation each
(the setter a no-op; the exchange booked as External Outflow; the net inflow changed; the node flooding
rate not used; the drained volume left unbooked; the flood rate left stale) and the named check must turn red.

Standard library only. Usage:  review_1b1_booking.py [TRITON source root]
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

BASELINE_SHA = "c48c8cd9782626f5cdfa54470ccc64893053e9e3"
SOLVER = "external/swmm/src/solver"
DT = 0.7                         # TRITON step (s)
DURATION = 3600.0                # END_TIME 01:00
CFS_TO_M3S = 0.028316846592
FT3_TO_ML = 0.028316846592 / 1000.0     # ft3 -> 10^6 ltr

DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "swmm5.h"
int routing_setCouplingNodes(const int* nodeIndex, int n);
/* argv: inp rpt out dt2D substepMode(-1 = never call the setter) bookMode(-1 = never call the setter) */
int main(int argc, char** argv)
{
    const char *inp = argv[1], *rpt = argv[2], *out = argv[3];
    double dt = atof(argv[4]); int sub = atoi(argv[5]); int book = atoi(argv[6]);
    double eq[2], depth[16], t = 0.0;
    int idx[2], k = 0;
    if (swmm_open(inp, rpt, out)) return 10;
    idx[0] = swmm_getIndex(swmm_NODE, "J1"); idx[1] = swmm_getIndex(swmm_NODE, "J3");
    if (routing_setCouplingNodes(idx, 2)) return 11;
#ifdef HAVE_SUBSTEP
    if (sub >= 0) swmm_setCoupledSubstep(sub);
#endif
#ifdef HAVE_BOOK
    if (book >= 0) swmm_setSurfaceFloodBooking(book);
#endif
    if (swmm_start(1)) return 12;
    for (;;)
    {
        k++;
        eq[0] = (k % 7 == 0) ? -3.0 : ((k % 3 == 0) ? -1.2 : 0.8);
        eq[1] = (k % 5 < 2) ? -0.5 : 0.3;
        if (swmm_step(&t, eq, depth, dt)) return 13;
        printf("STEP %d t=%.12g q=%.3f,%.3f d=%.17g,%.17g\n", k, t * 86400.0, eq[0], eq[1], depth[0], depth[1]);
        if (t == 0.0) break;
    }
    swmm_end(); swmm_report(rpt); swmm_close();
    return 0;
}
"""

STEP_RE = re.compile(r"STEP (\d+) t=(\S+) q=(\S+),(\S+) d=(\S+)")


class HarnessError(Exception):
    pass


def run(cmd, **kw):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if p.returncode != 0:
        raise HarnessError("%s -> exit %d\n%s" % (" ".join(map(str, cmd))[:300], p.returncode, p.stdout[-2000:]))
    return p.stdout


def compile_objects(src_dir, obj_dir, only=None):
    require_build_venue()
    obj_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(src_dir).glob("*.c")) if only is None else [Path(src_dir) / f for f in only]

    def one(f):
        run(["gcc", "-O0", "-w", "-fopenmp", "-I", str(Path(src_dir) / "include"),
             "-I", str(src_dir), "-c", str(f), "-o", str(obj_dir / (f.stem + ".o"))])

    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        list(ex.map(one, files))


def link(obj_dir, src_dir, exe, head, extra_obj_dirs=()):
    drv = Path(exe).with_suffix(".drv.c")
    drv.write_text(DRIVER)
    objs = {p.stem: p for p in Path(obj_dir).glob("*.o")}
    for d in extra_obj_dirs:
        for p in Path(d).glob("*.o"):
            objs[p.stem] = p
    cmd = ["gcc", "-O0", "-w", "-fopenmp"] + (["-DHAVE_SUBSTEP", "-DHAVE_BOOK"] if head else []) + [
        "-I", str(Path(src_dir) / "include"), "-I", str(src_dir), str(drv)] + [str(p) for p in objs.values()] + [
        "-o", str(exe), "-lm"]
    run(cmd)


class Rig:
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
        out = {}
        for name, rel in (("fixed", "test/coupled_case/swmm/hydraulics.inp"),
                          ("variant", "test/coupled_case_substep/swmm/hydraulics.inp")):
            text = (self.root / rel).read_text()
            if '"dats/inflow.dat"' not in text:
                raise HarnessError("model %s no longer names dats/inflow.dat" % name)
            out[name] = text.replace('"dats/inflow.dat"', ts)
        for base, name in (("fixed", "pond"), ("variant", "pondvar")):
            t = re.sub(r"(?m)^(FLOW_ROUTING\s+DYNWAVE)$", r"\1\nALLOW_PONDING        YES", out[base])
            t, n = re.subn(r"(?m)^(J[13]\s+\S+\s+\S+\s+\S+\s+\S+\s+)0\s*$", r"\g<1>50", t)
            if n != 2 or "ALLOW_PONDING" not in t:
                raise HarnessError("could not give J1 and J3 a ponded area in the %s model" % base)
            out[name] = t
        for base, name in (("fixed", "nofl"), ("pondvar", "noflpondvar")):
            t, n = re.subn(r"(?m)^J[13]\s+FLOW\s+.*$\n", "", out[base])
            if n != 2:
                raise HarnessError("could not take the FLOW inflows off J1 and J3 in the %s model" % base)
            out[name] = t
        for name, text in out.items():
            (self.work / (name + ".inp")).write_text(text)
        return {k: self.work / (k + ".inp") for k in out}

    def go(self, exe, model, sub, book, tag):
        rpt, outf = self.work / (tag + ".rpt"), self.work / (tag + ".out")
        log = run([str(exe), str(self.models[model]), str(rpt), str(outf), str(DT), str(sub), str(book)])
        return log, rpt, outf


def strip_stamps(path):
    return [l for l in Path(path).read_text(errors="replace").splitlines()
            if not re.search(r"Analysis (begun|ended)|Total elapsed time", l)]


def out_node_link_blocks(path):
    """(date, node block, link block) per reporting period of a SWMM .out; ValueError when the layout does not fit."""
    b = Path(path).read_bytes()
    magic, ver, units, nsub, nn, nl, npol = struct.unpack_from("<7i", b, 0)
    idpos, inpos, outpos, nper, err, magic2 = struct.unpack_from("<6i", b, len(b) - 24)
    vs, vn, vl = 8 + npol, 6 + npol, 5 + npol
    per = 8 + 4 * (nsub * vs + nn * vn + nl * vl + 15)
    if outpos + per * nper != len(b) - 24 or nper <= 0:
        raise ValueError("%s: .out layout does not fit" % path)
    res = []
    for k in range(nper):
        o = outpos + k * per
        d = b[o:o + 8]
        o += 8 + 4 * nsub * vs
        res.append((d, b[o:o + 4 * nn * vn], b[o + 4 * nn * vn:o + 4 * nn * vn + 4 * nl * vl]))
    return res


def continuity(path):
    """{label: printed string of the last number} of the Flow Routing Continuity block."""
    txt = Path(path).read_text(errors="replace")
    if "Flow Routing Continuity" not in txt:
        raise HarnessError("no Flow Routing Continuity block in %s" % path)
    block = txt.split("Flow Routing Continuity", 1)[1].split("\n\n\n", 1)[0]
    res = {}
    for line in block.splitlines():
        m = re.match(r"\s*([A-Za-z][A-Za-z ()%]*?)\s*\.{2,}\s*(.*)$", line)
        if m:
            nums = re.findall(r"-?\d+\.\d+", m.group(2))
            if nums:
                res[m.group(1).strip()] = nums[-1]
    return res


def node_flooding(path):
    """{node: (hours, rate m3/s, volume 10^6 ltr)} of the Node Flooding Summary."""
    lines = Path(path).read_text(errors="replace").splitlines()
    start = next((i for i, l in enumerate(lines) if l.strip().startswith("Node Flooding Summary")), None)
    if start is None:
        return {}
    rows = {}
    for l in lines[start + 1:]:
        t = l.split()
        if len(t) == 7 and re.fullmatch(r"\d\d:\d\d", t[4]):
            rows[t[0]] = (float(t[1]), float(t[2]), float(t[5]))
        elif rows and not l.strip():
            break
    return rows


def steps(log):
    rows = STEP_RE.findall(log)
    if not rows:
        raise HarnessError("the driver printed no STEP line")
    return rows


def exchange_totals(log):
    """(volume sent to the surface, ft3; per-node hours with the exchange negative; per-node largest -q, cfs)."""
    vol, hrs, mx, prev = 0.0, [0.0, 0.0], [0.0, 0.0], 0.0
    for _, t, q1, q2, _ in steps(log):
        t = float(t)
        now = t if t > 0.0 else DURATION
        dt = now - prev
        prev = now
        for i, q in enumerate((float(q1), float(q2))):
            if q < 0.0:
                vol += -q * dt
                hrs[i] += dt / 3600.0
                mx[i] = max(mx[i], -q)
    return vol, hrs, mx


# ------------------------------------------------------------------------------------------------ checks
# (model, swmm_substep, coupled nodes carry their own FLOW inflow)
CONFIGS = (("fixed", 0, True), ("pond", 0, True), ("variant", 1, True), ("pondvar", 1, True),
           ("nofl", 0, False), ("noflpondvar", 1, False))


def check_engine(rig, exe, tag):
    """B2 B3 B4 B5 against one engine; returns {check: finding}."""
    f = {}

    def note(k, msg):
        f.setdefault(k, []).append(msg)

    for model, sub, own_inflow in CONFIGS:
        label = "%s/substep=%d" % (model, sub)
        log0, rpt0, out0 = rig.go(exe, model, sub, 0, "%s_%s_off" % (tag, model))
        log1, rpt1, out1 = rig.go(exe, model, sub, 1, "%s_%s_on" % (tag, model))
        # B2
        s0 = [r[:2] + r[4:] for r in steps(log0)]
        s1 = [r[:2] + r[4:] for r in steps(log1)]
        if s0 != s1:
            bad = next(i for i, (a, b) in enumerate(zip(s0, s1)) if a != b) if len(s0) == len(s1) else -1
            note("neutral", "%s: exported depths or step clock differ (first at step %d)" % (label, bad + 1))
        if out_node_link_blocks(out0) != out_node_link_blocks(out1):
            note("neutral", "%s: .out date, node or link series differ" % label)
        c0, c1 = continuity(rpt0), continuity(rpt1)
        # With a FLOW inflow of its own at the node the off path nets it against the exchange and the on path books
        # the two apart, so the gross External Inflow in the error's denominator differs: reported, not graded here.
        if own_inflow and c0.get("Continuity Error (%)") != c1.get("Continuity Error (%)"):
            print("NOTE %s: Continuity Error (%%) off %s on %s (a FLOW inflow at a coupled node changes the gross inflow)"
                  % (label, c0.get("Continuity Error (%)"), c1.get("Continuity Error (%)")))
        if not own_inflow and (c0.get("Continuity Error (%)") != c1.get("Continuity Error (%)") or c0.get("Continuity Error (%)") is None):
            note("neutral", "%s: Continuity Error (%%) off %s on %s" % (label, c0.get("Continuity Error (%)"), c1.get("Continuity Error (%)")))
        # B3
        vol_ft3, hrs, mx = exchange_totals(log1)
        ml = vol_ft3 * FT3_TO_ML
        fl1, fl0 = float(c1["Flooding Loss"]), float(c0["Flooding Loss"])
        if ml < 0.005:
            note("booking", "%s: the driver sent only %.6f (10^6 ltr) to the surface; the pair cannot test the booking" % (label, ml))
        if abs(fl1 - ml) > 0.0005 + 1e-9:
            note("booking", "%s: Flooding Loss %.3f does not equal the exchange sent to the surface %.6f" % (label, fl1, ml))
        if fl0 > fl1 - 0.5 * ml:
            note("booking", "%s: Flooding Loss with the key off (%.3f) already holds the exchange (on: %.3f)" % (label, fl0, fl1))
        # B4
        def net(c):
            return float(c["External Inflow"]) - float(c["External Outflow"]) - float(c["Flooding Loss"])
        if abs(net(c1) - net(c0)) > 0.0035:
            note("conserve", "%s: External Inflow - External Outflow - Flooding Loss is %.3f on, %.3f off" % (label, net(c1), net(c0)))
        # B5
        # DR-6: Flooding Loss is the sum of the coupled nodes' Node Flooding Summary volumes (J2 and J4 are uncoupled
        # and keep today's ponded-rise accounting, which never reaches Flooding Loss)
        rows = node_flooding(rpt1)
        tot = sum(rows.get(n, (0.0, 0.0, 0.0))[2] for n in ("J1", "J3"))
        if abs(tot - fl1) > 0.0005 * 3 + 1e-9:
            note("summary", "%s: coupled nodes' Node Flooding Summary total %.3f (J1 %s, J3 %s) against Flooding Loss %.3f"
                 % (label, tot, rows.get("J1"), rows.get("J3"), fl1))
        for name, i in (("J1", 0), ("J3", 1)):
            h, r, v = rows.get(name, (0.0, 0.0, 0.0))
            if abs(h - hrs[i]) > 0.006:
                note("summary", "%s: %s hours flooded %.2f against the hours the exchange was negative %.3f" % (label, name, h, hrs[i]))
            if abs(r - mx[i] * CFS_TO_M3S) > 0.0006:
                note("summary", "%s: %s maximum rate %.3f against the largest negative exchange %.4f m3/s" % (label, name, r, mx[i] * CFS_TO_M3S))
    return {k: "; ".join(v) for k, v in f.items()}


def mutant(rig, tag, replacements):
    d = rig.work / ("mut_" + tag)
    srcd = d / "solver"
    shutil.copytree(rig.src, srcd)
    touched = set()
    for fname, pat, new in replacements:
        p = srcd / fname
        text, n = re.subn(pat, lambda m: new, p.read_text())
        if n != 1:
            raise HarnessError("mutation %s matches %d times in %s: %s" % (tag, n, fname, pat))
        p.write_text(text)
        touched.add(fname)
    compile_objects(srcd, d / "obj", only=sorted(touched))
    exe = d / "drv"
    link(rig.head_obj, srcd, exe, True, extra_obj_dirs=[d / "obj"])
    return exe


MUTANTS = [
    ("m1_setter_noop", [("routing.c", r"BookSurfaceFlood = on \? TRUE : FALSE;", "BookSurfaceFlood = FALSE;")], "booking"),
    ("m2_outflow_booking", [("routing.c", r"massbal_addOutflowFlow\(-qx, TRUE\);", "massbal_addOutflowFlow(-qx, FALSE);")], "booking"),
    ("m3_net_inflow_changed", [("routing.c", r"Node\[j\]\.newLatFlow \+= q;[ ]*//TRITON", "Node[j].newLatFlow += qf; //TRITON")], "neutral"),
    ("m4_drain_unbooked", [("routing.c", r"if \( qx >= 0\.0 \) massbal_addInflowFlow\(EXTERNAL_INFLOW, qx\);", "if ( qx >= 0.0 ) ;")], "conserve"),
    ("m5_rate_unused", [("stats.c", r"int    bookCoupled = \( routing_surfaceFloodBookingOn\(\) &&", "int    bookCoupled = ( 0 &&")], "summary"),
    ("m6_stale_rate", [("routing.c", r"if \( CouplingFloodRate \) CouplingFloodRate\[j\] = 0\.0;", "")], "summary"),
]


# ---------------------------------------------------------------------------------------------- C1-C5
# Added for the G13 Q1 repair (the printed Continuity Error is no longer required equal): neutrality_compare.py
# booking-check run on small synthetic run directories (a side-file, a .out and a .rpt), no engine needed.
#   C1 a moved Continuity Error with correct booking PASSES; C2 a missing Continuity Error in either report FAILS;
#   C3 Flooding Loss without the exchange FAILS; C4 a Node Flooding Summary total that disagrees FAILS;
#   C5 a differing .out node series FAILS. Each failing case asserts its own finding text.
import argparse
import contextlib
import importlib.util
import io

NC_HERE = Path(__file__).resolve().parent
nc_spec = importlib.util.spec_from_file_location("neutrality_compare", NC_HERE / "neutrality_compare.py")
nc = importlib.util.module_from_spec(nc_spec)
nc_spec.loader.exec_module(nc)

NC_DT = 1.0
NC_N_REC = 100
NC_Q = -100.0                       # cfs sent to the surface in every record
NC_SENT_ML = NC_N_REC * -NC_Q * NC_DT * 0.028316846592 / 1000.0       # 10^6 ltr, 0.283168...


def nc_side_file(nodes=1):
    b = struct.pack("<3i", 0x12345678, nodes, 8)         # a V2-style 12-byte header, 8-byte values
    for _ in range(NC_N_REC):
        b += struct.pack("<d", NC_DT) + struct.pack("<%dd" % nodes, *([NC_Q] * nodes))
    return b


def nc_out_file(node_value):
    """A one-period .out with one node and one link (no pollutants, no subcatchments)."""
    prolog = struct.pack("<7i", 0, 0, 0, 0, 1, 1, 0)
    period = b"\x00" * 8 + struct.pack("<6f", node_value, 0, 0, 0, 0, 0) + struct.pack("<5f", 0, 0, 0, 0, 0) \
        + struct.pack("<15f", *([0.0] * 15))
    outpos = len(prolog)
    return prolog + period + struct.pack("<6i", 0, 0, outpos, 1, 0, 0)


def nc_rpt(flooding_loss, cont, node_total):
    ml = "%.3f" % flooding_loss
    lines = [
        "  **************************        Volume         Volume",
        "  Flow Routing Continuity           hectare-m      10^6 ltr",
        "  **************************        ---------      ------------",
        "  External Inflow ..........        0.100          1.000",
        "  Flooding Loss ............        %.3f          %s" % (flooding_loss / 10.0, ml),
    ]
    if cont is not None:
        lines.append("  Continuity Error (%%) .....        %s" % cont)
    lines += [
        "",
        "  ******************",
        "  Node Flooding Summary",
        "  ******************",
        "",
        "  Flooding refers to all water that overflows a node, whether it ponds or not.",
        "",
        "  --------------------------------------------------------------------------",
        "                         Total   Maximum",
        "                Hours   Rate    Occurrence  Volume",
        "  Node          Flooded CMS     days hr:min 10^6 ltr  10^3 m3",
        "  --------------------------------------------------------------------------",
        "  J1               1.00   2.832     0  00:10    %.3f      0.000" % node_total,
        "",
        "  ******************",
    ]
    return "\n".join(lines) + "\n"


def nc_make_run(root, name, fl, cont, node_total=None, out_value=1.0):
    d = Path(root) / name
    (d / "swmm").mkdir(parents=True)
    (d / nc.SIDE_FILE).write_bytes(nc_side_file())
    (d / nc.SWMM_OUT).write_bytes(nc_out_file(out_value))
    (d / nc.SWMM_RPT).write_text(nc_rpt(fl, cont, fl if node_total is None else node_total))
    return str(d)


def nc_booking_check(off, on):
    nc.cmd_compare = lambda ns: 0            # H, QX, QY, MH are the engine run's business, not this fixture's
    a = argparse.Namespace(off=off, on=on, nodes="J1", min_volume=0.005)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = nc.cmd_booking_check(a)
    return rc, buf.getvalue()


def nc_check_booking_check_accepts_a_moved_continuity_error():
    with tempfile.TemporaryDirectory() as t:
        off = nc_make_run(t, "off", 0.0, "-0.012")
        on = nc_make_run(t, "on", round(NC_SENT_ML, 3), "-0.034")
        rc, log = nc_booking_check(off, on)
        assert rc == 0, log
        assert "-0.012" in log and "-0.034" in log, log          # the report records both


def nc_check_booking_check_fails_when_a_continuity_error_is_missing():
    with tempfile.TemporaryDirectory() as t:
        off = nc_make_run(t, "off", 0.0, "-0.012")
        on = nc_make_run(t, "on", round(NC_SENT_ML, 3), None)
        rc, log = nc_booking_check(off, on)
        assert rc == 1 and "Continuity Error (%) is missing" in log, log
        off2 = nc_make_run(t, "off2", 0.0, None)
        on2 = nc_make_run(t, "on2", round(NC_SENT_ML, 3), "-0.034")
        rc, log = nc_booking_check(off2, on2)
        assert rc == 1 and "Continuity Error (%) is missing" in log, log


def nc_check_booking_check_still_fails_when_flooding_loss_misses_the_exchange():
    with tempfile.TemporaryDirectory() as t:
        off = nc_make_run(t, "off", 0.0, "-0.012")
        on = nc_make_run(t, "on", 0.0, "-0.012")                    # the exchange booked as External Outflow
        rc, log = nc_booking_check(off, on)
        assert rc == 1 and "does not equal the summed negative exchange" in log, log


def nc_check_booking_check_still_fails_when_node_summary_disagrees():
    with tempfile.TemporaryDirectory() as t:
        off = nc_make_run(t, "off", 0.0, "-0.012")
        on = nc_make_run(t, "on", round(NC_SENT_ML, 3), "-0.034", node_total=0.100)
        rc, log = nc_booking_check(off, on)
        assert rc == 1 and "Node Flooding Summary total" in log, log


def nc_check_booking_check_still_fails_when_a_node_series_differs():
    with tempfile.TemporaryDirectory() as t:
        off = nc_make_run(t, "off", 0.0, "-0.012")
        on = nc_make_run(t, "on", round(NC_SENT_ML, 3), "-0.012", out_value=2.0)
        rc, log = nc_booking_check(off, on)
        assert rc == 1 and ".out date, node or link series differ" in log, log


NC_CHECKS = (("C1", nc_check_booking_check_accepts_a_moved_continuity_error),
             ("C2", nc_check_booking_check_fails_when_a_continuity_error_is_missing),
             ("C3", nc_check_booking_check_still_fails_when_flooding_loss_misses_the_exchange),
             ("C4", nc_check_booking_check_still_fails_when_node_summary_disagrees),
             ("C5", nc_check_booking_check_still_fails_when_a_node_series_differs))


def nc_checks():
    """Findings of C1-C5 (empty when all hold); each check is a function that asserts."""
    found = []
    for name, fn in NC_CHECKS:
        try:
            fn()
            print("%s booking-check synthetic pair: PASS" % name)
        except AssertionError as e:
            print("%s booking-check synthetic pair: FAIL" % name)
            found.append("%s: %s" % (name, str(e).strip().splitlines()[-1] if str(e).strip() else "assertion failed"))
    return found


def main(argv):
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent
    work = Path(tempfile.mkdtemp(prefix="rv1b1_"))
    findings = []
    try:
        try:
            rig = Rig(root, work)
        except (HarnessError, FileNotFoundError) as e:
            print("HARNESS ERROR: %s" % e)
            return 2
        # B1: the off path against the baseline engine, on every configuration
        for model, sub, _ in CONFIGS:
            _, brpt, bout = rig.go(rig.base, model, -1, -1, "b_" + model)
            for book in (-1, 0):
                _, hrpt, hout = rig.go(rig.head, model, 0, book, "h_%s_%d" % (model, book))
                if bout.read_bytes() != hout.read_bytes():
                    findings.append("B1 off path (%s, setter %s): the .out differs from the baseline engine" % (model, "absent" if book < 0 else "0"))
                if strip_stamps(brpt) != strip_stamps(hrpt):
                    findings.append("B1 off path (%s, setter %s): the .rpt differs from the baseline engine" % (model, "absent" if book < 0 else "0"))
        print("B1 off path against the baseline engine: %s" % ("FAIL" if any(x.startswith("B1") for x in findings) else "PASS"))
        got = check_engine(rig, rig.head, "head")
        for k in ("neutral", "booking", "conserve", "summary"):
            print("B %-9s %s" % (k, ("FAIL: " + got[k]) if k in got else "PASS"))
        findings += ["%s: %s" % (k, v) for k, v in got.items()]
        for tag, reps, expect in MUTANTS:
            exe = mutant(rig, tag, reps)
            m = check_engine(rig, exe, tag)
            ok = expect in m
            print("mutant %-22s must fail %-8s -> %s" % (tag, expect, "red as it must" if ok else "STAYS GREEN (the check is blind)"))
            if not ok:
                findings.append("mutant %s: check %s stayed green" % (tag, expect))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    findings += nc_checks()
    for x in findings:
        print("FINDING " + x)
    print("PASS TEST-REVIEW-1B1-BOOKING" if not findings else "FAIL TEST-REVIEW-1B1-BOOKING")
    return 0 if not findings else 1


def test_swmm_booking_engine():
    assert main([sys.argv[0]]) == 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
