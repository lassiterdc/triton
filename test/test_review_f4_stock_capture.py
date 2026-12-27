#!/usr/bin/env python3
"""REVIEW-F4-STOCK-CAPTURE -- AC-F4-1: the stock+capture build changes no state.

    python test/test_review_f4_stock_capture.py [--fixture-only]

DR-2 calibrates the per-node tolerance on a stock-behaving engine carrying the DR-1 capture.
That engine is EPA SWMM 5.2.4 (the version swmm-toolkit 0.15.x reports, swmm_getVersion 52004)
with test/stock_capture/node_volume_capture.patch applied; the patch only records. This test
decides whether that claim is true.

Pristine control. test/stock_capture/CMakeLists.txt builds the SAME upstream commit twice with
the same compiler and flags, once untouched and once patched. A patch that perturbed both arms
alike would pass a comparison against itself and fail one against the pristine build, so every
comparison here is patched-against-pristine:

  A  build        the commit is the one v5.2.4 names; both builds report version 52004; the two
                  CMake caches agree on compiler, flags and build type; the patched tree
                  differs from the pristine one in the four solver files the patch names and in
                  nothing else.
  B  identity     for each SWMM input, the patched build's .out and .rpt are byte-identical to
                  the pristine build's with the capture ON and with it OFF, through the library
                  API and through the stock runswmm command line. The .rpt is compared without
                  its wall-clock lines (begin, end, elapsed), the rule test_review_f1 and
                  test/neutrality_compare.py apply. Inputs: test/coupled_case_node_volume's SWMM
                  input as it is, the same input with ponding switched on (below), and the
                  SWMM-only Dorian and Nov 2009 inputs of the Norfolk verification.
  C  oracle       the patched build's capture on the fixture passes AC-F1-1's comparison
                  (test_review_f1_node_volume.compare: V1..V6 at 1e-9 relative / 1e-12 ft3) and
                  forces every branch at every node; with the capture off the getters record
                  nothing. AC-F1-1's controls run against the same comparison.
  D  controls     a one-byte change to a .out, and a changed .rpt line, are each reported by
                  the identity comparison.

Why ponding is switched on for the oracle. The fork forces canPond=1 (dynwave.c:849), and the
fixture's PondedArea is 0, so the fork's flooded branch ponds. Stock SWMM ponds only where
ALLOW_PONDING is YES and the node's PondedArea is positive; without it a flooded node clamps at
its rim and V5's "flooded exactly when the step ends above the rim" cannot hold. The oracle arm
therefore runs a copy of the fixture input with ALLOW_PONDING YES and PondedArea 100 on both
junctions: the stock engine takes the branch the fork forces. The unmodified input is still an
identity arm.

The SWMM-only Dorian and Nov 2009 inputs are produced by hhemt on the cluster and are not in this
repository. A durable copy, self-contained with the FILE series it names, is at F4_DEFAULT_INPUTS
on Rivanna project storage and is used by default; F4_SWMM_ONLY_INPUTS="dorian=/abs/a.inp,
nov2009=/abs/b.inp" names others. Without either, arm B over those two inputs has not run: the
command says so, prints INCOMPLETE and exits 3; only --fixture-only (which states the same) lets
it exit 0 on the fixture alone, and neither is the AC-F4-1 pass.

Environment: CC and CMAKE (defaults cc, cmake); SWMM524_GIT_URL (default the upstream GitHub
repository; a local clone works and needs no network). Needs git, cmake and a C compiler.
"""

import atexit
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_review_f1_node_volume as f1  # noqa: E402  (the AC-F1-1 comparison and controls)
from build_venue import require_build_venue  # noqa: E402

ROOT = HERE.parent
STOCK = HERE / "stock_capture"
PATCH = STOCK / "node_volume_capture.patch"
CASE_INP = HERE / "coupled_case_node_volume" / "swmm" / "hydraulics.inp"

TAG_COMMIT = "7952ca837988b1c32f791812eccc9fd64547e093"     # what v5.2.4 names upstream
UPSTREAM = "https://github.com/USEPA/Stormwater-Management-Model.git"
PATCHED_FILES = {"src/solver/dynwave.c", "src/solver/funcs.h",
                 "src/solver/include/swmm5.h", "src/solver/swmm5.c"}
WALL_CLOCK = ("Analysis begun on:", "Analysis ended on:", "Total elapsed time:")
F4_DEFAULT_INPUTS = Path("/project/quinnlab/dcl3nd/triton_test_inputs/f4_swmm_only")
CC = os.environ.get("CC", "cc")
CMAKE = os.environ.get("CMAKE", "cmake")
GIT_URL = os.environ.get("SWMM524_GIT_URL", UPSTREAM)

# The oracle's harness for stock SWMM: the same sixteen-field step table as
# test/coupled_case_node_volume/oracle.c, driven by the stock swmm_step(&elapsed), which takes
# one routing step per call (the fixture fixes ROUTING_STEP at 10 s and VARIABLE_STEP at 0).
#   harness <inp> <rpt> <out> [tsv|-] [capture 0|1]
HARNESS_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "swmm5.h"

static void fail(const char *what)
{
    char msg[512];
    swmm_getError(msg, (int)sizeof msg);
    fprintf(stderr, "%s: %s\n", what, msg);
    exit(2);
}

int main(int argc, char **argv)
{
    int k, step = 0, n = 0, w = 0, c = 0, p = 0, capture;
    double elapsed = 0.0, prev, crown = 0.0;
    double *fdepth = NULL, *flat = NULL, *path3 = NULL;
    int *br = NULL;
    FILE *tsv = NULL;

    if (argc < 4) { fprintf(stderr, "usage: harness inp rpt out [tsv|-] [capture]\n"); return 2; }
    capture = (argc > 5) ? atoi(argv[5]) : 1;
    if (argc > 4 && strcmp(argv[4], "-") != 0)
    {
        tsv = fopen(argv[4], "w");
        if (!tsv) { perror("cannot write the step table"); return 2; }
    }
    if (swmm_open(argv[1], argv[2], argv[3]) != 0) fail("swmm_open");
#ifndef NO_CAPTURE
    if (capture) swmm_setNodeVolumeCapture(1);
#endif
    if (swmm_start(0) != 0) fail("swmm_start");
    if (tsv)
    {
#ifdef NO_CAPTURE
        fprintf(stderr, "a step table needs the capture build\n");
        return 2;
#else
        n = swmm_getNonOutfallNodeCount();
        if (n <= 0) { fprintf(stderr, "unexpected non-outfall node count %d\n", n); return 2; }
        fdepth = malloc(n * sizeof *fdepth);
        flat = malloc(5 * n * sizeof *flat);
        path3 = malloc(n * sizeof *path3);
        br = malloc(3 * n * sizeof *br);
        crown = swmm_getValue(swmm_LINK_FULLDEPTH, 0);
        for (k = 0; k < n; ++k) fdepth[k] = swmm_getValue(swmm_NODE_MAXDEPTH, k);
        fprintf(tsv, "# n=%d dt=0 crown=%.17g capture=%d version=%d\n", n, crown, capture,
                swmm_getVersion());
        if (!capture)
        {
            w = swmm_getNodeVolumeStep(flat, 5 * n);
            c = swmm_getNodeVolumeBranches(br, 3 * n);
            fprintf(tsv, "# off w=%d c=%d\n", w, c);
        }
        for (k = 0; k < n; ++k)
            fprintf(tsv, "-1 0 %d %.17g %.17g %.17g 0 0 0 0 0 0 0 0 0 %.17g\n", k,
                    swmm_getValue(swmm_NODE_DEPTH, k), swmm_getValue(swmm_NODE_VOLUME, k),
                    swmm_getValue(swmm_NODE_INFLOW, k), fdepth[k]);
#endif
    }

    for (;;)
    {
        prev = elapsed;
        if (swmm_step(&elapsed) != 0) fail("swmm_step");
        if (elapsed <= prev) break;
#ifndef NO_CAPTURE
        if (tsv)
        {
            const double secs = (elapsed - prev) * 86400.0;
            if (capture)
            {
                w = swmm_getNodeVolumeStep(flat, 5 * n);
                c = swmm_getNodeVolumeBranches(br, 3 * n);
                p = swmm_getNodeStepDiagnostics(path3, n);
                if (w != n || c != n || p != n)
                {
                    fprintf(stderr, "step %d: the getters wrote %d/%d/%d values for %d nodes\n",
                            step, w, c, p, n);
                    return 3;
                }
            }
            else
            {
                for (k = 0; k < 5 * n; ++k) flat[k] = 0.0;
                for (k = 0; k < 3 * n; ++k) br[k] = 0;
                for (k = 0; k < n; ++k) path3[k] = 0.0;
            }
            for (k = 0; k < n; ++k)
                fprintf(tsv,
                        "%d %.17g %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %d %d %d %.17g\n",
                        step, secs, k,
                        swmm_getValue(swmm_NODE_DEPTH, k), swmm_getValue(swmm_NODE_VOLUME, k),
                        swmm_getValue(swmm_NODE_INFLOW, k),
                        flat[5 * k], flat[5 * k + 1], flat[5 * k + 2],
                        flat[5 * k + 3], flat[5 * k + 4], path3[k],
                        br[3 * k], br[3 * k + 1], br[3 * k + 2], fdepth[k]);
        }
#endif
        ++step;
    }
    if (swmm_end() != 0) fail("swmm_end");
    if (swmm_report() != 0) fail("swmm_report");
    if (swmm_close() != 0) fail("swmm_close");
    if (tsv) fclose(tsv);
    return 0;
}
"""


# ---------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------

def sh(cmd, cwd=None, check=True):
    p = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and p.returncode != 0:
        raise RuntimeError("%s failed (%d):\n%s"
                           % (" ".join(str(c) for c in cmd), p.returncode, p.stdout[-3000:]))
    return p.stdout


tempdir = f1.tempdir

_BUILD = {}


def builds():
    """Configure and build the pristine and the patched SWMM 5.2.4 once; the two build trees."""
    if _BUILD:
        return _BUILD
    require_build_venue()
    tmp = tempdir("f4b")
    sh([CMAKE, "-S", STOCK, "-B", tmp / "b", "-DSWMM524_GIT_URL=" + GIT_URL,
        "-DCMAKE_C_COMPILER=" + CC])
    sh([CMAKE, "--build", tmp / "b", "-j", os.cpu_count() or 1])
    for tag, name in (("stock", "unpatched"), ("capture", "capture")):
        build = tmp / "b" / name / "build"
        lib = build / "src" / "solver"
        if not list(lib.glob("libswmm5.*")):
            raise RuntimeError("the %s build left no libswmm5 in %s" % (tag, lib))
        _BUILD[tag] = {"src": tmp / "b" / name / "source", "build": build, "lib": lib,
                       "runswmm": build / "src" / "run" / "runswmm"}
    _BUILD["tmp"] = tmp
    return _BUILD


def harness(tag):
    """The stock harness compiled against one build; the capture build gets the capture calls."""
    b = builds()
    exe = b["tmp"] / ("harness_" + tag)
    if exe.exists():
        return exe
    src = b["tmp"] / "harness.c"
    src.write_text(HARNESS_C)
    cmd = [CC, "-fopenmp", "-O2", "-o", exe, src, "-I", b[tag]["src"] / "src" / "solver" / "include",
           "-L", b[tag]["lib"], "-lswmm5", "-lm", "-Wl,-rpath," + str(b[tag]["lib"])]
    if tag == "stock":
        cmd.insert(1, "-DNO_CAPTURE")
    sh(cmd)
    return exe


def report_lines(path):
    return [line for line in Path(path).read_text(errors="replace").splitlines()
            if not line.strip().startswith(WALL_CLOCK)]


def stage(inp_bytes, workdir):
    workdir.mkdir(parents=True, exist_ok=True)
    inp = workdir / "case.inp"
    inp.write_bytes(inp_bytes)
    return inp


def run_harness(tag, inp, workdir, capture, tsv=None):
    cmd = [harness(tag), inp, workdir / "case.rpt", workdir / "case.out",
           tsv if tsv else "-", 1 if capture else 0]
    sh(cmd)
    return workdir


def run_cli(tag, inp, workdir):
    sh([builds()[tag]["runswmm"], inp, workdir / "case.rpt", workdir / "case.out"])
    return workdir


def differences(ref, got, label):
    """Why got differs from ref (two run directories), as a list of text lines; [] if identical."""
    out = []
    a, b = (ref / "case.out").read_bytes(), (got / "case.out").read_bytes()
    if not a:
        out.append("%s: the pristine run wrote no binary output, so the comparison proves nothing"
                   % label)
    elif a != b:
        out.append("%s: .out differs (%d vs %d bytes)" % (label, len(a), len(b)))
    if report_lines(ref / "case.rpt") != report_lines(got / "case.rpt"):
        out.append("%s: .rpt differs" % label)
    return out


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def ponded_fixture():
    """The fixture's SWMM input with ponding on: ALLOW_PONDING YES and PondedArea 100 at J1, J2."""
    text = CASE_INP.read_text()
    text, n_opt = re.subn(r"^(VARIABLE_STEP[^\n]*\n)", r"\1ALLOW_PONDING        YES\n", text,
                          count=1, flags=re.M)
    lines, n_node, block = [], 0, None
    for line in text.splitlines(keepends=True):
        if line.startswith("["):
            block = line.strip()
        if block == "[JUNCTIONS]" and re.match(r"J[12]\s", line):
            f = line.split()
            assert len(f) == 6, line
            line = "%-7s %-11s %-9s %-10s %-15s %s\n" % (f[0], f[1], f[2], f[3], f[4], "100")
            n_node += 1
        lines.append(line)
    assert n_opt == 1 and n_node == 2, "the fixture input no longer has the shape this edit expects"
    return "".join(lines).encode()


def swmm_only_inputs():
    """{label: Path} named by F4_SWMM_ONLY_INPUTS, or, when it is not set, those under F4_DEFAULT_INPUTS."""
    spec = os.environ.get("F4_SWMM_ONLY_INPUTS", "").strip()
    if not spec:
        found = {k: F4_DEFAULT_INPUTS / k / "input.inp" for k in ("dorian", "nov2009")}
        return {k: p for k, p in found.items() if p.is_file()}
    out = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        label, _, path = item.partition("=")
        assert path, "F4_SWMM_ONLY_INPUTS entries are label=/abs/path.inp, got %r" % item
        assert Path(path).is_absolute() and Path(path).is_file(), "no such input: %s" % path
        out[label.strip()] = Path(path)
    return out


def identity_arms(label, inp_bytes, tmp):
    """Every identity comparison for one input; returns the list of difference lines."""
    found = []
    pristine = run_harness("stock", stage(inp_bytes, tmp / "stock"), tmp / "stock", False)
    for capture in (False, True):
        tag = "capture-%s" % ("on" if capture else "off")
        d = tmp / tag
        run_harness("capture", stage(inp_bytes, d), d, capture)
        found += differences(pristine, d, "%s, API, %s" % (label, tag))
    cli_ref = run_cli("stock", stage(inp_bytes, tmp / "cli_stock"), tmp / "cli_stock")
    cli = run_cli("capture", stage(inp_bytes, tmp / "cli_capture"), tmp / "cli_capture")
    found += differences(cli_ref, cli, "%s, runswmm" % label)
    return found


# ---------------------------------------------------------------------------
# A: the build
# ---------------------------------------------------------------------------

def test_a_both_builds_are_the_tagged_commit_and_differ_only_by_the_patch():
    b = builds()
    for tag in ("stock", "capture"):
        head = sh(["git", "-C", b[tag]["src"], "rev-parse", "HEAD"]).strip()
        assert head == TAG_COMMIT, (tag, head)
    changed = set(sh(["git", "-C", b["capture"]["src"], "diff", "--name-only"]).split())
    assert changed == PATCHED_FILES, changed
    assert sh(["git", "-C", b["stock"]["src"], "status", "--porcelain", "-uall"]).strip() == "", \
        "the pristine tree is not pristine"
    # the patch adds no file: every entry git reports in the patched tree is a modification
    for p in sh(["git", "-C", b["capture"]["src"], "status", "--porcelain", "-uall"]).splitlines():
        assert p[:2].strip() == "M", p


def test_a_both_builds_share_compiler_flags_and_type():
    b = builds()
    keys = ("CMAKE_C_COMPILER", "CMAKE_C_FLAGS", "CMAKE_BUILD_TYPE", "CMAKE_C_FLAGS_RELEASE",
            "CMAKE_POSITION_INDEPENDENT_CODE")
    caches = []
    for tag in ("stock", "capture"):
        cache = {}
        for line in (b[tag]["build"] / "CMakeCache.txt").read_text().splitlines():
            m = re.match(r"(\w+):[A-Z]+=(.*)$", line)
            if m and m.group(1) in keys:
                cache[m.group(1)] = m.group(2)
        caches.append(cache)
    assert caches[0] == caches[1] and caches[0].get("CMAKE_BUILD_TYPE") == "Release", caches


def test_a_both_builds_report_swmm_524():
    b = builds()
    for tag in ("stock", "capture"):
        exe = b["tmp"] / ("ver_" + tag)
        src = b["tmp"] / "ver.c"
        src.write_text('#include <stdio.h>\n#include "swmm5.h"\n'
                       'int main(void){printf("%d\\n", swmm_getVersion());return 0;}\n')
        sh([CC, "-fopenmp", "-o", exe, src, "-I", b[tag]["src"] / "src" / "solver" / "include",
            "-L", b[tag]["lib"], "-lswmm5", "-Wl,-rpath," + str(b[tag]["lib"])])
        assert sh([exe]).strip() == "52004", tag


# ---------------------------------------------------------------------------
# B: identity against the pristine build
# ---------------------------------------------------------------------------

def test_b_fixture_input_is_identical_with_the_capture_on_and_off():
    found = identity_arms("fixture", CASE_INP.read_bytes(), tempdir("f4id1"))
    assert not found, "\n".join(found)


def test_b_ponded_fixture_input_is_identical_with_the_capture_on_and_off():
    found = identity_arms("fixture+ponding", ponded_fixture(), tempdir("f4id2"))
    assert not found, "\n".join(found)


def test_b_swmm_only_dorian_and_nov2009_are_identical_with_the_capture_on_and_off():
    inputs = swmm_only_inputs()
    missing = [k for k in ("dorian", "nov2009") if k not in inputs]
    assert not missing, ("INCOMPLETE: the SWMM-only inputs %s were not found under %s or named "
                         "by F4_SWMM_ONLY_INPUTS; the identity arm over them has not run"
                         % (missing, F4_DEFAULT_INPUTS))
    found = []
    for label in ("dorian", "nov2009"):
        found += identity_arms(label, inputs[label].read_bytes(), tempdir("f4id_" + label))
    assert not found, "\n".join(found)


# ---------------------------------------------------------------------------
# C: the AC-F1-1 oracle over the patched build
# ---------------------------------------------------------------------------

_ORACLE = {}


def oracle():
    if _ORACLE:
        return _ORACLE
    tmp = tempdir("f4or")
    for capture in (1, 0):
        d = tmp / ("on" if capture else "off")
        run_harness("capture", stage(ponded_fixture(), d), d, capture, tsv=d / "steps.tsv")
        meta, rows = f1.parse_tsv(d / "steps.tsv")
        _ORACLE[capture] = {"meta": meta, "rows": rows}
    return _ORACLE


def test_c_capture_on_the_fixture_passes_the_f1_identities():
    o = oracle()[1]
    assert o["meta"]["version"] == 52004.0, o["meta"]
    found = f1.compare(o["rows"], float(o["meta"]["crown"]))
    assert not found, "\n".join(str(x) for x in found[:10])
    assert int(o["meta"]["n"]) == 2, o["meta"]
    ps = f1.pairs(o["rows"])
    wet = sum(1 for p, r in ps if p["depth"] > f1.WET and r["depth"] > f1.WET)
    assert wet >= 100, wet
    assert sum(r["dv"] for _, r in ps) > 0.0, "the case moves no volume"


def test_c_capture_forces_every_branch_at_every_node():
    o = oracle()[1]
    for node in range(int(o["meta"]["n"])):
        seq = [r for r in o["rows"] if r["node"] == node and r["step"] >= 0]
        counts = (sum(r["bn"] for r in seq), sum(r["bs"] for r in seq), sum(r["bf"] for r in seq))
        assert sum(counts) == len(seq), (node, counts, len(seq))
        assert all(c > 0 for c in counts), (node, counts)


def test_c_capture_off_records_nothing():
    meta = oracle()[0]["meta"]
    for key in ("w", "c"):
        assert meta.get(key) == -1.0, (key, meta)


def test_c_the_f1_controls_reject_what_they_must():
    f1.test_control_clean_rows_pass()
    f1.test_control_each_scaled_term_is_reported()
    f1.test_control_opposite_signs_are_reported()


# ---------------------------------------------------------------------------
# D: the identity comparison reports a difference
# ---------------------------------------------------------------------------

def test_d_a_changed_out_byte_and_a_changed_rpt_line_are_reported():
    tmp = tempdir("f4ctl")
    ref = run_harness("stock", stage(f1.CASE.joinpath("swmm", "hydraulics.inp").read_bytes(),
                                     tmp / "ref"), tmp / "ref", False)
    twin = tmp / "twin"
    shutil.copytree(ref, twin)
    assert differences(ref, twin, "twin") == [], "the copy must start identical"
    out = bytearray((twin / "case.out").read_bytes())
    out[len(out) // 2] ^= 1
    (twin / "case.out").write_bytes(bytes(out))
    assert any(".out differs" in d for d in differences(ref, twin, "twin"))
    (twin / "case.out").write_bytes((ref / "case.out").read_bytes())
    rpt = (twin / "case.rpt").read_text().replace("Flow Routing Continuity", "Flow Routing Continuitx", 1)
    assert rpt != (ref / "case.rpt").read_text(), "the control found no line to change"
    (twin / "case.rpt").write_text(rpt)
    assert any(".rpt differs" in d for d in differences(ref, twin, "twin"))


if __name__ == "__main__":
    fixture_only = "--fixture-only" in sys.argv[1:]
    fails = incomplete = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print("ok   ", name)
        except AssertionError as e:
            if str(e).startswith("INCOMPLETE"):
                incomplete += 1
                print("INCOMPLETE", name, e)
            else:
                fails += 1
                print("FAIL ", name, e)
        except Exception as e:  # a build or run that cannot happen is a failure, not a skip
            fails += 1
            print("FAIL ", name, "%s: %s" % (type(e).__name__, e))
    if fails:
        print("FAIL REVIEW-F4-STOCK-CAPTURE")
        sys.exit(1)
    if incomplete:
        print("INCOMPLETE REVIEW-F4-STOCK-CAPTURE: the SWMM-only Dorian and Nov 2009 identity arm "
              "has not run" + (" (--fixture-only)" if fixture_only else ""))
        sys.exit(0 if fixture_only else 3)
    print("PASS REVIEW-F4-STOCK-CAPTURE")
