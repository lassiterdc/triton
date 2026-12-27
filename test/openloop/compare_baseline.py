#!/usr/bin/env python3
"""The replay driver of this tree against the one of an older commit, output file for output file.

    python test/openloop/compare_baseline.py --baseline <sha>

Builds the open-loop driver (test/openloop/build_openloop.sh) from a clean clone at <sha> and at
this tree's HEAD, records one exchange series on the plain model (test/coupled_case) and one on the
driven-outfall model (test/coupled_case_driven_outfall) with the harness of
test_review_f3_openloop.py, runs both drivers over the same series in the arms recorded, substep4,
ponding and zeroexch, and compares every file each run wrote byte for byte (the report without its
wall-clock lines). A control copy with one byte changed must be reported.

Needs cc, cmake and git; no MPI and no TRITON host build. Commit before running: the builds take
HEAD, not the working tree.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "test"))
import test_review_f3_openloop as f3  # noqa: E402  (the recorder of the exchange series)

ARMS = ("recorded", "substep4", "ponding", "zeroexch")
WALL_CLOCK = (b"Analysis begun on:", b"Analysis ended on:", b"Total elapsed time:")


def build_driver(tmp, label, commit):
    tree = tmp / ("tree_" + label)
    f3.sh(["git", "clone", "--quiet", "--no-local", ROOT, tree])
    f3.sh(["git", "-C", tree, "checkout", "--quiet", "--detach", commit])
    out = tmp / ("build_" + label)
    f3.sh(["bash", tree / "test" / "openloop" / "build_openloop.sh", out])
    return out / "openloop_driver"


def run_driver(driver, run, arm, work):
    """One arm in its own directory, every path relative, so no output can name the directory."""
    shutil.copytree(run["dir"] / "swmm", work / "swmm")
    (work / "out").mkdir()
    shutil.copyfile(run["replay"], work / "replay.bin")
    cmd = [driver, "--inp", "swmm/hydraulics.inp", "--rpt", "out/o.rpt", "--out", "out/o.out",
           "--replay", "replay.bin", "--log", "out/log.tsv", "--arm", arm, "--report-prefix", "out/rep_"]
    for flag, key in (("--coupled-nodes", "coupled"), ("--stage", "stage"), ("--stage-nodes", "stage_nodes")):
        if run[key]:
            shutil.copyfile(run[key], work / Path(run[key]).name)
            cmd += [flag, Path(run[key]).name]
    f3.sh(cmd, cwd=work)
    return work / "out"


def content(path):
    data = path.read_bytes()
    if path.suffix == ".rpt":
        data = b"\n".join(ln for ln in data.split(b"\n") if not ln.strip().startswith(WALL_CLOCK))
    return data


def differences(a, b):
    """The files that differ between two output directories, or exist in only one."""
    files_a = {p.relative_to(a) for p in a.rglob("*") if p.is_file()}
    files_b = {p.relative_to(b) for p in b.rglob("*") if p.is_file()}
    out = sorted(str(p) for p in files_a ^ files_b)
    out += sorted(str(p) for p in files_a & files_b if content(a / p) != content(b / p))
    return out, len(files_a & files_b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", required=True)
    args = ap.parse_args()

    tmp = f3.tempdir("cmpb")
    head = f3.sh(["git", "-C", ROOT, "rev-parse", "HEAD"]).strip()
    base = build_driver(tmp, "base", args.baseline)
    test = build_driver(tmp, "head", head)

    failed = 0
    control = None
    for kind in ("plain", "driven"):
        run = f3.recorded_run(kind)
        for arm in ARMS:
            a = run_driver(base, run, arm, tmp / ("%s_%s_base" % (kind, arm)))
            b = run_driver(test, run, arm, tmp / ("%s_%s_head" % (kind, arm)))
            diff, n = differences(a, b)
            ok = not diff and n >= 3
            failed += not ok
            print("%s %s/%s: %d files compared%s" % ("PASS" if ok else "FAIL", kind, arm, n,
                                                     "; differ: " + ", ".join(diff) if diff else ""))
            control = control or (a, b)

    a, b = control
    changed = tmp / "control"
    shutil.copytree(b, changed)
    data = bytearray((changed / "o.out").read_bytes())
    data[len(data) // 2] ^= 1
    (changed / "o.out").write_bytes(bytes(data))
    diff, _ = differences(a, changed)
    ok = diff == ["o.out"]
    failed += not ok
    print("%s control: one changed byte of o.out is reported as %s" % ("PASS" if ok else "FAIL", diff))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
