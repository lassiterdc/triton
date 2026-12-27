#!/usr/bin/env python3
"""REVIEW-END-OF-STEP-SECOND -- the reviewer's test of chunk 1a.2 (swmm_exchange_end_of_step).

    HHEMT_COMPILE_VENUE=toolchain python test/test_review_end_of_step_second.py
    python test/test_review_end_of_step_second.py --no-build      (the selection check alone)

  selection   AC-A2-3 runs `ctest -R exchange_end_of_step`. ctest exits 0 when the expression
              selects no test, so every test registered for test_exchange_end_of_step must
              carry a name that expression matches (it is case-sensitive).
  hold        with the key on, swmm_diag_exchange_hold=1 must not write a record of zeros as if
              they were the depths the exchange read: the run is refused naming both keys, or
              exchange_hold.bin holds the flooded cell's depth. Builds the solver (or uses
              TRITON_EXE); rank 1.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
AC_A2_3_REGEX = "exchange_end_of_step"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "coupled_case_still_water"))
from build_venue import require_build_venue           # noqa: E402


def check_selection():
    text = (HERE / "unit" / "CMakeLists.txt").read_text()
    blocks = re.findall(r"add_test\(NAME\s+(\S+)\s+COMMAND\s+test_exchange_end_of_step\s", text)
    if not blocks:
        return ["no add_test runs test_exchange_end_of_step"]
    bad = [n for n in blocks if not re.search(AC_A2_3_REGEX, n.split("${")[0])]
    return ["`ctest -R %s` does not select the registered name %s" % (AC_A2_3_REGEX, n) for n in bad]


def check_hold():
    import make_case
    import test_review_still_water as sw

    work = Path(os.environ.get("STILL_WATER_WORK") or tempfile.mkdtemp(prefix="eos_second_"))
    work.mkdir(parents=True, exist_ok=True)
    exe = sw.build_solver(work)
    d = work / "hold"
    make_case.write_arm(d, "still_water", "one", "SLOT")
    (d / "run.cfg").write_text(make_case.cfg_text(0.36, 9.0, 1) + "swmm_diag_exchange_hold=1\n")
    (d / "build").mkdir(exist_ok=True)
    link = d / "build" / "triton.exe"
    if not link.exists():
        os.symlink(str(Path(exe).resolve()), str(link))
    p = subprocess.run(["./build/triton.exe", "run.cfg"], cwd=str(d), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        if "swmm_diag_exchange_hold" in p.stdout and "swmm_exchange_end_of_step" in p.stdout:
            return []
        return ["the run failed without naming the two keys:\n%s" % "\n".join(p.stdout.splitlines()[-8:])]
    path = d / "output" / "swmm" / "exchange_hold.bin"
    if not path.is_file():
        return ["the run completed and wrote no exchange_hold.bin"]
    b = path.read_bytes()
    _magic, _version, width, n, n_out = struct.unpack_from("<5i", b, 0)
    if width != 8 or n != 1:
        return ["unexpected exchange_hold.bin header: width %d, nodes %d" % (width, n)]
    # record: f64 t_end, f64 dt, f64 hold[n], f64 new_depth[n], f64 scale[n], f64 outfall_hold[n_out]
    size = 8 * (2 + 3 * n + n_out)
    holds = [struct.unpack_from("<d", b, off + 16)[0] for off in range(20 + 4 * n, len(b) - size + 1, size)]
    if not holds or max(holds) <= 0.0:
        return ["with the key on the run completed and exchange_hold.bin records a hold depth of %r over "
                "%d steps for a cell flooded 0.3 m deep" % (max(holds) if holds else None, len(holds))]
    return []


def main():
    findings = check_selection()
    if "--no-build" not in sys.argv[1:]:
        require_build_venue()
        findings += check_hold()
    for f in findings:
        print("FAIL: " + f)
    print("REVIEW-END-OF-STEP-SECOND: %s" % ("FAIL" if findings else "PASS"))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
