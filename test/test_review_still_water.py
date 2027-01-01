#!/usr/bin/env python3
"""REVIEW-STILL-WATER -- DR-8 / AC-A2-1: the still-water and steady-feed cases of the
end-of-step exchange key (swmm_exchange_end_of_step).

    HHEMT_COMPILE_VENUE=toolchain python test/test_review_still_water.py

Runs on Rivanna only (a solver is built and run): on any machine without
HHEMT_COMPILE_VENUE=toolchain the build gate refuses (exit 2). Builds the coupled solver
from this tree (or uses TRITON_EXE if set) and runs the fixture written by
test/coupled_case_still_water/make_case.py:

  still water   one junction alone, two junctions in one cell, and one that spills while
                its neighbour drinks; a full, closed sewer under a flooded closed surface.
                Measures, over the last 300 of 1800 s: the largest exchange at any junction
                (limit 0.002 m3/s), and over the whole run the volume the surface gave
                against the volume the sewer booked (limit 0.001 m3), and the least depth
                (no negative depth).
  steady feed   a constant 0.1 and 0.3 m3/s entering an uncoupled junction and reaching one
                coupled full junction through a pipe, the sewer with no other outlet.
                Measures, over the last 300 s: mean spill against the feed (limit 1 %) and
                the mean head above the street against (q / K)^2 (limit 0.005 m).

Both run with SLOT and EXTRAN, at fixed steps of 0.1, 0.36 and 1.0 s and once with steps
that change because the print interval cuts every last one short (courant set so the CFL
step is 0.36 s and the print interval 1.13 s: three 0.36 s steps and a 0.05 s cut, the
series of DR-6). The model states HEAD_TOLERANCE 0.00001 m and MAX_TRIALS 32.

SLOT runs a third arm (key 2 in the table): the key with swmm_node_volume_exact=1 and
swmm_slot_full_area_flow=1, on the same ranks and against the same limits.

With the key off the results are recorded (rank 1), still water as a known failure: a
key-off still-water arm that comes within the limits fails this test, because the case
would no longer show the failure it exists for. With the key on every arm must be within
the limits on 1 and 8 ranks. The limits stand in test/coupled_case_still_water/limits.tsv,
written before the first graded run; the results are stored in results.tsv beside it, and
a row the stored table calls "within" that the run now puts outside fails this test. The
test fails on any combination that does not finish or gives no measure.
"""
import argparse
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIX = HERE / "coupled_case_still_water"
LIMITS = FIX / "limits.tsv"
RESULTS = FIX / "results.tsv"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(FIX))
from build_venue import require_build_venue           # noqa: E402
import test_review_m1_node_trace as m1                 # noqa: E402  (decode_dnt1)
import make_case                                       # noqa: E402

FT = 0.3048
FT3 = FT ** 3
FT3_TRITON = 0.028316847           # src/constants.h FT3_TO_M3_FACTOR (TRITON's own m3/s -> ft3/s)
G = 9.81
D = make_case.D
K_ORIFICE = make_case.K
MAXDEPTH = make_case.MAXDEPTH
CELL_ROW, CELL_COL = make_case.COUPLED_ROW, make_case.COUPLED_COL
TAIL_START = 1500.0                # the last 300 of 1800 s
DT_ZERO = 1e-12

SCHEDULES = [
    ("dt0.1", dict(time_step=0.1, print_interval=9.0, fixed=False, courant=0.034310)),
    ("dt0.36", dict(time_step=0.36, print_interval=9.0, fixed=False, courant=0.123516)),
    ("dt1.0", dict(time_step=1.0, print_interval=9.0, fixed=False, courant=0.343100)),
    ("changing", dict(time_step=0.36, print_interval=1.13, fixed=False)),
]
METHODS = ("SLOT", "EXTRAN")
STILL_ARMS = ("one", "two", "spill")
FEED_ARMS = (("feed01", 0.1), ("feed03", 0.3))
RANKS_ON = (1, 8)                  # the key-on arms run on 1 and 8 ranks
RANK_OFF = 1                       # the key-off results are recorded on 1 rank
VOLUME_KEYS = 2                    # the key with the two volume keys, SLOT only


class NoNumber(Exception):
    """A combination ran but its measure cannot be given (the test fails on it)."""


class Refused(Exception):
    """The solver could not be built or the venue refused."""


# ---------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------

def build_solver(work):
    exe = os.environ.get("TRITON_EXE")
    if exe:
        p = Path(exe)
        if not p.is_file():
            raise Refused("TRITON_EXE=%s is not a file" % exe)
        return p
    src = ROOT
    kokkos = ROOT / "external" / "kokkos"
    if not (kokkos / "CMakeLists.txt").is_file():
        alt = os.environ.get("KOKKOS_DIR")
        if not alt or not (Path(alt) / "CMakeLists.txt").is_file():
            raise Refused("the Kokkos source is missing (external/kokkos is empty); set KOKKOS_DIR to a Kokkos "
                          "tree or TRITON_EXE to a built triton.exe")
        src = work / "src"
        if src.exists():
            shutil.rmtree(str(src))
        shutil.copytree(str(ROOT), str(src), ignore=shutil.ignore_patterns(".git", "__pycache__", "build*"))
        shutil.rmtree(str(src / "external" / "kokkos"), ignore_errors=True)
        shutil.copytree(alt, str(src / "external" / "kokkos"))
    bdir = work / "build"
    if (bdir / "triton.exe").is_file():
        return bdir / "triton.exe"
    bdir.mkdir(parents=True, exist_ok=True)
    cmake = os.environ.get("CMAKE", "cmake")
    flags = [
        "-DTRITON_IGNORE_MACHINE_FILES=ON",
        "-DTRITON_ENABLE_SWMM=ON",
        "-DBUILD_TESTS=OFF",
        "-DKokkos_ENABLE_OPENMP=ON",
        "-DKokkos_ENABLE_HIP=OFF",
        "-DKokkos_ENABLE_CUDA=OFF",
        "-DCMAKE_CXX_FLAGS=-O3 -fopenmp",
        "-DCMAKE_C_FLAGS=-fopenmp",
        "-DCMAKE_SHARED_LINKER_FLAGS=-fopenmp",
        "-DCMAKE_EXE_LINKER_FLAGS=-fopenmp",
    ]
    log = work / "build.log"
    with open(str(log), "w") as fh:
        p = subprocess.run([cmake, "-S", str(src), "-B", str(bdir)] + flags,
                           stdout=fh, stderr=subprocess.STDOUT)
        if p.returncode != 0:
            raise Refused("cmake configure failed (see %s)" % log)
        jobs = os.environ.get("STILL_WATER_JOBS", str(max(1, os.cpu_count() or 1)))
        p = subprocess.run([cmake, "--build", str(bdir), "--target", "triton.exe", "-j", jobs],
                           stdout=fh, stderr=subprocess.STDOUT)
        if p.returncode != 0:
            raise Refused("cmake build failed (see %s)" % log)
    exe = bdir / "triton.exe"
    if not exe.is_file():
        raise Refused("the build left no %s" % exe)
    return exe


def make_launcher(np):
    if np <= 1:
        return []
    base = os.environ.get("STILL_WATER_MPIRUN", "mpirun --allow-run-as-root --oversubscribe").split()
    return base + ["-n", str(np)]


# ---------------------------------------------------------------------------
# reading the outputs
# ---------------------------------------------------------------------------

def read_exchange_sidefile(path):
    """([(dt, [q...])], flags) from hydraulics_exchange_replay.bin; q in ft3/s, positive into the sewer."""
    b = path.read_bytes()
    if len(b) < 12:
        raise NoNumber("exchange side-file is only %d bytes" % len(b))
    magic, n, width = struct.unpack_from("<iii", b, 0)
    if magic not in (0x53574D32, 0x53574D33):
        raise NoNumber("exchange side-file magic %#x is not V2/V3" % magic)
    off = 12
    flags = 0
    if magic == 0x53574D33:
        if len(b) < 16:
            raise NoNumber("exchange side-file V3 header is short")
        flags = struct.unpack_from("<i", b, 12)[0]
        off = 16
    if width != 8:
        raise NoNumber("exchange side-file width is %d, not 8" % width)
    rec = 8 * (n + 1)
    body = len(b) - off
    if body % rec != 0:
        raise NoNumber("exchange side-file body %d is not a multiple of record %d" % (body, rec))
    out = []
    for i in range(body // rec):
        vals = struct.unpack_from("<%dd" % (n + 1), b, off + i * rec)
        out.append((vals[0], list(vals[1:])))
    return out, flags


def read_trace(out_dir):
    path = out_dir / "swmm_node_trace.bin"
    names_path = out_dir / "swmm_node_trace.nodes"
    if not path.is_file() or not names_path.is_file():
        raise NoNumber("no swmm_node_trace.bin beside its .nodes list")
    names = names_path.read_text().split()
    hdr, recs = m1.decode_dnt1(path.read_bytes(), len(names))
    if hdr[0] != m1.MAGIC_DNT1 or recs is None or not recs:
        raise NoNumber("swmm_node_trace.bin header %r or length is wrong" % (hdr,))
    return names, recs


def read_h_rasters(out_dir):
    """[(file, print_id, values[NR*NC])] sorted by print_id; H is in metres."""
    bdir = out_dir / "bin"
    files = sorted(bdir.glob("H_*_00.out"), key=lambda p: int(p.name.split("_")[1]))
    if not files:
        raise NoNumber("no H_*_00.out raster in %s" % bdir)
    out = []
    n = 2 + make_case.NR * make_case.NC
    for p in files:
        vals = struct.unpack("<%dd" % n, p.read_bytes())
        if int(round(vals[0])) != make_case.NR or int(round(vals[1])) != make_case.NC:
            raise NoNumber("%s header is %r, not (%d, %d)" % (p.name, vals[:2], make_case.NR, make_case.NC))
        out.append((p.name, int(p.name.split("_")[1]), vals[2:]))
    return out


def cell_of(vals):
    return vals[CELL_ROW * make_case.NC + CELL_COL]


def triton_times(trace_recs):
    """The cumulative TRITON time at the end of each routing step: the sum of the dt
    values, accumulated the way the step loop accumulates simtime (so a print written
    when simtime first reaches k * print_interval maps to the same record)."""
    t, out = 0.0, []
    for r in trace_recs:
        t += r["dt"]
        out.append(t)
    return out


def match_prints(times, n_prints, print_interval, trace_recs):
    """The trace record index at which each print instant k * print_interval was written,
    or None where the print landed on a trailing TRITON step that SWMM did not route
    (the accumulated TRITON time can pass its last print boundary only after the SWMM
    clock has reached the model's end time)."""
    idxs, start = [], 0
    for k in range(1, n_prints + 1):
        thr = k * print_interval
        i = start
        while i < len(times) and times[i] < thr:
            i += 1
        if i >= len(times):
            # A print on the trailing step: the step's dt carries the time past thr.
            if k == n_prints:
                idxs.append(None)
                continue
            raise NoNumber("no trace record reaches print %d (t=%.6g); last t=%.6g" % (k, thr, times[-1]))
        idxs.append(i)
        start = i + 1
    return idxs


# ---------------------------------------------------------------------------
# the measures
# ---------------------------------------------------------------------------

def measure_still(sf_recs, trace_recs, h_rasters):
    t, gave_ft3, max_tail = 0.0, 0.0, 0.0
    for dt, qs in sf_recs:
        t += dt
        gave_ft3 += sum(qs) * dt
        if t >= TAIL_START:
            for q in qs:
                max_tail = max(max_tail, abs(q))
    booked_ft3, min_y = 0.0, float("inf")
    for r in trace_recs:
        for nd in r["nodes"]:
            booked_ft3 += nd["dV"]
            min_y = min(min_y, nd["yNew"])
    min_h = min(min(vals) for _, _, vals in h_rasters)
    return dict(
        max_abs_q_tail=max_tail * FT3,
        volume_mismatch=abs(gave_ft3 - booked_ft3) * FT3,
        min_depth=min(min_h, min_y * FT),
    )


def measure_feed(trace_recs, h_rasters, print_interval, feed):
    times = triton_times(trace_recs)
    tail = []
    min_y = float("inf")
    for r, t in zip(trace_recs, times):
        for nd in r["nodes"]:
            min_y = min(min_y, nd["yNew"])
            if t >= TAIL_START:
                tail.append(-nd["q_ex"] * FT3)            # spill: out of the sewer, m3/s
    if not tail:
        raise NoNumber("no routing step in the last 300 s of the trace")
    mean_spill = sum(tail) / len(tail)
    spill_rel = abs(mean_spill - feed) / feed
    idxs = match_prints(times, len(h_rasters), print_interval, trace_recs)
    heads = []
    for (name, pid, vals), i in zip(h_rasters, idxs):
        if i is None or times[i] < TAIL_START:
            continue
        y_m = trace_recs[i]["nodes"][0]["yNew"] * FT
        heads.append(y_m - MAXDEPTH - cell_of(vals))
    if not heads:
        raise NoNumber("no print instant in the last 300 s")
    target = (feed / K_ORIFICE) ** 2
    head_abs = abs(sum(heads) / len(heads) - target)
    min_h = min(min(vals) for _, _, vals in h_rasters)
    return dict(
        spill_rel=spill_rel,
        head_abs_m=head_abs,
        min_depth=min(min_h, min_y * FT),
        mean_spill=mean_spill,
        target_head=target,
    )


# ---------------------------------------------------------------------------
# running one combination
# ---------------------------------------------------------------------------

def keys_on(method):
    return (1, VOLUME_KEYS) if method == "SLOT" else (1,)


def run_one(exe, work, case, arm, method, sched_name, sched, rank, key, feed=None):
    tag = "%s_%s_%s_%s_np%d_k%d" % (case, arm, method, sched_name, rank, key)
    d = work / "runs" / tag
    if d.exists():
        shutil.rmtree(str(d))
    make_case.write_arm(d, case, arm, method)
    (d / "run.cfg").write_text(make_case.cfg_text(sched["time_step"], sched["print_interval"], key > 0,
                                                  fixed=sched["fixed"], courant=sched.get("courant"),
                                                  volume_keys=key == VOLUME_KEYS))
    (d / "build").mkdir()
    os.symlink(str(exe), str(d / "build" / "triton.exe"))
    cmd = make_launcher(rank) + ["./build/triton.exe", "run.cfg"]
    try:
        p = subprocess.run(cmd, cwd=str(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except OSError as e:
        shutil.rmtree(str(d), ignore_errors=True)
        raise NoNumber("could not launch: %r" % (e,))
    out = d / "output"
    try:
        if p.returncode != 0 or "Simulation ends" not in p.stdout:
            tail = "\n".join(p.stdout.splitlines()[-12:])
            raise NoNumber("exit %d without a completed simulation:\n%s" % (p.returncode, tail))
        sf_recs, _flags = read_exchange_sidefile(out / "swmm" / "hydraulics_exchange_replay.bin")
        names, trace_recs = read_trace(out)
        h_rasters = read_h_rasters(out)
        if len(sf_recs) not in (len(trace_recs), len(trace_recs) + 1):
            raise NoNumber("exchange side-file has %d records, node trace %d"
                           % (len(sf_recs), len(trace_recs)))
        if case == "still_water":
            m = measure_still(sf_recs, trace_recs, h_rasters)
        else:
            m = measure_feed(trace_recs, h_rasters, sched["print_interval"], feed)
    finally:
        if not os.environ.get("STILL_WATER_KEEP"):
            shutil.rmtree(str(d), ignore_errors=True)
    return m


# ---------------------------------------------------------------------------
# limits, the stored table and its gate
# ---------------------------------------------------------------------------

def read_limits():
    out = {}
    for ln in LIMITS.read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.split("\t")
        out[(f[0], f[1])] = float(f[2])
    return out


RESULT_COLS = ("case", "arm", "method", "schedule", "rank", "key", "max_abs_q_tail", "volume_mismatch",
               "spill_rel", "head_abs_m", "min_depth", "status", "finding")


def read_stored():
    out = {}
    if not RESULTS.exists():
        return out
    for ln in RESULTS.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("case\t"):
            continue
        f = ln.split("\t")
        if len(f) < len(RESULT_COLS):
            continue
        row = dict(zip(RESULT_COLS, f))
        out[(row["case"], row["arm"], row["method"], row["schedule"], row["rank"], int(row["key"]))] = row
    return out


def write_stored(rows):
    lines = ["# still-water and steady-feed results (DR-8, test_review_still_water.py)",
             "\t".join(RESULT_COLS)]
    for tag in sorted(rows):
        r = rows[tag]
        vals = []
        for c in RESULT_COLS:
            v = r[c]
            vals.append("%.6g" % v if isinstance(v, float) else str(v))
        lines.append("\t".join(vals))
    RESULTS.write_text("\n".join(lines) + "\n")


def status_of(case, m, limits):
    checks = {
        "still_water": ("max_abs_q_tail", "volume_mismatch", "min_depth"),
        "steady_feed": ("spill_rel", "head_abs_m", "min_depth"),
    }[case]
    within = True
    for name in checks:
        lim = limits[(case, name)]
        v = m[name]
        if not math.isfinite(v):
            within = False
        elif name == "min_depth":
            if v < -1e-12:
                within = False
        elif v > lim:
            within = False
    return ("within" if within else "outside"), ("no" if within else "yes")


def stored_gate_findings(stored, current):
    out = []
    for tag, old in stored.items():
        cur = current.get(tag)
        if old["status"] == "within" and cur and cur["status"] != "within":
            out.append("%s: stored within, now outside" % (tag,))
    return out


# ---------------------------------------------------------------------------
# controls: the measures and the gate must be able to fail
# ---------------------------------------------------------------------------

def controls():
    # The design's two target heads from q / K: 0.017 m at 0.1 m3/s and 0.149 m at 0.3 m3/s.
    h01 = (0.1 / K_ORIFICE) ** 2
    h03 = (0.3 / K_ORIFICE) ** 2
    assert abs(h01 - 0.017) < 0.001, h01
    assert abs(h03 - 0.149) < 0.001, h03
    lim = {("still_water", "max_abs_q_tail"): 0.002, ("still_water", "volume_mismatch"): 0.001,
           ("still_water", "min_depth"): 0.0, ("steady_feed", "spill_rel"): 0.01,
           ("steady_feed", "head_abs_m"): 0.005, ("steady_feed", "min_depth"): 0.0}
    good = dict(max_abs_q_tail=0.001, volume_mismatch=0.0005, min_depth=0.0)
    bad = dict(max_abs_q_tail=0.003, volume_mismatch=0.0005, min_depth=0.0)
    assert status_of("still_water", good, lim)[0] == "within"
    assert status_of("still_water", bad, lim)[0] == "outside"
    old = {("still_water", "one", "SLOT", "dt0.1", "1", 1): dict(status="within")}
    assert stored_gate_findings(old, {("still_water", "one", "SLOT", "dt0.1", "1", 1): dict(status="outside")})
    assert stored_gate_findings(old, {("still_water", "one", "SLOT", "dt0.1", "1", 1): dict(status="within")}) == []


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def combinations():
    """(case, arm, method, sched_name, sched, rank, key, feed) of every run."""
    out = []
    for arm in STILL_ARMS:
        for method in METHODS:
            for sname, sched in SCHEDULES:
                out.append(("still_water", arm, method, sname, sched, RANK_OFF, 0, None))
                for rank in RANKS_ON:
                    for key in keys_on(method):
                        out.append(("still_water", arm, method, sname, sched, rank, key, None))
    for arm, feed in FEED_ARMS:
        for method in METHODS:
            for sname, sched in SCHEDULES:
                out.append(("steady_feed", arm, method, sname, sched, RANK_OFF, 0, feed))
                for rank in RANKS_ON:
                    for key in keys_on(method):
                        out.append(("steady_feed", arm, method, sname, sched, rank, key, feed))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls-only", action="store_true", help="run only the self-checks, no build or run")
    args = ap.parse_args()
    controls()
    if args.controls_only:
        print("controls: PASS")
        return 0
    require_build_venue()
    work = Path(os.environ.get("STILL_WATER_WORK") or tempfile.mkdtemp(prefix="still_water_"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        exe = build_solver(work)
    except Refused as e:
        print("REFUSED:", e)
        return 2
    limits = read_limits()
    stored = read_stored()
    current = {}
    details = {}
    failures = []
    print("case\tarm\tmethod\tschedule\trank\tkey\tmax_abs_q_tail\tvolume_mismatch\tspill_rel\thead_abs_m\tmin_depth\tstatus\tfinding")
    for (case, arm, method, sname, sched, rank, key, feed) in combinations():
        try:
            m = run_one(exe, work, case, arm, method, sname, sched, rank, key, feed)
            status, finding = status_of(case, m, limits)
            tag = (case, arm, method, sname, str(rank), key)
            row = dict(case=case, arm=arm, method=method, schedule=sname, rank=str(rank), key=key,
                       max_abs_q_tail=m.get("max_abs_q_tail", "-"),
                       volume_mismatch=m.get("volume_mismatch", "-"),
                       spill_rel=m.get("spill_rel", "-"),
                       head_abs_m=m.get("head_abs_m", "-"),
                       min_depth=m["min_depth"], status=status, finding=finding)
            current[tag] = row
            details[tag] = m
            shown = []
            for col in ("max_abs_q_tail", "volume_mismatch", "spill_rel", "head_abs_m", "min_depth"):
                v = row[col]
                shown.append("%.6g" % v if isinstance(v, float) else str(v))
            print("%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\t%s" % (case, arm, method, sname, rank, key,
                                                          "\t".join(shown), status, finding))
            if status == "outside":
                print("FINDING: %s %s %s %s np%d key=%d misses a limit: %r"
                      % (case, arm, method, sname, rank, key, m))
            if key > 0 and status != "within":
                failures.append("key on arm %s %s %s %s np%d missed a limit: %r"
                                % (case, arm, method, sname, rank, m))
            if key == 0 and case == "still_water" and status == "within":
                failures.append("key off still water %s %s %s np%d came within the limits: the case does not "
                                "show the failure it exists for (%r)"
                                % (arm, method, sname, rank, m))
        except NoNumber as e:
            failures.append("%s %s %s %s np%d key=%d: %s" % (case, arm, method, sname, rank, key, e))
            print("%s\t%s\t%s\t%s\t%d\t%d\tnone\t-\t-\t-\t-\tFAIL\tno"
                  % (case, arm, method, sname, rank, key))
        except Exception as e:                      # any build/run error is a failure, not a crash
            failures.append("%s %s %s %s np%d key=%d: %r" % (case, arm, method, sname, rank, key, e))
            print("%s\t%s\t%s\t%s\t%d\t%d\tnone\t-\t-\t-\t-\tFAIL\tno"
                  % (case, arm, method, sname, rank, key))

    failures += stored_gate_findings(stored, current)
    if failures:
        for f in failures:
            print("FAIL: " + f)
        print("STILL WATER: FAIL")
        return 1
    if len(current) == len(combinations()):
        write_stored(current)
    print("STILL WATER: PASS (%d combinations; limits in %s)" % (len(current), LIMITS.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
