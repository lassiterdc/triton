#!/usr/bin/env python3
"""Comparator and checks of the diagnostics neutrality suite (test/diagnostics_neutrality_suite.sh).

Every subcommand prints what it measured and exits 0 on PASS, 1 on a finding, 2 on a usage or
input error, so the suite reads the verdict from the exit status itself, unpiped.

  compare          byte-compare two run output directories: the H, QX, QY and MH rasters of bin/, the
                   exchange side-file, the SWMM .out and the .rpt flow-routing continuity block; with
                   --captures also the named capture files. Exit 1 on any byte that differs.
  flip-byte        copy a run's output directory and flip one byte of one raster (case N8).
  captures-absent  no capture file exists in the output directory (every capture switched off).
  captures-check   every enabled capture file exists with 16 + records x record size bytes (or, for
                   the csv files, a header row and whole rows) and no other capture file exists.
  perf-nonzero     named performance.txt columns of one rank are above zero (SWMM_SOLVE, SWMM_LOG).
  capture-coverage which of the required coverage items a capture-on run exercised (extbc_m3,
                   swmm_exchange_m3, east and north edge flux, a non-converged T1a block, S(0)).
  perf-diff        per-rank differential of performance.txt: a capture-on run against the band of the
                   capture-off runs of the same configuration (Invariant B); the MPI column of a rank
                   additionally allows the DIAG gap to the busiest rank (erratum E-18).
  print-steps      N20 part 2: from dt_limiter.bin of a test_print_step_shared=1 run (--on) and of the run
                   with the switch off (--off), the step lengths at the end of each interval between print instants.
  spin-us          the busy-wait length (microseconds per step) whose total is a multiple of a band.
  first-balance    the first domain_balance.csv row's delta stored volume against S(t_end) - S(0)
                   computed from the t=0 and first-print H rasters (case N3).
  count-rows       the number of data rows of a capture csv file.
  end-drain        the T3 end-of-run arm: the exchange side-file's final cumulative dt equals the run
                   end time and SWMM stepped after the last print instant (case N12).
  steps-per-interval  TRITON steps (side-file records) per print interval of a run (case N12).
  coverage         the fixed case enters every capture branch (run-close condition R4).
  source-sites     N11: no capture call outside the T1 rows lies inside an #ifdef TRITON_SWMM region
                   or the global_num_of_swmm_links guard.
  make-n11-fixture write the N11 control: a copy of src/triton.h with the capture flush moved inside
                   the #ifdef TRITON_SWMM block (the iteration-6 position).
  substep-check    N16: a swmm_substep=1 run (side-file SWM3 with flags 1, swmm_step_diag.bin DSP2 with a
                   record of at least two sub-steps, SWMM's clock equal to each record's stamp, the .out
                   period count of the swmm_substep=0 run, an Average Time Step below the mean TRITON step).
  booking-check    N17: swmm_book_surface_flood=1 against 0 on one configuration (H, QX, QY, MH, the side-file,
                   the .out node and link series equal; the printed Continuity Error read from both and not compared; Flooding Loss equal
                   to the summed negative exchange x dt and to the coupled nodes' Node Flooding Summary total).
  driven-check     N18: a swmm_substep=1 run with driven outfalls (the SWMM-side volume through each driven
                   outfall's link, summed over the sub-steps of swmm_substep_diag.bin, equals the volume
                   outfall_stage.bin asks TRITON to exchange within a relative tolerance, the cap deficit reported;
                   the continuity error within max(floor, factor x the swmm_substep=0 run's); the per-sub-step
                   path-3 total equal to the swmm_step_diag.bin total, and to the node file's total).
  conservation-check N19: the continuity error of a swmm_substep=1 run within max(floor, factor x the
                   swmm_substep=0 run's) percent.
"""
import argparse
import glob
import math
import os
import re
import shutil
import struct
import sys

CAPTURE_FILES = [
    "swmm_step_diag.bin", "swmm_node_path3.bin", "swmm_node_path3_step.bin", "swmm_link_flow_diag.bin",
    "edge_flux.bin", "dt_limiter.bin", "wet_cells.csv", "domain_balance.csv",
    "swmm_node_diag.nodes", "swmm_link_flow_diag.links",
    "swmm_substep_diag.bin", "swmm_substep_node_p3.bin", "swmm_substep_node_p3.nodes",
]
# toggle group -> the files it writes (erratum E-11's recorded mapping, E-9 for the surface files)
GROUPS = {
    "t1": ["swmm_step_diag.bin", "swmm_node_path3.bin", "swmm_node_diag.nodes"],
    "t1c": ["swmm_node_path3_step.bin", "swmm_node_diag.nodes"],
    "t1d": ["swmm_link_flow_diag.bin", "swmm_link_flow_diag.links"],
    "t2": ["edge_flux.bin", "domain_balance.csv"],
    "t5": ["wet_cells.csv"],
    "t6": ["dt_limiter.bin"],
}
MAGIC = {
    "swmm_step_diag.bin": 0x44535031, "swmm_node_path3.bin": 0x44504E33, "swmm_node_path3_step.bin": 0x44505333,
    "swmm_link_flow_diag.bin": 0x444C4631, "edge_flux.bin": 0x44454631, "dt_limiter.bin": 0x44444C31,
}
WET_HEADER = "%print_id, simtime, rank, wet_mean, wet_at_print"
BAL_HEADER = ("%t_end, d_storage_m3, runoff_m3, inflow_m3, extbc_m3, clamp_m3, swmm_exchange_m3, edge_west_m3, "
              "edge_east_m3, edge_south_m3, edge_north_m3, residual_m3")
PERF_CATEGORIES = ["Compute", "MPI", "IO", "Resize", "SWMM", "SWMM_XFER", "SWMM_MPI", "SWMM_STEP", "SWMM_OTHER",
                   "SWMM_SOLVE", "SWMM_LOG", "Other"]
NOISY = ("IO", "MPI", "Other")
SIDE_FILE = os.path.join("swmm", "hydraulics_exchange_replay.bin")
SWMM_OUT = os.path.join("swmm", "hydraulics.out")
SWMM_RPT = os.path.join("swmm", "hydraulics.rpt")


def rd(path):
    with open(path, "rb") as f:
        return f.read()


def say(msg):
    print(msg)
    sys.stdout.flush()


# ---------------------------------------------------------------- compare

def rpt_section(path, header):
    """Lines of the .rpt section whose header line starts with `header`, up to the next banner."""
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith(header):
            out, j = [], i + 2
            while j < len(lines) and not lines[j].strip().startswith("*****"):
                out.append(lines[j])
                j += 1
            return out
    return None


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


def cmd_compare(a):
    """Hydraulic outputs byte for byte; exit 1 on any difference or on a vacuous comparison."""
    fails, compared = [], []

    def one(label, pa, pb):
        if not os.path.exists(pa) or not os.path.exists(pb):
            fails.append("%s: missing (%s %s, %s %s)" % (label, pa, os.path.exists(pa), pb, os.path.exists(pb)))
            return
        ba, bb = rd(pa), rd(pb)
        compared.append((label, len(ba)))
        if ba != bb:
            fails.append("%s: differs (first differing byte %d; sizes %d and %d)" % (label, first_diff(ba, bb), len(ba), len(bb)))

    da, db = os.path.join(a.a, a.raster_dir), os.path.join(a.b, a.raster_dir)
    names_a = sorted(n for n in os.listdir(da)) if os.path.isdir(da) else []
    names_b = sorted(n for n in os.listdir(db)) if os.path.isdir(db) else []
    wanted = re.compile(r"^(H|QX|QY|MH)_")
    ra = [n for n in names_a if wanted.match(n)]
    rb = [n for n in names_b if wanted.match(n)]
    if not ra:
        fails.append("no H/QX/QY/MH raster in %s (a vacuous comparison)" % da)
    if ra != rb:
        fails.append("raster file sets differ: only in a %s, only in b %s" % (sorted(set(ra) - set(rb))[:5], sorted(set(rb) - set(ra))[:5]))
    for n in ra:
        if n in rb:
            one(a.raster_dir + "/" + n, os.path.join(da, n), os.path.join(db, n))
    if not a.no_swmm:
        one(SIDE_FILE, os.path.join(a.a, SIDE_FILE), os.path.join(a.b, SIDE_FILE))
        one(SWMM_OUT, os.path.join(a.a, SWMM_OUT), os.path.join(a.b, SWMM_OUT))
        sa = rpt_section(os.path.join(a.a, SWMM_RPT), "Flow Routing Continuity") if os.path.exists(os.path.join(a.a, SWMM_RPT)) else None
        sb = rpt_section(os.path.join(a.b, SWMM_RPT), "Flow Routing Continuity") if os.path.exists(os.path.join(a.b, SWMM_RPT)) else None
        if sa is None or sb is None:
            fails.append(".rpt Flow Routing Continuity block missing (a %s, b %s)" % (sa is not None, sb is not None))
        else:
            compared.append((".rpt Flow Routing Continuity (%d lines)" % len(sa), len("\n".join(sa))))
            if sa != sb:
                fails.append(".rpt Flow Routing Continuity block differs")
    for n in (a.captures.split(",") if a.captures else []):
        n = n.strip()
        if not n:
            continue
        one("capture " + n, os.path.join(a.a, n), os.path.join(a.b, n))
        if os.path.exists(os.path.join(a.a, n)) and os.path.getsize(os.path.join(a.a, n)) == 0:
            fails.append("capture %s is empty (a vacuous comparison)" % n)
    say("compare a=%s b=%s: %d item(s) compared, %d byte(s) read" % (a.a, a.b, len(compared), sum(c[1] for c in compared)))
    for label, size in compared:
        say("  compared %s (%d bytes)" % (label, size))
    for f in fails:
        say("  DIFFERENCE: " + f)
    say("RESULT %s compare" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


def cmd_flip_byte(a):
    if os.path.exists(a.dst):
        shutil.rmtree(a.dst)
    shutil.copytree(a.src, a.dst, symlinks=True)
    cands = sorted(glob.glob(os.path.join(a.dst, "bin", "H_*")))
    if not cands:
        say("no H raster to flip in %s" % a.dst)
        return 2
    p = cands[-1]
    b = bytearray(rd(p))
    k = len(b) // 2
    old = b[k]
    b[k] ^= 0x01
    with open(p, "wb") as f:
        f.write(bytes(b))
    say("flipped bit 0 of byte %d of %s (0x%02x -> 0x%02x)" % (k, p, old, b[k]))
    return 0


# ---------------------------------------------------------------- captures

def read_header(path):
    b = rd(path)
    if len(b) < 16:
        return None, b
    return struct.unpack_from("<4i", b, 0), b


def walk_t1a(b):
    """Records of swmm_step_diag.bin; returns (n_records, ends_at_eof, stamps)."""
    off, n, stamps = 16, 0, []
    while off + 48 <= len(b):
        t, dt, trials, nnc = struct.unpack_from("<ddii", b, off)
        if nnc < 0 or off + 48 + 4 * nnc > len(b):
            return n, False, stamps
        stamps.append(t)
        off += 48 + 4 * nnc
        n += 1
    return n, off == len(b), stamps


def read_lines(path):
    with open(path) as f:
        return [l for l in f.read().split("\n") if l != ""]


def csv_rows(path):
    return [l for l in read_lines(path) if not l.startswith("%")]


def cmd_captures_absent(a):
    present = [n for n in CAPTURE_FILES if os.path.exists(os.path.join(a.out, n))]
    for n in present:
        say("  capture file present with every capture off: %s" % n)
    say("checked %d capture file name(s) in %s: %d present" % (len(CAPTURE_FILES), a.out, len(present)))
    say("RESULT %s captures-absent" % ("FAIL" if present else "PASS"))
    return 1 if present else 0


def cmd_captures_check(a):
    enabled = [g.strip() for g in a.enabled.split(",") if g.strip()]
    if enabled == ["all"]:
        enabled = ["t1", "t1c", "t1d", "t2", "t5", "t6"]
    expect = set()
    for g in enabled:
        if g not in GROUPS:
            say("unknown capture group %r" % g)
            return 2
        expect.update(GROUPS[g])
    fails, counts = [], {}
    for n in CAPTURE_FILES:
        p = os.path.join(a.out, n)
        if n not in expect:
            if os.path.exists(p):
                fails.append("%s exists but its toggle is off" % n)
            continue
        if not os.path.exists(p):
            fails.append("%s is missing" % n)
    nodes = read_lines(os.path.join(a.out, "swmm_node_diag.nodes")) if os.path.exists(os.path.join(a.out, "swmm_node_diag.nodes")) else None
    links = read_lines(os.path.join(a.out, "swmm_link_flow_diag.links")) if os.path.exists(os.path.join(a.out, "swmm_link_flow_diag.links")) else None
    for n in sorted(expect):
        p = os.path.join(a.out, n)
        if not os.path.exists(p):
            continue
        size = os.path.getsize(p)
        if n in MAGIC:
            h, b = read_header(p)
            if h is None:
                fails.append("%s shorter than its 16-byte header (%d bytes)" % (n, size))
                continue
            if h[0] != MAGIC[n] or h[1] != 1 or h[2] != 8:
                fails.append("%s header {magic %#x, version %d, width %d} is not {%#x, 1, 8}" % (n, h[0], h[1], h[2], MAGIC[n]))
            if n == "swmm_step_diag.bin":
                recs, ok, _ = walk_t1a(b)
                counts[n] = recs
                if not ok:
                    fails.append("%s: the record walk does not end at the end of the file (%d bytes)" % (n, size))
                if h[3] != 0:
                    fails.append("%s n_items %d is not 0" % (n, h[3]))
            else:
                rs = {"swmm_node_path3.bin": lambda: 8 + 20 * len(nodes), "swmm_node_path3_step.bin": lambda: 16 + 8 * len(nodes),
                      "swmm_link_flow_diag.bin": lambda: 8 + 8 * len(links), "edge_flux.bin": lambda: 40, "dt_limiter.bin": lambda: 48}[n]
                if n.startswith("swmm_node") and nodes is None or n == "swmm_link_flow_diag.bin" and links is None:
                    fails.append("%s: its sidecar is missing" % n)
                    continue
                size_rec = rs()
                recs = (size - 16) // size_rec
                counts[n] = recs
                if (size - 16) % size_rec != 0 or size != 16 + recs * size_rec:
                    fails.append("%s: %d bytes is not 16 + records x %d" % (n, size, size_rec))
                want_items = {"swmm_node_path3.bin": len(nodes or []), "swmm_node_path3_step.bin": len(nodes or []),
                              "swmm_link_flow_diag.bin": len(links or []), "edge_flux.bin": 4, "dt_limiter.bin": 0}[n]
                if h[3] != want_items:
                    fails.append("%s n_items %d is not %d" % (n, h[3], want_items))
        elif n == "wet_cells.csv":
            lines = read_lines(p)
            counts[n] = len(csv_rows(p))
            if not lines or lines[0] != WET_HEADER:
                fails.append("wet_cells.csv header is %r" % (lines[0] if lines else None))
            if a.ranks and counts[n] % a.ranks != 0:
                fails.append("wet_cells.csv has %d rows, not a whole number of %d-rank intervals" % (counts[n], a.ranks))
            if counts[n] == 0:
                fails.append("wet_cells.csv has no data row")
        elif n == "domain_balance.csv":
            lines = read_lines(p)
            counts[n] = len(csv_rows(p))
            if not lines or lines[0] != BAL_HEADER:
                fails.append("domain_balance.csv header is %r" % (lines[0] if lines else None))
            if counts[n] == 0:
                fails.append("domain_balance.csv has no data row")
            if any(len(r.split(",")) != 12 for r in csv_rows(p)):
                fails.append("domain_balance.csv has a row of other than 12 fields")
    if "swmm_step_diag.bin" in counts and "swmm_node_path3_step.bin" in counts and counts["swmm_step_diag.bin"] != counts["swmm_node_path3_step.bin"]:
        fails.append("T1a has %d records, T1c %d" % (counts["swmm_step_diag.bin"], counts["swmm_node_path3_step.bin"]))
    if "swmm_step_diag.bin" in counts and "swmm_link_flow_diag.bin" in counts and counts["swmm_step_diag.bin"] != counts["swmm_link_flow_diag.bin"]:
        fails.append("T1a has %d records, T1d %d" % (counts["swmm_step_diag.bin"], counts["swmm_link_flow_diag.bin"]))
    sf = os.path.join(a.out, SIDE_FILE)
    if "swmm_step_diag.bin" in counts and os.path.exists(sf) and not a.no_side_file_count:
        nrec = side_file_records(sf)[0]
        say("  T1a records %d against exchange side-file records %d" % (counts["swmm_step_diag.bin"], nrec))
        if nrec != counts["swmm_step_diag.bin"]:
            fails.append("T1a has %d records, the exchange side-file %d (a writer that ignores stepped_this_step)" % (counts["swmm_step_diag.bin"], nrec))
    if "edge_flux.bin" in counts and "dt_limiter.bin" in counts:
        if a.fixed_dt:
            if counts["dt_limiter.bin"] != 0:
                fails.append("fixed time increment: dt_limiter.bin holds %d records, not 0" % counts["dt_limiter.bin"])
            if os.path.exists(os.path.join(a.out, "dt_limiter.bin")) and os.path.getsize(os.path.join(a.out, "dt_limiter.bin")) != 16:
                fails.append("fixed time increment: dt_limiter.bin is not the 16-byte header alone")
        elif counts["edge_flux.bin"] != counts["dt_limiter.bin"]:
            fails.append("edge_flux.bin has %d records, dt_limiter.bin %d" % (counts["edge_flux.bin"], counts["dt_limiter.bin"]))
    if "edge_flux.bin" in counts and counts["edge_flux.bin"] == 0:
        fails.append("edge_flux.bin holds no record")
    if "dt_limiter.bin" in counts and not a.fixed_dt and counts["dt_limiter.bin"] == 0:
        fails.append("dt_limiter.bin holds no record")
    if a.end_time is not None and "edge_flux.bin" in counts and counts["edge_flux.bin"] > 0:
        b = rd(os.path.join(a.out, "edge_flux.bin"))
        last = struct.unpack_from("<d", b, 16 + (counts["edge_flux.bin"] - 1) * 40)[0]
        say("  edge_flux.bin last stamp %r against run end %r" % (last, a.end_time))
        if abs(last - a.end_time) > 1e-6:
            fails.append("edge_flux.bin last stamp %r is not the run end %r" % (last, a.end_time))
    for n in sorted(expect):
        p = os.path.join(a.out, n)
        say("  %s: %s bytes, %s records" % (n, os.path.getsize(p) if os.path.exists(p) else "missing", counts.get(n, "-")))
    for f in fails:
        say("  FINDING: " + f)
    say("RESULT %s captures-check enabled=%s" % ("FAIL" if fails else "PASS", ",".join(enabled)))
    return 1 if fails else 0


# ---------------------------------------------------------------- performance

def read_perf(out):
    p = os.path.join(out, "performance.txt")
    lines = [l for l in rd(p).decode().splitlines() if l.strip()]
    hdr = [h for h in re.split(r"[,\s]+", lines[0].lstrip("%")) if h]
    rows = {}
    for ln in lines[1:]:
        row = [x for x in re.split(r"[,\s]+", ln) if x]
        if len(row) == len(hdr) and row[0].isdigit():   # the "Average" row is not a rank
            rows[int(row[0])] = dict(zip(hdr, [float(x) for x in row]))
    return rows


def parse_ranks(spec, available):
    if spec in (None, "", "all"):
        return sorted(available)
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return [r for r in out if r in available]


def band_for(off_rows, rank, col, floor, rel=0.0):
    """The band of a category on a rank: the larger of the capture-off runs' spread, an absolute floor
    (the printed precision and clock noise of a short run) and a fraction of the capture-off mean."""
    vals = [o[rank][col] for o in off_rows]
    spread = max(vals) - min(vals)
    mean = sum(vals) / len(vals)
    return max(spread, floor, rel * abs(mean)), mean, spread


def cmd_perf_diff(a):
    on = read_perf(a.on)
    offs = [read_perf(o) for o in a.off]
    if len(offs) < 2:
        say("--off needs two capture-off runs (their spread is the band)")
        return 2
    cols = [c for c in (a.cols.split(",") if a.cols else PERF_CATEGORIES)]
    ranks = parse_ranks(a.ranks, set(on) & set.intersection(*[set(o) for o in offs]))
    if not ranks:
        say("no rank in common between the runs")
        return 2
    fails = []
    for r in ranks:
        for c in cols:
            if c not in on[r]:
                fails.append("rank %d has no column %s" % (r, c))
                continue
            rel = a.rel_floor_noisy if c in NOISY else a.rel_floor
            band, mean, spread = band_for(offs, r, c, a.abs_floor, rel)
            delta = on[r][c] - mean
            # Per-rank restatement of Invariant B (erratum E-18): the MPI column of a rank may rise by
            # the DIAG that the busiest rank spends beyond this rank's own; the reading that a rank with
            # less DIAG waits in MPI for a rank with more is an INFERENCE (below). The allowance is zero on the
            # busiest rank and for every other column, and it only widens the upper side.
            # INFERENCE, not a finding: on the A100 np2 runs the rank 1 MPI shift (+0.376 s with
            # gpu_direct_flag 0, +0.391 s with 1; six of six capture-on runs) is about the DIAG gap
            # (gd0: rank 0 DIAG 1.454 s, rank 1 DIAG 1.122 s, gap 0.33 s; gd1: 1.467 s and 1.128 s,
            # gap 0.34 s). No run varied the capture set to test it. Measured residual: in the 12 per-run
            # A100 np2 comparisons of that round the rank 1 MPI delta exceeds the DIAG gap by +0.0265 to
            # +0.0839 s in 12 of 12 runs (gap 0.324 to 0.356 s), so the gap accounts for 81 to 93 percent
            # of the shift and the rest sits inside the band.
            allow = 0.0
            if c == "MPI":
                diags = [on[k]["DIAG"] for k in on if "DIAG" in on[k]]
                if diags and "DIAG" in on[r]:
                    allow = max(diags) - on[r]["DIAG"]
            out = delta > band + allow or delta < -band
            tag = "OUT" if out else "in"
            extra = "  (allowance %g: DIAG gap)" % allow if allow > 0.0 else ""
            say("  rank %d %-10s on %-9g off mean %-9g spread %-9g band %-9g delta %+9g %s%s" % (r, c, on[r][c], mean, spread, band, delta, tag, extra))
            if out:
                fails.append("rank %d %s leaves the capture-off band (delta %+g, band %g, DIAG-gap allowance %g)" % (r, c, delta, band, allow))
    if a.diag_positive:
        dr = parse_ranks(a.diag_positive, set(on))
        for r in dr:
            say("  rank %d DIAG %g (must be > 0)" % (r, on[r].get("DIAG", 0.0)))
            if not on[r].get("DIAG", 0.0) > 0.0:
                fails.append("rank %d DIAG is %g, not above 0 (the capture bracket never ran)" % (r, on[r].get("DIAG", 0.0)))
    for f in fails:
        say("  FINDING: " + f)
    say("RESULT %s perf-diff on=%s cols=%s ranks=%s" % ("FAIL" if fails else "PASS", a.on, ",".join(cols), ",".join(map(str, ranks))))
    return 1 if fails else 0


SIDE_MAGIC_V3 = 0x53574D33
DSP2_MAGIC = 0x44535032
DSP2_FIXED = 64


def side_file_header(b):
    """(magic, num_nodes, width, coupling_flags, header_bytes) of an exchange side-file; a V2 header reads as flags 0."""
    magic, nn, w = struct.unpack_from("<3i", b, 0)
    if magic == SIDE_MAGIC_V3:
        return magic, nn, w, struct.unpack_from("<i", b, 12)[0], 16
    return magic, nn, w, 0, 12


def side_file_records(path):
    b = rd(path)
    magic, nn, w, flags, hb = side_file_header(b)
    rs = w * (1 + nn)
    return (len(b) - hb) // rs, nn, w


def side_file_dts(path):
    b = rd(path)
    magic, nn, w, flags, hb = side_file_header(b)
    if w not in (4, 8):
        raise SystemExit("side-file value width %d is neither 4 nor 8" % w)
    rs = w * (1 + nn)
    fmt = "<d" if w == 8 else "<f"
    return [struct.unpack_from(fmt, b, hb + k * rs)[0] for k in range((len(b) - hb) // rs)]


def walk_dsp2(b):
    """Records of a DSP2 swmm_step_diag.bin as dicts; returns (records, ends_at_eof)."""
    off, recs = 16, []
    while off + DSP2_FIXED <= len(b):
        t, dt, trials, nnc, p3p, p3n, lv, nsub, nncsub, clock = struct.unpack_from("<ddiidddiid", b, off)
        if nnc < 0 or off + DSP2_FIXED + 4 * nnc > len(b):
            return recs, False
        recs.append({"t": t, "dt": dt, "trials": trials, "nnc": nnc, "nsub": nsub, "nncsub": nncsub, "clock": clock})
        off += DSP2_FIXED + 4 * nnc
    return recs, off == len(b)


def out_periods(path):
    """Number of reporting periods in a SWMM .out file: the fourth of the six int32 of its epilogue."""
    b = rd(path)
    return struct.unpack_from("<i", b, len(b) - 12)[0]


def rpt_average_step(path):
    with open(path, errors="replace") as f:
        m = re.search(r"Average Time Step\s*:\s*([0-9.eE+-]+)\s*sec", f.read())
    return float(m.group(1)) if m else None


def cmd_substep_check(a):
    """N16: every assertion of the sub-stepping run; exit 1 on any finding."""
    fails = []
    sf = os.path.join(a.out, SIDE_FILE)
    sb = rd(sf)
    magic, nn, w, flags, hb = side_file_header(sb)
    say("side-file header: magic 0x%08x, flags %d, header bytes %d" % (magic & 0xffffffff, flags, hb))
    if magic != SIDE_MAGIC_V3 or flags != 1:
        fails.append("side-file header is not SWM3 with flags 1 (magic 0x%08x, flags %d)" % (magic & 0xffffffff, flags))

    dp = os.path.join(a.out, "swmm_step_diag.bin")
    db = rd(dp)
    hdr = struct.unpack_from("<4i", db, 0)
    if hdr[0] != DSP2_MAGIC:
        fails.append("swmm_step_diag.bin magic is 0x%08x, not DSP2 0x%08x" % (hdr[0] & 0xffffffff, DSP2_MAGIC))
        recs = []
    else:
        recs, whole = walk_dsp2(db)
        if not whole or not recs:
            fails.append("swmm_step_diag.bin is not a whole number of DSP2 records (%d read)" % len(recs))
    if recs:
        top = max(r["nsub"] for r in recs)
        gaps = [abs(r["clock"] - r["t"]) for r in recs]
        say("DSP2: %d records, largest n_substeps %d, largest |swmm_clock_s - simtime| %.3e s" % (len(recs), top, max(gaps)))
        if top < a.min_substeps:
            fails.append("largest n_substeps is %d, below %d: the option did not sub-step" % (top, a.min_substeps))
        late = [i for i, g in enumerate(gaps) if g > a.clock_tol]
        if late:
            r = recs[late[0]]
            fails.append("%d record(s) end SWMM's clock away from the TRITON step: first is record %d, stamp %.9g, clock %.9g"
                         % (len(late), late[0], r["t"], r["clock"]))

    pa, pb = out_periods(os.path.join(a.out, SWMM_OUT)), out_periods(os.path.join(a.off, SWMM_OUT))
    say(".out reporting periods: sub-stepping %d, single step %d" % (pa, pb))
    if pa != pb or pa <= 0:
        fails.append(".out reporting periods differ (%d against %d)" % (pa, pb))

    avg = rpt_average_step(os.path.join(a.out, SWMM_RPT))
    dts = side_file_dts(sf)
    mean_dt = sum(dts) / len(dts) if dts else None
    say("report Average Time Step %s sec, mean TRITON step %s sec over %d side-file record(s)" % (avg, mean_dt, len(dts)))
    if avg is None or mean_dt is None:
        fails.append("no Average Time Step in the .rpt or no side-file record")
    elif not avg < mean_dt:
        fails.append("Average Time Step %.2f is not below the mean TRITON step %.6g" % (avg, mean_dt))
    for f in fails:
        say("  FINDING: " + f)
    say("RESULT %s substep-check" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


def out_blocks(path):
    """(date, node block, link block) of every reporting period of a SWMM .out file, as raw bytes.

    The layout is the prolog counts, then per period an 8-byte date, the subcatchment block, the node
    block (6 + pollutants floats per node), the link block (5 + pollutants floats per link) and the 15
    system floats; the epilogue is six int32 whose fourth is the period count. A file whose size does
    not equal that layout raises ValueError, so a misread layout cannot give a vacuous comparison."""
    b = rd(path)
    magic, ver, units, nsub, nn, nl, npol = struct.unpack_from("<7i", b, 0)
    idpos, inpos, outpos, nper, err, magic2 = struct.unpack_from("<6i", b, len(b) - 24)
    vs, vn, vl = 8 + npol, 6 + npol, 5 + npol
    per = 8 + 4 * (nsub * vs + nn * vn + nl * vl + 15)
    if outpos + per * nper != len(b) - 24 or nper <= 0 or nn <= 0 or nl <= 0:
        raise ValueError("%s: size %d does not fit %d period(s) of %d bytes from byte %d (nodes %d, links %d)"
                         % (path, len(b), nper, per, outpos, nn, nl))
    out = []
    for k in range(nper):
        o = outpos + k * per
        d = b[o:o + 8]
        o += 8 + 4 * nsub * vs
        nb = b[o:o + 4 * nn * vn]
        o += 4 * nn * vn
        lb = b[o:o + 4 * nl * vl]
        out.append((d, nb, lb))
    return out


def rpt_number(lines, label, col=0):
    """The col-th number after the dotted leader of the report line that starts with `label`; None if absent."""
    for line in lines:
        if line.strip().startswith(label):
            nums = re.findall(r"(?<![\w.])-?\d+\.\d+|(?<![\w.])-?\d+(?![\w.])", line.split("..")[-1])
            if len(nums) > col:
                return float(nums[col]), nums[col]
    return None


def rpt_node_flooding(path):
    """{node: total flood volume (10^6 ltr)} of the Node Flooding Summary; {} when no node floods."""
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("Node Flooding Summary"):
            start = i
            break
    if start is None:
        return {}
    row = re.compile(r"^\s*(\S+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d\d:\d\d)\s+([\d.]+)\s+([\d.]+)\s*$")
    vols = {}
    for line in lines[start + 1:]:
        m = row.match(line)
        if m:
            vols[m.group(1)] = float(m.group(6))
        elif vols and not line.strip():
            break
        elif line.strip().startswith("*****") and vols:
            break
    return vols


def cmd_booking_check(a):
    """N17: swmm_book_surface_flood=1 against 0 on one configuration; exit 1 on any finding.

    Neutrality: H, QX, QY, MH, the exchange side-file and the node and link series of the .out are
    byte-identical. The printed flow-routing Continuity Error (%) moves by design (ruling G13 Q1): it is read from both .rpt files and printed, and a finding only if either is missing or unparseable. Booking: Flooding Loss
    (10^6 ltr, three decimals, so one cubic metre) equals the sum over the side-file of the negative
    exchange times dt, and equals the sum of the Node Flooding Summary volumes of the coupled nodes,
    each at printed precision; the pair must show a Flooding Loss of at least --min-volume, and the
    swmm_book_surface_flood=0 run must show none of the exchange in it."""
    fails = []

    class Ns(object):
        pass
    ns = Ns()
    ns.a, ns.b, ns.captures, ns.no_swmm, ns.raster_dir = a.off, a.on, "", True, "bin"
    if cmd_compare(ns) != 0:
        fails.append("H, QX, QY or MH differs between the two runs")

    sa, sb = rd(os.path.join(a.off, SIDE_FILE)), rd(os.path.join(a.on, SIDE_FILE))
    say("side-file: %d and %d bytes" % (len(sa), len(sb)))
    if sa != sb or not sa:
        fails.append("the exchange side-files differ (or are empty)")

    oa, ob = out_blocks(os.path.join(a.off, SWMM_OUT)), out_blocks(os.path.join(a.on, SWMM_OUT))
    say(".out: %d and %d reporting period(s) of node and link results" % (len(oa), len(ob)))
    if len(oa) != len(ob):
        fails.append(".out reporting-period counts differ (%d and %d)" % (len(oa), len(ob)))
    else:
        bad = [k for k in range(len(oa)) if oa[k] != ob[k]]
        if bad:
            fails.append(".out date, node or link series differ (first at period %d of %d)" % (bad[0], len(oa)))

    ra = rpt_section(os.path.join(a.off, SWMM_RPT), "Flow Routing Continuity")
    rb = rpt_section(os.path.join(a.on, SWMM_RPT), "Flow Routing Continuity")
    if ra is None or rb is None:
        fails.append("Flow Routing Continuity block missing from a report")
        for f in fails:
            say("  FINDING: " + f)
        say("RESULT FAIL booking-check")
        return 1
    ca, cb = rpt_number(ra, "Continuity Error"), rpt_number(rb, "Continuity Error")
    say("Continuity Error (%%): off %s, on %s" % (ca and ca[1], cb and cb[1]))
    if ca is None or cb is None:
        fails.append("printed Continuity Error (%%) is missing or unparseable (off %s, on %s)" % (ca and ca[1], cb and cb[1]))

    # the exchange volume the side-file holds, in 10^6 ltr: the engine takes the exchange in cfs
    b = sb
    magic, nn, w, flags, hb = side_file_header(b)
    if w not in (4, 8):
        raise ValueError("side-file value width %d is neither 4 nor 8" % w)
    rs, fmt = w * (1 + nn), ("<d" if w == 8 else "<f")
    vol_ft3 = 0.0
    for k in range((len(b) - hb) // rs):
        o = hb + k * rs
        dt = struct.unpack_from(fmt, b, o)[0]
        for q in struct.unpack_from("<%d%s" % (nn, fmt[1]), b, o + w):
            if q < 0.0:
                vol_ft3 += -q * dt
    ml = vol_ft3 * 0.028316846592 / 1000.0
    fl_on, fl_off = rpt_number(rb, "Flooding Loss", 1), rpt_number(ra, "Flooding Loss", 1)
    say("Flooding Loss (10^6 ltr): off %s, on %s; summed negative exchange x dt %.6f" % (fl_off and fl_off[1], fl_on and fl_on[1], ml))
    if fl_on is None or fl_off is None:
        fails.append("no Flooding Loss line in a report")
    else:
        if ml < a.min_volume:
            fails.append("the side-file holds only %.6f (10^6 ltr) sent to the surface, below %g: the pair cannot test the booking"
                         % (ml, a.min_volume))
        if abs(fl_on[0] - ml) > 0.0005 + 1e-9:
            fails.append("Flooding Loss %.3f does not equal the summed negative exchange %.6f at printed precision" % (fl_on[0], ml))
        if fl_off[0] > fl_on[0] - 0.5 * ml:
            fails.append("Flooding Loss with booking off (%.3f) already holds the exchange (on: %.3f)" % (fl_off[0], fl_on[0]))
        vols = rpt_node_flooding(os.path.join(a.on, SWMM_RPT))
        names = [n.strip() for n in a.nodes.split(",") if n.strip()]
        tot = sum(vols.get(n, 0.0) for n in names)
        say("Node Flooding Summary volumes of the coupled nodes %s: %s, total %.3f" % (names, [vols.get(n) for n in names], tot))
        if abs(tot - fl_on[0]) > 0.0005 * (len(names) + 1) + 1e-9:
            fails.append("Flooding Loss %.3f does not equal the Node Flooding Summary total %.3f of the coupled nodes at printed precision"
                         % (fl_on[0], tot))
    for f in fails:
        say("  FINDING: " + f)
    say("RESULT %s booking-check" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


OUTFALL_STAGE_MAGIC = 0x444F5331
SUBSTEP_DIAG_MAGIC = 0x44535331
SUBSTEP_NODE_MAGIC = 0x44534E31


def read_name_list(path):
    with open(path) as f:
        return [l.strip() for l in f.read().split("\n") if l.strip()]


def read_outfall_stage(out):
    """(names, records) of outfall_stage.bin: per SWMM step {t, dt, q_out (m3/s, + to the open water), q_back_applied (m3/s)}."""
    b = rd(os.path.join(out, "outfall_stage.bin"))
    magic, ver, width, n = struct.unpack_from("<4i", b, 0)
    if magic != OUTFALL_STAGE_MAGIC or ver != 1 or width != 8:
        raise ValueError("outfall_stage.bin header {%#x, %d, %d} is not {%#x, 1, 8}" % (magic & 0xffffffff, ver, width, OUTFALL_STAGE_MAGIC))
    rec = 8 * (2 + 3 * n)
    if (len(b) - 16) % rec != 0:
        raise ValueError("outfall_stage.bin: %d bytes is not 16 + records x %d" % (len(b), rec))
    names = read_name_list(os.path.join(out, "outfall_stage.nodes"))
    if len(names) != n:
        raise ValueError("outfall_stage.nodes names %d outfalls, the header says %d" % (len(names), n))
    recs = []
    for k in range((len(b) - 16) // rec):
        v = struct.unpack_from("<%dd" % (2 + 3 * n), b, 16 + k * rec)
        recs.append({"t": v[0], "dt": v[1], "q_out": v[2 + n:2 + 2 * n], "q_back": v[2 + 2 * n:2 + 3 * n]})
    return names, recs


def read_substep_diag(out):
    """(n_driven, records) of swmm_substep_diag.bin; records carry the volume through each driven outfall's link (m3, + into the outfall)."""
    b = rd(os.path.join(out, "swmm_substep_diag.bin"))
    magic, ver, width, n = struct.unpack_from("<4i", b, 0)
    if magic != SUBSTEP_DIAG_MAGIC or ver != 1 or width != 8:
        raise ValueError("swmm_substep_diag.bin header {%#x, %d, %d} is not {%#x, 1, 8}" % (magic & 0xffffffff, ver, width, SUBSTEP_DIAG_MAGIC))
    rec = 48 + 8 * n
    if (len(b) - 16) % rec != 0:
        raise ValueError("swmm_substep_diag.bin: %d bytes is not 16 + records x %d" % (len(b), rec))
    recs = []
    for k in range((len(b) - 16) // rec):
        o = 16 + k * rec
        clock, h, trials, nnc, p3p, p3n, nsur, nclamp = struct.unpack_from("<ddiiddii", b, o)
        vol = struct.unpack_from("<%dd" % n, b, o + 48) if n else ()
        recs.append({"clock": clock, "h": h, "trials": trials, "nnc": nnc, "p3p": p3p, "p3n": p3n,
                     "nsur": nsur, "nclamp": nclamp, "vol": vol})
    return n, recs


def read_substep_node_total(out):
    """(node count, records, sum of every cell) of swmm_substep_node_p3.bin; the cells are 3 per listed node."""
    b = rd(os.path.join(out, "swmm_substep_node_p3.bin"))
    magic, ver, width, n = struct.unpack_from("<4i", b, 0)
    if magic != SUBSTEP_NODE_MAGIC or ver != 1 or width != 8:
        raise ValueError("swmm_substep_node_p3.bin header {%#x, %d, %d} is not {%#x, 1, 8}" % (magic & 0xffffffff, ver, width, SUBSTEP_NODE_MAGIC))
    rec = 8 + 24 * n
    if (len(b) - 16) % rec != 0:
        raise ValueError("swmm_substep_node_p3.bin: %d bytes is not 16 + records x %d" % (len(b), rec))
    names = read_name_list(os.path.join(out, "swmm_substep_node_p3.nodes"))
    if len(names) != n:
        raise ValueError("swmm_substep_node_p3.nodes names %d nodes, the header says %d" % (len(names), n))
    total, nrec = 0.0, (len(b) - 16) // rec
    for k in range(nrec):
        total += sum(struct.unpack_from("<%dd" % (3 * n), b, 16 + k * rec + 8))
    return n, nrec, total


def step_diag_net_p3(out):
    """(records, net path-3 volume, gross) of a DSP2 swmm_step_diag.bin: net = sum of p3_pos + p3_neg over its records (ft3)."""
    b = rd(os.path.join(out, "swmm_step_diag.bin"))
    if struct.unpack_from("<i", b, 0)[0] != DSP2_MAGIC:
        raise ValueError("swmm_step_diag.bin is not DSP2")
    off, n, net, gross = 16, 0, 0.0, 0.0
    while off + DSP2_FIXED <= len(b):
        t, dt, trials, nnc, p3p, p3n = struct.unpack_from("<ddiidd", b, off)
        if nnc < 0 or off + DSP2_FIXED + 4 * nnc > len(b):
            raise ValueError("swmm_step_diag.bin ends in a partial record")
        net += p3p + p3n
        gross += abs(p3p) + abs(p3n)
        off += DSP2_FIXED + 4 * nnc
        n += 1
    return n, net, gross


def continuity_error(out):
    """(value, printed text) of the .rpt Flow Routing Continuity error (%); None when absent."""
    sec = rpt_section(os.path.join(out, SWMM_RPT), "Flow Routing Continuity")
    return rpt_number(sec, "Continuity Error") if sec is not None else None


def conservation_findings(on_dir, off_dir, floor, factor):
    """Findings and the (on, off) errors of the conservation bound |err_on| <= max(floor, factor x |err_off|)."""
    fails = []
    con, coff = continuity_error(on_dir), continuity_error(off_dir)
    say("Continuity Error (%%): swmm_substep=1 %s, swmm_substep=0 %s" % (con and con[1], coff and coff[1]))
    if con is None or coff is None:
        fails.append("printed Continuity Error (%%) is missing or unparseable (sub-stepping %s, single step %s)"
                     % (con and con[1], coff and coff[1]))
        return fails
    bound = max(floor, factor * abs(coff[0]))
    say("conservation bound max(%g, %g x |%s|) = %.6g percent" % (floor, factor, coff[1], bound))
    if abs(con[0]) > bound:
        fails.append("the sub-stepping run's Continuity Error %s percent exceeds the bound %.6g percent" % (con[1], bound))
    return fails


def agree(x, y, tol, floor=0.0):
    """True when |x - y| <= tol x max(|x|, |y|), or within the absolute allowance `floor`."""
    d = abs(x - y)
    return d <= tol * max(abs(x), abs(y)) or d <= floor


def cmd_driven_check(a):
    """N18: the driven outfall's exchange under sub-stepping, the conservation bound and the per-sub-step capture."""
    fails = []
    names, srecs = read_outfall_stage(a.out)
    n, subs = read_substep_diag(a.out)
    if n != len(names):
        fails.append("swmm_substep_diag.bin carries %d driven outfalls, outfall_stage.bin %d" % (n, len(names)))
        n = min(n, len(names))
    say("outfall_stage.bin: %d SWMM-step record(s); swmm_substep_diag.bin: %d sub-step record(s)" % (len(srecs), len(subs)))
    if len(subs) <= len(srecs):
        fails.append("the run holds %d sub-step records for %d SWMM steps: no step held two sub-steps, so a last-sub-step read "
                     "could not be told from the volume" % (len(subs), len(srecs)))
    covered = False
    for i in range(n):
        swmm_side = sum(r["vol"][i] for r in subs)
        requested = sum(r["q_out"][i] * r["dt"] for r in srecs)
        gross = sum(abs(r["vol"][i]) for r in subs)
        deficit = sum((max(-r["q_out"][i], 0.0) - r["q_back"][i]) * r["dt"] for r in srecs)
        say("outfall %s: SWMM-side volume %.9g m3, TRITON-requested exchange %.9g m3 (+ to the open water), gross %.6g m3, "
            "cap deficit (requested minus applied backflow) %.6g m3" % (names[i], swmm_side, requested, gross, deficit))
        if gross >= a.min_volume:
            covered = True
        if not agree(swmm_side, requested, a.tol, 1e-12 * gross):
            fails.append("outfall %s: the volume SWMM moved through its link (%.9g m3) differs from the volume TRITON was asked to "
                         "exchange (%.9g m3) by more than %g relative" % (names[i], swmm_side, requested, a.tol))
    if not covered:
        fails.append("no driven outfall moved %g m3 through its link: the run cannot test the exchange" % a.min_volume)
    fails += conservation_findings(a.out, a.off, a.cont_floor, a.cont_factor)

    nsteps, net_step, gross_step = step_diag_net_p3(a.out)
    net_sub = sum(r["p3p"] + r["p3n"] for r in subs)
    gross_sub = sum(abs(r["p3p"]) + abs(r["p3n"]) for r in subs)
    say("path-3 net (ft3): per-sub-step capture %.12g over %d sub-steps, swmm_step_diag.bin %.12g over %d steps"
        % (net_sub, len(subs), net_step, nsteps))
    if not agree(net_sub, net_step, a.tol, 1e-12 * max(gross_sub, gross_step)):
        fails.append("the per-sub-step capture's path-3 total %.12g differs from swmm_step_diag.bin's %.12g by more than %g relative"
                     % (net_sub, net_step, a.tol))
    if a.nodes_all:
        nn, nrec, node_total = read_substep_node_total(a.out)
        say("path-3 net (ft3): swmm_substep_node_p3.bin %.12g over %d node(s) and %d step(s)" % (node_total, nn, nrec))
        if not agree(node_total, net_sub, a.tol, 1e-12 * max(gross_sub, gross_step)):
            fails.append("swmm_substep_node_p3.bin's total %.12g differs from the per-sub-step capture's %.12g by more than %g relative"
                         % (node_total, net_sub, a.tol))
    for f in fails:
        say("  FINDING: " + f)
    say("RESULT %s driven-check" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


def cmd_conservation_check(a):
    """N19: the continuity error of the sub-stepping run is within the conservation bound; exit 1 on a finding."""
    fails = conservation_findings(a.out, a.off, a.cont_floor, a.cont_factor)
    for f in fails:
        say("  FINDING: " + f)
    say("RESULT %s conservation-check" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


def cmd_spin_us(a):
    offs = [read_perf(o) for o in a.offs]
    ranks = set.intersection(*[set(o) for o in offs])
    band = 0.0
    for r in ranks:
        band = max(band, band_for(offs, r, a.col, a.abs_floor, a.rel_floor)[0])
    steps = side_file_records(os.path.join(a.steps_from, SIDE_FILE))[0]
    us = int(math.ceil(a.factor * band * 1e6 / steps))
    say("band of %s over ranks %s = %g s; TRITON steps (side-file records) = %d; spin = %g x band / steps" % (a.col, sorted(ranks), band, steps, a.factor))
    say("SPIN_US %d" % us)
    return 0


def cmd_perf_nonzero(a):
    rows = read_perf(a.out)
    fails = []
    for c in a.cols.split(","):
        v = rows[a.rank].get(c)
        say("  rank %d %s = %r (must be > 0)" % (a.rank, c, v))
        if not (v is not None and v > 0.0):
            fails.append("rank %d %s is %r" % (a.rank, c, v))
    for f in fails:
        say("  FINDING: " + f)
    say("RESULT %s perf-nonzero" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


def cmd_capture_coverage(a):
    """Which of the required coverage items a capture-on run exercised (run-close condition R4)."""
    items = []
    rows = [r.split(",") for r in csv_rows(os.path.join(a.out, "domain_balance.csv"))]
    col = {n: i for i, n in enumerate(BAL_HEADER.lstrip("%").replace(" ", "").split(","))}

    def nz(name):
        return sum(1 for r in rows if float(r[col[name]]) != 0.0)

    items.append(("extbc_m3 nonzero in domain_balance.csv rows", nz("extbc_m3"), len(rows)))
    items.append(("swmm_exchange_m3 nonzero rows", nz("swmm_exchange_m3"), len(rows)))
    items.append(("edge_east_m3 nonzero rows", nz("edge_east_m3"), len(rows)))
    items.append(("edge_north_m3 nonzero rows", nz("edge_north_m3"), len(rows)))
    items.append(("initial stored volume: first row d_storage_m3 (nonzero)", 1 if float(rows[0][col["d_storage_m3"]]) != 0.0 else 0, 1))
    b = rd(os.path.join(a.out, "edge_flux.bin"))
    n = (len(b) - 16) // 40
    ee = sum(1 for k in range(n) if struct.unpack_from("<d", b, 16 + k * 40 + 16)[0] != 0.0)
    en = sum(1 for k in range(n) if struct.unpack_from("<d", b, 16 + k * 40 + 32)[0] != 0.0)
    items.append(("edge_flux.bin steps with a nonzero east flux", ee, n))
    items.append(("edge_flux.bin steps with a nonzero north flux", en, n))
    b = rd(os.path.join(a.out, "swmm_step_diag.bin"))
    off, steps, nc, listed = 16, 0, 0, 0
    while off + 48 <= len(b):
        t0, dt, trials, nnc = struct.unpack_from("<ddii", b, off)
        steps += 1
        nc += 1 if nnc > 0 else 0
        listed += nnc
        off += 48 + 4 * nnc
    items.append(("swmm_step_diag.bin steps with a non-converged node (T1a variable block, %d ordinals listed)" % listed, nc, steps))
    fails = []
    for label, count, of in items:
        say("  %s: %d of %d" % (label, count, of))
        if count == 0:
            fails.append(label)
    for f in fails:
        say("  NOT EXERCISED: " + f)
    say("RESULT %s capture-coverage" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


# ---------------------------------------------------------------- balance and rasters

def read_dem_values(path, header_rows):
    with open(path) as f:
        lines = f.read().splitlines()
    vals = []
    for ln in lines[header_rows:]:
        if ln.strip():
            vals.append([float(x) for x in ln.split()])
    return vals


def read_raster(path, nrows, ncols):
    """A BIN or ASC raster written by TRITON, as a list of rows."""
    b = rd(path)
    n = nrows * ncols
    # a BIN raster is the grid of doubles after a short header (16 bytes on the fixed case)
    if len(b) < n * 8 or len(b) - n * 8 not in (0, 16):
        raise SystemExit("raster %s has %d bytes, which is not %d doubles plus a 0- or 16-byte header" % (path, len(b), n))
    vals = struct.unpack("<%dd" % n, b[len(b) - n * 8:])
    return [list(vals[i * ncols:(i + 1) * ncols]) for i in range(nrows)]


def raster_files(out, prefix):
    return sorted(glob.glob(os.path.join(out, "bin", prefix + "_*")))


def cmd_first_balance(a):
    init = read_dem_values(a.init_h, 0)
    nrows, ncols = len(init), len(init[0])
    area = a.cell * a.cell
    s0 = sum(sum(r) for r in init) * area
    hs = raster_files(a.out, "H")
    if not hs:
        say("no H raster in %s" % os.path.join(a.out, "bin"))
        return 2
    s1 = sum(sum(r) for r in read_raster(hs[0], nrows, ncols)) * area
    rows = csv_rows(os.path.join(a.out, "domain_balance.csv"))
    if not rows:
        say("domain_balance.csv has no data row")
        return 2
    f = rows[0].split(",")
    t_end, d_storage = float(f[0]), float(f[1])
    derived = s1 - s0
    say("first raster %s; S(0) = %.9g m3, S(t_end) = %.9g m3, derived delta %.9g m3; row 1: t_end %g, d_storage_m3 %.9g; S(0) must be nonzero: %s"
        % (os.path.basename(hs[0]), s0, s1, derived, t_end, d_storage, s0 != 0.0))
    tol = max(1e-9 * max(abs(s0), abs(s1), 1.0), 1e-9)
    ok = s0 != 0.0 and abs(d_storage - derived) <= tol
    say("  |row 1 - derived| = %.3g, tolerance %.3g" % (abs(d_storage - derived), tol))
    say("RESULT %s first-balance" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cmd_count_rows(a):
    n = len(csv_rows(a.file))
    say("%s: %d data row(s)" % (a.file, n))
    say("ROWS %d" % n)
    return 0


def cmd_end_drain(a):
    dts = side_file_dts(os.path.join(a.out, SIDE_FILE))
    cum, ends = 0.0, []
    for d in dts:
        cum += d
        ends.append(cum)
    # the run's own end: TRITON's last step ends at or just past sim_duration, so the end is the last
    # per-step stamp of edge_flux.bin (captured in this run), not sim_duration itself
    b = rd(os.path.join(a.out, "edge_flux.bin"))
    n = (len(b) - 16) // 40
    end_time = struct.unpack_from("<d", b, 16 + (n - 1) * 40)[0]
    last_print = math.floor(a.sim_duration / a.print_interval + 1e-9) * a.print_interval
    after = [e for e in ends if e > last_print + 1e-6]
    need_after = a.sim_duration > last_print + 1e-6   # a run that ends on a print instant has nothing after it
    say("side-file records %d; final cumulative dt %.9f; run end (last edge_flux.bin stamp) %.9f; last print instant %.3f; records ending after it: %d (required: %s)"
        % (len(dts), cum, end_time, last_print, len(after), "at least 1" if need_after else "none, the run ends on a print instant"))
    ok = abs(cum - end_time) <= 1e-6 and (len(after) >= 1 or not need_after)
    say("RESULT %s end-drain" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cmd_steps_per_interval(a):
    dts = side_file_dts(os.path.join(a.out, SIDE_FILE))
    cum, counts, k = 0.0, {}, 0
    for d in dts:
        cum += d
        k = int(math.ceil(cum / a.print_interval - 1e-9))
        counts[k] = counts.get(k, 0) + 1
    seq = [counts.get(i, 0) for i in range(1, max(counts) + 1)] if counts else []
    say("TRITON steps per print interval (side-file records, interval 1..n): %s" % seq)
    if a.pick_candidates:
        cands = [int(x) for x in a.pick_candidates.split(",")]
        idx = a.interval_index
        n = sum(seq[:idx])   # the accumulator at checkpoint idx depends on the steps since the run start
        pick = next((c for c in cands if n % c != 0), None)
        say("%d steps have run by print instant %d; swmm_coupling_interval candidates %s" % (n, idx, cands))
        say("PICK %s" % pick)
        return 0 if pick is not None else 1
    return 0


# ---------------------------------------------------------------- print-steps (N20 part 2)

DT_LIMITER_MAGIC = 0x44444C31
DT_LIMITER_RECORD = struct.Struct("<ddiiiidd")   # t_end, dt, rank, grow, gcol, reason, h, celerity
PRINT_EQUAL_TOL = 1e-9   # s: two steps are equal
PRINT_SHORTER_TOL = 1e-6   # s: the equal pair is shorter than the step before it by more than this
PRINT_MARK_TOL = 1e-6   # s: a step's end time is a print instant


def print_intervals(out, interval):
    """(complete intervals, records left over) of out/dt_limiter.bin: each complete interval is the list of the
    step lengths after one print instant up to and including the step that ends on the next one."""
    path = os.path.join(out, "dt_limiter.bin")
    head, b = read_header(path)
    if head is None or head[0] != DT_LIMITER_MAGIC or (len(b) - 16) % DT_LIMITER_RECORD.size:
        raise ValueError("%s is not a dt_limiter.bin of whole records (%d bytes)" % (path, len(b)))
    done, steps = [], []
    for off in range(16, len(b), DT_LIMITER_RECORD.size):
        t_end, dt = DT_LIMITER_RECORD.unpack_from(b, off)[:2]
        steps.append(dt)
        if abs(t_end - round(t_end / interval) * interval) <= PRINT_MARK_TOL:
            done.append(steps)
            steps = []
    return done, len(steps)


def shorter_last(steps):
    return len(steps) >= 2 and steps[-1] < steps[-2] - PRINT_EQUAL_TOL


def equal_shorter_pair(steps):
    return (len(steps) >= 3 and abs(steps[-1] - steps[-2]) <= PRINT_EQUAL_TOL
            and steps[-3] - max(steps[-1], steps[-2]) > PRINT_SHORTER_TOL)


def cmd_print_steps(a):
    on, on_left = print_intervals(a.on, a.print_interval)
    off, off_left = print_intervals(a.off, a.print_interval)
    if not on or not off:
        say("ERROR no complete interval (switch on %d, switch off %d)" % (len(on), len(off)))
        return 2
    bad_a = [k for k, s in enumerate(on) if shorter_last(s)]
    hit_b = [k for k, s in enumerate(on) if equal_shorter_pair(s)]
    hit_c = [k for k, s in enumerate(off) if shorter_last(s)]
    checked = sum(len(s) >= 2 for s in on)
    say("switch on: %d complete interval(s), %d step(s) after the last print instant; switch off: %d, %d" %
        (len(on), on_left, len(off), off_left))
    for label, idx, runs in (("a", bad_a, on), ("b", hit_b, on), ("c", hit_c, off)):
        for k in idx[:3]:
            say("  %s: interval %d ends with steps %s s" % (label, k + 1, ", ".join("%.12g" % d for d in runs[k][-3:])))
    ok_a, ok_b, ok_c = checked > 0 and not bad_a, bool(hit_b), bool(hit_c)
    say("figures: a %s (%d of %d interval(s) with a shorter last step), b %s (%d of %d end with an equal shorter pair), "
        "c %s (%d of %d switch-off interval(s) with a shorter last step)" %
        ("PASS" if ok_a else "FAIL", len(bad_a), checked, "PASS" if ok_b else "FAIL", len(hit_b), len(on),
         "PASS" if ok_c else "FAIL", len(hit_c), len(off)))
    ok = ok_a and ok_b and ok_c
    say("RESULT %s print-steps" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ---------------------------------------------------------------- coverage

def cmd_coverage(a):
    fails = []
    rpt = os.path.join(a.out, SWMM_RPT)
    txt = open(rpt, errors="replace").read()
    m = re.search(r"% of Steps Not Converging\s*:\s*([0-9.]+)", txt)
    nonconv = float(m.group(1)) if m else None
    say("  non-converged: .rpt '%% of Steps Not Converging' = %s (must be > 0)" % nonconv)
    if not nonconv:
        fails.append("no non-converged SWMM step (%% of Steps Not Converging %s)" % nonconv)
    sec = rpt_section(rpt, "Node Flooding Summary")
    flooded = [l for l in (sec or []) if re.match(r"^\s*[A-Za-z0-9_]+\s+[0-9.]+\s+[0-9.]+", l)]
    say("  flooded nodes: %d row(s) in the Node Flooding Summary %s" % (len(flooded), [l.split()[0] for l in flooded]))
    if not flooded:
        fails.append("no flooded node")
    nrows = ncols = None
    dem = read_dem_values(a.dem, 6)
    nrows, ncols = len(dem), len(dem[0])
    hs = raster_files(a.out, "H")
    qxs = raster_files(a.out, "QX")
    qys = raster_files(a.out, "QY")
    if not hs or not qxs or not qys:
        fails.append("no H/QX/QY raster to read")
    else:
        r0, r1 = a.extbc_rows
        extbc_cells = [(i, 0) for i in range(r0, r1 + 1)]
        hmax = 0.0
        for p in hs:
            g = read_raster(p, nrows, ncols)
            hmax = max(hmax, max(g[i][j] for i, j in extbc_cells))
        say("  extbc type-1 cells: west column rows %d-%d, largest depth over %d H rasters = %g (must be > 0)" % (r0, r1, len(hs), hmax))
        if not hmax > 0.0:
            fails.append("no extbc cell is wet")
        qe = qw = qn = 0.0
        for p in qxs:
            g = read_raster(p, nrows, ncols)
            qe = max(qe, max(abs(g[i][ncols - 1]) for i in range(nrows)))
            qw = max(qw, max(abs(g[i][0]) for i in range(nrows)))
        for p in qys:
            g = read_raster(p, nrows, ncols)
            qn = max(qn, max(abs(v) for v in g[0]))
        say("  edge flow: max |qx| on the east column %g, on the west column %g, max |qy| on the north row %g (east and north must be > 0)" % (qe, qw, qn))
        if not (qe > 0.0 and qn > 0.0):
            fails.append("no nonzero east-edge qx or north-edge qy")
    init = read_dem_values(a.init_h, 0)
    s0 = sum(sum(r) for r in init) * a.cell * a.cell
    say("  initial stored volume S(0) = %.9g m3 (must be > 0)" % s0)
    if not s0 > 0.0:
        fails.append("the case does not start wet")
    for f in fails:
        say("  FINDING: " + f)
    say("RESULT %s coverage" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


# ---------------------------------------------------------------- source scan (N11)

CAPTURE_CALL = re.compile(r"\bdiag_surface\.\w+\s*\(|\bdiag_log::\w+\s*\(|\bdiag_print_row\s*\(|\bdiagnostics::\w+\s*\(|\bst\.(start|stop)\(DIAG_TIME\)|(?<!void )(?<!::)\bdiag_driven_outfall_ledger\s*\(")
# erratum E-9: the one swmm_exchange_m3 read of exchange_q after the coupling block closes SWMM_TIME
EXEMPT_CALLS = re.compile(r"\badd_exchange\s*\(")
# the T1 rows: statements guarded by the predicate of a per-step or per-interval SWMM capture (rank 0, no collective)
T1_GUARD = re.compile(r"step_diag_due\s*\(|node_path3_enabled\s*\(|node_volume_enabled\s*\(|conduit_attribution_enabled\s*\(|conduit_momentum_enabled\s*\(")
SWMM_GUARD = re.compile(r"global_num_of_swmm_links")
# erratum E-75, rows R-1 and R-2 of rule 6 (chunk 1j.1's T2 driven-outfall positions, rank-local, no collective):
# R-1 the one-time setup call that switches the two driven-outfall balance columns on, the line itself;
# R-2 the body of triton<T>::diag_driven_outfall_ledger(): its DIAG_TIME bracket and add_outfall_backflow call only
R1_CALL = re.compile(r"diag_surface\.enable_domain_balance\s*\([^;]*swmm_model\.driven_active\(\)\s*\)\s*;")
R2_DEF = re.compile(r"^\s*void\s+triton<T>::diag_driven_outfall_ledger\s*\(\s*\)")
# rows R-3 and R-4 (E-76): the two call sites of the ledger wrapper, rank-local, in the SWMM region, bound to the driven_active()
# guard, after the SWMM step returns on the live path; exactly two lines, in the form of the guard
R34_CALL = re.compile(r"^\s*if\s*\(\s*diag_surface\.domain_balance\s*&&\s*swmm_model\.driven_active\(\)\s*\)\s*diag_driven_outfall_ledger\s*\(\s*\)\s*;")
R2_CALL = re.compile(r"\bst\.(start|stop)\(DIAG_TIME\)|\bdiag_surface\.add_outfall_backflow\s*\(")


def strip_comment(line):
    return re.sub(r"//.*$", "", line)


def block_lines(lines, start):
    """Line indices of the statement that starts at `start` (an if with a brace block, or one statement)."""
    depth, opened, i = 0, False, start
    while i < len(lines):
        s = strip_comment(lines[i])
        for ch in s:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
        if opened and depth <= 0:
            return range(start, i + 1)
        if not opened and s.rstrip().endswith(";"):
            return range(start, i + 1)
        i += 1
    return range(start, len(lines))


def scan_sites(path):
    """Capture calls inside an #ifdef TRITON_SWMM region or the global_num_of_swmm_links guard,
    outside the T1 rows and the E-9 exemption. Returns (violations, exempt_count, calls_total)."""
    lines = rd(path).decode().replace("\r", "").split("\n")
    in_swmm_ifdef = [False] * len(lines)
    stack = []  # each entry: [condition_is_swmm, in_else]
    for i, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("#"):
            d = re.match(r"#\s*(ifdef|ifndef|if|else|elif|endif)\b\s*(.*)", s)
            if d:
                kind, rest = d.group(1), d.group(2)
                if kind in ("ifdef", "ifndef", "if"):
                    is_swmm = kind == "ifdef" and rest.strip() == "TRITON_SWMM"
                    neg_swmm = kind == "ifndef" and rest.strip() == "TRITON_SWMM"
                    stack.append([is_swmm, neg_swmm, False])
                elif kind == "else" and stack:
                    stack[-1][2] = True
                elif kind == "endif" and stack:
                    stack.pop()
        inside = False
        for is_swmm, neg_swmm, in_else in stack:
            if (is_swmm and not in_else) or (neg_swmm and in_else):
                inside = True
        in_swmm_ifdef[i] = inside
    guard = [False] * len(lines)
    t1 = [False] * len(lines)
    for i, raw in enumerate(lines):
        s = strip_comment(raw)
        if re.match(r"\s*(else\s+)?if\s*\(", s):
            if T1_GUARD.search(s):
                for k in block_lines(lines, i):
                    t1[k] = True
            if SWMM_GUARD.search(s):
                for k in block_lines(lines, i):
                    guard[k] = True
    # E-9: the statement block holding the add_exchange read (its DIAG_TIME bracket included) is exempt
    ex_block = [False] * len(lines)
    for i, raw in enumerate(lines):
        if EXEMPT_CALLS.search(strip_comment(raw)):
            j = i
            while j >= 0 and not re.match(r"\s*(else\s+)?if\s*\(", strip_comment(lines[j])):
                j -= 1
            if j >= 0 and i in block_lines(lines, j):
                for k in block_lines(lines, j):
                    ex_block[k] = True
            else:
                ex_block[i] = True
    # E-75 R-2: the lines of the ledger function's body
    r2_body = [False] * len(lines)
    for i, raw in enumerate(lines):
        if R2_DEF.match(strip_comment(raw)):
            for k in block_lines(lines, i):
                r2_body[k] = True
    viol, exempt, total = [], 0, 0
    r1_used = False
    r34_used = 0
    for i, raw in enumerate(lines):
        s = strip_comment(raw)
        if not CAPTURE_CALL.search(s) and not EXEMPT_CALLS.search(s):
            continue
        total += 1
        if ex_block[i]:
            exempt += 1
            continue
        # E-75 R-1: the setup call, only where it reads swmm_model.driven_active() (inside the SWMM region by construction)
        if R1_CALL.search(s) and in_swmm_ifdef[i] and not r1_used:
            r1_used = True   # exactly one such call is a row; a second copy is a call at an unlisted position
            exempt += 1
            continue
        # E-76 R-3 and R-4: the wrapper's two call sites in the guard form, in the SWMM region
        if R34_CALL.search(s) and in_swmm_ifdef[i] and r34_used < 2:
            r34_used += 1
            exempt += 1
            continue
        # E-75 R-2: only the bracket and the add_outfall_backflow call, only in the ledger function's body
        if r2_body[i] and R2_CALL.search(s):
            exempt += 1
            continue
        if t1[i]:
            continue
        if in_swmm_ifdef[i] or guard[i]:
            viol.append((i + 1, "inside %s: %s" % ("#ifdef TRITON_SWMM" if in_swmm_ifdef[i] else "the global_num_of_swmm_links guard", raw.strip()[:110])))
    return viol, exempt, total


def cmd_source_sites(a):
    viol, exempt, total = scan_sites(a.file)
    say("%s: %d capture-call line(s) found, %d exempt (the E-9 add_exchange read and its DIAG_TIME bracket, and the E-75 rows R-1 and R-2, the E-76 rows R-3 and R-4), %d outside every T1 row lie inside an #ifdef TRITON_SWMM region or the guard"
        % (a.file, total, exempt, len(viol)))
    for ln, why in viol:
        say("  VIOLATION line %d %s" % (ln, why))
    if total == 0:
        say("  the scan matched no capture call at all: the matcher is broken")
        say("RESULT FAIL source-sites")
        return 2
    say("RESULT %s source-sites" % ("FAIL" if viol else "PASS"))
    return 1 if viol else 0


def cmd_make_n11_fixture(a):
    """Move the capture flush block inside the #ifdef TRITON_SWMM block of the exchange-log flush."""
    lines = rd(a.src).decode().split("\n")
    flush_at = next((i for i, l in enumerate(lines) if "diag_log::any_open()" in l and re.match(r"\s*if\s*\(", l)), None)
    if flush_at is None:
        say("the capture flush block (if (diag_log::any_open())) was not found in %s" % a.src)
        return 2
    blk = list(block_lines([l.replace("\r", "") for l in lines], flush_at))
    block = lines[blk[0]:blk[-1] + 1]
    anchor = next((i for i, l in enumerate(lines) if "flush_exchange_log" in l), None)
    if anchor is None:
        say("flush_exchange_log not found in %s" % a.src)
        return 2
    endif_at = next((i for i in range(anchor, len(lines)) if re.match(r"\s*#\s*endif", lines[i])), None)
    if endif_at is None or endif_at > flush_at:
        say("no #endif between the exchange-log flush and the capture flush in %s" % a.src)
        return 2
    out = lines[:endif_at] + block + lines[endif_at:blk[0]] + lines[blk[-1] + 1:]
    with open(a.dst, "w", newline="") as f:
        f.write("\n".join(out))
    say("moved the capture flush block (source lines %d-%d) before the #endif at source line %d into %s" % (blk[0] + 1, blk[-1] + 1, endif_at + 1, a.dst))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd")
    sp.required = True   # the keyword form needs Python 3.7; Rivanna's default python3 is 3.6
    p = sp.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--captures", default="")
    p.add_argument("--no-swmm", action="store_true", help="skip the side-file, .out and .rpt (uncoupled builds)")
    p.add_argument("--raster-dir", default="bin", help="directory of the rasters under the output folder (bin; asc for ASC output)")
    p.set_defaults(f=cmd_compare)
    p = sp.add_parser("flip-byte")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.set_defaults(f=cmd_flip_byte)
    p = sp.add_parser("captures-absent")
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_captures_absent)
    p = sp.add_parser("captures-check")
    p.add_argument("--out", required=True)
    p.add_argument("--enabled", required=True, help="comma list of t1,t1c,t1d,t2,t5,t6 or all")
    p.add_argument("--ranks", type=int, default=0)
    p.add_argument("--fixed-dt", action="store_true")
    p.add_argument("--end-time", type=float, default=None)
    p.add_argument("--no-side-file-count", action="store_true")
    p.set_defaults(f=cmd_captures_check)
    p = sp.add_parser("perf-diff")
    p.add_argument("--on", required=True)
    p.add_argument("--off", nargs="+", required=True)
    p.add_argument("--cols", default="")
    p.add_argument("--ranks", default="all")
    p.add_argument("--abs-floor", type=float, default=0.05)
    p.add_argument("--rel-floor", type=float, default=0.15)
    p.add_argument("--rel-floor-noisy", type=float, default=0.5, help="IO (raster writes to a shared file system), MPI (waiting) and Other (the residual) vary most from run to run")
    p.add_argument("--diag-positive", default="")
    p.set_defaults(f=cmd_perf_diff)
    p = sp.add_parser("perf-nonzero")
    p.add_argument("--out", required=True)
    p.add_argument("--cols", required=True)
    p.add_argument("--rank", type=int, default=0)
    p.set_defaults(f=cmd_perf_nonzero)
    p = sp.add_parser("capture-coverage")
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_capture_coverage)
    p = sp.add_parser("spin-us")
    p.add_argument("--offs", nargs="+", required=True)
    p.add_argument("--col", default="Compute")
    p.add_argument("--factor", type=float, default=10.0)
    p.add_argument("--abs-floor", type=float, default=0.05)
    p.add_argument("--rel-floor", type=float, default=0.15)
    p.add_argument("--steps-from", required=True)
    p.set_defaults(f=cmd_spin_us)
    p = sp.add_parser("first-balance")
    p.add_argument("--out", required=True)
    p.add_argument("--init-h", required=True)
    p.add_argument("--cell", type=float, required=True)
    p.set_defaults(f=cmd_first_balance)
    p = sp.add_parser("count-rows")
    p.add_argument("--file", required=True)
    p.set_defaults(f=cmd_count_rows)
    p = sp.add_parser("end-drain")
    p.add_argument("--out", required=True)
    p.add_argument("--sim-duration", type=float, required=True)
    p.add_argument("--print-interval", type=float, required=True)
    p.set_defaults(f=cmd_end_drain)
    p = sp.add_parser("steps-per-interval")
    p.add_argument("--out", required=True)
    p.add_argument("--print-interval", type=float, required=True)
    p.add_argument("--pick-candidates", default="")
    p.add_argument("--interval-index", type=int, default=1)
    p.set_defaults(f=cmd_steps_per_interval)
    p = sp.add_parser("print-steps")
    p.add_argument("--on", required=True, help="output folder of the test_print_step_shared=1 run (diag_dt_limiter=1)")
    p.add_argument("--off", required=True, help="output folder of the run with the switch off (diag_dt_limiter=1)")
    p.add_argument("--print-interval", type=float, required=True)
    p.set_defaults(f=cmd_print_steps)
    p = sp.add_parser("coverage")
    p.add_argument("--out", required=True)
    p.add_argument("--dem", required=True)
    p.add_argument("--init-h", required=True)
    p.add_argument("--cell", type=float, required=True)
    p.add_argument("--extbc-rows", type=int, nargs=2, required=True)
    p.set_defaults(f=cmd_coverage)
    p = sp.add_parser("source-sites")
    p.add_argument("--file", required=True)
    p.set_defaults(f=cmd_source_sites)
    p = sp.add_parser("make-n11-fixture")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.set_defaults(f=cmd_make_n11_fixture)
    p = sp.add_parser("substep-check")
    p.add_argument("--out", required=True, help="the swmm_substep=1 run's output folder (swmm_diag_steps=1)")
    p.add_argument("--off", required=True, help="the swmm_substep=0 run of the same variant")
    p.add_argument("--min-substeps", type=int, default=2)
    p.add_argument("--clock-tol", type=float, default=1e-6)
    p.set_defaults(f=cmd_substep_check)
    p = sp.add_parser("booking-check")
    p.add_argument("--off", required=True, help="the swmm_book_surface_flood=0 run")
    p.add_argument("--on", required=True, help="the swmm_book_surface_flood=1 run of the same configuration")
    p.add_argument("--nodes", required=True, help="comma-separated names of the coupled nodes (J1,J3 on the fixed case)")
    p.add_argument("--min-volume", type=float, default=0.005,
                   help="least Flooding Loss (10^6 ltr) the pair must show, so a pair that books nothing cannot pass")
    p.set_defaults(f=cmd_booking_check)
    p = sp.add_parser("driven-check")
    p.add_argument("--out", required=True, help="the swmm_substep=1 run (swmm_diag_steps=1, swmm_diag_substeps=1, driven outfalls listed)")
    p.add_argument("--off", required=True, help="the swmm_substep=0 run of the same configuration")
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--cont-floor", type=float, default=0.5, help="percent")
    p.add_argument("--cont-factor", type=float, default=2.0)
    p.add_argument("--min-volume", type=float, default=0.1, help="least gross volume (m3) some driven outfall must move")
    p.add_argument("--nodes-all", action="store_true", help="swmm_substep_node_p3.bin lists every non-outfall node: check its total too")
    p.set_defaults(f=cmd_driven_check)
    p = sp.add_parser("conservation-check")
    p.add_argument("--out", required=True, help="the swmm_substep=1 run")
    p.add_argument("--off", required=True, help="the swmm_substep=0 run of the same variant")
    p.add_argument("--cont-floor", type=float, default=0.5, help="percent")
    p.add_argument("--cont-factor", type=float, default=2.0)
    p.set_defaults(f=cmd_conservation_check)
    a = ap.parse_args()
    try:
        return a.f(a)
    except (OSError, struct.error, KeyError, ValueError) as e:
        say("ERROR %s: %s" % (type(e).__name__, e))
        return 2


if __name__ == "__main__":
    sys.exit(main())
