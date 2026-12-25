#!/usr/bin/env python3
"""REVIEW-F6-EXCHANGE-HOLD -- the AC-F6-1 oracle of the pre-exchange depth capture and the build entry point.

    python test/test_review_f6_exchange_hold.py

Three parts, one command. Needs g++, cc, cmake, git and tar; no MPI, no Kokkos and no TRITON host build.

A  the capture kernel. exchange_one_coupled_cell and coupled_node_flow are cut out of src/swmm_triton.h
   by their own text and compiled in a small harness (the Kokkos macro stubbed to `inline`, the constants
   of src/constants.h written out). The kernel runs twice over identical state, once with the three capture
   pointers null and once with them set, over one flat grid holding a dry lone node, a wet lone node,
   a tiny-depth lone node, a shared cell whose limiter binds and a shared cell it does not. Then:

     K1  neutrality: h, qx, qy and exchange_q are bit-identical with the capture on and off;
     K2  hold is the cell depth BEFORE the exchange, not after, at every node (and the harness proves the
         exchange moved the depth, so a post-exchange capture cannot pass);
     K3  new_depth is the node depth the exchange was handed;
     K4  scale is 1 for a node alone in its cell, and for a shared cell it equals the limiter's scale
         recomputed here from the nodes' flows (written from the design's law, not from the C++), and is
         below 1 where the limiter binds;
     K5  exchange_q of a shared cell is each node's own flow times its scale (outflows only).

B  the contract the toolkit reads. exchange_hold.bin's header, record layout and magic are pinned against
   the toolkit decoder's documented layout (hhemt coupling_diagnostics.read_exchange_hold): a 20-byte
   header {magic 0x45484331, version, value_width 8, n_nodes, n_outfalls}, int32 cell_index[n_nodes],
   then {f64 simtime_end, f64 dt, f64 hold[n], f64 new_depth[n], f64 scale[n], f64 outfall_hold[m]}. The key
   swmm_diag_exchange_hold defaults to 0, and the three refusals (interval, lag, resume) hang on
   swmm_diag_exchange_hold == 1 alone, so a swmm_diag_steps=1 run is never refused on this account.

C  the build entry point. test/openloop/build_openloop.sh runs on a clean copy of the tree at HEAD:
   the receipt's commit is that tree's HEAD and its two sha256 values are those of the built driver and of
   the libswmm5 it links; on a dirty tree the script refuses, writes no receipt and removes a stale one.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from build_venue import require_build_venue

HERE = Path(__file__).resolve().parent
TREE = HERE.parent
SRC = TREE / "src"
SWMM_TRITON_H = (SRC / "swmm_triton.h").read_text()

_TMP = Path(tempfile.mkdtemp(prefix="review_f6_"))


def _cleanup():
    shutil.rmtree(_TMP, ignore_errors=True)


import atexit  # noqa: E402

atexit.register(_cleanup)


def sh(cmd, cwd=None, check=True, env=None):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError("%s failed (%d):\n%s\n%s" % (" ".join(map(str, cmd)), r.returncode, r.stdout[-3000:], r.stderr[-3000:]))
    return r


# ---------------------------------------------------------------------------
# A: the kernel
# ---------------------------------------------------------------------------

def kernel_text():
    start = SWMM_TRITON_H.index("template<typename T>\n\tKOKKOS_INLINE_FUNCTION T coupled_node_flow")
    end = SWMM_TRITON_H.index("template<typename T>\n\tvoid compute_swmm_triton_exchange")
    return SWMM_TRITON_H[start:end]


HARNESS = r"""
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#define KOKKOS_INLINE_FUNCTION inline
#define PI_ 3.1415926536
#define _G_ 9.81
#define EPS12 1e-12
#define FT3_TO_M3_FACTOR 0.028316847
namespace SWMM_triton {
%KERNEL%
}
using namespace SWMM_triton;

static void emit(const char* tag, const std::vector<double>& v) {
  printf("%s", tag);
  for (double x : v) printf(" %.17g", x);
  printf("\n");
}

int main() {
  double dx, dt, hextra; int ncells, nnodes, ncellsH;
  if (scanf("%lf %lf %lf %d %d %d", &dx, &dt, &hextra, &ncells, &nnodes, &ncellsH) != 6) return 2;
  std::vector<int> cell_start(ncells + 1), cell_nodes(nnodes), pos(nnodes);
  std::vector<double> h0(ncellsH), loss(nnodes), d(nnodes), maxd(nnodes), newd(nnodes);
  for (auto& x : cell_start) scanf("%d", &x);
  for (auto& x : cell_nodes) scanf("%d", &x);
  for (auto& x : pos) scanf("%d", &x);
  for (auto& x : h0) scanf("%lf", &x);
  for (auto& x : loss) scanf("%lf", &x);
  for (auto& x : d) scanf("%lf", &x);
  for (auto& x : maxd) scanf("%lf", &x);
  for (auto& x : newd) scanf("%lf", &x);
  for (int capture = 0; capture < 2; ++capture) {
    std::vector<double> h = h0, qx(ncellsH, 0.5), qy(ncellsH, -0.5), q(nnodes, 0.0);
    std::vector<double> hold(nnodes, -7.0), nd(nnodes, -7.0), sc(nnodes, -7.0);
    for (int c = 0; c < ncells; ++c)
      exchange_one_coupled_cell<double>(c, cell_start.data(), cell_nodes.data(), dx, dt, h.data(), qx.data(), qy.data(),
          hextra, pos.data(), loss.data(), d.data(), maxd.data(), newd.data(), q.data(),
          capture ? hold.data() : nullptr, capture ? nd.data() : nullptr, capture ? sc.data() : nullptr);
    const char* sfx = capture ? "_on" : "_off";
    char tag[32];
    snprintf(tag, sizeof tag, "h%s", sfx);  emit(tag, h);
    snprintf(tag, sizeof tag, "qx%s", sfx); emit(tag, qx);
    snprintf(tag, sizeof tag, "qy%s", sfx); emit(tag, qy);
    snprintf(tag, sizeof tag, "q%s", sfx);  emit(tag, q);
    if (capture) { emit("hold", hold); emit("new_depth", nd); emit("scale", sc); }
  }
  return 0;
}
"""

DX, DT, HEXTRA = 2.0, 0.5, 0.001
PI_, G, FT3 = 3.1415926536, 9.81, 0.028316847

# node: (cell, hold depth of its cell, new_depth, max_depth, loss, diameter)
CELLS = [
    # c0: a lone node over a wet pond, weir inflow to the sewer (case 1)
    [(0.30, 0.20, 1.0, 0.30, 0.40)],
    # c1: a lone node over dry ground with the sewer above it (case 3, sewer to surface)
    [(0.0, 1.50, 1.0, 0.50, 0.50)],
    # c2: a lone node under a film thinner than hextra (the below-hextra branch, velocities removed)
    [(0.0005, 0.0, 1.0, 0.60, 0.60)],
    # c3: two nodes in a deep pond whose outflows together exceed the cell's water: the limiter binds
    [(1.00, 0.00, 1.0, 0.95, 1.80), (1.00, 0.00, 1.0, 0.90, 1.60)],
    # c4: two nodes in a pond they cannot empty: the limiter does not bind
    [(0.50, 0.00, 1.0, 0.02, 0.10), (0.50, 0.30, 1.0, 0.03, 0.12)],
]


def node_flow(h, nd, md, loss, d):
    area = PI_ * 0.25 * d * d
    if h > 0.0 and nd <= md:
        return -(2.0 / 3.0) * loss * PI_ * d * (2.0 * G * h) ** 0.5 * h
    if h > 0.0 and nd <= md + h:
        return -loss * area * (2.0 * G * (h + md - nd)) ** 0.5
    if nd > md + h:
        return loss * area * (2.0 * G * (nd - md - h)) ** 0.5
    return 0.0


def run_kernel():
    require_build_venue()
    src = _TMP / "kernel.cpp"
    exe = _TMP / "kernel"
    src.write_text(HARNESS.replace("%KERNEL%", kernel_text()))
    sh(["g++", "-std=c++17", "-O0", "-Wall", "-o", str(exe), str(src)])
    cell_start, cell_nodes, pos = [0], [], []
    h0, loss, d, maxd, newd = [], [], [], [], []
    node_cell = []
    for ci, nodes in enumerate(CELLS):
        h0.append(nodes[0][0])
        for (h, nd, md, lo, di) in nodes:
            assert h == nodes[0][0]
            cell_nodes.append(len(loss))
            pos.append(ci)
            node_cell.append(ci)
            loss.append(lo); d.append(di); maxd.append(md); newd.append(nd)
        cell_start.append(len(cell_nodes))
    nn = len(loss)
    stdin = "%r %r %r %d %d %d\n" % (DX, DT, HEXTRA, len(CELLS), nn, len(CELLS))
    for arr in (cell_start, cell_nodes, pos, h0, loss, d, maxd, newd):
        stdin += " ".join(repr(x) for x in arr) + "\n"
    out = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True, check=True).stdout
    got = {}
    for line in out.splitlines():
        k, *vals = line.split()
        got[k] = vals
    return dict(got=got, node_cell=node_cell, h0=h0, loss=loss, d=d, maxd=maxd, newd=newd, cell_nodes=cell_nodes)


_K = {}


def kernel():
    if "k" not in _K:
        _K["k"] = run_kernel()
    return _K["k"]


def floats(vals):
    return [float(v) for v in vals]


def test_capture_is_neutral_bit_for_bit():
    g = kernel()["got"]
    for name in ("h", "qx", "qy", "q"):
        assert g[name + "_on"] == g[name + "_off"], (name, g[name + "_on"], g[name + "_off"])
    # the harness is not vacuous: the exchange moved the state it claims to leave alone
    assert g["h_off"] != [repr(float(x)) for x in kernel()["h0"]]
    assert any(float(v) != 0.0 for v in g["q_off"])


def test_hold_is_the_depth_before_the_exchange_at_every_node():
    k = kernel(); g = k["got"]
    hold = floats(g["hold"]); h_after = floats(g["h_off"])
    for n, c in enumerate(k["node_cell"]):
        assert hold[n] == k["h0"][c], (n, hold[n], k["h0"][c])
    # a capture taken after the exchange would read these instead; they must differ where the exchange acted
    moved = [c for c in range(len(CELLS)) if h_after[c] != k["h0"][c]]
    assert len(moved) >= 4, moved
    for n, c in enumerate(k["node_cell"]):
        if h_after[c] != k["h0"][c]:
            assert hold[n] != h_after[c], (n, hold[n], h_after[c])


def test_new_depth_is_the_node_depth_the_exchange_was_handed():
    k = kernel()
    assert floats(k["got"]["new_depth"]) == k["newd"]


def shared_scale(nodes_idx, k):
    c = k["node_cell"][nodes_idx[0]]
    hold = k["h0"][c]
    flows = [node_flow(hold, k["newd"][i], k["maxd"][i], k["loss"][i], k["d"][i]) for i in nodes_idx]
    in_sum = sum(f for f in flows if f > 0.0)
    out_sum = sum(f for f in flows if not f > 0.0)
    hij = hold + ((in_sum + out_sum) * DT) / (DX * DX)
    scale = 1.0
    if hij < 0.0 and out_sum < 0.0:
        scale = (-(hold * DX * DX / DT) - in_sum) / out_sum
        scale = min(max(scale, 0.0), 1.0)
    return scale, flows


def test_scale_is_one_for_a_lone_node_and_the_limiters_for_a_shared_cell():
    k = kernel(); g = k["got"]
    scale = floats(g["scale"]); q = floats(g["q_off"])
    by_cell = {}
    for n, c in enumerate(k["node_cell"]):
        by_cell.setdefault(c, []).append(n)
    saw_binding = False
    for c, idx in by_cell.items():
        if len(idx) == 1:
            assert scale[idx[0]] == 1.0, (c, scale[idx[0]])
            continue
        want, flows = shared_scale(idx, k)
        for n, f in zip(idx, flows):
            assert abs(scale[n] - want) <= 1e-12 + 1e-9 * abs(want), (c, n, scale[n], want)
            want_q = -(f * want if f < 0.0 else f) / FT3
            assert abs(q[n] - want_q) <= 1e-12 + 1e-9 * abs(want_q), (c, n, q[n], want_q)
        if want < 1.0:
            saw_binding = True
        else:
            assert all(scale[n] == 1.0 for n in idx)
    assert saw_binding, "the fixture must contain a shared cell whose limiter binds"
    assert any(all(scale[n] == 1.0 for n in idx) for idx in by_cell.values() if len(idx) == 2), "and one where it does not"


def test_control_a_post_exchange_capture_is_told_apart():
    """The comparison in the hold test must fail for the wrong implementation: a hold read after the exchange."""
    k = kernel()
    h_after = floats(k["got"]["h_off"])
    wrong = [h_after[c] for c in k["node_cell"]]
    right = floats(k["got"]["hold"])
    assert wrong != right


# ---------------------------------------------------------------------------
# B: the contract the toolkit reads
# ---------------------------------------------------------------------------

def test_file_layout_matches_the_toolkit_decoder():
    assert re.search(r"MAGIC_EXCHANGE_HOLD\s*=\s*0x45484331\b", SWMM_TRITON_H)
    # header {magic, version, value_width, n_nodes, n_outfalls}, then the int32 cell_index block
    assert re.search(r"fields\[5\]\s*=\s*\{\s*MAGIC_EXCHANGE_HOLD,\s*diag_log::FORMAT_VERSION,\s*diag_log::VALUE_WIDTH,", SWMM_TRITON_H)
    assert "sizeof(int32_t) * global_cell_index_.size()" in SWMM_TRITON_H
    # the record: simtime_end, dt, hold[n], new_depth[n], scale[n], outfall_hold[m]
    body = SWMM_TRITON_H[SWMM_TRITON_H.index("void swmm_triton::log_exchange_hold"):]
    body = body[:body.index("\n\t}\n")]
    assert "rec(2 + 3 * (std::size_t)n + (std::size_t)m)" in body
    assert "rec[0] = simtime_end;" in body and "rec[1] = dt;" in body
    assert "rec[2 + k] = static_cast<double>(global_hold_cap[k]);" in body
    assert "rec[2 + n + k] = static_cast<double>(global_new_depth_cap[k]);" in body
    assert "rec[2 + 2 * n + k] = static_cast<double>(global_scale_cap[k]);" in body
    assert "rec[2 + 3 * (std::size_t)n + i] = driven.hold_m[i];" in body
    # the record is stamped with the end of the TRITON step
    assert "log_exchange_hold((double)(simtime + global_dt), (double)global_dt)" in (SRC / "triton.h").read_text()


def test_key_defaults_off_and_the_refusals_hang_on_it_alone():
    cu = (SRC / "config_utils.h").read_text()
    assert re.search(r'swmm_diag_exchange_hold\s*=\s*atoi\(\(argsd\("swmm_diag_exchange_hold",\s*argmap,\s*"0"\)\)', cu)
    th = (SRC / "triton.h").read_text()
    i = th.index("arglist.swmm_diag_exchange_hold == 1 && !arglist.inp_filename.empty()")
    block = th[i:i + 2600]
    assert "swmm_coupling_interval != 1" in block and "swmm_coupling_lag != 0" in block and "checkpoint_id > 0" in block
    code = "\n".join(l for l in th[i - 400:i + 2600].splitlines() if not l.strip().startswith("//"))
    assert "swmm_diag_steps" not in code, "a diagnostics-only run must never be refused on this account"
    # every rank is stopped, before the heavy start-up and before any rank opens the file
    assert "MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE)" in block
    assert i < th.index("swmm_model.initialize(rank, size, arglist.inp_filename")


def test_the_suite_is_registered_with_ctest():
    cm = (TREE / "test" / "CMakeLists.txt").read_text()
    assert "NAME EXCHANGE-HOLD-CAPTURE" in cm and "exchange_hold_capture_suite.sh" in cm
    assert (TREE / "test" / "exchange_hold_capture_suite.sh").stat().st_mode & 0o111


# ---------------------------------------------------------------------------
# C: the build entry point
# ---------------------------------------------------------------------------

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clean_copy_of_head():
    """The committed tree, as a fresh git repository of its own, with one commit."""
    dest = _TMP / "tree"
    dest.mkdir()
    arc = subprocess.run(["git", "-C", str(TREE), "archive", "HEAD"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=arc, check=True)
    git = ["git", "-C", str(dest), "-c", "user.name=t", "-c", "user.email=t@t"]
    sh(git + ["init", "-q"])
    sh(git + ["add", "-A"])
    sh(git + ["commit", "-q", "-m", "snapshot"])
    return dest, git


_BUILD = {}


def build_receipt():
    if "r" in _BUILD:
        return _BUILD["r"]
    require_build_venue()
    dest, git = clean_copy_of_head()
    out = _TMP / "out"
    r = subprocess.run(["bash", str(dest / "test/openloop/build_openloop.sh"), str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    head = sh(git + ["rev-parse", "HEAD"]).stdout.strip()
    receipt = json.loads((out / "openloop_build_receipt.json").read_text())
    _BUILD["r"] = (dest, git, out, head, receipt)
    return _BUILD["r"]


def test_receipt_names_the_tree_commit_and_the_built_bytes():
    dest, git, out, head, receipt = build_receipt()
    assert set(receipt) == {"commit", "driver_sha256", "libswmm5_sha256"}
    assert receipt["commit"] == head
    assert receipt["driver_sha256"] == sha(out / "openloop_driver")
    libdir = out / "swmm_build" / "src" / "solver"
    libs = sorted(libdir.glob("libswmm5.*"))
    assert libs, "no libswmm5 built"
    assert receipt["libswmm5_sha256"] in {sha(p) for p in libs if p.is_file()}


def test_a_dirty_tree_is_refused_and_the_stale_receipt_is_removed():
    dest, git, out, head, receipt = build_receipt()
    assert (out / "openloop_build_receipt.json").exists()
    (dest / "src" / "untracked_new_source.h").write_text("// a new file the build would compile\n")
    r = subprocess.run(["bash", str(dest / "test/openloop/build_openloop.sh"), str(out)], capture_output=True, text=True)
    assert r.returncode != 0
    assert "dirty" in r.stderr and "untracked_new_source.h" in r.stderr, r.stderr
    assert not (out / "openloop_build_receipt.json").exists(), "a refusal must leave no receipt behind, stale or fresh"
    # a tracked-file edit is refused the same way
    (dest / "src" / "untracked_new_source.h").unlink()
    with open(dest / "README.md", "a") as f:
        f.write("\nedit\n")
    r = subprocess.run(["bash", str(dest / "test/openloop/build_openloop.sh"), str(out)], capture_output=True, text=True)
    assert r.returncode != 0 and not (out / "openloop_build_receipt.json").exists()


def test_the_script_checks_its_usage():
    dest, git, out, head, receipt = build_receipt()
    r = subprocess.run(["bash", str(dest / "test/openloop/build_openloop.sh")], capture_output=True, text=True)
    assert r.returncode == 2 and "usage" in r.stderr


TESTS = [
    test_capture_is_neutral_bit_for_bit,
    test_hold_is_the_depth_before_the_exchange_at_every_node,
    test_new_depth_is_the_node_depth_the_exchange_was_handed,
    test_scale_is_one_for_a_lone_node_and_the_limiters_for_a_shared_cell,
    test_control_a_post_exchange_capture_is_told_apart,
    test_file_layout_matches_the_toolkit_decoder,
    test_key_defaults_off_and_the_refusals_hang_on_it_alone,
    test_the_suite_is_registered_with_ctest,
    test_receipt_names_the_tree_commit_and_the_built_bytes,
    test_a_dirty_tree_is_refused_and_the_stale_receipt_is_removed,
    test_the_script_checks_its_usage,
]

if __name__ == "__main__":
    fails = 0
    for t in TESTS:
        try:
            t()
            print("PASS  " + t.__name__)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL  %s: %s" % (t.__name__, str(e)[:1500]))
    print("=== %d passed, %d failed ===" % (len(TESTS) - fails, fails))
    sys.exit(1 if fails else 0)
