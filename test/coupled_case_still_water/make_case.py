#!/usr/bin/env python3
"""Fixtures of the still-water and steady-feed cases (DR-8, test_review_still_water.py).

    python3 make_case.py [DIR]        (default: a temporary directory, printing it)

Each arm is a small coupled TRITON-SWMM model: an 8 x 4 grid of 5 m cells (40 m x 20 m),
flat ground at 10.0 m, every cell flooded 0.3 m deep, and closed edges (open_boundaries=0):
no source, no runoff, no boundary, nothing leaves the domain. The 8 rows give each of 8
MPI ranks its own row strip.

The SWMM sewer is a closed ring of two full junctions joined by one 20 m circular conduit
of 0.61 m diameter, plus an unattached FREE outfall O1 (SWMM requires at least one outfall
object; an outfall with no link is no outlet, so the sewer stays closed). The junctions'
inverts sit at ground - MaxDepth, so each junction's rim is the ground of its cell. The
model file states HEAD_TOLERANCE 0.00001 m (metres, CMS units) and MAX_TRIALS 32.

  still_water / one     one coupled junction J1 in cell (2, 1); J2 is an uncoupled junction
                        of the same closed sewer, in cell (6, 3). Both start full (depth 1.0 m).
  still_water / two     two coupled junctions J1 and J2 in cell (2, 1), both replaced by
                        coordinates inside that cell. Both start full.
  still_water / spill   two coupled junctions in cell (2, 1): J1 starts 1.6 m deep (0.3 m above
                        the street level 1.0 + 0.3) and spills, J2 starts 0.7 m deep (below the
                        rim 1.0 and 0.6 m below the street) and drinks; J2 crosses the rim.
  steady_feed / feed01  J_in (uncoupled, in cell (6, 3)) takes a constant inflow of 0.1 m3/s and
  steady_feed / feed03  reaches one coupled full junction J_out (cell (2, 1)) through the conduit;
                        the sewer has no other outlet, so J_out spills the feed to the street.
                        feed03 is the same with 0.3 m3/s.

The surface never moves far: the coupled cell is 25 m2, as in the design's calculation.
The two manhole constants are diameter 0.61 m and loss 0.6, so the orifice constant is
K = 0.6 * pi * 0.61^2 / 4 * sqrt(2 g) = 0.7767, and (q/K)^2 is 0.0166 m at 0.1 m3/s and
0.1492 m at 0.3 m3/s.

write_arm(dst, case, arm, method) writes elevation.dem, init_h.dem, swmm/hydraulics.inp,
coupled.txt (swmm_coupling_nodes) and traced.txt (swmm_diag_node_trace), with the sewer
method SLOT or EXTRAN. cfg_text(dt, print_interval, key, fixed) returns the run's cfg; with
volume_keys=True it also sets swmm_node_volume_exact=1 and swmm_slot_full_area_flow=1 (SLOT only).
"""
import math
import os
import sys
from pathlib import Path

NR, NC, DX = 8, 4, 5.0
GROUND = 10.0
MAXDEPTH = 1.0
INVERT = GROUND - MAXDEPTH
COUPLED_ROW, COUPLED_COL = 2, 1       # the cell holding the coupled junction(s), 0-based
D = 0.61
LOSS = 0.6
G = 9.81
K = LOSS * (math.pi * D * D / 4.0) * math.sqrt(2.0 * G)
# courant for the changing-step arm: the CFL step at h = 0.3 m is 0.36 s with dx = 5 m
CFL_COURANT = 0.36 * 3.132091953 * math.sqrt(0.3) / DX

# coordinates: cell (2,1) is x in [5,10], y in [25,30]; cell (6,3) is x in [15,20], y in [5,10]
COORDS = {
    "J1": (6.5, 26.5),
    "J2": (8.5, 28.5),
    "Jin": (17.5, 7.5),
    "Jout": (7.5, 27.5),
    "O1": (17.5, 7.5),
}
ARMS = {
    ("still_water", "one"): dict(junctions=("J1", "J2"), coupled=("J1",), traced=("J1", "J2"),
                                 depths={"J1": 1.0, "J2": 1.0}, surdepth={"J1": 0.0, "J2": 0.0},
                                 conduit=("J1", "J2"), feed=None),
    ("still_water", "two"): dict(junctions=("J1", "J2"), coupled=("J1", "J2"), traced=("J1", "J2"),
                                 depths={"J1": 1.0, "J2": 1.0}, surdepth={"J1": 0.0, "J2": 0.0},
                                 conduit=("J1", "J2"), feed=None),
    ("still_water", "spill"): dict(junctions=("J1", "J2"), coupled=("J1", "J2"), traced=("J1", "J2"),
                                   depths={"J1": 1.6, "J2": 0.7}, surdepth={"J1": 1.0, "J2": 1.0},
                                   conduit=("J1", "J2"), feed=None),
    ("steady_feed", "feed01"): dict(junctions=("Jin", "Jout"), coupled=("Jout",), traced=("Jout",),
                                    depths={"Jin": 1.0, "Jout": 1.0},
                                    surdepth={"Jin": 0.0, "Jout": 0.0},
                                    conduit=("Jin", "Jout"), feed=("Jin", 0.1)),
    ("steady_feed", "feed03"): dict(junctions=("Jin", "Jout"), coupled=("Jout",), traced=("Jout",),
                                    depths={"Jin": 1.0, "Jout": 1.0},
                                    surdepth={"Jin": 0.0, "Jout": 0.0},
                                    conduit=("Jin", "Jout"), feed=("Jin", 0.3)),
}


def dem_text():
    lines = ["ncols         %d" % NC, "nrows         %d" % NR, "xllcorner     0.0", "yllcorner     0.0",
             "cellsize      %.1f" % DX, "NODATA_value  -9999"]
    for _ in range(NR):
        lines.append(" ".join("%.4f" % GROUND for _ in range(NC)))
    return "\n".join(lines) + "\n"


def init_h_text(depth=0.3):
    return "\n".join(" ".join("%.4f" % depth for _ in range(NC)) for _ in range(NR)) + "\n"


def inp_text(case, arm, method):
    if method not in ("SLOT", "EXTRAN"):
        raise ValueError("method must be SLOT or EXTRAN: %r" % (method,))
    spec = ARMS[(case, arm)]
    junc = "\n".join("%-7s  %.4f      %.1f       %-10g %-15g %g"
                     % (name, INVERT, MAXDEPTH, spec["depths"][name], spec["surdepth"][name], 0.0)
                     for name in spec["junctions"])
    a, b = spec["conduit"]
    inflow = ""
    if spec["feed"] is not None:
        node, q = spec["feed"]
        inflow = "\n[INFLOWS]\n;;Node  Constituent  TimeSeries  Type  Mfactor  Sfactor  Baseline\n" \
                 "%s      FLOW         \"\"          FLOW  1.0      1.0      %.17g\n" % (node, q)
    coords = "\n".join("%-7s  %-6.1f  %-6.1f" % (name, COORDS[name][0], COORDS[name][1])
                       for name in list(spec["junctions"]) + ["O1"])
    return """[TITLE]
Still-water and steady-feed coupled case (see make_case.py): %s / %s / %s

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         HORTON
FLOW_ROUTING         DYNWAVE
LINK_OFFSETS         DEPTH
IGNORE_QUALITY       YES
START_DATE           01/01/2000
START_TIME           00:00:00
REPORT_START_DATE    01/01/2000
REPORT_START_TIME    00:00:00
END_DATE             01/01/2000
END_TIME             00:30:00
REPORT_STEP          00:01:00
WET_STEP             00:00:10
DRY_STEP             00:01:00
ROUTING_STEP         00:00:01
MAX_TRIALS           32
HEAD_TOLERANCE       0.00001
SURCHARGE_METHOD     %s

[JUNCTIONS]
;;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea
%s

[OUTFALLS]
;;Name  InvertElev  Type
O1      %.4f      FREE

[CONDUITS]
;;Name  From  To  Length  Roughness  InOffset  OutOffset  InitFlow  MaxFlow
C1      %s  %s  20.0    0.013      0         0          0         0

[XSECTIONS]
;;Link  Shape     Geom1  Geom2  Geom3  Geom4  Barrels
C1      CIRCULAR  %.2f   0      0      0      1
%s
[REPORT]
INPUT      NO
CONTROLS   NO
NODES ALL
LINKS ALL

[COORDINATES]
;;Node  X      Y
%s
""" % (case, arm, method, method, junc, INVERT, a, b, D, inflow, coords)


CFG_TEMPLATE = """# Still-water / steady-feed coupled case (make_case.py)
dem_filename="elevation.dem"
inp_filename="swmm/hydraulics.inp"
manhole_diameter=%g
manhole_loss=%g
input_format=ASC
input_option=SEQ
outfile_pattern="%%s/%%s/%%s_%%02d_%%02d"
output_format=BIN
output_option=SEQ
output_folder="output"
num_sources=0
hydrograph_filename=""
src_loc_file=""
n_infile=""
const_mann=0.03
num_runoffs=0
runoff_filename=""
runoff_map=""
num_extbc=0
extbc_dir="."
extbc_file=""
observation_loc_file=""
time_series_flag=0
print_option=h
max_value_print_option=h
sim_start_time=0
sim_duration=1800
checkpoint_id=0
time_increment_fixed=%d
time_step=%.17g
print_interval=%.17g
h_infile="init_h.dem"
qx_infile=""
qy_infile=""
it_count=0
courant=%.17g
hextra=0.001
gpu_direct_flag=0
domain_decomposition=static
factor_interval_domain_decomposition=2
open_boundaries=0
swmm_coupling_nodes="coupled.txt"
swmm_diag_node_trace="traced.txt"
swmm_exchange_end_of_step=%d
"""


def cfg_text(time_step, print_interval, key, fixed=True, courant=None, volume_keys=False):
    text = CFG_TEMPLATE % (D, LOSS, 1 if fixed else 0, time_step, print_interval,
                           (courant if courant is not None else (0.5 if fixed else CFL_COURANT)), int(key))
    if volume_keys:
        text += "swmm_node_volume_exact=1\nswmm_slot_full_area_flow=1\n"
    return text


def write_arm(dst, case, arm, method):
    """Write one arm's static files into dst; returns dst."""
    dst = Path(dst)
    spec = ARMS[(case, arm)]
    (dst / "swmm").mkdir(parents=True, exist_ok=True)
    (dst / "elevation.dem").write_text(dem_text())
    (dst / "init_h.dem").write_text(init_h_text())
    (dst / "swmm" / "hydraulics.inp").write_text(inp_text(case, arm, method))
    (dst / "coupled.txt").write_text("\n".join(spec["coupled"]) + "\n")
    (dst / "traced.txt").write_text("\n".join(spec["traced"]) + "\n")
    return dst


def main(default=None):
    dst = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("STILL_WATER_FIXTURES", "/tmp/still_water_fixtures"))
    for (case, arm) in ARMS:
        for method in ("SLOT", "EXTRAN"):
            d = dst / case / arm / method
            write_arm(d, case, arm, method)
            (d / "TRITONSWMM.cfg").write_text(cfg_text(0.36, 9.0, 0))
    print(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
