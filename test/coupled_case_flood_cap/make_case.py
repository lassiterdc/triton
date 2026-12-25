#!/usr/bin/env python3
"""Writes the case of the flood head cap tests (test/coupled_case_flood_cap/).

The committed files in this directory are this script's output:

    python3 make_case.py [DIR]        (default: the directory holding this script)

A flat, walled 16 x 16 domain of 5 m cells at elevation 1 m with no source and no boundary
condition, so the surface and the sewer exchange water only with each other. Junctions J1 and J2
share one cell and J3 is alone in its own, several rows away, so that on 8 ranks they sit on
different ranks and rank 0 holds none. Every junction's rim is the ground (invert 0, MaxDepth 1).

  * swmm/hydraulics.inp ("flood"): J3 -> J1 -> J2 -> O1. An inflow pulse of 3 minutes floods the
    junctions, then the street drains back through them and the narrow outfall pipe.
    Initial surface depth 0.05 m (init_h.dem), coupling list coupling.txt.
  * swmm/still.inp ("still"): a full and closed sewer (J1-J2 and J3-J5, every pipe full to the
    rim) under still water 0.3 m deep (init_h_still.dem); J4 -> O1 is a dry, uncoupled branch
    that gives the model its outfall. Coupling list coupling_still.txt.
"""
import os
import sys

NR = NC = 16
DX = 5.0
RIM = 1.0

COORDS = {"J1": (22.0, 42.0), "J2": (23.0, 43.0), "J3": (52.0, 22.0), "J4": (72.0, 72.0),
          "J5": (62.0, 22.0), "O1": (72.0, 62.0)}


def grid(value):
    return "".join(" ".join(["%.4f" % value] * NC) + "\n" for _ in range(NR))


def dem_text():
    return ("ncols         %d\nnrows         %d\nxllcorner     0.0\nyllcorner     0.0\n"
            "cellsize      %.1f\nNODATA_value  -9999\n" % (NC, NR, DX)) + grid(RIM)


def inp_text(title, junctions, outfall_invert, conduits, diameters, inflows):
    lines = ["[TITLE]", title, "", "[OPTIONS]",
             "FLOW_UNITS           CMS", "INFILTRATION         HORTON", "FLOW_ROUTING         DYNWAVE",
             "SURCHARGE_METHOD     EXTRAN", "LINK_OFFSETS         DEPTH", "IGNORE_QUALITY       YES",
             "START_DATE           01/01/2000", "START_TIME           00:00:00",
             "REPORT_START_DATE    01/01/2000", "REPORT_START_TIME    00:00:00",
             "END_DATE             01/01/2000", "END_TIME             01:00:00",
             "REPORT_STEP          00:01:00", "WET_STEP             00:00:10", "DRY_STEP             00:01:00",
             "ROUTING_STEP         0.5", "MAX_TRIALS           20", "HEAD_TOLERANCE       0.0001",
             "", "[JUNCTIONS]", ";;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea"]
    lines += ["%-7s 0.0         %.1f       %.1f        0               0" % (n, RIM, d) for n, d in junctions]
    lines += ["", "[OUTFALLS]", "O1      %.2f       FREE" % outfall_invert, "", "[CONDUITS]"]
    lines += ["%-7s %-5s %-5s 20.0    0.013  0  0  0  0" % c for c in conduits]
    lines += ["", "[XSECTIONS]"]
    lines += ["%-7s CIRCULAR  %.2f  0  0  0  1" % (c[0], d) for c, d in zip(conduits, diameters)]
    if inflows:
        lines += ["", "[TIMESERIES]", "TSIN  0:00  1.0", "TSIN  0:03  1.0", "TSIN  0:04  0.0", "TSIN  1:00  0.0",
                  "", "[INFLOWS]"]
        lines += ["%-7s FLOW  TSIN  FLOW  1.0  %.2f" % f for f in inflows]
    lines += ["", "[REPORT]", "INPUT      NO", "CONTROLS   NO", "NODES ALL", "LINKS ALL", "", "[COORDINATES]"]
    names = [n for n, _ in junctions] + ["O1"]
    lines += ["%-7s %-6.1f %-6.1f" % ((n,) + COORDS[n]) for n in names]
    return "\n".join(lines) + "\n"


CFG = """#---------------------------------------------------------------------------
# Case of the flood head cap tests (see make_case.py).
# Every path is relative to the working directory the test runs in.
#---------------------------------------------------------------------------
dem_filename="elevation.dem"
inp_filename="swmm/hydraulics.inp"
swmm_coupling_nodes=coupling.txt
manhole_diameter=0.6
manhole_loss=0.6
input_format=ASC
input_option=SEQ
outfile_pattern="%s/%s/%s_%02d_%02d"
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
print_option=huv
max_value_print_option=h
sim_start_time=0
sim_duration=600
checkpoint_id=0
time_increment_fixed=0
time_step=1.0
print_interval=30
h_infile="init_h.dem"
qx_infile=""
qy_infile=""
it_count=0
courant=0.5
hextra=0.001
gpu_direct_flag=0
domain_decomposition=static
factor_interval_domain_decomposition=2
open_boundaries=0
"""


def main():
    d = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(d, "swmm"), exist_ok=True)
    flood = inp_text("Flooding case of the flood head cap tests (see make_case.py)",
                     [("J1", 0.0), ("J2", 0.0), ("J3", 0.0)], -0.10,
                     [("C1", "J1", "J2"), ("C2", "J2", "O1"), ("C3", "J3", "J1")], [0.30, 0.15, 0.30],
                     [("J1", 0.40), ("J3", 0.30)])
    still = inp_text("Still water over a full and closed sewer (see make_case.py)",
                     [("J1", RIM), ("J2", RIM), ("J3", RIM), ("J4", 0.0), ("J5", RIM)], -0.10,
                     [("C1", "J1", "J2"), ("C3", "J3", "J5"), ("C4", "J4", "O1")], [0.30, 0.30, 0.30], [])
    files = {
        "elevation.dem": dem_text(), "init_h.dem": grid(0.05), "init_h_still.dem": grid(0.3),
        "coupling.txt": "J1\nJ2\nJ3\n", "coupling_still.txt": "J1\nJ2\nJ3\nJ5\n",
        "swmm/hydraulics.inp": flood, "swmm/still.inp": still, "TRITONSWMM.cfg": CFG,
    }
    for name, text in files.items():
        with open(os.path.join(d, name), "w", newline="\n") as f:
            f.write(text)
        print("wrote", name, len(text), "bytes")


if __name__ == "__main__":
    main()
