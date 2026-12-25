#!/usr/bin/env python3
"""Reviewer's volume tests of the flood head cap on the still-water case.

    python test/test_review_flood_cap_second.py

Needs what test_review_flood_head_cap.py needs. Still water stands over a full and closed
sewer, so the sewer can take in nothing and give back nothing:

  step1   over the first step the returned water equals the exchanged water;
  volume  over the whole run the surface neither loses nor gains water.

Each runs for EXTRAN and SLOT at coupling intervals 1 and 4 (step1 at interval 1 only).
"""
import sys

from test_review_flood_head_cap import balance, run

TOL_M3 = 1e-3


def still(surcharge, **keys):
    keys.update(swmm_flood_head_cap=1, diag_domain_balance=1)
    return run(1, "still", surcharge, keys)[0]


def check_step1(surcharge):
    d = still(surcharge, swmm_coupling_interval=1, sim_duration=1, print_interval=1)
    row = balance(d)[0]
    exch, back = row["swmm_exchange_m3"], row["swmm_spill_return_m3"]
    assert abs(exch + back) < TOL_M3, "first step: %.6g m3 left the surface, %.6g m3 came back (%s)" % (-exch, back, d)


def check_volume(surcharge, interval):
    d = still(surcharge, swmm_coupling_interval=interval)
    gained = sum(row["d_storage_m3"] for row in balance(d))
    assert abs(gained) < TOL_M3, "still water over a closed full sewer changed by %+.4g m3 (%s)" % (gained, d)


def main():
    failed = 0
    cases = [(check_step1, s) for s in ("EXTRAN", "SLOT")]
    cases += [(check_volume, s, i) for s in ("EXTRAN", "SLOT") for i in (1, 4)]
    for check, *args in cases:
        label = "%s %s" % (check.__name__, args)
        try:
            check(*args)
            print("PASS", label)
        except AssertionError as e:
            failed += 1
            print("FAIL", label, e)
    print("%d failed" % failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
