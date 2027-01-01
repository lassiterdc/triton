#!/usr/bin/env python3
"""Review of AC-S1-2 and DR-1: what test_node_volume_exact.py does not hold.

The exchange test needs no build. The others run the open-loop driver and skip unless
HHEMT_COMPILE_VENUE=toolchain.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_node_volume_exact as T      # noqa: E402  (builds nothing at import)


class _Captured(Exception):
    pass


@pytest.mark.parametrize("case_test, t", [(T.test_closed_chain_over_the_rim, 500.0),
                                          (T.test_hanging_outlet, 500.0)])
def test_the_exchange_is_handed_to_the_driver_in_engine_units(monkeypatch, case_test, t):
    # swmm_step takes the exchange in ft3/s (src/swmm_triton.h: q / FT3_TO_M3_FACTOR),
    # whatever the model's FLOW_UNITS; both cases mean 0.5 m3/s at this time.
    def capture(case, dt, seconds, nodes, q, *args, **kwargs):
        raise _Captured(q(t))

    monkeypatch.setattr(T, "run", capture)
    with pytest.raises(_Captured) as seen:
        case_test()
    assert seen.value.args[0] == pytest.approx(0.5 / T.FT3, rel=1e-3)


def _engine_units(q):
    """q in m3/s as the driver's replay takes it, whatever T.run does with its own cases."""
    return lambda t: q(t) / T.FT3


def _interval_balance(res):
    """T3, every run with the volume key: per node and print interval, inflow less stored water at
    most 0.001 m times the surface area (0.001 m3 if larger), and no step carries more than 0.01 m."""
    recs, t0 = T.trace(res), 0.0
    volumes = T.node_volume(res)
    assert volumes
    for rec in volumes:
        inside = [r for r in recs if t0 + 1e-6 < r["t_end"] <= rec["t_end"] + 1e-6]
        t0 = rec["t_end"]
        for k in range(len(res["nodes"])):
            area = min(r["nodes"][k]["surfArea"] for r in inside) * T.FT ** 2
            late = (rec["dv"][k] - rec["dvol"][k] - rec["dlink"][k]) * T.FT3
            assert abs(late) <= max(1e-3 * area, 1e-3), "t=%g node %d: %.4g m3" % (rec["t_end"], k, late)
            assert rec["carry_level_max"][k] * T.FT <= 0.01, "t=%g node %d" % (rec["t_end"], k)


def test_interval_balance_over_the_rim():
    res = T.run("closed_chain", 0.2, 1800.0, ["J1", "J2", "J3", "J4", "S5"], _engine_units(T.inflow),
                extra=list(T.KEYS_ON),
                edit=lambda s: T.re.sub(r"(?m)^(J\d\s+\S+\s+)10\.0", r"\g<1>2.0", s))
    _interval_balance(res)


def test_interval_balance_at_a_critical_end():
    res = T.run("hanging_outlet", 0.4, 900.0, ["J1", "J2"],
                _engine_units(lambda t: 0.5 * min(1.0, t / 60.0)), extra=list(T.KEYS_ON))
    _interval_balance(res)


def test_a_resumed_run_closes_the_print_windows_of_the_full_run():
    nodes = ["J1", "J2", "J3", "J4", "S5"]
    keys, q = list(T.KEYS_ON), _engine_units(T.inflow)
    full = T.run("closed_chain", 0.4, 1800.0, nodes, q, extra=keys)
    snap = full["dir"].parent / (full["dir"].name + ".snapshot")
    k = int(round(T.STOP_AT / 0.4))
    T.run("closed_chain", 0.4, 1800.0, nodes, q, extra=keys + ["--save-snapshot", snap, "--stop-record", k])
    resumed = T.run("closed_chain", 0.4, 1800.0, nodes, q,
                    extra=keys + ["--load-snapshot", snap, "--skip-records", k])
    ends = lambda res: [round(v["t_end"], 6) for v in T.node_volume(res)]
    assert ends(resumed) == [e for e in ends(full) if e > T.STOP_AT + 1e-6]


def test_a_type1_pump_on_a_junction_is_refused():
    def add_pump(text):
        return text + "\n[PUMPS]\nP1 J4 S5 PC1 ON 0 0\n\n[CURVES]\nPC1 PUMP1 0 0.1\nPC1 1 0.2\n"

    with pytest.raises(AssertionError, match=r"(?s)driver exit 3.*swmm_setNodeVolumeParts"):
        T.run("closed_chain", 0.4, 60.0, ["J1", "J2", "J3", "J4", "S5"], lambda t: 0.0,
              extra=list(T.KEYS_ON), edit=add_pump)
