#!/usr/bin/env python3
"""Which step series neutrality_compare.py print-steps accepts and which it refuses (N20, part 2).

The expected answers come from the design of the coupled check, not from the comparator. Between two print
instants: (a) the last step is not shorter than the one before it, to 1e-9 s; (b) at least one interval ends
with two steps equal to 1e-9 s and shorter, by more than 1e-6 s, than the step before them; (c) the run with
the switch off has at least one shorter last step. A run whose c finds none has not tested the rule.

Each case writes synthetic dt_limiter.bin files (switch on, switch off) and runs print-steps as a subprocess,
reading its exit status and its "figures:" line. No solver and no build.

Usage:  python3 test/test_neutrality_print_steps.py      (exit 0 only when every case holds)
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(HERE, "neutrality_compare.py")

# the solver's dt_limiter.bin: four int32 header fields, then one record per step
HEADER = struct.pack("<4i", 0x44444C31, 1, 8, 0)
RECORD = struct.Struct("<ddiiiidd")   # t_end, dt, rank, row, col, reason, h, celerity
T = 60.0

FAILURES = []


def run_rule(rule, natural, intervals):
    """Step lengths per interval when the solver would take `natural` s at every step.

    "shared": the time left r, with natural < r < 2 natural, is taken as two steps of r / 2.
    "none":   only the cut at the print instant.
    "whole":  the wrong rule that takes such a remainder in one longer step.
    """
    out, t = [], 0.0
    for k in range(intervals):
        mark, steps = (k + 1) * T, []
        while t < mark:
            left, dt = mark - t, natural
            if dt < left < 2 * dt:
                if rule == "shared":
                    dt = left / 2
                elif rule == "whole":
                    dt = left
            if t + dt > mark:
                dt = left
            t += dt
            steps.append(dt)
        out.append(steps)
    return out


def ending(*tail):
    """One interval of length T ending in the given steps; a leading step fills the rest."""
    return [T - sum(tail), *tail]


def write_run(d, intervals, trailing=()):
    os.makedirs(d)
    with open(os.path.join(d, "dt_limiter.bin"), "wb") as f:
        f.write(HEADER)
        for k, steps in enumerate(intervals):
            t = k * T
            for i, dt in enumerate(steps):
                t = (k + 1) * T if i == len(steps) - 1 else t + dt
                f.write(RECORD.pack(t, dt, 0, 1, 1, 0, 0.1, 1.0))
        t = len(intervals) * T
        for dt in trailing:
            t += dt
            f.write(RECORD.pack(t, dt, 0, 1, 1, 0, 0.1, 1.0))


def check(name, on, off, want, on_trailing=(), off_trailing=(), counts=None):
    """want: the verdicts of a, b, c as P, F or ? (not fixed by the design), or None: the run must not pass."""
    with tempfile.TemporaryDirectory() as tmp:
        d_on, d_off = os.path.join(tmp, "on"), os.path.join(tmp, "off")
        write_run(d_on, on, on_trailing)
        write_run(d_off, off, off_trailing)
        r = subprocess.run([sys.executable, "-I", COMPARE, "print-steps", "--on", d_on, "--off", d_off,
                            "--print-interval", repr(T)], capture_output=True, text=True)
    problems = []
    must_pass = want == "PPP"
    if (r.returncode == 0) != must_pass:
        problems.append("exit %d, must %s" % (r.returncode, "be 0" if must_pass else "not be 0"))
    if want is not None:
        found = dict(re.findall(r"\b([abc]) (PASS|FAIL) \(", r.stdout))
        got = "".join(found.get(c, "?")[0] for c in "abc")
        if any(w not in ("?", g) for w, g in zip(want, got)):
            problems.append("conditions a,b,c read %s, must read %s" % (got, want))
        if counts is not None:
            n = dict((c, int(v)) for c, v in re.findall(r"\b([abc]) (?:PASS|FAIL) \((\d+) of", r.stdout))
            got_n = tuple(n.get(c) for c in "abc")
            if got_n != counts:
                problems.append("counts a,b,c read %s, must read %s" % (got_n, counts))
    print("%s %s%s" % ("ok  " if not problems else "FAIL", name, "" if not problems else ": " + "; ".join(problems)))
    if problems:
        FAILURES.append(name)
        print(r.stdout + r.stderr)


def main():
    # switch-off series with a shorter last step, and switch-on series that meets a and b
    short = [ending(10.0, 10.0, 4.0)]
    good = [ending(12.0, 10.0, 10.0)]

    # the rules of the solver, at a step that does not divide the interval (60 = 8 x 7.3 + 1.6)
    no_rule = run_rule("none", 7.3, 30)
    check("the right rule passes", run_rule("shared", 7.3, 30), no_rule, "PPP", counts=(0, 30, 30))
    check("no rule fails a and b", no_rule, no_rule, "FFP", counts=(30, 0, 30))
    # 60 = 7 x 7 + 11 and 7 < 11 < 14: the wrong rule takes 11 s, a longer last step
    check("the whole remainder in one step fails b alone", run_rule("whole", 7.0, 5), run_rule("none", 7.0, 5), "PFP",
          counts=(0, 0, 5))
    check("equal steps that divide the interval fail b", run_rule("shared", 7.5, 5), no_rule, "PFP")

    # condition a, to 1e-9 s
    check("last step shorter by 5e-10 s is equal", [ending(12.0, 10.0, 10.0 - 5e-10)], short, "PPP")
    check("last step shorter by 2e-9 s is shorter", [ending(12.0, 10.0, 10.0 - 2e-9)], short, "FFP")
    check("one bad interval among good ones fails a", good + [ending(10.0, 10.0, 4.0)] + good, short, "FPP",
          counts=(1, 2, 1))

    # condition b
    check("a pair 2e-9 s apart is not equal", [ending(12.0, 10.0, 10.0 + 2e-9)], short, "PFP")
    check("a pair 5e-7 s shorter than the step before is not shorter", [ending(10.0 + 5e-7, 10.0, 10.0)], short, "PFP")
    check("a pair 2e-6 s shorter than the step before is shorter", [ending(10.0 + 2e-6, 10.0, 10.0)], short, "PPP")
    check("an interval of two equal steps has no step before them", [[30.0, 30.0]], short, "PFP")
    check("one interval with the pair is enough", [ending(10.0, 10.0, 10.0)] + good, short, "PPP", counts=(0, 1, 1))

    # an interval with a single step
    check("a single-step interval breaks nothing beside a good one", [[T]] + good, short, "PPP")
    check("single-step intervals alone show no pair", [[T], [T]], short, "?FP")

    # steps after the last print instant belong to no interval
    check("a shorter last step after the last instant does not fail a", good, short, "PPP", on_trailing=(10.0, 4.0))
    check("an equal pair after the last instant does not meet b", [[T]], short, "?FP", on_trailing=(12.0, 10.0, 10.0))

    # condition c reads the switch-off run
    check("a switch-off run with no shorter last step fails c", good, good, "PPF")
    check("a switch-off step shorter by 5e-10 s is not shorter", good, [ending(12.0, 10.0, 10.0 - 5e-10)], "PPF")
    check("a shorter step after the last instant does not meet c", good, good, "PPF", off_trailing=(10.0, 4.0))

    # no complete interval
    check("no complete interval with the switch on", [], short, None, on_trailing=(12.0, 10.0, 10.0))
    check("no complete interval with the switch off", good, [], None, off_trailing=(10.0, 4.0))
    check("no record at all", [], [], None)

    print("RESULT %s test_neutrality_print_steps (%d case(s) failed)" % ("FAIL" if FAILURES else "PASS", len(FAILURES)))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
