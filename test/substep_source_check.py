#!/usr/bin/env python3
"""REVIEW-1A1-SUBSTEP -- source-level checks of the swmm_substep change that need no build.

What it asserts, each on the code that carries it:

  S1  swmm_step takes the sub-step path only under `CoupledSubstep && DoRouting`, and the
      statement it replaces (execRouting) still computes the step limit and still runs the
      TRITON step unchanged: the off path is the old path.
  S2  execRoutingSubsteps computes the step limit once (one routing_getRoutingStep call), credits
      the limiting element n - 1 more times, divides the TRITON step into equal sub-steps and lands
      the last one on the target time.
  S3  every statement of dynwave.c that writes an accumulator of the sub-step capture sits behind
      SubstepDiagOn, so the off path executes none of it.
  S4  the side-file writer emits the V2 header when the flags word is 0 and V3 only otherwise, and
      the setter is called in init_swmm directly after routing_setCouplingNodes.
  S5  the magics are DSP2 = 0x44535032 and SWM3 = 0x53574D33, and swmm5.h declares both new
      entry points.

The predicates are run first on a deliberately broken copy of each text, so a predicate that can
no longer go red is itself a failure.

Pure Python over the source tree: no build, no MPI, no SWMM. Usage:
    substep_source_check.py {TRITON source root}
"""

import re
import sys
from pathlib import Path

SOLVER = "external/swmm/src/solver/"


def body_of(text, signature):
    """Text of the function whose definition line starts with `signature`, brace to brace."""
    m = re.search(r"^[^\n;]*" + re.escape(signature) + r"[^;{]*\{", text, re.M)
    if not m:
        return None
    depth, i = 1, m.end()
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[m.start():i]


def check_s1(swmm5):
    step = body_of(swmm5, "int DLLEXPORT swmm_step(")
    old = body_of(swmm5, "void execRouting(")
    if step is None or old is None:
        return ["swmm_step or execRouting not found"]
    out = []
    if not re.search(r"if \( CoupledSubstep && DoRouting \)\s*//TRITON\s*\{\s*execRoutingSubsteps\(", step):
        out.append("swmm_step does not guard execRoutingSubsteps with CoupledSubstep && DoRouting")
    if not re.search(r"else execRouting\(exchange_q, swmm_newDepth, dt2D\);", step):
        out.append("swmm_step no longer calls execRouting on the off path")
    if "routing_getRoutingStep(RouteModel, RouteStep)" not in old:
        out.append("execRouting no longer computes the step limit (the off path must run its old statements)")
    if "execRoutingStep(exchange_q, swmm_newDepth, dt2D)" not in old:
        out.append("execRouting does not take the TRITON step as given")
    if not re.search(r"if \( SaveResultsFlag && !substepped \)", step):
        out.append("swmm_step would save results twice after the sub-step loop")
    return out


def check_s2(swmm5):
    sub = body_of(swmm5, "void execRoutingSubsteps(")
    if sub is None:
        return ["execRoutingSubsteps not found"]
    out = []
    if len(re.findall(r"routing_getRoutingStep\(", sub)) != 1:
        out.append("the step limit is not computed exactly once per TRITON step")
    if not re.search(r"dynwave_creditCriticalElement\(n - 1\)", sub):
        out.append("the limiting element is not credited n - 1 more times")
    if not re.search(r"n = \(int\)ceil\(dt2D / s\)", sub):
        out.append("n is not ceil(dt2D / s)")
    if not re.search(r"else\s+step = dt2D / n;", sub):
        out.append("sub-steps are not dt2D / n")
    if not re.search(r"step = \(target - NewRoutingTime\) / 1000\.0", sub):
        out.append("the last sub-step does not land on the target time")
    if not re.search(r"k < n && NewRoutingTime < target", sub):
        out.append("the loop is not bounded by n and by the target time")
    if re.search(r"swmm_stride\s*\(", sub):
        out.append("the loop reuses swmm_stride, which G5 Q1 forbids")
    return out


ACCUM = ("DiagPath3Sum", "DiagNonConvAny", "DiagTrialsSum", "DiagSubSteps", "DiagNonConvSubSteps")


def check_s3(dynwave):
    out = []
    ex = body_of(dynwave, "int dynwave_execute(")
    rs = body_of(dynwave, "void dynwave_resetStepDiagnostics(")
    if ex is None or rs is None:
        return ["dynwave_execute or dynwave_resetStepDiagnostics not found"]
    m = re.search(r"if \( SubstepDiagOn[^\n]*\n\s*\{(.*?)\n    \}\n    return Steps;", ex, re.S)
    if not m:
        out.append("dynwave_execute: the accumulation block is not behind SubstepDiagOn")
    outside = ex[:m.start()] if m else ex
    for name in ACCUM:
        if re.search(r"\b" + name + r"\b\s*(\[[^\]]*\])?\s*(\+\+|\+=|=[^=])", outside):
            out.append("dynwave_execute writes %s outside the SubstepDiagOn block" % name)
    r = re.search(r"if \( SubstepDiagOn[^\n]*\n\s*\{(.*?)\n    \}\n\}", rs, re.S)
    if not r:
        out.append("dynwave_resetStepDiagnostics: the zeroing is not behind SubstepDiagOn")
    elif any(re.search(r"\b" + n + r"\b\s*(\[[^\]]*\])?\s*=", rs[:r.start()]) for n in ACCUM):
        out.append("dynwave_resetStepDiagnostics zeroes an accumulator outside the SubstepDiagOn block")
    return out


def check_s4(swmm_triton):
    out = []
    w = body_of(swmm_triton, "static inline void write_exchange_log_header(")
    if w is None or "coupling_flags != 0 ? EXCHANGE_LOG_MAGIC_V3 : EXCHANGE_LOG_MAGIC_V2" not in w:
        out.append("write_exchange_log_header does not keep the V2 header for flags 0")
    if w is not None and not re.search(r"if \(coupling_flags != 0\)\s*out\.write", w):
        out.append("write_exchange_log_header writes the flags word unconditionally")
    i = swmm_triton.find("routing_setCouplingNodes(swmm_index.data()")
    j = swmm_triton.find("swmm_setCoupledSubstep(coupled_substep)")
    k = swmm_triton.find("swmm_step(", i if i >= 0 else 0)
    if i < 0 or j < 0 or not (i < j) or (k >= 0 and k < j):
        out.append("swmm_setCoupledSubstep is not called after routing_setCouplingNodes and before any swmm_step")
    return out


def check_s5(diag_log, swmm5_h, swmm_triton):
    out = []
    if not re.search(r"MAGIC_SWMM_STEP_DIAG_V2 = 0x44535032", diag_log):
        out.append("DSP2 magic is not 0x44535032")
    if not re.search(r"EXCHANGE_LOG_MAGIC_V3 = 0x53574D33", swmm_triton):
        out.append("SWM3 magic is not 0x53574D33")
    for name in ("swmm_setCoupledSubstep", "swmm_getSubstepDiagnostics"):
        if name not in swmm5_h:
            out.append("swmm5.h does not declare " + name)
    return out


def self_test(texts):
    """Each predicate must go red on a broken copy of its text."""
    s = texts
    broken = [
        ("S1", check_s1, s["swmm5"].replace("CoupledSubstep && DoRouting", "CoupledSubstep")),
        ("S2", check_s2, s["swmm5"].replace("dynwave_creditCriticalElement(n - 1)", "dynwave_creditCriticalElement(0)")),
        ("S3", check_s3, s["dynwave"].replace("if ( SubstepDiagOn && DiagPath3Sum && DiagNonConvAny )", "if ( DiagPath3Sum )")),
        ("S4", check_s4, s["swmm_triton"].replace("coupling_flags != 0 ? EXCHANGE_LOG_MAGIC_V3 : EXCHANGE_LOG_MAGIC_V2", "EXCHANGE_LOG_MAGIC_V3")),
    ]
    ok = True
    for name, fn, text in broken:
        red = bool(fn(text))
        print("self-test %s: broken copy %s" % (name, "fails as it must" if red else "PASSES (the predicate is blind)"))
        ok = ok and red
    return ok


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    root = Path(argv[1])

    def rd(rel):
        return (root / rel).read_text(encoding="utf-8", errors="replace")

    texts = {
        "swmm5": rd(SOLVER + "swmm5.c"),
        "dynwave": rd(SOLVER + "dynwave.c"),
        "swmm5_h": rd(SOLVER + "include/swmm5.h"),
        "swmm_triton": rd("src/swmm_triton.h"),
        "diag_log": rd("src/diag_log.h"),
    }
    ok = self_test(texts)
    findings = (check_s1(texts["swmm5"]) + check_s2(texts["swmm5"]) + check_s3(texts["dynwave"])
                + check_s4(texts["swmm_triton"]) + check_s5(texts["diag_log"], texts["swmm5_h"], texts["swmm_triton"]))
    for f in findings:
        print("FAIL " + f)
    ok = ok and not findings
    print("PASS REVIEW-1A1-SUBSTEP" if ok else "FAIL REVIEW-1A1-SUBSTEP")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
