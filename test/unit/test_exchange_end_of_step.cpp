/** @file test_exchange_end_of_step.cpp
 *  @brief Tier-1 tests for the end-of-step exchange rule of swmm_exchange_end_of_step
 *         (DR-5, AC-A2-3): the cell solution alone, against hand-worked values.
 *
 *  No solver run, no cluster, no SWMM call. The tests call the pure functions in
 *  swmm_triton.h on the CPU:
 *
 *    exchange_end_of_step_cell        -- one cell's end-of-step exchange, applied to the cell;
 *    exchange_end_of_step_rise        -- R = dt / (A + S dt / 2), or 1 / S when A = 0;
 *    exchange_end_of_step_other_inflow -- P = dy (A / dt0 - S / 2) - q0, or -q0 when A = 0;
 *    exchange_end_of_step_node        -- one junction's exchange at a candidate cell depth h1.
 *
 *  The reference values are worked out here from the closed-form equations, with the
 *  ordinary quadratic formula, not with the helpers under test: one junction and
 *  several junctions above the rim, a dry cell, A = 0 and S = 0, a level exactly at
 *  the rim, the limiter, and P worked out over two steps of different length.
 *
 *  Each test function is selectable by name from argv[1] so CTest registers one node
 *  id per property; with no argument every test runs.
 */

// The same include prefix as test_coupled_cells.cpp: swmm_triton.h compiles only
// after main.cpp's include chain.
#include <iostream>
#include "mpi.h"
#include "constants.h"
#include "kokkos_utils.h"

#include "swmm_triton.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace SWMM_triton;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(expr, msg)                                                          \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(expr)) {                                                            \
            ++g_failures;                                                         \
            std::fprintf(stderr, "  FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);\
        }                                                                         \
    } while (0)

static bool near(double a, double b, double tol)
{
    return std::fabs(a - b) <= tol * (std::fabs(a) + std::fabs(b) + 1.0);
}

/** One cell holding the given coupling nodes; runs exchange_end_of_step_cell. */
struct eos_cell
{
    double h = 0.0, dx = 10.0, dt = 0.36, qx = 0.0, qy = 0.0;
    std::vector<double> loss, diam, max_depth, new_depth, a, s, p, exq;
    std::vector<int> pos, start, nodes;

    double run(double hextra = 0.001)
    {
        const int n = static_cast<int>(loss.size());
        exq.assign(n, 0.0);
        pos.assign(n, 0);
        build_coupled_cell_index(pos, start, nodes);
        exchange_end_of_step_cell<double>(0, start.data(), nodes.data(), dx, dt, &h, &qx, &qy,
                                          hextra, pos.data(), loss.data(), diam.data(),
                                          max_depth.data(), new_depth.data(),
                                          a.data(), s.data(), p.data(), exq.data());
        return h;
    }
    double q(int i) const { return exq[i] * FT3_TO_M3_FACTOR; }   // m3/s into the sewer
};

/** The reference of one junction above the rim with P = 0 and S = 0: q solves
 *  q^2 + K^2 c q - K^2 d0 = 0 with c = dt/dx^2 + R and d0 = h0 + z - y. */
static double ref_above_rim_q(double h0, double dx, double dt, double z, double y,
                              double A, double loss, double D)
{
    const double K = loss * (PI_ * 0.25 * D * D) * std::sqrt(2.0 * _G_);
    const double R = dt / A;
    const double c = dt / (dx * dx) + R;
    const double d0 = h0 + z - y;
    const double K2 = K * K;
    return (-K2 * c + std::sqrt(K2 * K2 * c * c + 4.0 * K2 * d0)) / 2.0;
}

/** A reference exchange at a candidate cell depth h1 for one junction (the two branches
 *  of DR-5 written out again, with the quadratic formula for the orifice branch). */
static double ref_node_q(double h1, double h0, double y, double z, double A, double S,
                         double P, double dt, double loss, double D)
{
    if (!(A > 0 || S > 0)) return 0.0;
    const double R = (A > 0) ? dt / (A + 0.5 * S * dt) : 1.0 / S;
    if (y > z) {
        const double K = loss * (PI_ * 0.25 * D * D) * std::sqrt(2.0 * _G_);
        const double d = h1 + z - y - R * P;
        const double ad = std::fabs(d);
        if (ad == 0.0) return 0.0;
        const double b = K * R;
        const double x = (-b + std::sqrt(b * b + 4.0 * ad)) / 2.0;
        return (d > 0.0) ? K * x : -K * x;
    }
    double w = 0.0;
    if (h0 > 0.0)
        w = (2.0 / 3.0) * loss * PI_ * D * std::sqrt(2.0 * _G_ * h0) * h0;
    double cap = (h1 + z - y) / R - P;
    if (cap < 0.0) cap = 0.0;
    return (w < cap) ? w : cap;
}

// ---------------------------------------------------------------------------
// Property: one junction above the rim matches the hand-worked closed solution.
// Class: A > 0, S = 0, P = 0, y > z. Why: the closed solution of q = K sqrt(e) with
// e = h1 + z - y - R q and h1 = h0 - q dt / dx^2 is a quadratic in q; the kernel
// must give that q and a cell that gives up exactly q dt.
// ---------------------------------------------------------------------------
static void E1_one_junction_hand_worked()
{
    eos_cell c;
    c.h = 0.3; c.dx = 10.0; c.dt = 0.36;
    c.loss = {0.6}; c.diam = {0.61}; c.max_depth = {1.0}; c.new_depth = {1.2};
    c.a = {1.167}; c.s = {0.0}; c.p = {0.0};
    const double h1 = c.run();
    const double q = c.q(0);
    const double want_q = ref_above_rim_q(0.3, 10.0, 0.36, 1.0, 1.2, 1.167, 0.6, 0.61);
    const double want_h1 = 0.3 - want_q * 0.36 / 100.0;
    CHECK(near(q, want_q, 1e-12), "one junction above the rim: exchange equals the hand-worked q");
    CHECK(near(h1, want_h1, 1e-12), "one junction above the rim: cell depth equals h0 - q dt / dx^2");
    CHECK(c.qx == 0.0 && c.qy == 0.0, "one junction above the rim: velocities unchanged");
}

// ---------------------------------------------------------------------------
// Property: several junctions of one cell are solved together, against a hand-worked
// reference: each q_i matches the law at the one cell depth h1, and their sum is the
// cell's change.
// Class: two junctions above the rim with different areas, diameters and losses.
// ---------------------------------------------------------------------------
static void E2_several_junctions_share_one_surface()
{
    eos_cell c;
    c.h = 0.4; c.dx = 10.0; c.dt = 0.36;
    c.loss = {0.6, 0.3}; c.diam = {0.61, 0.8};
    c.max_depth = {1.0, 1.0}; c.new_depth = {1.5, 1.2};
    c.a = {1.167, 3.0}; c.s = {0.0, 0.5}; c.p = {0.0, 0.02};
    const double h0 = c.h;
    const double h1 = c.run();
    // Independent hand-worked reference: one bisection on f(h1) with the
    // closed-form per-node q written out in ref_node_q.
    double lo = 0.0, hi = 10.0;
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double f = mid - h0 + (c.dt / (c.dx * c.dx)) *
            (ref_node_q(mid, h0, c.new_depth[0], c.max_depth[0], c.a[0], c.s[0], c.p[0], c.dt, c.loss[0], c.diam[0]) +
             ref_node_q(mid, h0, c.new_depth[1], c.max_depth[1], c.a[1], c.s[1], c.p[1], c.dt, c.loss[1], c.diam[1]));
        if (f > 0.0) hi = mid; else lo = mid;
    }
    const double want_h1 = 0.5 * (lo + hi);
    const double q1 = ref_node_q(want_h1, h0, c.new_depth[0], c.max_depth[0], c.a[0], c.s[0], c.p[0], c.dt, c.loss[0], c.diam[0]);
    const double q2 = ref_node_q(want_h1, h0, c.new_depth[1], c.max_depth[1], c.a[1], c.s[1], c.p[1], c.dt, c.loss[1], c.diam[1]);
    CHECK(near(h1, want_h1, 1e-12), "several junctions: the cell depth matches the hand-worked root");
    CHECK(near(c.q(0), q1, 1e-9), "several junctions: junction 1 matches the hand-worked q");
    CHECK(near(c.q(1), q2, 1e-9), "several junctions: junction 2 matches the hand-worked q");
    CHECK(near((c.q(0) + c.q(1)) * c.dt / 100.0, 0.4 - h1, 1e-12),
          "several junctions: the sum of exchanges equals the change of the cell");
}

// ---------------------------------------------------------------------------
// Property: a dry cell (h0 = 0) with the sewer below the rim exchanges nothing; a dry
// cell under a sewer above the rim gains water against the same closed solution.
// ---------------------------------------------------------------------------
static void E3_dry_cell()
{
    {
        eos_cell c;
        c.h = 0.0; c.dx = 10.0; c.dt = 0.36;
        c.loss = {0.6}; c.diam = {0.61}; c.max_depth = {1.0}; c.new_depth = {0.5};
        c.a = {1.167}; c.s = {0.0}; c.p = {0.0};
        const double h1 = c.run();
        CHECK(c.q(0) == 0.0, "a dry cell over a sewer below the rim: no exchange");
        CHECK(h1 == 0.0, "a dry cell over a sewer below the rim: stays dry");
    }
    {
        eos_cell c;
        c.h = 0.0; c.dx = 10.0; c.dt = 0.36;
        c.loss = {0.6}; c.diam = {0.61}; c.max_depth = {1.0}; c.new_depth = {1.5};
        c.a = {1.167}; c.s = {0.0}; c.p = {0.0};
        const double h1 = c.run();
        const double K = 0.6 * (PI_ * 0.25 * 0.61 * 0.61) * std::sqrt(2.0 * _G_);
        const double K2 = K * K;
        // u = -q > 0, h1 = u dt / dx^2, R = dt / A, and e = h1 + z - y + R u = u (dt/dx^2 + R) - (y - z):
        // u^2 + K^2 (dt/dx^2 + R) u - K^2 (y - z) = 0.
        const double cc = c.dt / 100.0 + c.dt / 1.167;
        const double u = (-K2 * cc + std::sqrt(K2 * K2 * cc * cc + 4.0 * K2 * (1.5 - 1.0))) / 2.0;
        CHECK(near(-c.q(0), u, 1e-12), "a dry cell under a full sewer: the spill equals the hand-worked u");
        CHECK(near(h1, u * c.dt / 100.0, 1e-12), "a dry cell under a full sewer: the cell gains u dt");
    }
}

// ---------------------------------------------------------------------------
// Property: A = 0 and S = 0 is no exchange and no division by zero; a full EXTRAN
// junction (A = 0, S > 0) uses R = 1 / S.
// ---------------------------------------------------------------------------
static void E4_A_zero()
{
    {
        eos_cell c;
        c.h = 0.3; c.dx = 10.0; c.dt = 0.36;
        c.loss = {0.6}; c.diam = {0.61}; c.max_depth = {1.0}; c.new_depth = {1.5};
        c.a = {0.0}; c.s = {0.0}; c.p = {0.0};
        const double h1 = c.run();
        CHECK(c.q(0) == 0.0, "A = 0 and S = 0: no exchange");
        CHECK(h1 == 0.3, "A = 0 and S = 0: the cell is unchanged");
    }
    {
        // A cell with one junction out of service (A = S = 0) beside one working
        // junction: the zero one contributes nothing and the other is solved normally.
        eos_cell c;
        c.h = 0.3; c.dx = 10.0; c.dt = 0.36;
        c.loss = {0.6, 0.6}; c.diam = {0.61, 0.61};
        c.max_depth = {1.0, 1.0}; c.new_depth = {1.5, 1.2};
        c.a = {0.0, 1.167}; c.s = {0.0, 0.0}; c.p = {0.0, 0.0};
        c.run();
        const double want_q = ref_above_rim_q(0.3, 10.0, 0.36, 1.0, 1.2, 1.167, 0.6, 0.61);
        CHECK(c.q(0) == 0.0, "A = S = 0 beside a working junction: the zero junction exchanges nothing");
        CHECK(near(c.q(1), want_q, 1e-12), "A = S = 0 beside a working junction: the working one is the one-junction q");
    }
    {
        // Full EXTRAN junction: A = 0, S > 0, R = 1 / S, P = -q0.
        eos_cell c;
        c.h = 0.3; c.dx = 10.0; c.dt = 0.36;
        c.loss = {0.6}; c.diam = {0.61}; c.max_depth = {1.0}; c.new_depth = {1.2};
        c.a = {0.0}; c.s = {5.0}; c.p = {-0.05};
        const double h1 = c.run();
        const double K = 0.6 * (PI_ * 0.25 * 0.61 * 0.61) * std::sqrt(2.0 * _G_);
        const double K2 = K * K;
        const double R = 1.0 / 5.0;
        // e = d0 - c q with d0 = h0 + z - y - R P and c = dt/dx^2 + R.
        const double d0 = 0.3 + 1.0 - 1.2 - R * (-0.05);
        const double cc = 0.36 / 100.0 + R;
        const double want_q = (-K2 * cc + std::sqrt(K2 * K2 * cc * cc + 4.0 * K2 * d0)) / 2.0;
        CHECK(near(c.q(0), want_q, 1e-12), "A = 0, S > 0: R = 1/S and the hand-worked q");
        CHECK(near(h1, 0.3 - want_q * c.dt / 100.0, 1e-12), "A = 0, S > 0: the cell loses q dt");
    }
}

// ---------------------------------------------------------------------------
// Property: a sewer level exactly at the rim takes the free-fall branch (today's weir
// law from the depth at the start of the step), not the orifice branch.
// ---------------------------------------------------------------------------
static void E5_level_exactly_at_rim()
{
    eos_cell c;
    c.h = 0.3; c.dx = 10.0; c.dt = 0.36;
    c.loss = {0.6}; c.diam = {0.61}; c.max_depth = {2.0}; c.new_depth = {2.0};  // y == z
    c.a = {2.0}; c.s = {0.0}; c.p = {0.0};
    const double h1 = c.run();
    const double w = (2.0 / 3.0) * 0.6 * PI_ * 0.61 * std::sqrt(2.0 * _G_ * 0.3) * 0.3;
    CHECK(near(c.q(0), w, 1e-12), "level exactly at the rim: the free-fall weir flow, not the orifice flow");
    CHECK(near(h1, 0.3 - w * c.dt / 100.0, 1e-12), "level exactly at the rim: the cell loses w dt");
    // Control: just above the rim the orifice branch gives a different exchange.
    eos_cell c2;
    c2.h = 0.3; c2.dx = 10.0; c2.dt = 0.36;
    c2.loss = {0.6}; c2.diam = {0.61}; c2.max_depth = {2.0}; c2.new_depth = {2.000001};
    c2.a = {2.0}; c2.s = {0.0}; c2.p = {0.0};
    c2.run();
    CHECK(std::fabs(c2.q(0) - w) > 1e-4, "control: just above the rim the exchange differs from the weir flow");
}

// ---------------------------------------------------------------------------
// Property: the limiter keeps the cell from going below zero: the cell ends at 0,
// the exchanges into the sewer are scaled together and sum to the prior water, and an
// inflow from the sewer is not scaled.
// ---------------------------------------------------------------------------
static void E6_limiter_drains_to_zero()
{
    {
        eos_cell c;
        c.h = 0.001; c.dx = 1.0; c.dt = 10.0;
        c.loss = {0.6}; c.diam = {0.61}; c.max_depth = {2.0}; c.new_depth = {1.0};
        c.a = {0.02}; c.s = {0.0}; c.p = {0.0};
        const double h0 = c.h;
        const double h1 = c.run();
        CHECK(c.q(0) > 0.0, "limiter: the junction drains the cell");
        CHECK(h1 == 0.0, "limiter: the cell ends at exactly zero");
        CHECK(near(c.q(0) * c.dt, h0 * c.dx * c.dx, 1e-12), "limiter: the outflow is exactly the prior water");
    }
    {
        // Beside the draining junction, one whose sewer is just above the street
        // spills into the cell; the limiter scales only the removal, never the inflow.
        eos_cell c;
        c.h = 0.001; c.dx = 1.0; c.dt = 10.0;
        c.loss = {0.6, 0.6}; c.diam = {0.61, 0.61};
        c.max_depth = {2.0, 2.0}; c.new_depth = {1.0, 2.0005};
        c.a = {0.02, 0.02}; c.s = {0.0, 0.0}; c.p = {0.0, 0.0};
        const double h0 = c.h;
        const double h1 = c.run();
        const double want_in = ref_node_q(0.0, 0.001, 2.0005, 2.0, 0.02, 0.0, 0.0, 10.0, 0.6, 0.61);
        CHECK(h1 == 0.0, "limiter with an inflow: the cell still ends at exactly zero");
        CHECK(want_in < 0.0, "control: the second junction spills into the cell");
        CHECK(near(c.q(1), want_in, 1e-12), "limiter with an inflow: the inflow is not scaled");
        CHECK(near((c.q(0) + c.q(1)) * c.dt, h0 * c.dx * c.dx, 1e-12),
              "limiter with an inflow: the paired removals end at the prior water");
    }
}

// ---------------------------------------------------------------------------
// Property: P is worked out over steps of different length: from the last level
// change dy, the last exchange q0 and the last step length dt0, P = dy(A/dt0 - S/2)
// - q0; for A = 0, P = -q0; the rise R is dt/(A + S dt/2) and 1/S for A = 0.
// ---------------------------------------------------------------------------
static void E7_P_over_two_steps_different_length()
{
    const double A = 2.0, S = 1.5, q0 = 0.3;
    const double dt0 = 0.36, dt1 = 0.10, q1 = 0.12;
    const double R0 = exchange_end_of_step_rise(A, S, dt0);
    const double R1 = exchange_end_of_step_rise(A, S, dt1);
    CHECK(near(R0, dt0 / (A + 0.5 * S * dt0), 1e-14), "R = dt / (A + S dt/2)");
    CHECK(near(R1, dt1 / (A + 0.5 * S * dt1), 1e-14), "R follows the step length");
    CHECK(near(exchange_end_of_step_rise(0.0, 5.0, 0.36), 0.2, 1e-14), "A = 0, S > 0: R = 1/S");
    CHECK(exchange_end_of_step_rise(0.0, 0.0, 0.36) == 0.0, "A = S = 0: R = 0");

    // Step 1 (length dt0): the other flow entering the step is O0; the level rises by
    // dy0 = R0 (q0 + O0) and the pipes' reaction leaves O1 = O0 - S dy0 at its end.
    const double O0 = 0.4;
    const double dy0 = R0 * (q0 + O0);
    const double O1 = O0 - S * dy0;
    const double P1 = exchange_end_of_step_other_inflow(dy0, A, dt0, S, q0);
    CHECK(near(P1, O1, 1e-12), "P from step 1 equals the other flow at its end");

    // Step 2 (length dt1): the same, with the shorter step, and P worked out again
    // from that step's dy, q and dt0 = dt1.
    const double dy1 = R1 * (q1 + O1);
    const double O2 = O1 - S * dy1;
    const double P2 = exchange_end_of_step_other_inflow(dy1, A, dt1, S, q1);
    CHECK(near(P2, O2, 1e-12), "P from the second step, of another length, equals the other flow at its end");
    // Control: the wrong step length does not reconstruct O2.
    const double P_wrong = exchange_end_of_step_other_inflow(dy1, A, dt0, S, q1);
    CHECK(std::fabs(P_wrong - O2) > 1e-3, "control: using the other step length gives a different P");

    // A full EXTRAN junction has P = -q0 whatever the level change.
    CHECK(near(exchange_end_of_step_other_inflow(dy0, 0.0, dt0, 5.0, q0), -q0, 1e-15),
          "A = 0: P = -q0");
}

struct test_entry { const char* name; void (*fn)(); };
static const test_entry kTests[] = {
    {"E1_one_junction_hand_worked", E1_one_junction_hand_worked},
    {"E2_several_junctions_share_one_surface", E2_several_junctions_share_one_surface},
    {"E3_dry_cell", E3_dry_cell},
    {"E4_A_zero", E4_A_zero},
    {"E5_level_exactly_at_rim", E5_level_exactly_at_rim},
    {"E6_limiter_drains_to_zero", E6_limiter_drains_to_zero},
    {"E7_P_over_two_steps_different_length", E7_P_over_two_steps_different_length},
};

/** Runs the test named in argv[1], or every test; exits 1 on any failure. */
int main(int argc, char** argv)
{
    bool ran = false;
    for (const auto& t : kTests) {
        if (argc > 1 && std::strcmp(argv[1], t.name) != 0) continue;
        ran = true;
        t.fn();
    }
    if (argc > 1 && !ran) {
        std::fprintf(stderr, "unknown test: %s\n", argv[1]);
        return 2;
    }
    if (g_failures) {
        std::fprintf(stderr, "FAIL: %d of %d checks\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: %d checks\n", g_checks);
    return 0;
}
