/*
 * oracle.c -- the AC-F1-1 harness over test/coupled_case_node_volume.
 *
 * Drives the fork's SWMM library with ONE routing step per print interval
 * (dt2D = the fixture's REPORT_STEP) and, after every swmm_step, prints beside the
 * capture's per-node sums exactly the engine reads the acceptance test compares
 * them against: NODE_DEPTH, NODE_VOLUME and NODE_INFLOW.
 *
 *   oracle <inp> <rpt> <out> [tsv|-] [capture 0|1] [dt2D sec]
 *
 * One row per non-outfall node per advancing step, sixteen fields:
 *
 *   step dt node depth vol inflow dv dvol dlink vin vout path3 bn bs bf full_depth
 *
 * The step -1 rows are the state after swmm_start: the "before" side of the first
 * step's differences. Feet and ft3 (the case runs in CFS, so UCF is 1 and
 * swmm_getValue returns the same numbers the capture sums).
 *
 * Built twice by test/test_review_f1_node_volume.py: against the chunk's library,
 * and with -DNO_CAPTURE against the library of the tree before the chunk, where
 * the capture entry points do not exist and only the run's .rpt/.out are wanted.
 *
 * Paths are passed relative and the working directory is a short one under /tmp:
 * swmm_open's getAbsolutePath hands realpath a buffer that a deep worktree path
 * overflows (glibc aborts in __realpath_chk), so a harness must never resolve the
 * case through its in-tree path.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "swmm5.h"

#define MAXN 512

static void fail(const char *what)
{
    char msg[512];
    swmm_getError(msg, (int)sizeof msg);
    fprintf(stderr, "%s: %s\n", what, msg);
    exit(2);
}

int main(int argc, char **argv)
{
    int k, step = 0, n, w = 0, c = 0, p = 0, capture;
    double elapsed = 0.0, prev, dt, crown;
    double fdepth[MAXN], flat[5 * MAXN], path3[MAXN];
    int br[3 * MAXN];
    FILE *tsv = NULL;

    if (argc < 4)
    {
        fprintf(stderr, "usage: %s <inp> <rpt> <out> [tsv|-] [capture 0|1] [dt2D sec]\n", argv[0]);
        return 2;
    }
    capture = (argc > 5) ? atoi(argv[5]) : 1;
    dt = (argc > 6) ? atof(argv[6]) : 10.0;
    if (argc > 4 && strcmp(argv[4], "-") != 0)
    {
        tsv = fopen(argv[4], "w");
        if (!tsv) { perror("cannot write the step table"); return 2; }
    }

    if (swmm_open(argv[1], argv[2], argv[3]) != 0) fail("swmm_open");
#ifndef NO_CAPTURE
    if (capture) swmm_setNodeVolumeCapture(1);
#endif
    n = swmm_getNonOutfallNodeCount();
    if (n <= 0 || n > MAXN)
    {
        fprintf(stderr, "unexpected non-outfall node count %d\n", n);
        return 2;
    }
    if (swmm_start(0) != 0) fail("swmm_start");

    /* the conduit's full depth: the crown above a node's invert is its link offset
       plus this, and the case's [CONDUITS] offsets are 0 */
    crown = swmm_getValue(swmm_LINK_FULLDEPTH, 0);
    for (k = 0; k < n; ++k) fdepth[k] = swmm_getValue(swmm_NODE_MAXDEPTH, k);
    if (tsv) fprintf(tsv, "# n=%d dt=%.17g crown=%.17g capture=%d\n", n, dt, crown, capture);

#ifndef NO_CAPTURE
    if (!capture && tsv)
    {
        /* the off state records nothing: the getters write no value and say so */
        w = swmm_getNodeVolumeStep(flat, 5 * MAXN);
        c = swmm_getNodeVolumeBranches(br, 3 * MAXN);
        fprintf(tsv, "# off w=%d c=%d\n", w, c);
    }
#endif

    for (k = 0; k < n; ++k)
    {
        if (!tsv) continue;
        /* step dt node depth vol inflow, then dv dvol dlink vin vout path3, then the
           three branch counts, then the node's rim */
        fprintf(tsv, "-1 0 %d %.17g %.17g %.17g 0 0 0 0 0 0 0 0 0 %.17g\n", k,
                swmm_getValue(swmm_NODE_DEPTH, k), swmm_getValue(swmm_NODE_VOLUME, k),
                swmm_getValue(swmm_NODE_INFLOW, k), fdepth[k]);
    }

    for (;;)
    {
        prev = elapsed;
        swmm_step(&elapsed, NULL, NULL, dt);
        if (elapsed <= prev) break;     /* the call that ends the run advanced nothing */
        const double secs = (elapsed - prev) * 86400.0;
#ifndef NO_CAPTURE
        if (capture)
        {
            w = swmm_getNodeVolumeStep(flat, 5 * MAXN);
            c = swmm_getNodeVolumeBranches(br, 3 * MAXN);
            p = swmm_getNodeStepDiagnostics(path3, MAXN);
            if (w != n || c != n || p != n)
            {
                fprintf(stderr, "step %d: the getters wrote %d/%d/%d values for %d nodes\n",
                        step, w, c, p, n);
                return 3;
            }
        }
        else
        {
            for (k = 0; k < 5 * n; ++k) flat[k] = 0.0;
            for (k = 0; k < 3 * n; ++k) br[k] = 0;
            for (k = 0; k < n; ++k) path3[k] = 0.0;
        }
#endif
        for (k = 0; k < n; ++k)
        {
            if (!tsv) continue;
            fprintf(tsv,
                    "%d %.17g %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %d %d %d %.17g\n",
                    step, secs, k,
                    swmm_getValue(swmm_NODE_DEPTH, k), swmm_getValue(swmm_NODE_VOLUME, k),
                    swmm_getValue(swmm_NODE_INFLOW, k),
                    flat[5 * k], flat[5 * k + 1], flat[5 * k + 2],
                    flat[5 * k + 3], flat[5 * k + 4], path3[k],
                    br[3 * k], br[3 * k + 1], br[3 * k + 2], fdepth[k]);
        }
        ++step;
    }

    if (swmm_end() != 0) fail("swmm_end");
    if (swmm_close() != 0) fail("swmm_close");
    if (tsv) fclose(tsv);
    return 0;
}
