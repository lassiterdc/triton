/*
 * openloop_driver.c -- the open-loop driver of the coupled solver's SWMM side (DR-6).
 *
 * pyswmm and swmm-toolkit cannot call the fork's swmm_step(elapsed, exchange_q, newDepth, dt2D),
 * and a resume replay refuses a changed sub-step flag, so this driver links the fork's SWMM
 * library directly, reads the exchange series a coupled run recorded
 * (<name>_exchange_replay.bin, header V2 or V3) and, when the run had driven outfalls, its
 * outfall_stage.bin with the outfall_stage.nodes sidecar, and calls swmm_step once per record.
 * The recorded series is one input; an ARM changes exactly one input beside it:
 *
 *   recorded   each record's dt is one swmm_step, as the coupled run took it (the base arm)
 *   substep4   each record's dt is split into four equal swmm_steps of dt/4. Every sub-step gets
 *              the record's exchange FLOW q (a rate, so the volume over the record is q x dt, not
 *              4 x q x dt) and holds the record's outfall stages unchanged
 *   ponding    the recorded arm with swmm_setStockPonding(1) (DR-3), canPond following the
 *              node's AllowPonding and pondedArea
 *   zeroexch   the recorded arm with every exchange flow set to 0
 *
 * The recorded series is identical across arms by construction: the same bytes are read and the
 * same stage is set at every sub-step. The setter that drives an outfall's stage is the one the
 * coupled solver uses, swmm_setValue(swmm_NODE_HEAD, node, stage), the stage in the model's
 * length unit (a US model's metres divided by 0.3048; src/swmm_triton.h driven_stage_to_model_units).
 *
 *   openloop_driver --inp F --rpt F --out F --replay F --log F [--arm NAME]
 *                   [--coupled-nodes F] [--stage F --stage-nodes F]
 *                   [--book-surface-flood 0|1] [--report-prefix P]
 *
 * --coupled-nodes names the coupling nodes one per line (a ';' line is a comment), in the
 * order of the recorded exchange slots, which is SWMM node-index order; without it the slots
 * are every non-outfall node, which must equal the file's node count. The coupled run's
 * swmm_substep flag is read from the replay header (V3 bit 0) and handed to the engine in every
 * arm, because it is a property of the recorded series, not an input an arm varies.
 *
 * The log (TSV; '#' lines carry key=value metadata):
 *   R rec dt nsub                   one per record: its dt and the number of swmm_steps taken
 *   E rec slot vol                  one per record and slot: the volume handed to the engine,
 *                                   the sum over the record's steps of q_applied x step_dt
 *   T rec sub node stage_set stage_read
 *                                   one per step and driven outfall: the stage handed to the setter
 *                                   (model length unit) and the engine's head read back after the step; the
 *                                   readback is a diagnostic, since SWMM's outfall rule lifts an outfall's
 *                                   depth above its fixed stage while its link discharges critically
 *   C rec sub elapsed_s             the engine clock after the step, in seconds
 * Exit codes: 0 ran, 2 bad arguments or files, 3 the engine refused a call.
 *
 * Capture files. swmm_setNodeVolumeCapture(1) is set before the first step, and after every step the
 * driver reads swmm_getStepDiagnostics, swmm_getNonConvergedNodes, swmm_getSubstepDiagnostics,
 * swmm_getNodeVolumeStep and swmm_getNodeVolumeBranches. It writes, into the directory of --out,
 * the four files reduce_analysis.py load_pair requires, in the coupled solver's byte layouts:
 *   swmm_step_diag.bin + swmm_node_diag.nodes    one record per recorded record, stamped with its
 *                                                end time; DSP1, or DSP2 when the replay header's
 *                                                substep flag is set or the arm is substep4. The
 *                                                substep4 arm writes ONE record per recorded record
 *                                                (n_substeps 4): trials and path-3 sums are summed
 *                                                over its four steps, the non-converged nodes are
 *                                                their union, the link volume the last step's
 *   swmm_node_volume.bin + swmm_node_volume.nodes one record per print interval, stamped with the
 *                                                interval's end time, summed over every swmm_step
 * Both sidecars list the non-outfall node names in SWMM node-index order. A record's end time is the
 * stage file's stamp when --stage is given, else the running sum of the recorded dt.
 * --print-interval S (seconds) sets the node-volume interval; the replay file does not carry it, so
 * without the option every recorded record closes its own interval. At the end of the series a
 * partial interval holding a step is written, as the coupled solver's tail does.
 *
 * Paths: swmm_open resolves paths through getAbsolutePath, which overflows its buffer on a long
 * path, so a caller hands this driver short absolute paths.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "swmm5.h"

/* routing_setCouplingNodes is not part of swmm5.h: the coupled solver declares it extern "C"
   (src/swmm_triton.h) and calls it after every swmm_open, before any step. */
extern int routing_setCouplingNodes(const int *nodeIndex, int n);

#define MAGIC_V2 0x53574D32
#define MAGIC_V3 0x53574D33
#define MAGIC_STAGE 0x444F5331
#define FLAG_SUBSTEP 1
#define MAXNAME 1024

enum { ARM_RECORDED, ARM_SUBSTEP4, ARM_PONDING, ARM_ZEROEXCH };

/* --- the capture files the coupled solver writes (swmm_diag_steps, swmm_diag_node_volume): the
   16-byte header {magic, version 1, value width 8, n_items} of src/diag_log.h, then the records
   of src/swmm_triton.h encode_step_diag_record{,_v2} and node_volume_interval_t::take, in native
   (little-endian) byte order. The getters are read after every swmm_step, never before. --- */
#define MAGIC_DSP1 0x44535031
#define MAGIC_DSP2 0x44535032
#define MAGIC_DNV1 0x444E5631

static void die(const char *what);

static struct
{
    int n;                       /* non-outfall node count */
    int dsp2;                    /* swmm_step_diag.bin carries DSP2 records */
    FILE *fstep, *fvol;
    double *vbuf;                /* swmm_getNodeVolumeStep: 5 values per node, node-major */
    int *brbuf;                  /* swmm_getNodeVolumeBranches: 3 per node, node-major */
    int *ordbuf;                 /* swmm_getNonConvergedNodes */
    double *sum;                 /* interval sums, 5 columns of n (dv, dvol, dlink, vin, vout) */
    int32_t *brsum;              /* interval sums, 3 columns of n (normal, surcharged, flooded) */
    unsigned char *nc;           /* nodes non-converged in any step of the current record */
    long vsteps;                 /* swmm_steps added to the interval sums */
    int trials, nc_steps, nsub, ncsub;
    double p3p, p3n, lv, clock;
    long pid;                    /* print instants closed */
} cap;

static void put(FILE *f, const void *p, size_t bytes)
{
    if (bytes > 0 && fwrite(p, 1, bytes, f) != bytes) die("cannot write a capture file");
}

static void put_header(FILE *f, int32_t magic, int32_t n_items)
{
    const int32_t h[4] = { magic, 1, 8, n_items };
    put(f, h, sizeof h);
}

/* The non-outfall node names in SWMM node-index order, one per line, to both sidecars. */
static void cap_write_sidecars(const char *dir)
{
    static const char *files[2] = { "swmm_node_diag.nodes", "swmm_node_volume.nodes" };
    int j, i, total = swmm_getCount(swmm_NODE);
    char path[4600], name[MAXNAME];
    for (j = 0; j < 2; ++j)
    {
        FILE *f;
        snprintf(path, sizeof path, "%s/%s", dir, files[j]);
        f = fopen(path, "w");
        if (!f) die("cannot write a node sidecar");
        for (i = 0; i < total; ++i)
        {
            if ((int)swmm_getValue(swmm_NODE_TYPE, i) == swmm_OUTFALL) continue;
            name[0] = '\0';
            swmm_getName(swmm_NODE, i, name, (int)sizeof name);
            fprintf(f, "%s\n", name);
        }
        if (fclose(f) != 0) die("cannot write a node sidecar");
    }
}

/* Opens the four files in the directory of the SWMM .out file; call after swmm_start. */
static void cap_open(const char *outpath, int dsp2)
{
    char dir[4096], path[4600];
    const char *slash = strrchr(outpath, '/');
    size_t len = slash ? (size_t)(slash - outpath) : 0;
    if (len >= sizeof dir) die("the --out path is too long");
    if (slash) { memcpy(dir, outpath, len); dir[len] = '\0'; if (len == 0) strcpy(dir, "/"); }
    else strcpy(dir, ".");

    cap.n = swmm_getNonOutfallNodeCount();
    if (cap.n <= 0) die("the model lists no non-outfall node to capture");
    cap.dsp2 = dsp2;
    cap.vbuf = (double *)calloc(5 * (size_t)cap.n, sizeof(double));
    cap.brbuf = (int *)calloc(3 * (size_t)cap.n, sizeof(int));
    cap.ordbuf = (int *)calloc((size_t)cap.n, sizeof(int));
    cap.sum = (double *)calloc(5 * (size_t)cap.n, sizeof(double));
    cap.brsum = (int32_t *)calloc(3 * (size_t)cap.n, sizeof(int32_t));
    cap.nc = (unsigned char *)calloc((size_t)cap.n, 1);
    cap_write_sidecars(dir);
    snprintf(path, sizeof path, "%s/swmm_step_diag.bin", dir);
    cap.fstep = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/swmm_node_volume.bin", dir);
    cap.fvol = fopen(path, "wb");
    if (!cap.fstep || !cap.fvol) die("cannot write a capture file");
    put_header(cap.fstep, dsp2 ? MAGIC_DSP2 : MAGIC_DSP1, 0);
    put_header(cap.fvol, MAGIC_DNV1, cap.n);
}

static void cap_begin_record(void)
{
    cap.trials = cap.nc_steps = cap.nsub = cap.ncsub = 0;
    cap.p3p = cap.p3n = cap.lv = cap.clock = 0.0;
}

/* Reads every capture getter after one swmm_step: the step record's parts accumulate over the
   record's steps (one, or four in the substep4 arm), the node volumes over the interval. */
static void cap_after_step(void)
{
    const int n = cap.n;
    int t = 0, nnc = 0, g, ns = 0, nns = 0, w, c, k;
    double pp = 0.0, pn = 0.0, lv = 0.0, clk = 0.0;

    swmm_getStepDiagnostics(&t, &nnc, &pp, &pn, &lv);
    g = swmm_getNonConvergedNodes(cap.ordbuf, n);
    if (g < 0) g = 0;
    for (k = 0; k < g; ++k)
    {
        if (cap.ordbuf[k] < 0 || cap.ordbuf[k] >= n) die("a non-converged node ordinal lies outside the non-outfall node range");
        cap.nc[cap.ordbuf[k]] = 1;
    }
    swmm_getSubstepDiagnostics(&ns, &nns, &clk);
    cap.trials += t;
    cap.p3p += pp;
    cap.p3n += pn;
    cap.lv = lv;                       /* a state, not a flow: the last step's */
    if (g > 0) ++cap.nc_steps;
    cap.nsub += ns;
    cap.ncsub += nns;
    cap.clock = clk;

    w = swmm_getNodeVolumeStep(cap.vbuf, 5 * n);
    if (w < 0) memset(cap.vbuf, 0, 5 * (size_t)n * sizeof(double));      /* no dynamic wave solution: zero by contract */
    else if (w != n) { fprintf(stderr, "swmm_getNodeVolumeStep wrote %d of %d nodes\n", w, n); exit(3); }
    c = swmm_getNodeVolumeBranches(cap.brbuf, 3 * n);
    if (c < 0) memset(cap.brbuf, 0, 3 * (size_t)n * sizeof(int));
    else if (c != n) { fprintf(stderr, "swmm_getNodeVolumeBranches wrote %d of %d nodes\n", c, n); exit(3); }
    for (k = 0; k < n; ++k)
    {
        int j;
        for (j = 0; j < 5; ++j) cap.sum[(size_t)j * n + k] += cap.vbuf[5 * k + j];
        for (j = 0; j < 3; ++j) cap.brsum[(size_t)j * n + k] += cap.brbuf[3 * k + j];
    }
    ++cap.vsteps;
}

/* One swmm_step_diag.bin record per recorded record, stamped with its end time. Under DSP2 the
   sub-step counts are the engine's own when the record is one swmm_step, and the record's
   swmm_steps (n_substeps) and those that ended non-converged (n_nonconv_substeps) in the
   substep4 arm. A record lists the union of the nodes non-converged in any of its steps. */
static void cap_end_record(double t_end, double dt, int nsub, int substep4)
{
    int32_t trials = (int32_t)cap.trials, nnc = 0, nsb, nnsb, k;
    int32_t *ord = (int32_t *)malloc((size_t)cap.n * sizeof(int32_t));
    for (k = 0; k < cap.n; ++k)
        if (cap.nc[k]) { ord[nnc++] = k; cap.nc[k] = 0; }
    put(cap.fstep, &t_end, 8);
    put(cap.fstep, &dt, 8);
    put(cap.fstep, &trials, 4);
    put(cap.fstep, &nnc, 4);
    put(cap.fstep, &cap.p3p, 8);
    put(cap.fstep, &cap.p3n, 8);
    put(cap.fstep, &cap.lv, 8);
    if (cap.dsp2)
    {
        nsb = substep4 ? (int32_t)nsub : (int32_t)cap.nsub;
        nnsb = substep4 ? (int32_t)cap.nc_steps : (int32_t)cap.ncsub;
        put(cap.fstep, &nsb, 4);
        put(cap.fstep, &nnsb, 4);
        put(cap.fstep, &cap.clock, 8);
    }
    put(cap.fstep, ord, (size_t)nnc * 4);
    free(ord);
}

/* One swmm_node_volume.bin record: the interval's end time, then the five volume columns (ft3)
   and three branch-count columns, each over the n nodes; the sums restart at zero. */
static void cap_flush_interval(double t_end)
{
    put(cap.fvol, &t_end, 8);
    put(cap.fvol, cap.sum, 5 * (size_t)cap.n * sizeof(double));
    put(cap.fvol, cap.brsum, 3 * (size_t)cap.n * sizeof(int32_t));
    memset(cap.sum, 0, 5 * (size_t)cap.n * sizeof(double));
    memset(cap.brsum, 0, 3 * (size_t)cap.n * sizeof(int32_t));
    cap.vsteps = 0;
}

/* The coupled solver closes an interval at the record whose end reaches the next print instant
   (its drain makes that record end exactly there). Without --print-interval, which the recorded
   series does not carry, every record closes its own interval. */
static void cap_close_interval_if_due(double t_end, double print_interval)
{
    if (!(print_interval > 0.0)) { cap_flush_interval(t_end); return; }
    if (t_end >= print_interval * (double)(cap.pid + 1) - 1e-6)
    {
        cap_flush_interval(t_end);
        cap.pid = (long)floor(t_end / print_interval + 1e-6);
    }
}

/* The final partial interval, under the same rule as the solver's tail: only if it holds a step. */
static void cap_close(double t_end)
{
    if (cap.vsteps > 0) cap_flush_interval(t_end);
    if (fclose(cap.fstep) != 0 || fclose(cap.fvol) != 0) die("cannot write a capture file");
}

static void fail_engine(const char *what, int rc)
{
    char msg[512];
    msg[0] = '\0';
    swmm_getError(msg, (int)sizeof msg);
    fprintf(stderr, "%s returned %d: %s\n", what, rc, msg);
    exit(3);
}

static void die(const char *what)
{
    fprintf(stderr, "openloop_driver: %s\n", what);
    exit(2);
}

/* The coupling or outfall names of a file, one per line; returns the count (names is malloc'd). */
static int read_names(const char *path, char ***names)
{
    FILE *f = fopen(path, "r");
    char line[MAXNAME];
    int n = 0, cap = 16;
    if (!f) { fprintf(stderr, "openloop_driver: cannot read %s\n", path); exit(2); }
    *names = (char **)malloc(cap * sizeof(char *));
    while (fgets(line, sizeof line, f))
    {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' || line[len - 1] == ' ' ||
                           line[len - 1] == '\t')) line[--len] = '\0';
        if (len == 0 || line[0] == ';') continue;
        if (n == cap) { cap *= 2; *names = (char **)realloc(*names, cap * sizeof(char *)); }
        (*names)[n++] = strdup(line);
    }
    fclose(f);
    return n;
}

static int read_i32(FILE *f, int32_t *v)
{
    return fread(v, sizeof *v, 1, f) == 1;
}

/* One value of the file's stored width, widened to double. */
static int read_value(FILE *f, int width, double *v)
{
    if (width == 4)
    {
        float x;
        if (fread(&x, 4, 1, f) != 1) return 0;
        *v = (double)x;
        return 1;
    }
    return fread(v, 8, 1, f) == 1;
}

int main(int argc, char **argv)
{
    const char *inp = NULL, *rpt = NULL, *out = NULL, *replay = NULL, *logp = NULL;
    const char *coupled_file = NULL, *stage_file = NULL, *stage_nodes_file = NULL;
    const char *prefix = "";
    const char *arm_name = "recorded";
    int arm = ARM_RECORDED, book = 0;
    int i, k, n, rc;
    int32_t magic, nfile, width, flags = 0;
    FILE *fr, *fs = NULL, *fl;
    char **cnames = NULL, **snames = NULL;
    int *slot_node, *drv_node = NULL;
    int n_drv = 0, nsub, us;
    double *q, *qapp, *newdepth, *vol, *stage = NULL, *stage_set_buf = NULL;
    double dt, elapsed = 0.0, stage_dt = 0.0, stage_t = 0.0;
    long rec = 0;
    int ended = 0, substep;
    double print_interval = 0.0, t_end = 0.0, cum_t = 0.0;

    for (i = 1; i < argc; i += 2)
    {
        const char *key = argv[i];
        if (i + 1 >= argc) die("every option takes a value");
        if (!strcmp(key, "--inp")) inp = argv[i + 1];
        else if (!strcmp(key, "--rpt")) rpt = argv[i + 1];
        else if (!strcmp(key, "--out")) out = argv[i + 1];
        else if (!strcmp(key, "--replay")) replay = argv[i + 1];
        else if (!strcmp(key, "--log")) logp = argv[i + 1];
        else if (!strcmp(key, "--arm")) arm_name = argv[i + 1];
        else if (!strcmp(key, "--coupled-nodes")) coupled_file = argv[i + 1];
        else if (!strcmp(key, "--stage")) stage_file = argv[i + 1];
        else if (!strcmp(key, "--stage-nodes")) stage_nodes_file = argv[i + 1];
        else if (!strcmp(key, "--book-surface-flood")) book = atoi(argv[i + 1]);
        else if (!strcmp(key, "--report-prefix")) prefix = argv[i + 1];
        else if (!strcmp(key, "--print-interval")) print_interval = atof(argv[i + 1]);
        else { fprintf(stderr, "openloop_driver: unknown option %s\n", key); return 2; }
    }
    if (!inp || !rpt || !out || !replay || !logp) die("--inp, --rpt, --out, --replay and --log are required");
    if (!strcmp(arm_name, "recorded")) arm = ARM_RECORDED;
    else if (!strcmp(arm_name, "substep4")) arm = ARM_SUBSTEP4;
    else if (!strcmp(arm_name, "ponding")) arm = ARM_PONDING;
    else if (!strcmp(arm_name, "zeroexch")) arm = ARM_ZEROEXCH;
    else die("--arm is one of recorded, substep4, ponding, zeroexch");
    if ((stage_file != NULL) != (stage_nodes_file != NULL)) die("--stage and --stage-nodes go together");

    /* --- the recorded exchange series: header, then {dt, q[n]} per record --- */
    fr = fopen(replay, "rb");
    if (!fr) die("cannot read the replay file");
    if (!read_i32(fr, &magic) || !read_i32(fr, &nfile) || !read_i32(fr, &width))
        die("the replay file is shorter than its header");
    if (magic != MAGIC_V2 && magic != MAGIC_V3) die("the replay file's magic is neither V2 nor V3");
    if (magic == MAGIC_V3 && !read_i32(fr, &flags)) die("the V3 replay header is cut");
    if (width != 4 && width != 8) die("the replay file's value width is neither 4 nor 8");
    if (nfile <= 0) die("the replay file holds no exchange node");
    if ((flags & ~FLAG_SUBSTEP) != 0) die("the replay header sets a coupling flag this driver does not know");
    substep = (flags & FLAG_SUBSTEP) != 0;
    n = nfile;

    if (swmm_open(inp, rpt, out) != 0) fail_engine("swmm_open", 1);
    if (swmm_start(1) != 0) fail_engine("swmm_start", 1);

    /* --- the coupling slots, in SWMM node-index order, as the coupled solver builds them --- */
    slot_node = (int *)malloc(n * sizeof(int));
    if (coupled_file)
    {
        int cn = read_names(coupled_file, &cnames);
        if (cn != n) { fprintf(stderr, "openloop_driver: %s names %d nodes, the replay file %d\n", coupled_file, cn, n); return 2; }
        for (k = 0; k < n; ++k)
        {
            slot_node[k] = swmm_getIndex(swmm_NODE, cnames[k]);
            if (slot_node[k] < 0) { fprintf(stderr, "openloop_driver: %s is not a node of the model\n", cnames[k]); return 2; }
            if (k > 0 && slot_node[k] <= slot_node[k - 1]) die("the coupling nodes are not in strictly increasing node-index order");
        }
    }
    else
    {
        int cnt = 0, total = swmm_getCount(swmm_NODE);
        for (k = 0; k < total; ++k)
            if ((int)swmm_getValue(swmm_NODE_TYPE, k) != swmm_OUTFALL)
            {
                if (cnt < n) slot_node[cnt] = k;
                ++cnt;
            }
        if (cnt != n) { fprintf(stderr, "openloop_driver: the model has %d non-outfall nodes, the replay file %d: pass --coupled-nodes\n", cnt, n); return 2; }
    }
    rc = routing_setCouplingNodes(slot_node, n);
    if (rc != 0) fail_engine("routing_setCouplingNodes", rc);
    swmm_setCoupledSubstep(substep);
    swmm_setSurfaceFloodBooking(book);
    swmm_setStockPonding(arm == ARM_PONDING ? 1 : 0);
    swmm_setNodeVolumeCapture(1);                       /* records only; no hydraulic value changes */
    cap_open(out, substep || arm == ARM_SUBSTEP4);

    us = ((int)swmm_getValue(swmm_FLOWUNITS, 0) >= swmm_CFS && (int)swmm_getValue(swmm_FLOWUNITS, 0) <= swmm_MGD);

    /* --- the driven outfalls' recorded stages --- */
    if (stage_file)
    {
        int32_t smagic, sver, swidth, sn;
        n_drv = read_names(stage_nodes_file, &snames);
        fs = fopen(stage_file, "rb");
        if (!fs) die("cannot read the stage file");
        if (!read_i32(fs, &smagic) || !read_i32(fs, &sver) || !read_i32(fs, &swidth) || !read_i32(fs, &sn))
            die("the stage file is shorter than its header");
        if (smagic != MAGIC_STAGE) die("the stage file's magic is not DOS1");
        if (swidth != 8) die("the stage file's value width is not 8");
        if (sn != n_drv) die("the stage file's item count differs from its node list");
        drv_node = (int *)malloc(n_drv * sizeof(int));
        for (k = 0; k < n_drv; ++k)
        {
            drv_node[k] = swmm_getIndex(swmm_NODE, snames[k]);
            if (drv_node[k] < 0 || (int)swmm_getValue(swmm_NODE_TYPE, drv_node[k]) != swmm_OUTFALL)
            { fprintf(stderr, "openloop_driver: %s is not an outfall of the model\n", snames[k]); return 2; }
        }
        stage = (double *)malloc(3 * n_drv * sizeof(double));
        stage_set_buf = (double *)malloc(n_drv * sizeof(double));
    }

    q = (double *)malloc(n * sizeof(double));
    qapp = (double *)malloc(n * sizeof(double));
    vol = (double *)malloc(n * sizeof(double));
    newdepth = (double *)malloc(n * sizeof(double));

    fl = fopen(logp, "w");
    if (!fl) die("cannot write the log");
    fprintf(fl, "# arm=%s n_slots=%d n_driven=%d width=%d flags=%d ponding=%d book=%d us=%d\n",
            arm_name, n, n_drv, (int)width, (int)flags, arm == ARM_PONDING, book, us);

    for (;;)
    {
        if (!read_value(fr, width, &dt)) break;                      /* end of the series */
        for (k = 0; k < n; ++k)
            if (!read_value(fr, width, &q[k])) die("the replay file ends inside a record");
        if (fs)
        {
            if (fread(&stage_t, 8, 1, fs) != 1 || fread(&stage_dt, 8, 1, fs) != 1 ||
                fread(stage, 8, 3 * n_drv, fs) != (size_t)(3 * n_drv))
                die("the stage file ends before the replay file does");
            /* the stage file pairs record for record; its dt is a double where the replay's is value_t */
            if (fabs(stage_dt - dt) > (width == 4 ? 1e-6 : 1e-12) * fabs(dt))
            { fprintf(stderr, "openloop_driver: record %ld: stage dt %.17g differs from replay dt %.17g\n", rec, stage_dt, dt); return 2; }
        }
        for (k = 0; k < n; ++k)
        {
            qapp[k] = (arm == ARM_ZEROEXCH) ? 0.0 : q[k];
            vol[k] = 0.0;
        }

        nsub = (arm == ARM_SUBSTEP4) ? 4 : 1;
        cap_begin_record();
        {
            const double sub_dt = dt / nsub;
            int s;
            for (s = 0; s < nsub; ++s)
            {
                double prev_clock = elapsed;
                for (k = 0; k < n_drv; ++k)
                {
                    stage_set_buf[k] = us ? stage[k] / 0.3048 : stage[k];
                    swmm_setValue(swmm_NODE_HEAD, drv_node[k], stage_set_buf[k]);
                }
                rc = swmm_step(&elapsed, qapp, newdepth, sub_dt);
                if (rc != 0) fail_engine("swmm_step", rc);
                if (elapsed <= 0.0 || elapsed < prev_clock) { ended = 1; break; }   /* the call that ends the run advanced nothing */
                cap_after_step();
                for (k = 0; k < n; ++k) vol[k] += qapp[k] * sub_dt;
                for (k = 0; k < n_drv; ++k)
                    fprintf(fl, "T\t%ld\t%d\t%d\t%.17g\t%.17g\n", rec, s, k, stage_set_buf[k],
                            swmm_getValue(swmm_NODE_HEAD, drv_node[k]));
                fprintf(fl, "C\t%ld\t%d\t%.17g\n", rec, s, elapsed * 86400.0);
            }
        }
        if (ended) break;
        fprintf(fl, "R\t%ld\t%.17g\t%d\n", rec, dt, nsub);
        for (k = 0; k < n; ++k) fprintf(fl, "E\t%ld\t%d\t%.17g\n", rec, k, vol[k]);
        /* the record's end time: the stage file stamps it with the coupled run's own simtime + dt;
           without one it is the running sum of the recorded dt */
        cum_t += dt;
        t_end = fs ? stage_t : cum_t;
        cap_end_record(t_end, dt, nsub, arm == ARM_SUBSTEP4);
        cap_close_interval_if_due(t_end, print_interval);
        ++rec;
    }
    cap_close(t_end);
    fprintf(fl, "# records=%ld ended_by_engine=%d\n", rec, ended);
    fclose(fl);
    fclose(fr);
    if (fs) fclose(fs);

    rc = swmm_end();
    if (rc != 0) fail_engine("swmm_end", rc);
    rc = swmm_report(prefix);
    if (rc != 0) fail_engine("swmm_report", rc);
    rc = swmm_close();
    if (rc != 0) fail_engine("swmm_close", rc);
    return 0;
}
