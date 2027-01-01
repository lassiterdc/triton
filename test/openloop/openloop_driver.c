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
 *                   [--book-surface-flood 0|1] [--node-area-mean 0|1] [--report-prefix P]
 *                   [--print-interval S]
 *                   [--node-trace F] [--substeps N] [--exchange-circshift K]
 *                   [--exchange-reverse] [--exchange-frontload] [--exchange-backload]
 *
 * --coupled-nodes names the coupling nodes one per line (a ';' line is a comment), in the
 * order of the recorded exchange slots, which is SWMM node-index order; without it the slots
 * are every non-outfall node, which must equal the file's node count. The coupled run's
 * swmm_substep flag is read from the replay header (V3 bit 0) and handed to the engine in every
 * arm, because it is a property of the recorded series, not an input an arm varies.
 *
 * --node-area-mean 0|1 (default 0) is swmm_node_area_mean, handed to swmm_setNodeAreaMean: 1
 * divides setNodeDepth's normal branch by the mean of the first trial's and the present trial's
 * surface areas (each raised to MinSurfArea) at a junction at or below its rim at the start of the
 * step and in the present trial. Anything else stops the driver.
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
 * --node-volume-exact 0|1 and --slot-full-area-flow 0|1 (default 0) are swmm_node_volume_exact and
 * swmm_slot_full_area_flow. --node-volume-parts N (0..15, a sum of SWMM_NODE_STORE_*) switches the parts
 * of the volume-exact update one by one; no cfg key can, and it excludes --node-volume-exact. With any
 * part on swmm_node_volume.bin is DNV4: DNV2 plus carry_end (ft3) and carry_level_max (ft), 8 + 116n bytes.
 * --test-slot-width R (0 <= R < 1, default 0) replaces the slot width above the crown cutoff (Sjoberg's, or the narrow one with
 * the slot part on) by the constant R x the pipe's maximum width, a test switch no cfg key sets; 0 leaves the run byte for byte unchanged.
 * --conduit-momentum 1 writes swmm_conduit_momentum.bin and .links (DCM1) as swmm_diag_conduit_momentum.
 * --save-snapshot F --stop-record N stops after N records and writes the engine's state snapshot F;
 * --load-snapshot F --skip-records N restores it and feeds the records after the first N. The resumed run
 * writes the capture records of its own steps; N closes a print window.
 *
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
 * --node-trace F (the swmm_diag_node_trace of the coupled solver) names the traced nodes, one per line
 * as --coupled-nodes does, none an outfall and none repeated. The driver sets swmm_setNodeTrace
 * before the first step and writes swmm_node_trace.bin (DNT1) and swmm_node_trace.nodes beside the
 * other captures: one record per routing step the engine ran, in the byte layout of src/swmm_triton.h
 * node_trace_record_bytes, 24 + 152n bytes for n traced nodes. The trace changes no hydraulic value.
 *
 * --test-ponded-state-consistent, --test-store-drop-booked, --test-min-surfarea-off and
 * --test-relaxation-converged (each 0 or 1, default 0) are the coupled solver's swmm_test_* keys:
 * the M4 test switches, each changing one term of the engine's setNodeDepth or getFloodedDepth.
 * --manhole-diameter D (metres, default 0) gives every coupling node the manhole diameter from
 * which swmm_setNodeEffectiveArea hands the engine A_eff = pi D^2 / 4; the ponded-state switch
 * needs it above zero. With every switch at 0 the run is bitwise equal to a run without them.
 *
 * --substeps N (an integer of 1 or more) splits every record's dt into N equal swmm_steps of dt/N, as the
 * substep4 arm does for N = 4 (--arm substep4 is --substeps 4; giving both with another N is refused). The
 * driver still writes ONE swmm_step_diag.bin record per recorded record, DSP2 with n_substeps N when N > 1.
 * Without the option, or with N = 1, the run is the recorded arm.
 *
 * --test-ponded-relaxed, --test-ponded-implicit and --test-crown-area-off (default 0) are the coupled
 * solver's swmm_test_ponded_relaxed (0 or 1), swmm_test_ponded_implicit (0, 1 or 2) and
 * swmm_test_crown_area_off (0 or 1), handed to swmm_setRepairSwitches. The two ponding switches need
 * --test-ponded-state-consistent 1 and exclude each other; with either on, swmm_node_volume.bin is DNV3
 * (8 + 112n bytes a record), DNV2 plus the two agreement columns of swmm_getNodeVolumeAgreement.
 *
 * Permutation arms (M5). --exchange-circshift K, --exchange-reverse, --exchange-frontload and
 * --exchange-backload reorder the recorded exchange in time inside each print window W (the records
 * between two print instants, the --print-interval windows the capture closes) at every coupling node, one
 * node at a time. At most one is given, and --print-interval is required: without it a window is one
 * record and there is nothing to reorder. The order arms are bare flags (an explicit 0 or 1 after one is
 * also read). The record's dt and the driven outfall stages stay where they are; what moves is the exchange
 * VOLUME q x dt, handed back as the flow volume / dt of the record it lands in, so a node's volume over W,
 * its volume into the sewer and its volume to the surface are unchanged (records of equal dt take the moved
 * flow itself, with no rounding, and K = 0 is the recorded series byte for byte):
 *   circshift K   record i takes the volume of record (i - K) mod m, m the window's record count
 *   reverse       record i takes the volume of record m - 1 - i
 *   frontload     the node's into-sewer (q > 0) volumes first, in recorded order, then the others in
 *                 recorded order
 *   backload      the others first, then the into-sewer volumes
 * A partial window at the end of the series is permuted over the records it holds.
 *
 * Applied exchange (M5 capture). swmm_exchange_applied.bin (DEA1, magic 0x44454131) is written for every
 * run, beside the other captures, and changes no hydraulic value. The header is {int32 magic, version 1,
 * value width 8, n_nodes, n_steps, n_windows} (24 bytes), then n_steps step records {f64 t_end,
 * f64[c] q_applied} (8 + 8c bytes, one per swmm_step, the flow handed to the engine in the engine's flow
 * unit, t_end the step's end time) and n_windows window records {f64 w_end, f64[c] vol_into_sewer,
 * f64[c] vol_to_surface} (8 + 16c bytes, one per print window, closing where the node-volume record
 * closes) over the c coupling slots (c = n_nodes, the replay file's slot count; the columns follow the slot
 * order, which is SWMM node-index order or the --coupled-nodes order, and no node-name sidecar is written for
 * this file: the names are that list, not swmm_node_volume.nodes, which holds every non-outfall node). A window's volumes are the sums over its
 * steps of max(q, 0) x step_dt and max(-q, 0) x step_dt (a positive q is an inflow to the sewer node), so
 * both are non-negative, in the engine's volume unit. The step count is not known until the end, so the
 * header is rewritten in place when the file is closed.
 *
 * The log's '# stage_sha256=' line is the sha256 of the driven outfalls' recorded stages the driver set,
 * record by record, as little-endian doubles in the stage file's own unit (none when there is no stage
 * file). It does not depend on the arm, so two arms that differ only in the exchange carry one digest.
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
/* the state snapshot of external/swmm/src/solver/snapshot.c, as src/swmm_triton.h declares it */
extern int snapshot_save(const char *path);
extern int snapshot_load(const char *path, char *errMsg, int errMsgLen);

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
#define MAGIC_DNV2 0x444E5632
#define MAGIC_DNV3 0x444E5633    /* DNV2 plus the two agreement columns, when a ponding switch is on */
#define MAGIC_DNV4 0x444E5634    /* DNV2 plus the two carried-water columns, under the volume-exact update */
#define MAGIC_DCM1 0x44434D31
#define MAGIC_DCA1 0x44434131
#define MAGIC_DEA1 0x44454131
#define DEA1_HEADER_BYTES 24

enum { PERM_NONE, PERM_CIRCSHIFT, PERM_REVERSE, PERM_FRONTLOAD, PERM_BACKLOAD };

static void die(const char *what);

static struct
{
    int n;                       /* non-outfall node count */
    int dsp2;                    /* swmm_step_diag.bin carries DSP2 records */
    FILE *fstep, *fvol;
    double *vbuf;                /* swmm_getNodeVolumeStep: 5 values per node, node-major */
    double *tbuf;                /* swmm_getNodeVolumeTerms: 6 values per node, node-major */
    int *brbuf;                  /* swmm_getNodeVolumeBranches: 3 per node, node-major */
    int *ordbuf;                 /* swmm_getNonConvergedNodes */
    double *sum;                 /* interval sums, 11 columns of n (dv, dvol, dlink, vin, vout, q_lost, d_drop, c_floor, gind_link, gind_lateral, gind_exchange) */
    int32_t *brsum;              /* interval sums, 3 columns of n (normal, surcharged, flooded) */
    int agree;                   /* swmm_node_volume.bin carries DNV3 records */
    int carried;                 /* swmm_node_volume.bin carries DNV4 records */
    double *cbuf;                /* swmm_getNodeCarry: 2 values per node */
    double *cend, *cmax;         /* the interval's carried water at its end and largest level */
    double *abuf, *amax;         /* swmm_getNodeVolumeAgreement and the interval's largest, one per node */
    int *nbuf;                   /* swmm_getNodeVolumeAgreement: steps over, one per node */
    int32_t *aover;              /* the interval's steps over, one per node */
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

/* The directory of the SWMM .out file, where every capture file goes. */
static void out_dir(const char *outpath, char *dir, size_t size)
{
    const char *slash = strrchr(outpath, '/');
    size_t len = slash ? (size_t)(slash - outpath) : 0;
    if (len >= size) die("the --out path is too long");
    if (slash) { memcpy(dir, outpath, len); dir[len] = '\0'; if (len == 0) strcpy(dir, "/"); }
    else strcpy(dir, ".");
}

/* Opens the four files in the directory of the SWMM .out file; call after swmm_start. */
static void cap_open(const char *outpath, int dsp2, int agree, int carried)
{
    char dir[4096], path[4600];
    out_dir(outpath, dir, sizeof dir);

    cap.n = swmm_getNonOutfallNodeCount();
    if (cap.n <= 0) die("the model lists no non-outfall node to capture");
    cap.dsp2 = dsp2;
    cap.vbuf = (double *)calloc(5 * (size_t)cap.n, sizeof(double));
    cap.tbuf = (double *)calloc(6 * (size_t)cap.n, sizeof(double));
    cap.brbuf = (int *)calloc(3 * (size_t)cap.n, sizeof(int));
    cap.ordbuf = (int *)calloc((size_t)cap.n, sizeof(int));
    cap.sum = (double *)calloc(11 * (size_t)cap.n, sizeof(double));
    cap.brsum = (int32_t *)calloc(3 * (size_t)cap.n, sizeof(int32_t));
    cap.nc = (unsigned char *)calloc((size_t)cap.n, 1);
    cap.agree = agree;
    cap.abuf = (double *)calloc((size_t)cap.n, sizeof(double));
    cap.amax = (double *)calloc((size_t)cap.n, sizeof(double));
    cap.nbuf = (int *)calloc((size_t)cap.n, sizeof(int));
    cap.aover = (int32_t *)calloc((size_t)cap.n, sizeof(int32_t));
    cap.carried = carried;
    cap.cbuf = (double *)calloc(2 * (size_t)cap.n, sizeof(double));
    cap.cend = (double *)calloc((size_t)cap.n, sizeof(double));
    cap.cmax = (double *)calloc((size_t)cap.n, sizeof(double));
    cap_write_sidecars(dir);
    snprintf(path, sizeof path, "%s/swmm_step_diag.bin", dir);
    cap.fstep = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/swmm_node_volume.bin", dir);
    cap.fvol = fopen(path, "wb");
    if (!cap.fstep || !cap.fvol) die("cannot write a capture file");
    put_header(cap.fstep, dsp2 ? MAGIC_DSP2 : MAGIC_DSP1, 0);
    put_header(cap.fvol, carried ? MAGIC_DNV4 : agree ? MAGIC_DNV3 : MAGIC_DNV2, cap.n);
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
    w = swmm_getNodeVolumeTerms(cap.tbuf, 6 * n);
    if (w < 0) memset(cap.tbuf, 0, 6 * (size_t)n * sizeof(double));
    else if (w != n) { fprintf(stderr, "swmm_getNodeVolumeTerms wrote %d of %d nodes\n", w, n); exit(3); }
    for (k = 0; k < n; ++k)
    {
        int j;
        for (j = 0; j < 5; ++j) cap.sum[(size_t)j * n + k] += cap.vbuf[5 * k + j];
        for (j = 0; j < 6; ++j) cap.sum[(size_t)(5 + j) * n + k] += cap.tbuf[6 * k + j];
        for (j = 0; j < 3; ++j) cap.brsum[(size_t)j * n + k] += cap.brbuf[3 * k + j];
    }
    if (cap.agree)
    {
        w = swmm_getNodeVolumeAgreement(cap.abuf, cap.nbuf, n);
        if (w < 0)                       /* no dynamic wave solution: zero by contract */
        {
            memset(cap.abuf, 0, (size_t)n * sizeof(double));
            memset(cap.nbuf, 0, (size_t)n * sizeof(int));
        }
        else if (w != n) { fprintf(stderr, "swmm_getNodeVolumeAgreement wrote %d of %d nodes\n", w, n); exit(3); }
        for (k = 0; k < n; ++k)
        {
            if (cap.abuf[k] > cap.amax[k]) cap.amax[k] = cap.abuf[k];
            cap.aover[k] += cap.nbuf[k];
        }
    }
    if (cap.carried)
    {
        w = swmm_getNodeCarry(cap.cbuf, 2 * n);
        if (w != n) { fprintf(stderr, "swmm_getNodeCarry wrote %d of %d nodes\n", w, n); exit(3); }
        for (k = 0; k < n; ++k)
        {
            cap.cend[k] = cap.cbuf[2 * k];
            if (cap.cbuf[2 * k + 1] > cap.cmax[k]) cap.cmax[k] = cap.cbuf[2 * k + 1];
        }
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

/* --- the conduit attribution (swmm_diag_conduit_attribution): swmm_conduit_attribution.bin, DCA1,
   in the coupled solver's layout (src/swmm_triton.h conduit_attribution_interval_t::take): per
   interval {f64 t_end, i32 n_steps, i32 reserved, nine f64[m] columns: v_start, v_end, h1_start,
   h1_end, h2_start, h2_end, attrib_end1, attrib_end2, abs_q_dt}. The start snapshot is the end
   snapshot of the interval's previous step (zero before the first), as the solver keeps it. --- */
static struct
{
    int on, m;
    FILE *f;
    double *snap, *att;          /* swmm_getConduitSnapshot / swmm_getConduitAttribution: 3 per conduit, node-major */
    double *prev, *start;        /* 3 per conduit (v, h1, h2): the last step's end / the interval's start */
    double *sum;                 /* 3 per conduit: attrib_end1, attrib_end2, abs_q_dt */
    int32_t nroute;              /* routing steps added to the interval */
    long steps;                  /* swmm_steps added to the interval */
} ca;

/* Switches the engine's capture on and opens swmm_conduit_attribution.bin and .links beside the
   .out file; call after swmm_start. */
static void ca_open(const char *outpath)
{
    char dir[4096], path[4600], name[MAXNAME];
    int *links, k;
    FILE *fl;
    size_t c3;

    if (swmm_setConduitAttribution(1) != 0) die("swmm_setConduitAttribution refused its argument");
    ca.m = swmm_getConduitCount();
    if (ca.m <= 0) die("the model lists no conduit to capture");
    c3 = 3 * (size_t)ca.m;
    links = (int *)malloc((size_t)ca.m * sizeof(int));
    if (swmm_getConduitLinks(links, ca.m) != ca.m) die("swmm_getConduitLinks did not write every conduit");
    out_dir(outpath, dir, sizeof dir);
    snprintf(path, sizeof path, "%s/swmm_conduit_attribution.links", dir);
    fl = fopen(path, "w");
    if (!fl) die("cannot write the conduit sidecar");
    for (k = 0; k < ca.m; ++k)
    {
        name[0] = '\0';
        swmm_getName(swmm_LINK, links[k], name, (int)sizeof name);
        fprintf(fl, "%s\n", name);
    }
    if (fclose(fl) != 0) die("cannot write the conduit sidecar");
    free(links);
    ca.snap = (double *)calloc(c3, sizeof(double));
    ca.att = (double *)calloc(c3, sizeof(double));
    ca.prev = (double *)calloc(c3, sizeof(double));
    ca.start = (double *)calloc(c3, sizeof(double));
    ca.sum = (double *)calloc(c3, sizeof(double));
    snprintf(path, sizeof path, "%s/swmm_conduit_attribution.bin", dir);
    ca.f = fopen(path, "wb");
    if (!ca.f) die("cannot write a capture file");
    put_header(ca.f, MAGIC_DCA1, ca.m);
    ca.on = 1;
}

/* Reads the conduit getters after one swmm_step. */
static void ca_after_step(void)
{
    const size_t c3 = 3 * (size_t)ca.m;
    int s, w, r;
    size_t k;

    if (!ca.on) return;
    s = swmm_getConduitSnapshot(ca.snap, (int)c3);
    if (s >= 0 && s != ca.m) { fprintf(stderr, "swmm_getConduitSnapshot wrote %d of %d conduits\n", s, ca.m); exit(3); }
    w = swmm_getConduitAttribution(ca.att, (int)c3);
    if (w < 0) memset(ca.att, 0, c3 * sizeof(double));       /* no dynamic wave solution: zero by contract */
    else if (w != ca.m) { fprintf(stderr, "swmm_getConduitAttribution wrote %d of %d conduits\n", w, ca.m); exit(3); }
    r = swmm_getConduitSteps();
    if (ca.steps == 0) memcpy(ca.start, ca.prev, c3 * sizeof(double));
    if (s >= 0) memcpy(ca.prev, ca.snap, c3 * sizeof(double));
    for (k = 0; k < c3; ++k) ca.sum[k] += ca.att[k];
    ca.nroute += r > 0 ? r : 0;
    ++ca.steps;
}

/* One swmm_conduit_attribution.bin record; the interval restarts and the end snapshot becomes the
   next start. */
static void ca_flush_interval(double t_end)
{
    const int32_t reserved = 0;
    double *col = (double *)malloc((size_t)ca.m * sizeof(double));
    int j, k;

    if (ca.steps == 0) memcpy(ca.start, ca.prev, 3 * (size_t)ca.m * sizeof(double));
    put(ca.f, &t_end, 8);
    put(ca.f, &ca.nroute, 4);
    put(ca.f, &reserved, 4);
    for (j = 0; j < 3; ++j)                                  /* v, h1, h2: each start then end */
    {
        for (k = 0; k < ca.m; ++k) col[k] = ca.start[3 * k + j];
        put(ca.f, col, (size_t)ca.m * sizeof(double));
        for (k = 0; k < ca.m; ++k) col[k] = ca.prev[3 * k + j];
        put(ca.f, col, (size_t)ca.m * sizeof(double));
    }
    for (j = 0; j < 3; ++j)                                  /* attrib_end1, attrib_end2, abs_q_dt */
    {
        for (k = 0; k < ca.m; ++k) col[k] = ca.sum[3 * k + j];
        put(ca.f, col, (size_t)ca.m * sizeof(double));
    }
    memset(ca.sum, 0, 3 * (size_t)ca.m * sizeof(double));
    ca.nroute = 0;
    ca.steps = 0;
    free(col);
}

/* --- the conduit momentum record (swmm_diag_conduit_momentum): DCM1, per interval {f64 t_end,
   i32 n_steps, i32 reserved, six f64[m] columns: full_time, head_diff_time, flow_sq_time, q_start,
   q_end, max_miss}, as src/swmm_triton.h conduit_momentum_interval_t::take writes it. --- */
static struct
{
    int m;
    FILE *f;
    double *buf;                 /* swmm_getConduitMomentum: 6 per conduit, node-major */
    double *col;                 /* 6 columns of m */
    int32_t nsteps;              /* swmm_steps that routed in the interval */
} cm;

static void cm_open(const char *outpath)
{
    char dir[4096], path[4600], name[MAXNAME];
    int *links, k, total = swmm_getCount(swmm_LINK);
    FILE *fl;

    if (swmm_setConduitMomentum(1) != 0) die("swmm_setConduitMomentum refused its argument");
    links = (int *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int));
    cm.m = swmm_getConduitMomentumLinks(links, total);
    if (cm.m <= 0) die("the model lists no conduit to capture");
    out_dir(outpath, dir, sizeof dir);
    snprintf(path, sizeof path, "%s/swmm_conduit_momentum.links", dir);
    fl = fopen(path, "w");
    if (!fl) die("cannot write the conduit sidecar");
    for (k = 0; k < cm.m; ++k)
    {
        name[0] = '\0';
        swmm_getName(swmm_LINK, links[k], name, (int)sizeof name);
        fprintf(fl, "%s\n", name);
    }
    if (fclose(fl) != 0) die("cannot write the conduit sidecar");
    free(links);
    cm.buf = (double *)calloc(6 * (size_t)cm.m, sizeof(double));
    cm.col = (double *)calloc(6 * (size_t)cm.m, sizeof(double));
    snprintf(path, sizeof path, "%s/swmm_conduit_momentum.bin", dir);
    cm.f = fopen(path, "wb");
    if (!cm.f) die("cannot write a capture file");
    put_header(cm.f, MAGIC_DCM1, cm.m);
}

static void cm_after_step(void)
{
    int w, k, j;
    if (!cm.f) return;
    w = swmm_getConduitMomentum(cm.buf, 6 * cm.m);
    if (w == 0) return;                        /* no dynamic wave solution in this step */
    if (w != cm.m) { fprintf(stderr, "swmm_getConduitMomentum wrote %d of %d conduits\n", w, cm.m); exit(3); }
    for (k = 0; k < cm.m; ++k)
    {
        const double *v = cm.buf + 6 * k;
        for (j = 0; j < 3; ++j) cm.col[j * cm.m + k] += v[j];
        if (cm.nsteps == 0) cm.col[3 * cm.m + k] = v[3];
        cm.col[4 * cm.m + k] = v[4];
        if (v[5] > cm.col[5 * cm.m + k]) cm.col[5 * cm.m + k] = v[5];
    }
    ++cm.nsteps;
}

static void cm_flush_interval(double t_end)
{
    const int32_t reserved = 0;
    put(cm.f, &t_end, 8);
    put(cm.f, &cm.nsteps, 4);
    put(cm.f, &reserved, 4);
    put(cm.f, cm.col, 6 * (size_t)cm.m * sizeof(double));
    memset(cm.col, 0, 6 * (size_t)cm.m * sizeof(double));
    cm.nsteps = 0;
}

/* --- the applied exchange (M5): swmm_exchange_applied.bin, DEA1. Step records stream to the file; the
   window records collect in memory and follow them, because the header's two counts are known only at
   the end. The windows close where the node-volume record closes (cap_flush_interval). --- */
static struct
{
    FILE *f;
    int c;                       /* coupling nodes */
    long n_steps, n_windows, wsteps;
    double *into, *surf;         /* the open window's volumes, c each */
    double *win;                 /* closed window records, 1 + 2c doubles each */
    size_t win_len, win_cap;     /* in doubles */
} ea;

static void ea_write_header(void)
{
    int32_t h[6];
    if (ea.n_steps > 2147483647L || ea.n_windows > 2147483647L) die("the applied-exchange record count overflows its int32 header field");
    h[0] = MAGIC_DEA1; h[1] = 1; h[2] = 8; h[3] = (int32_t)ea.c; h[4] = (int32_t)ea.n_steps; h[5] = (int32_t)ea.n_windows;
    put(ea.f, h, sizeof h);
}

/* Opens swmm_exchange_applied.bin beside the .out file; the header is a placeholder until ea_close. */
static void ea_open(const char *outpath, int c)
{
    char dir[4096], path[4600];
    out_dir(outpath, dir, sizeof dir);
    snprintf(path, sizeof path, "%s/swmm_exchange_applied.bin", dir);
    ea.f = fopen(path, "wb");
    if (!ea.f) die("cannot write a capture file");
    ea.c = c;
    ea.into = (double *)calloc((size_t)c, sizeof(double));
    ea.surf = (double *)calloc((size_t)c, sizeof(double));
    ea_write_header();
}

/* One step record, and the step's volumes into the open window. */
static void ea_step(double t_end, const double *q, double sub_dt)
{
    int k;
    put(ea.f, &t_end, 8);
    put(ea.f, q, (size_t)ea.c * sizeof(double));
    for (k = 0; k < ea.c; ++k)
    {
        if (q[k] > 0.0) ea.into[k] += q[k] * sub_dt;
        else if (q[k] < 0.0) ea.surf[k] += -q[k] * sub_dt;
    }
    ++ea.n_steps;
    ++ea.wsteps;
}

/* Closes the open window: its record joins the in-memory list and the sums restart. */
static void ea_flush_window(double w_end)
{
    const size_t rec_len = 1 + 2 * (size_t)ea.c;
    if (ea.win_len + rec_len > ea.win_cap)
    {
        ea.win_cap = ea.win_cap ? 2 * ea.win_cap : 64 * rec_len;
        while (ea.win_len + rec_len > ea.win_cap) ea.win_cap *= 2;
        ea.win = (double *)realloc(ea.win, ea.win_cap * sizeof(double));
        if (!ea.win) die("out of memory for the applied-exchange windows");
    }
    ea.win[ea.win_len] = w_end;
    memcpy(ea.win + ea.win_len + 1, ea.into, (size_t)ea.c * sizeof(double));
    memcpy(ea.win + ea.win_len + 1 + ea.c, ea.surf, (size_t)ea.c * sizeof(double));
    ea.win_len += rec_len;
    memset(ea.into, 0, (size_t)ea.c * sizeof(double));
    memset(ea.surf, 0, (size_t)ea.c * sizeof(double));
    ea.wsteps = 0;
    ++ea.n_windows;
}

/* Appends the window records, writes the final header over the placeholder and closes the file. */
static void ea_close(void)
{
    put(ea.f, ea.win, ea.win_len * sizeof(double));
    if (fseek(ea.f, 0, SEEK_SET) != 0) die("cannot rewind the applied-exchange file");
    ea_write_header();
    if (fclose(ea.f) != 0) die("cannot write a capture file");
    ea.f = NULL;
    free(ea.win);
    free(ea.into);
    free(ea.surf);
}

/* One swmm_node_volume.bin record (DNV2): the interval's end time, then the eleven volume columns
   (ft3) and three branch-count columns, each over the n nodes, and under DNV3 the two agreement
   columns; the sums restart at zero. The conduit attribution record closes with it. */
static void cap_flush_interval(double t_end)
{
    put(cap.fvol, &t_end, 8);
    put(cap.fvol, cap.sum, 11 * (size_t)cap.n * sizeof(double));
    put(cap.fvol, cap.brsum, 3 * (size_t)cap.n * sizeof(int32_t));
    if (cap.agree)
    {
        put(cap.fvol, cap.amax, (size_t)cap.n * sizeof(double));
        put(cap.fvol, cap.aover, (size_t)cap.n * sizeof(int32_t));
        memset(cap.amax, 0, (size_t)cap.n * sizeof(double));
        memset(cap.aover, 0, (size_t)cap.n * sizeof(int32_t));
    }
    if (cap.carried)
    {
        put(cap.fvol, cap.cend, (size_t)cap.n * sizeof(double));
        put(cap.fvol, cap.cmax, (size_t)cap.n * sizeof(double));
        memset(cap.cmax, 0, (size_t)cap.n * sizeof(double));
    }
    memset(cap.sum, 0, 11 * (size_t)cap.n * sizeof(double));
    memset(cap.brsum, 0, 3 * (size_t)cap.n * sizeof(int32_t));
    cap.vsteps = 0;
    if (ca.on) ca_flush_interval(t_end);
    if (cm.f) cm_flush_interval(t_end);
    if (ea.f) ea_flush_window(t_end);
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
    if (ca.on && fclose(ca.f) != 0) die("cannot write a capture file");
    if (ea.f) ea_close();
    if (cm.f && fclose(cm.f) != 0) die("cannot write a capture file");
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

/* --- the node trace (swmm_diag_node_trace): swmm_node_trace.bin, DNT1, in the coupled solver's
   layout (src/swmm_triton.h encode_node_trace_record). The engine's records are doubles; the
   branch and flag values and the trial count are written as the int32 the layout names. --- */
#define MAGIC_DNT1 0x444E5431

static struct
{
    int n;                       /* traced node count */
    FILE *f;
    double *buf;                 /* one swmm_step's records */
    size_t cap;                  /* buf's length in doubles */
} trace;

/* Sets the traced list and opens swmm_node_trace.bin and swmm_node_trace.nodes beside the .out file. */
static void trace_open(const char *outpath, const char *listpath)
{
    char dir[4096], path[4600];
    char **names = NULL;
    int *idx, k, j;
    FILE *fn;

    trace.n = read_names(listpath, &names);
    if (trace.n <= 0) die("--node-trace names no node");
    idx = (int *)malloc((size_t)trace.n * sizeof(int));
    for (k = 0; k < trace.n; ++k)
    {
        idx[k] = swmm_getIndex(swmm_NODE, names[k]);
        if (idx[k] < 0) { fprintf(stderr, "openloop_driver: %s is not a node of the model\n", names[k]); exit(2); }
        if ((int)swmm_getValue(swmm_NODE_TYPE, idx[k]) == swmm_OUTFALL)
        { fprintf(stderr, "openloop_driver: %s is an outfall, which the node trace cannot follow\n", names[k]); exit(2); }
        for (j = 0; j < k; ++j)
            if (idx[j] == idx[k]) { fprintf(stderr, "openloop_driver: --node-trace names %s twice\n", names[k]); exit(2); }
    }
    if (swmm_setNodeTrace(idx, trace.n) != 0) die("swmm_setNodeTrace refused the node list");

    out_dir(outpath, dir, sizeof dir);
    snprintf(path, sizeof path, "%s/swmm_node_trace.nodes", dir);
    fn = fopen(path, "w");
    if (!fn) die("cannot write the node trace sidecar");
    for (k = 0; k < trace.n; ++k) fprintf(fn, "%s\n", names[k]);
    if (fclose(fn) != 0) die("cannot write the node trace sidecar");
    snprintf(path, sizeof path, "%s/swmm_node_trace.bin", dir);
    trace.f = fopen(path, "wb");
    if (!trace.f) die("cannot write the node trace");
    put_header(trace.f, MAGIC_DNT1, trace.n);
    for (k = 0; k < trace.n; ++k) free(names[k]);
    free(names);
    free(idx);
}

/* Appends one record per routing step of the swmm_step that just returned. */
static void trace_after_step(void)
{
    size_t stride, need;
    int steps, w, s, k;

    if (!trace.f) return;
    steps = swmm_getNodeTraceSteps();
    if (steps < 0) die("swmm_getNodeTraceSteps reports no trace configured");
    if (steps == 0) return;                        /* no dynamic wave solution in this step */
    stride = SWMM_NODE_TRACE_HEADER_VALUES + (size_t)trace.n * SWMM_NODE_TRACE_NODE_VALUES;
    need = (size_t)steps * stride;
    if (need > trace.cap)
    {
        trace.buf = (double *)realloc(trace.buf, need * sizeof(double));
        if (!trace.buf) die("out of memory for the node trace");
        trace.cap = need;
    }
    w = swmm_getNodeTrace(trace.buf, (int)need);
    if (w != steps) { fprintf(stderr, "swmm_getNodeTrace wrote %d of %d routing steps\n", w, steps); exit(3); }
    for (s = 0; s < steps; ++s)
    {
        const double *h = trace.buf + (size_t)s * stride;
        const int32_t trials = (int32_t)h[2], reserved = 0;
        put(trace.f, &h[0], 8);
        put(trace.f, &h[1], 8);
        put(trace.f, &trials, 4);
        put(trace.f, &reserved, 4);
        for (k = 0; k < trace.n; ++k)
        {
            const double *r = h + SWMM_NODE_TRACE_HEADER_VALUES + (size_t)k * SWMM_NODE_TRACE_NODE_VALUES;
            const int32_t branch = (int32_t)r[0], flags = (int32_t)r[1];
            put(trace.f, &branch, 4);
            put(trace.f, &flags, 4);
            put(trace.f, r + 2, 8 * 18);
        }
    }
}

static void trace_close(void)
{
    if (trace.f && fclose(trace.f) != 0) die("cannot write the node trace");
    trace.f = NULL;
    free(trace.buf);
    trace.buf = NULL;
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

/* --- the sha256 of the driven outfalls' stage series (FIPS 180-4), for the arm manifest --- */
typedef struct { uint32_t h[8]; uint64_t len; unsigned char buf[64]; size_t nb; } sha256_t;

static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

#define ROR32(x, nbits) (((x) >> (nbits)) | ((x) << (32 - (nbits))))

static void sha_init(sha256_t *s)
{
    static const uint32_t iv[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    memcpy(s->h, iv, sizeof iv);
    s->len = 0;
    s->nb = 0;
}

static void sha_block(sha256_t *s, const unsigned char *p)
{
    uint32_t w[64], v[8], t1, t2;
    int i;
    for (i = 0; i < 16; ++i)
        w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) | (uint32_t)p[4 * i + 3];
    for (i = 16; i < 64; ++i)
    {
        const uint32_t s0 = ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    memcpy(v, s->h, sizeof v);
    for (i = 0; i < 64; ++i)
    {
        t1 = v[7] + (ROR32(v[4], 6) ^ ROR32(v[4], 11) ^ ROR32(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K256[i] + w[i];
        t2 = (ROR32(v[0], 2) ^ ROR32(v[0], 13) ^ ROR32(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
        v[7] = v[6]; v[6] = v[5]; v[5] = v[4]; v[4] = v[3] + t1;
        v[3] = v[2]; v[2] = v[1]; v[1] = v[0]; v[0] = t1 + t2;
    }
    for (i = 0; i < 8; ++i) s->h[i] += v[i];
}

static void sha_update(sha256_t *s, const void *data, size_t bytes)
{
    const unsigned char *p = (const unsigned char *)data;
    s->len += bytes;
    while (bytes > 0)
    {
        size_t take = 64 - s->nb < bytes ? 64 - s->nb : bytes;
        memcpy(s->buf + s->nb, p, take);
        s->nb += take; p += take; bytes -= take;
        if (s->nb == 64) { sha_block(s, s->buf); s->nb = 0; }
    }
}

/* Finishes the digest into 64 hex digits and a terminating NUL. */
static void sha_hex(sha256_t *s, char *hex)
{
    const uint64_t bits = s->len * 8;
    static const unsigned char pad = 0x80, zero = 0;
    unsigned char lenb[8];
    int i;
    sha_update(s, &pad, 1);
    while (s->nb != 56) sha_update(s, &zero, 1);
    for (i = 0; i < 8; ++i) lenb[i] = (unsigned char)(bits >> (56 - 8 * i));
    sha_update(s, lenb, 8);
    for (i = 0; i < 8; ++i) snprintf(hex + 8 * i, 9, "%08x", (unsigned)s->h[i]);
}

static void select_perm(int *perm, int want)
{
    if (*perm != PERM_NONE) die("at most one of --exchange-circshift, --exchange-reverse, --exchange-frontload and --exchange-backload");
    *perm = want;
}

/* Reorders the recorded exchange of one window of m records in time, node by node. What moves is the
   volume q x dt; record i gets the flow volume / dt_i of the record its order names, so the window's
   volume per node and per direction is unchanged. Equal dt hands the flow over untouched. */
static void permute_window(double *wq, const double *wdt, size_t m, int n, int perm, long shift)
{
    size_t *src = (size_t *)malloc(m * sizeof(size_t));
    double *col = (double *)malloc(m * sizeof(double));
    size_t i, p;
    int k;
    if (!src || !col) die("out of memory for a window permutation");
    for (k = 0; k < n; ++k)
    {
        if (perm == PERM_CIRCSHIFT)
        {
            const size_t sh = (size_t)(((shift % (long)m) + (long)m) % (long)m);
            for (i = 0; i < m; ++i) src[i] = (i + m - sh) % m;
        }
        else if (perm == PERM_REVERSE)
        {
            for (i = 0; i < m; ++i) src[i] = m - 1 - i;
        }
        else
        {
            const int into_first = (perm == PERM_FRONTLOAD);
            p = 0;
            for (i = 0; i < m; ++i) if ((wq[i * (size_t)n + k] > 0.0) == (into_first != 0)) src[p++] = i;
            for (i = 0; i < m; ++i) if ((wq[i * (size_t)n + k] > 0.0) != (into_first != 0)) src[p++] = i;
        }
        for (i = 0; i < m; ++i)
        {
            const size_t j = src[i];
            const double qj = wq[j * (size_t)n + k];
            col[i] = (wdt[j] == wdt[i]) ? qj : qj * wdt[j] / wdt[i];
        }
        for (i = 0; i < m; ++i) wq[i * (size_t)n + k] = col[i];
    }
    free(src);
    free(col);
}

int main(int argc, char **argv)
{
    const char *inp = NULL, *rpt = NULL, *out = NULL, *replay = NULL, *logp = NULL;
    const char *coupled_file = NULL, *stage_file = NULL, *stage_nodes_file = NULL;
    const char *prefix = "";
    const char *trace_file = NULL;
    const char *arm_name = "recorded";
    int arm = ARM_RECORDED, book = 0, node_area_mean = 0;
    int i, k, n, rc;
    int32_t magic, nfile, width, flags = 0;
    FILE *fr, *fs = NULL, *fl;
    char **cnames = NULL, **snames = NULL;
    int *slot_node, *drv_node = NULL;
    int n_drv = 0, nsub, us;
    double *qapp, *newdepth, *vol, *stage = NULL, *stage_set_buf = NULL;
    double dt, elapsed = 0.0, stage_dt = 0.0, stage_t = 0.0;
    long rec = 0;
    int ended = 0, substep;
    double print_interval = 0.0, t_end = 0.0, cum_t = 0.0;
    int cond_attr = 0;
    int nv_exact = 0, nv_parts = -1, slot_flow = 0, momentum = 0;
    double slot_width = 0.0;
    const char *save_file = NULL, *load_file = NULL;
    long stop_record = -1, skip_records = 0;
    int test_ponded = 0, test_drop = 0, test_minsurf = 0, test_relax = 0;
    double manhole_diameter = 0.0;
    int perm = PERM_NONE, substeps_opt = -1;
    long shift = 0, pid_g = 0;
    size_t wcap = 0, wm = 0;
    double *wdt = NULL, *wte = NULL, *wq = NULL, *wstg = NULL;
    int test_prelaxed = 0, test_pimplicit = 0, test_crown = 0;
    int series_end = 0;
    sha256_t shs;

    for (i = 1; i < argc; i += 2)
    {
        const char *key = argv[i];
        if (!strcmp(key, "--exchange-reverse") || !strcmp(key, "--exchange-frontload") || !strcmp(key, "--exchange-backload"))
        {
            /* a bare flag; an explicit 0 or 1 after it is read too. The loop adds 2, so back up one. */
            int on = 1;
            if (i + 1 < argc && (!strcmp(argv[i + 1], "0") || !strcmp(argv[i + 1], "1"))) on = atoi(argv[++i]);
            if (on)
                select_perm(&perm, !strcmp(key, "--exchange-reverse") ? PERM_REVERSE
                                   : !strcmp(key, "--exchange-frontload") ? PERM_FRONTLOAD : PERM_BACKLOAD);
            i -= 1;
            continue;
        }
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
        else if (!strcmp(key, "--node-area-mean")) node_area_mean = atoi(argv[i + 1]);
        else if (!strcmp(key, "--report-prefix")) prefix = argv[i + 1];
        else if (!strcmp(key, "--print-interval")) print_interval = atof(argv[i + 1]);
        else if (!strcmp(key, "--node-trace")) trace_file = argv[i + 1];
        else if (!strcmp(key, "--conduit-attribution")) cond_attr = atoi(argv[i + 1]);
        else if (!strcmp(key, "--node-volume-exact")) nv_exact = atoi(argv[i + 1]);
        else if (!strcmp(key, "--node-volume-parts")) nv_parts = atoi(argv[i + 1]);
        else if (!strcmp(key, "--slot-full-area-flow")) slot_flow = atoi(argv[i + 1]);
        else if (!strcmp(key, "--test-slot-width")) slot_width = atof(argv[i + 1]);
        else if (!strcmp(key, "--conduit-momentum")) momentum = atoi(argv[i + 1]);
        else if (!strcmp(key, "--save-snapshot")) save_file = argv[i + 1];
        else if (!strcmp(key, "--stop-record")) stop_record = atol(argv[i + 1]);
        else if (!strcmp(key, "--load-snapshot")) load_file = argv[i + 1];
        else if (!strcmp(key, "--skip-records")) skip_records = atol(argv[i + 1]);
        else if (!strcmp(key, "--test-ponded-state-consistent")) test_ponded = atoi(argv[i + 1]);
        else if (!strcmp(key, "--test-store-drop-booked")) test_drop = atoi(argv[i + 1]);
        else if (!strcmp(key, "--test-min-surfarea-off")) test_minsurf = atoi(argv[i + 1]);
        else if (!strcmp(key, "--test-relaxation-converged")) test_relax = atoi(argv[i + 1]);
        else if (!strcmp(key, "--test-ponded-relaxed")) test_prelaxed = atoi(argv[i + 1]);
        else if (!strcmp(key, "--test-ponded-implicit")) test_pimplicit = atoi(argv[i + 1]);
        else if (!strcmp(key, "--test-crown-area-off")) test_crown = atoi(argv[i + 1]);
        else if (!strcmp(key, "--manhole-diameter")) manhole_diameter = atof(argv[i + 1]);
        else if (!strcmp(key, "--exchange-circshift")) { select_perm(&perm, PERM_CIRCSHIFT); shift = atol(argv[i + 1]); }
        else if (!strcmp(key, "--substeps")) substeps_opt = atoi(argv[i + 1]);
        else { fprintf(stderr, "openloop_driver: unknown option %s\n", key); return 2; }
    }
    if (!inp || !rpt || !out || !replay || !logp) die("--inp, --rpt, --out, --replay and --log are required");
    if (node_area_mean != 0 && node_area_mean != 1) die("--node-area-mean must be 0 or 1");
    if ((nv_exact | slot_flow | momentum) & ~1) die("--node-volume-exact, --slot-full-area-flow and --conduit-momentum are 0 or 1");
    if (nv_parts < -1 || nv_parts > 15) die("--node-volume-parts is 0 to 15");
    if (nv_parts >= 0 && nv_exact) die("--node-volume-parts and --node-volume-exact exclude each other");
    if (nv_parts < 0) nv_parts = nv_exact ? 15 : 0;
    if ((save_file != NULL) != (stop_record > 0)) die("--save-snapshot and --stop-record go together");
    if ((load_file != NULL) != (skip_records > 0)) die("--load-snapshot and --skip-records go together");
    if (!strcmp(arm_name, "recorded")) arm = ARM_RECORDED;
    else if (!strcmp(arm_name, "substep4")) arm = ARM_SUBSTEP4;
    else if (!strcmp(arm_name, "ponding")) arm = ARM_PONDING;
    else if (!strcmp(arm_name, "zeroexch")) arm = ARM_ZEROEXCH;
    else die("--arm is one of recorded, substep4, ponding, zeroexch");
    if ((stage_file != NULL) != (stage_nodes_file != NULL)) die("--stage and --stage-nodes go together");
    if (substeps_opt != -1 && substeps_opt < 1) die("--substeps is an integer of 1 or more");
    if (arm == ARM_SUBSTEP4 && substeps_opt != -1 && substeps_opt != 4) die("--arm substep4 is --substeps 4: give one of them, or both as 4");
    nsub = substeps_opt != -1 ? substeps_opt : (arm == ARM_SUBSTEP4 ? 4 : 1);
    if (perm != PERM_NONE && !(print_interval > 0.0)) die("the --exchange-* arms permute within a print window: give --print-interval");
    sha_init(&shs);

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
    swmm_setNodeAreaMean(node_area_mean);
    if ((test_ponded | test_drop | test_minsurf | test_relax) & ~1) die("the --test-* switches are 0 or 1");
    if (test_ponded && arm == ARM_PONDING) die("--test-ponded-state-consistent has no effect with the ponding arm (stock canPond)");
    if (test_ponded && !(manhole_diameter > 0.0)) die("--test-ponded-state-consistent needs --manhole-diameter above zero");
    rc = swmm_setTestSwitches(test_ponded, test_drop, test_minsurf, test_relax);
    if (rc != 0) fail_engine("swmm_setTestSwitches", rc);
    if ((test_prelaxed | test_crown) & ~1) die("--test-ponded-relaxed and --test-crown-area-off are 0 or 1");
    if (test_pimplicit < 0 || test_pimplicit > 2) die("--test-ponded-implicit is 0, 1 or 2");
    if ((test_prelaxed || test_pimplicit) && !test_ponded) die("--test-ponded-relaxed and --test-ponded-implicit need --test-ponded-state-consistent 1");
    if (test_prelaxed && test_pimplicit) die("--test-ponded-relaxed and --test-ponded-implicit cannot both be on");
    rc = swmm_setRepairSwitches(test_prelaxed, test_pimplicit, test_crown);
    if (rc != 0) fail_engine("swmm_setRepairSwitches", rc);
    if (manhole_diameter > 0.0)
    {
        double *a_eff = (double *)malloc((size_t)n * sizeof(double));
        for (k = 0; k < n; ++k) a_eff[k] = 0.25 * 3.14159265358979323846 * manhole_diameter * manhole_diameter;
        rc = swmm_setNodeEffectiveArea(slot_node, a_eff, n);
        free(a_eff);
        if (rc != 0) fail_engine("swmm_setNodeEffectiveArea", rc);
    }
    rc = swmm_setTestSlotWidth(slot_width);            /* before the parts, which read the slot area */
    if (rc != 0) fail_engine("swmm_setTestSlotWidth", rc);
    rc = swmm_setNodeVolumeParts(nv_parts);
    if (rc != 0) fail_engine("swmm_setNodeVolumeParts", rc);
    rc = swmm_setSlotFullAreaFlow(slot_flow);
    if (rc != 0) fail_engine("swmm_setSlotFullAreaFlow", rc);
    swmm_setNodeVolumeCapture(1);                       /* records only; no hydraulic value changes */
    cap_open(out, substep || nsub > 1, test_prelaxed || test_pimplicit, nv_parts != 0);
    if (momentum) cm_open(out);
    if (trace_file) trace_open(out, trace_file);
    if (cond_attr) ca_open(out);
    ea_open(out, n);
    if (load_file)
    {
        char msg[512] = "";
        if (snapshot_load(load_file, msg, (int)sizeof msg) != 0) { fprintf(stderr, "openloop_driver: %s\n", msg); return 3; }
    }
    /* the volume-exact update holds pipe water before the first step: the first attribution
       interval starts from the engine's state */
    if (ca.on && nv_parts != 0 && swmm_getConduitSnapshot(ca.prev, 3 * ca.m) != ca.m)
        die("swmm_getConduitSnapshot did not write every conduit");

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

    qapp = (double *)malloc(n * sizeof(double));
    vol = (double *)malloc(n * sizeof(double));
    newdepth = (double *)malloc(n * sizeof(double));

    fl = fopen(logp, "w");
    if (!fl) die("cannot write the log");
    fprintf(fl, "# arm=%s n_slots=%d n_driven=%d width=%d flags=%d ponding=%d book=%d us=%d substeps=%d exchange_perm=%s exchange_shift=%ld\n",
            arm_name, n, n_drv, (int)width, (int)flags, arm == ARM_PONDING, book, us, nsub,
            perm == PERM_CIRCSHIFT ? "circshift" : perm == PERM_REVERSE ? "reverse"
            : perm == PERM_FRONTLOAD ? "frontload" : perm == PERM_BACKLOAD ? "backload" : "none", shift);

    for (;;)
    {
        size_t wi;

        /* --- gather one print window: the records up to and including the one that reaches the next
           print instant (the rule cap_close_interval_if_due applies), or one record without
           --print-interval --- */
        wm = 0;
        while (!series_end)
        {
            double rdt, rte;
            if (!read_value(fr, width, &rdt)) { series_end = 1; break; }       /* end of the series */
            if (wm == wcap)
            {
                wcap = wcap ? 2 * wcap : 64;
                wdt = (double *)realloc(wdt, wcap * sizeof(double));
                wte = (double *)realloc(wte, wcap * sizeof(double));
                wq = (double *)realloc(wq, wcap * (size_t)n * sizeof(double));
                if (n_drv > 0) wstg = (double *)realloc(wstg, wcap * 3 * (size_t)n_drv * sizeof(double));
                if (!wdt || !wte || !wq || (n_drv > 0 && !wstg)) die("out of memory for a print window");
            }
            for (k = 0; k < n; ++k)
                if (!read_value(fr, width, &wq[wm * (size_t)n + k])) die("the replay file ends inside a record");
            if (fs)
            {
                if (fread(&stage_t, 8, 1, fs) != 1 || fread(&stage_dt, 8, 1, fs) != 1 ||
                    fread(stage, 8, 3 * n_drv, fs) != (size_t)(3 * n_drv))
                    die("the stage file ends before the replay file does");
                /* the stage file pairs record for record; its dt is a double where the replay's is value_t */
                if (fabs(stage_dt - rdt) > (width == 4 ? 1e-6 : 1e-12) * fabs(rdt))
                { fprintf(stderr, "openloop_driver: record %ld: stage dt %.17g differs from replay dt %.17g\n", rec + (long)wm, stage_dt, rdt); return 2; }
                memcpy(wstg + wm * 3 * (size_t)n_drv, stage, 3 * (size_t)n_drv * sizeof(double));
                sha_update(&shs, stage, (size_t)n_drv * sizeof(double));
            }
            /* the record's end time: the stage file stamps it with the coupled run's own simtime + dt;
               without one it is the running sum of the recorded dt */
            wdt[wm] = rdt;
            cum_t += rdt;
            rte = fs ? stage_t : cum_t;
            wte[wm] = rte;
            ++wm;
            if (!(print_interval > 0.0)) break;
            if (rte >= print_interval * (double)(pid_g + 1) - 1e-6)
            {
                pid_g = (long)floor(rte / print_interval + 1e-6);
                break;
            }
        }
        if (wm == 0) break;
        if (rec < skip_records)      /* records before the loaded snapshot: read, not fed */
        {
            rec += (long)wm;
            cap.pid = pid_g;         /* the capture's print instants closed, as the stopped run left it */
            continue;
        }
        if (perm != PERM_NONE) permute_window(wq, wdt, wm, n, perm, shift);

        for (wi = 0; wi < wm; ++wi)
        {
            const double *rq = wq + wi * (size_t)n;
            const double *stg = wstg ? wstg + wi * 3 * (size_t)n_drv : NULL;
            const double rec_end = wte[wi];
            dt = wdt[wi];
            for (k = 0; k < n; ++k)
            {
                qapp[k] = (arm == ARM_ZEROEXCH) ? 0.0 : rq[k];
                vol[k] = 0.0;
            }

            cap_begin_record();
            {
                const double sub_dt = dt / nsub;
                int s;
                for (s = 0; s < nsub; ++s)
                {
                    double prev_clock = elapsed;
                    for (k = 0; k < n_drv; ++k)
                    {
                        stage_set_buf[k] = us ? stg[k] / 0.3048 : stg[k];
                        swmm_setValue(swmm_NODE_HEAD, drv_node[k], stage_set_buf[k]);
                    }
                    rc = swmm_step(&elapsed, qapp, newdepth, sub_dt);
                    if (rc != 0) fail_engine("swmm_step", rc);
                    if (elapsed <= 0.0 || elapsed < prev_clock) { ended = 1; break; }   /* the call that ends the run advanced nothing */
                    cap_after_step();
                    cm_after_step();
                    ca_after_step();
                    trace_after_step();
                    ea_step(s == nsub - 1 ? rec_end : rec_end - dt + (double)(s + 1) * sub_dt, qapp, sub_dt);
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
            t_end = rec_end;
            cap_end_record(t_end, dt, nsub, nsub > 1);
            cap_close_interval_if_due(t_end, print_interval);
            ++rec;
            if (rec == stop_record) break;
        }
        if (ended || rec == stop_record) break;
    }
    if (save_file && snapshot_save(save_file) != 0) die("cannot write the state snapshot");
    trace_close();
    cap_close(t_end);
    {
        char hex[65];
        if (fs) sha_hex(&shs, hex);
        else strcpy(hex, "none");
        fprintf(fl, "# stage_sha256=%s\n", hex);
    }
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
