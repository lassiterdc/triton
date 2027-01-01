//-----------------------------------------------------------------------------
//   snapshot.c
//
//   Project:  TRITON-SWMM coupling (vendored EPA SWMM tree; TRITON-owned file)
//   Purpose:  full-precision capture/restore of SWMM's routing state and its
//             statistics and mass-balance accumulators, so a coupled hotstart
//             resume can rebuild SWMM at t_k directly instead of replaying the
//             whole exchange history from t=0 (a replay whose cost grows with
//             t_k and during which no device array exists yet).
//
//   This file is not EPA source. It lives in the vendored tree only because the
//   accumulators it captures are `static` in stats.c/dynwave.c/routing.c and
//   cannot be reached by `extern`. The shipped hotstart.c is not usable here:
//   it round-trips state through `float`, which breaks the bit-for-bit resume
//   requirement. Every value below is stored as binary64, integers included.
//
//   Format (little-endian): int32 magic "SNS1"; int32 version; int32
//   value_width; int32 shape[SNAPSHOT_SHAPE_FIELDS]; int32 manifest_len;
//   char manifest[] ("Object.field" names in payload order); double payload[].
//   The manifest is embedded so a snapshot cannot be separated from the
//   description of its contents. Writes are field-by-field, never whole-struct,
//   so an upstream field removal/rename fails the build instead of silently
//   shifting the payload.
//-----------------------------------------------------------------------------

#define _CRT_SECURE_NO_DEPRECATE

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include "headers.h"

//-----------------------------------------------------------------------------
//  Imported variables
//-----------------------------------------------------------------------------
extern TSubcatchStats* SubcatchStats;          // defined in STATS.C
extern TNodeStats*     NodeStats;
extern TLinkStats*     LinkStats;
extern TStorageStats*  StorageStats;
extern TOutfallStats*  OutfallStats;
extern TPumpStats*     PumpStats;
extern double          MaxOutfallFlow;
extern double          MaxRunoffFlow;
extern double          RoutingTimeSpan;

extern TRunoffTotals   RunoffTotals;           // defined in MASSBAL.C
extern TLoadingTotals* LoadingTotals;
extern TGwaterTotals   GwaterTotals;
extern TRoutingTotals  FlowTotals;
extern TRoutingTotals* QualTotals;
extern TRoutingTotals* StepQualTotals;
extern TRoutingTotals  StepFlowTotals;
extern TRoutingTotals  OldStepFlowTotals;
extern double*         NodeInflow;
extern double*         NodeOutflow;
extern double          TotalArea;

//-----------------------------------------------------------------------------
//  Constants
//-----------------------------------------------------------------------------
#define SNAPSHOT_MAGIC    0x534E5331   // "SNS1"

// The version names the admitted field set (V2: routing-state fields and the
// nConduit/nXnode shape dims; V3: the global routing clocks; V4: the routing
// sentinels BetweenEvents/VariableStep; V5: the output-period count Nperiods;
// V6: Outfall.wRouted always carries Nobjects[POLLUT] values per outfall, zeros
// for a route-less one -- the field set is unchanged, the per-outfall value
// count is not, and a V5 reader would misreport a complete V6 file as short).
// V7: Node and Link oldQual/newQual and Link totalLoad carry Nobjects[POLLUT]
// values per element, and StepQualTotals (the per-pollutant step accumulator
// massbal_updateRoutingTotals reads at the next step's start) carries one
// TRoutingTotals row per pollutant -- water-quality state a quality-routed
// resume needs; the field set grows, so V6 files are refused.
// snapshot_load refuses an exact inequality BEFORE reading the shape block, so
// an older file is rejected with both versions named rather than mis-strided;
// the magic is not bumped because the format family is unchanged.
#define SNAPSHOT_VERSION  7

// Compile-time bound only; stats.c hands its real MAX_STATS at runtime and a
// disagreement is refused in snapshot_traverse.
#define SNAPSHOT_MAX_STATS 5

//-----------------------------------------------------------------------------
//  THE sizeof GUARD
//-----------------------------------------------------------------------------
//  Build-time struct-size guard. Field removal/rename is caught by the
//  field-by-field writes themselves; this catches an upstream ADDITION that
//  grows a struct (it is blind to one landing in existing padding -- that case
//  is closed by the inventory regeneration check, test/inventory/).
//-----------------------------------------------------------------------------
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
  #define SNAPSHOT_SIZE_GUARD(T, n) \
      _Static_assert(sizeof(T) == (n), \
          #T " changed size: the vendored EPA struct no longer matches what " \
             "snapshot.c serializes. Re-run " \
             "test/inventory/regenerate_snapshot_inventory.py and update the " \
             "serializer and deserializer together.")
#else
  #define SNAPSHOT_SIZE_GUARD(T, n) \
      typedef char snapshot_size_guard_##T[(sizeof(T) == (n)) ? 1 : -1]
#endif

SNAPSHOT_SIZE_GUARD(TNodeStats,     128);
SNAPSHOT_SIZE_GUARD(TLinkStats,     176);
SNAPSHOT_SIZE_GUARD(TStorageStats,   56);
SNAPSHOT_SIZE_GUARD(TOutfallStats,   32);
SNAPSHOT_SIZE_GUARD(TPumpStats,      72);
SNAPSHOT_SIZE_GUARD(TSubcatchStats,  64);
SNAPSHOT_SIZE_GUARD(TTimeStepStats, 120);
SNAPSHOT_SIZE_GUARD(TMaxStats,       16);

//-----------------------------------------------------------------------------
//  Shape: the model dimensions a snapshot describes. A mismatch is refused with
//  the dimension named -- restoring one anyway would stride the payload wrong.
//-----------------------------------------------------------------------------
typedef struct
{
    int nNodes, nLinks, nSubcatch, nPollut;
    int nStorage, nOutfall, nPump;
    int maxStats, timeLevels, flowClasses;
    // nConduit: Conduit[] is indexed by Nlinks[CONDUIT], not Nobjects[LINK].
    // nXnode: dynwave.c's extended nodal array length (Nobjects[NODE] under
    // dynamic wave, 0 otherwise) -- recording it refuses a snapshot taken under
    // a different routing model instead of mis-striding its Xnode payload.
    int nConduit, nXnode;
} TSnapshotShape;

#define SNAPSHOT_SHAPE_FIELDS 12

static void snapshot_currentShape(TSnapshotShape* s, int maxStats)
{
    s->nNodes      = Nobjects[NODE];
    s->nLinks      = Nobjects[LINK];
    s->nSubcatch   = Nobjects[SUBCATCH];
    s->nPollut     = Nobjects[POLLUT];
    s->nStorage    = Nnodes[STORAGE];
    s->nOutfall    = Nnodes[OUTFALL];
    s->nPump       = Nlinks[PUMP];
    s->nConduit    = Nlinks[CONDUIT];
    s->nXnode      = dynwave_getSnapshotCount();
    s->maxStats    = maxStats;
    s->timeLevels  = TIMELEVELS;
    s->flowClasses = MAX_FLOW_CLASSES;
}

//-----------------------------------------------------------------------------
//  Emitter state. One traversal drives manifest, write and read, so the three
//  cannot fall out of order.
//
//  SNAP_COUNT touches no file: snap_d/i/l/c fall through both mode branches and
//  only count, so c->count ends at the number of values the payload carries for
//  the running model. The array guards fire in it exactly as in SNAP_WRITE; that
//  matters because its one field load (the Outfall guard's s->routeTo and
//  s->wRouted) is safe only behind the pre-loop !Outfall guard, so neither guard
//  may be narrowed to WRITE/READ nor bypassed by a count-only fast path.
//-----------------------------------------------------------------------------
typedef enum { SNAP_MANIFEST, SNAP_WRITE, SNAP_READ, SNAP_COUNT } TSnapMode;

typedef struct
{
    TSnapMode mode;
    FILE*     f;
    char*     manifest;      // SNAP_MANIFEST only
    size_t    manifestLen;
    size_t    manifestCap;
    long      count;         // values visited
    int       error;
} TSnapCtx;

static void snap_name(TSnapCtx* c, const char* obj, const char* field)
{
    size_t need;
    char   line[128];

    if ( c->mode != SNAP_MANIFEST ) return;
    snprintf(line, sizeof(line), "%s.%s\n", obj, field);
    need = strlen(line);
    if ( c->manifestLen + need + 1 > c->manifestCap )
    {
        size_t cap = (c->manifestCap ? c->manifestCap * 2 : 4096);
        char*  p;
        while ( cap < c->manifestLen + need + 1 ) cap *= 2;
        p = (char*) realloc(c->manifest, cap);
        if ( !p ) { c->error = 1; return; }
        c->manifest    = p;
        c->manifestCap = cap;
    }
    memcpy(c->manifest + c->manifestLen, line, need);
    c->manifestLen += need;
    c->manifest[c->manifestLen] = '\0';
}

// Visit one double-valued slot. On SNAP_WRITE it is written; on SNAP_READ it is
// overwritten from the file; on SNAP_MANIFEST nothing is touched.
static void snap_d(TSnapCtx* c, double* v)
{
    if ( c->error ) return;
    c->count++;
    if ( c->mode == SNAP_WRITE )
    {
        if ( fwrite(v, sizeof(double), 1, c->f) != 1 ) c->error = 1;
    }
    else if ( c->mode == SNAP_READ )
    {
        if ( fread(v, sizeof(double), 1, c->f) != 1 ) c->error = 1;
    }
}

// Integer slots are stored as double so the file carries one value width; every
// integer here is far inside binary64's exact range, so the round trip is lossless.
static void snap_i(TSnapCtx* c, int* v)
{
    double d;
    if ( c->error ) return;
    c->count++;
    if ( c->mode == SNAP_WRITE )
    {
        d = (double) *v;
        if ( fwrite(&d, sizeof(double), 1, c->f) != 1 ) c->error = 1;
    }
    else if ( c->mode == SNAP_READ )
    {
        if ( fread(&d, sizeof(double), 1, c->f) != 1 ) c->error = 1;
        else *v = (int) d;
    }
}

static void snap_l(TSnapCtx* c, long* v)
{
    double d;
    if ( c->error ) return;
    c->count++;
    if ( c->mode == SNAP_WRITE )
    {
        d = (double) *v;
        if ( fwrite(&d, sizeof(double), 1, c->f) != 1 ) c->error = 1;
    }
    else if ( c->mode == SNAP_READ )
    {
        if ( fread(&d, sizeof(double), 1, c->f) != 1 ) c->error = 1;
        else *v = (long) d;
    }
}

// char slots (SWMM's boolean flags) use the same double container.
static void snap_c(TSnapCtx* c, char* v)
{
    double d;
    if ( c->error ) return;
    c->count++;
    if ( c->mode == SNAP_WRITE )
    {
        d = (double) *v;
        if ( fwrite(&d, sizeof(double), 1, c->f) != 1 ) c->error = 1;
    }
    else if ( c->mode == SNAP_READ )
    {
        if ( fread(&d, sizeof(double), 1, c->f) != 1 ) c->error = 1;
        else *v = (char) d;
    }
}

#define SNAP_D(ctx, obj, s, f)  do { snap_name(ctx, obj, #f); snap_d(ctx, &((s).f)); } while (0)
#define SNAP_I(ctx, obj, s, f)  do { snap_name(ctx, obj, #f); snap_i(ctx, &((s).f)); } while (0)
#define SNAP_L(ctx, obj, s, f)  do { snap_name(ctx, obj, #f); snap_l(ctx, &((s).f)); } while (0)
#define SNAP_C(ctx, obj, s, f)  do { snap_name(ctx, obj, #f); snap_c(ctx, &((s).f)); } while (0)

//-----------------------------------------------------------------------------
//  The traversal. Field order here IS payload order and IS manifest order; the
//  committed record of what it must cover is test/inventory/snapshot_inventory.txt.
//
//  MANIFEST mode must not touch model memory (it must be answerable with no
//  model open), so every count is 1 and every slot below is one of these
//  dummies: snap_* only touch the real slot in WRITE and READ.
static TNodeStats     _snapDummyNode;
static TLinkStats     _snapDummyLink;
static TStorageStats  _snapDummyStorage;
static TOutfallStats  _snapDummyOutfall;
static TPumpStats     _snapDummyPump;
static TSubcatchStats _snapDummySubcatch;
static TTimeStepStats _snapDummyTimeStep;
static TMaxStats      _snapDummyMax;
static TRunoffTotals  _snapDummyRunoff;
static TGwaterTotals  _snapDummyGwater;
static TRoutingTotals _snapDummyRouting;
static TLoadingTotals _snapDummyLoading;
static double         _snapDummyScalar;
static long           _snapDummyLong;
static int            _snapDummyInt;
// Routing objects; the ...Obj suffix avoids clashing with the *Stats* dummies above.
static TNode          _snapDummyNodeObj;
static TLink          _snapDummyLinkObj;
static TConduit       _snapDummyConduit;
static TOutfall       _snapDummyOutfallObj;
static TStorage       _snapDummyStorageObj;

#define SNAP_N(c, real)  ((c)->mode == SNAP_MANIFEST ? 1 : (real))
#define SNAP_P(c, arr, i, dummy)  ((c)->mode == SNAP_MANIFEST ? &(dummy) : &((arr)[i]))

static void snapshot_traverse(TSnapCtx* c, int maxStats)
{
    int i, k;
    // Outfall.wRouted placeholder for a route-less outfall: the zero WRITE emits,
    // the discard READ fills. Function-local so this file's bytes do not depend
    // on any other use of the shared _snapDummyScalar.
    double          wRoutedPlaceholder = 0.0;
    TTimeStepStats* tss    = NULL;
    TMaxStats*      mbe    = NULL;
    TMaxStats*      cc     = NULL;
    TMaxStats*      ft     = NULL;
    TMaxStats*      nc     = NULL;
    double*         sysOut = NULL;
    int             nStats = 0;

    if ( c->mode != SNAP_MANIFEST )
    {
        stats_getSnapshotRefs(&tss, &mbe, &cc, &ft, &nc, &sysOut, &nStats);
        if ( nStats != maxStats ) { c->error = 1; return; }  // diverged MAX_STATS: refuse
    }

    // --- NodeStats
    if ( c->mode != SNAP_MANIFEST && Nobjects[NODE] > 0 && !NodeStats ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[NODE]); i++)
    {
        TNodeStats* s = SNAP_P(c, NodeStats, i, _snapDummyNode);
        SNAP_D(c, "NodeStats", *s, avgDepth);
        SNAP_D(c, "NodeStats", *s, maxDepth);
        SNAP_D(c, "NodeStats", *s, maxDepthDate);
        SNAP_D(c, "NodeStats", *s, maxRptDepth);
        SNAP_D(c, "NodeStats", *s, volFlooded);
        SNAP_D(c, "NodeStats", *s, timeFlooded);
        SNAP_D(c, "NodeStats", *s, timeSurcharged);
        SNAP_D(c, "NodeStats", *s, timeCourantCritical);
        SNAP_D(c, "NodeStats", *s, totLatFlow);
        SNAP_D(c, "NodeStats", *s, maxLatFlow);
        SNAP_D(c, "NodeStats", *s, maxInflow);
        SNAP_D(c, "NodeStats", *s, maxOverflow);
        SNAP_D(c, "NodeStats", *s, maxPondedVol);
        SNAP_I(c, "NodeStats", *s, nonConvergedCount);
        SNAP_D(c, "NodeStats", *s, maxInflowDate);
        SNAP_D(c, "NodeStats", *s, maxOverflowDate);
    }

    // --- LinkStats
    if ( c->mode != SNAP_MANIFEST && Nobjects[LINK] > 0 && !LinkStats ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[LINK]); i++)
    {
        TLinkStats* s = SNAP_P(c, LinkStats, i, _snapDummyLink);
        SNAP_D(c, "LinkStats", *s, maxFlow);
        SNAP_D(c, "LinkStats", *s, maxFlowDate);
        SNAP_D(c, "LinkStats", *s, maxVeloc);
        SNAP_D(c, "LinkStats", *s, maxDepth);
        SNAP_D(c, "LinkStats", *s, maxStreetFilled);
        SNAP_D(c, "LinkStats", *s, timeNormalFlow);
        SNAP_D(c, "LinkStats", *s, timeInletControl);
        SNAP_D(c, "LinkStats", *s, timeSurcharged);
        SNAP_D(c, "LinkStats", *s, timeFullUpstream);
        SNAP_D(c, "LinkStats", *s, timeFullDnstream);
        SNAP_D(c, "LinkStats", *s, timeFullFlow);
        SNAP_D(c, "LinkStats", *s, timeCapacityLimited);
        for (k = 0; k < MAX_FLOW_CLASSES; k++)
        {
            snap_name(c, "LinkStats", "timeInFlowClass");
            snap_d(c, &s->timeInFlowClass[k]);
        }
        SNAP_D(c, "LinkStats", *s, timeCourantCritical);
        SNAP_L(c, "LinkStats", *s, flowTurns);
        SNAP_I(c, "LinkStats", *s, flowTurnSign);
    }

    // --- StorageStats
    if ( c->mode != SNAP_MANIFEST && Nnodes[STORAGE] > 0 && !StorageStats ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nnodes[STORAGE]); i++)
    {
        TStorageStats* s = SNAP_P(c, StorageStats, i, _snapDummyStorage);
        SNAP_D(c, "StorageStats", *s, initVol);
        SNAP_D(c, "StorageStats", *s, avgVol);
        SNAP_D(c, "StorageStats", *s, maxVol);
        SNAP_D(c, "StorageStats", *s, maxFlow);
        SNAP_D(c, "StorageStats", *s, evapLosses);
        SNAP_D(c, "StorageStats", *s, exfilLosses);
        SNAP_D(c, "StorageStats", *s, maxVolDate);
    }

    // --- OutfallStats. totalLoad is a per-pollutant array hanging off the
    //     struct; the POINTER is not serialized, its contents are.
    if ( c->mode != SNAP_MANIFEST && Nnodes[OUTFALL] > 0 && !OutfallStats ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nnodes[OUTFALL]); i++)
    {
        TOutfallStats* s = SNAP_P(c, OutfallStats, i, _snapDummyOutfall);
        SNAP_D(c, "OutfallStats", *s, avgFlow);
        SNAP_D(c, "OutfallStats", *s, maxFlow);
        SNAP_I(c, "OutfallStats", *s, totalPeriods);
        for (k = 0; k < SNAP_N(c, Nobjects[POLLUT]); k++)
        {
            snap_name(c, "OutfallStats", "totalLoad");
            if ( c->mode == SNAP_MANIFEST ) continue;
            if ( !s->totalLoad ) { c->error = 1; return; }
            snap_d(c, &s->totalLoad[k]);
        }
    }

    // --- PumpStats
    if ( c->mode != SNAP_MANIFEST && Nlinks[PUMP] > 0 && !PumpStats ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nlinks[PUMP]); i++)
    {
        TPumpStats* s = SNAP_P(c, PumpStats, i, _snapDummyPump);
        SNAP_D(c, "PumpStats", *s, utilized);
        SNAP_D(c, "PumpStats", *s, minFlow);
        SNAP_D(c, "PumpStats", *s, avgFlow);
        SNAP_D(c, "PumpStats", *s, maxFlow);
        SNAP_D(c, "PumpStats", *s, volume);
        SNAP_D(c, "PumpStats", *s, energy);
        SNAP_D(c, "PumpStats", *s, offCurveLow);
        SNAP_D(c, "PumpStats", *s, offCurveHigh);
        SNAP_I(c, "PumpStats", *s, startUps);
        SNAP_I(c, "PumpStats", *s, totalPeriods);
    }

    // --- SubcatchStats
    if ( c->mode != SNAP_MANIFEST && Nobjects[SUBCATCH] > 0 && !SubcatchStats ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[SUBCATCH]); i++)
    {
        TSubcatchStats* s = SNAP_P(c, SubcatchStats, i, _snapDummySubcatch);
        SNAP_D(c, "SubcatchStats", *s, precip);
        SNAP_D(c, "SubcatchStats", *s, runon);
        SNAP_D(c, "SubcatchStats", *s, evap);
        SNAP_D(c, "SubcatchStats", *s, infil);
        SNAP_D(c, "SubcatchStats", *s, runoff);
        SNAP_D(c, "SubcatchStats", *s, maxFlow);
        SNAP_D(c, "SubcatchStats", *s, impervRunoff);
        SNAP_D(c, "SubcatchStats", *s, pervRunoff);
    }

    // --- TimeStepStats: a single instance, private to stats.c
    {
        TTimeStepStats* s = (c->mode == SNAP_MANIFEST) ? &_snapDummyTimeStep : tss;
        if ( !s ) { c->error = 1; return; }
        SNAP_D(c, "TimeStepStats", *s, minTimeStep);
        SNAP_D(c, "TimeStepStats", *s, maxTimeStep);
        SNAP_D(c, "TimeStepStats", *s, routingTime);
        SNAP_I(c, "TimeStepStats", *s, timeStepCount);
        SNAP_D(c, "TimeStepStats", *s, trialsCount);
        SNAP_D(c, "TimeStepStats", *s, steadyStateTime);
        for (k = 0; k < TIMELEVELS; k++)
        {
            snap_name(c, "TimeStepStats", "timeStepIntervals");
            snap_d(c, &s->timeStepIntervals[k]);
        }
        for (k = 0; k < TIMELEVELS; k++)
        {
            snap_name(c, "TimeStepStats", "timeStepCounts");
            snap_i(c, &s->timeStepCounts[k]);
        }
    }

    // --- the four critical-statistics arrays. stats_findMaxStats() recomputes
    //     them at report time, so restoring them is redundant but harmless; they
    //     are serialized so this file's contents do not depend on that derivation.
    {
        TMaxStats*  arrays[4];
        const char* names[4] = { "MaxMassBalErrs", "MaxCourantCrit",
                                 "MaxFlowTurns",   "MaxNonConverged" };
        int a;
        arrays[0] = mbe; arrays[1] = cc; arrays[2] = ft; arrays[3] = nc;
        for (a = 0; a < 4; a++)
        {
            for (i = 0; i < SNAP_N(c, maxStats); i++)
            {
                TMaxStats* s = (c->mode == SNAP_MANIFEST)
                             ? &_snapDummyMax : &arrays[a][i];
                if ( c->mode != SNAP_MANIFEST && !arrays[a] ) { c->error = 1; return; }
                SNAP_I(c, names[a], *s, objType);
                SNAP_I(c, names[a], *s, index);
                SNAP_D(c, names[a], *s, value);
            }
        }
    }

    // --- mass-balance accumulators
    {
        TRunoffTotals* s = (c->mode == SNAP_MANIFEST) ? &_snapDummyRunoff : &RunoffTotals;
        SNAP_D(c, "RunoffTotals", *s, rainfall);
        SNAP_D(c, "RunoffTotals", *s, evap);
        SNAP_D(c, "RunoffTotals", *s, infil);
        SNAP_D(c, "RunoffTotals", *s, runoff);
        SNAP_D(c, "RunoffTotals", *s, drains);
        SNAP_D(c, "RunoffTotals", *s, runon);
        SNAP_D(c, "RunoffTotals", *s, initStorage);
        SNAP_D(c, "RunoffTotals", *s, finalStorage);
        SNAP_D(c, "RunoffTotals", *s, initSnowCover);
        SNAP_D(c, "RunoffTotals", *s, finalSnowCover);
        SNAP_D(c, "RunoffTotals", *s, snowRemoved);
        SNAP_D(c, "RunoffTotals", *s, pctError);
    }
    {
        TGwaterTotals* s = (c->mode == SNAP_MANIFEST) ? &_snapDummyGwater : &GwaterTotals;
        SNAP_D(c, "GwaterTotals", *s, infil);
        SNAP_D(c, "GwaterTotals", *s, upperEvap);
        SNAP_D(c, "GwaterTotals", *s, lowerEvap);
        SNAP_D(c, "GwaterTotals", *s, lowerPerc);
        SNAP_D(c, "GwaterTotals", *s, gwater);
        SNAP_D(c, "GwaterTotals", *s, initStorage);
        SNAP_D(c, "GwaterTotals", *s, finalStorage);
        SNAP_D(c, "GwaterTotals", *s, pctError);
    }
    {
        TRoutingTotals* rt[3];
        const char* rtn[3] = { "FlowTotals", "StepFlowTotals", "OldStepFlowTotals" };
        int a;
        rt[0] = &FlowTotals; rt[1] = &StepFlowTotals; rt[2] = &OldStepFlowTotals;
        for (a = 0; a < 3; a++)
        {
            TRoutingTotals* s = (c->mode == SNAP_MANIFEST) ? &_snapDummyRouting : rt[a];
            SNAP_D(c, rtn[a], *s, dwInflow);
            SNAP_D(c, rtn[a], *s, wwInflow);
            SNAP_D(c, rtn[a], *s, gwInflow);
            SNAP_D(c, rtn[a], *s, iiInflow);
            SNAP_D(c, rtn[a], *s, exInflow);
            SNAP_D(c, rtn[a], *s, flooding);
            SNAP_D(c, rtn[a], *s, outflow);
            SNAP_D(c, rtn[a], *s, evapLoss);
            SNAP_D(c, rtn[a], *s, seepLoss);
            SNAP_D(c, rtn[a], *s, reacted);
            SNAP_D(c, rtn[a], *s, initStorage);
            SNAP_D(c, rtn[a], *s, finalStorage);
            SNAP_D(c, rtn[a], *s, pctError);
        }
    }

    // --- per-pollutant totals
    if ( c->mode != SNAP_MANIFEST && Nobjects[POLLUT] > 0 && !LoadingTotals ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[POLLUT]); i++)
    {
        TLoadingTotals* s = SNAP_P(c, LoadingTotals, i, _snapDummyLoading);
        SNAP_D(c, "LoadingTotals", *s, initLoad);
        SNAP_D(c, "LoadingTotals", *s, buildup);
        SNAP_D(c, "LoadingTotals", *s, deposition);
        SNAP_D(c, "LoadingTotals", *s, sweeping);
        SNAP_D(c, "LoadingTotals", *s, bmpRemoval);
        SNAP_D(c, "LoadingTotals", *s, infil);
        SNAP_D(c, "LoadingTotals", *s, runoff);
        SNAP_D(c, "LoadingTotals", *s, finalLoad);
        SNAP_D(c, "LoadingTotals", *s, pctError);
    }
    if ( c->mode != SNAP_MANIFEST && Nobjects[POLLUT] > 0 && !QualTotals ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[POLLUT]); i++)
    {
        TRoutingTotals* s = SNAP_P(c, QualTotals, i, _snapDummyRouting);
        SNAP_D(c, "QualTotals", *s, dwInflow);
        SNAP_D(c, "QualTotals", *s, wwInflow);
        SNAP_D(c, "QualTotals", *s, gwInflow);
        SNAP_D(c, "QualTotals", *s, iiInflow);
        SNAP_D(c, "QualTotals", *s, exInflow);
        SNAP_D(c, "QualTotals", *s, flooding);
        SNAP_D(c, "QualTotals", *s, outflow);
        SNAP_D(c, "QualTotals", *s, evapLoss);
        SNAP_D(c, "QualTotals", *s, seepLoss);
        SNAP_D(c, "QualTotals", *s, reacted);
        SNAP_D(c, "QualTotals", *s, initStorage);
        SNAP_D(c, "QualTotals", *s, finalStorage);
        SNAP_D(c, "QualTotals", *s, pctError);
    }
    if ( c->mode != SNAP_MANIFEST && Nobjects[POLLUT] > 0 && !StepQualTotals ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[POLLUT]); i++)
    {
        TRoutingTotals* s = SNAP_P(c, StepQualTotals, i, _snapDummyRouting);
        SNAP_D(c, "StepQualTotals", *s, dwInflow);
        SNAP_D(c, "StepQualTotals", *s, wwInflow);
        SNAP_D(c, "StepQualTotals", *s, gwInflow);
        SNAP_D(c, "StepQualTotals", *s, iiInflow);
        SNAP_D(c, "StepQualTotals", *s, exInflow);
        SNAP_D(c, "StepQualTotals", *s, flooding);
        SNAP_D(c, "StepQualTotals", *s, outflow);
        SNAP_D(c, "StepQualTotals", *s, evapLoss);
        SNAP_D(c, "StepQualTotals", *s, seepLoss);
        SNAP_D(c, "StepQualTotals", *s, reacted);
        SNAP_D(c, "StepQualTotals", *s, initStorage);
        SNAP_D(c, "StepQualTotals", *s, finalStorage);
        SNAP_D(c, "StepQualTotals", *s, pctError);
    }

    // --- per-node mass-balance volumes; mass-balance errors are divided by these.
    if ( c->mode != SNAP_MANIFEST && Nobjects[NODE] > 0 && (!NodeInflow || !NodeOutflow) )
    { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[NODE]); i++)
    {
        snap_name(c, "NodeInflow", "value");
        snap_d(c, (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : &NodeInflow[i]);
    }
    for (i = 0; i < SNAP_N(c, Nobjects[NODE]); i++)
    {
        snap_name(c, "NodeOutflow", "value");
        snap_d(c, (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : &NodeOutflow[i]);
    }

    // --- scalar accumulators (ReportStepCount and NonConvergeCount live in no
    //     stats struct and are divisors used by the report writers).
    {
        double* dd; long* ll;
        dd = (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : &MaxOutfallFlow;
        snap_name(c, "MaxOutfallFlow", "value");  snap_d(c, dd);
        dd = (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : &MaxRunoffFlow;
        snap_name(c, "MaxRunoffFlow", "value");   snap_d(c, dd);
        dd = (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : &RoutingTimeSpan;
        snap_name(c, "RoutingTimeSpan", "value"); snap_d(c, dd);
        dd = (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : &TotalArea;
        snap_name(c, "TotalArea", "value");       snap_d(c, dd);
        dd = (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : sysOut;
        if ( !dd ) { c->error = 1; return; }
        snap_name(c, "SysOutfallFlow", "value");  snap_d(c, dd);
        ll = (c->mode == SNAP_MANIFEST) ? &_snapDummyLong : &ReportStepCount;
        snap_name(c, "ReportStepCount", "value");  snap_l(c, ll);
        ll = (c->mode == SNAP_MANIFEST) ? &_snapDummyLong : &NonConvergeCount;
        snap_name(c, "NonConvergeCount", "value"); snap_l(c, ll);
        ll = (c->mode == SNAP_MANIFEST) ? &_snapDummyLong : &TotalStepCount;
        snap_name(c, "TotalStepCount", "value");   snap_l(c, ll);
    }

    // =====================================================================
    // Routing state live across the swmm_step boundary: everything below is
    // reset by the start path, read before the step writes it, and therefore
    // carried by a resume. The admitted set is the Criterion-P section of
    // test/inventory/snapshot_inventory.txt.
    // =====================================================================

    // --- Node[]: the routing half of TNode. surDepth is deliberately absent:
    //     it is .inp configuration with no routing write anywhere, and a stale
    //     snapshot of it would silently override the running model.
    if ( c->mode != SNAP_MANIFEST && Nobjects[NODE] > 0 && !Node ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[NODE]); i++)
    {
        TNode* s = SNAP_P(c, Node, i, _snapDummyNodeObj);
        SNAP_D(c, "Node", *s, inflow);
        SNAP_D(c, "Node", *s, outflow);
        SNAP_D(c, "Node", *s, losses);
        SNAP_D(c, "Node", *s, newVolume);
        SNAP_D(c, "Node", *s, overflow);
        SNAP_D(c, "Node", *s, oldDepth);
        SNAP_D(c, "Node", *s, newDepth);
        SNAP_D(c, "Node", *s, newLatFlow);
        SNAP_D(c, "Node", *s, oldFlowInflow);
        SNAP_D(c, "Node", *s, oldNetInflow);
        SNAP_C(c, "Node", *s, updated);
        // Water-quality state (V7), Nobjects[POLLUT] values each. Emitted
        // whatever IgnoreQuality says, so the payload length stays a function
        // of the shape block alone; the NULL test sits inside the loop, so a
        // pollutant-free model's zero-length arrays never reach it.
        for (k = 0; k < SNAP_N(c, Nobjects[POLLUT]); k++)
        {
            snap_name(c, "Node", "oldQual");
            if ( c->mode == SNAP_MANIFEST ) continue;
            if ( !s->oldQual ) { c->error = 1; return; }
            snap_d(c, &s->oldQual[k]);
        }
        for (k = 0; k < SNAP_N(c, Nobjects[POLLUT]); k++)
        {
            snap_name(c, "Node", "newQual");
            if ( c->mode == SNAP_MANIFEST ) continue;
            if ( !s->newQual ) { c->error = 1; return; }
            snap_d(c, &s->newQual[k]);
        }
    }

    // --- Link[]: the routing half of TLink.
    if ( c->mode != SNAP_MANIFEST && Nobjects[LINK] > 0 && !Link ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nobjects[LINK]); i++)
    {
        TLink* s = SNAP_P(c, Link, i, _snapDummyLinkObj);
        SNAP_D(c, "Link", *s, newFlow);
        SNAP_D(c, "Link", *s, newDepth);
        SNAP_D(c, "Link", *s, newVolume);
        SNAP_D(c, "Link", *s, setting);
        SNAP_D(c, "Link", *s, targetSetting);
        SNAP_D(c, "Link", *s, timeLastSet);
        SNAP_D(c, "Link", *s, froude);
        SNAP_D(c, "Link", *s, dqdh);
        SNAP_I(c, "Link", *s, flowClass);
        SNAP_C(c, "Link", *s, normalFlow);
        SNAP_C(c, "Link", *s, inletControl);
        // Water-quality state (V7), as in the Node[] block above.
        for (k = 0; k < SNAP_N(c, Nobjects[POLLUT]); k++)
        {
            snap_name(c, "Link", "oldQual");
            if ( c->mode == SNAP_MANIFEST ) continue;
            if ( !s->oldQual ) { c->error = 1; return; }
            snap_d(c, &s->oldQual[k]);
        }
        for (k = 0; k < SNAP_N(c, Nobjects[POLLUT]); k++)
        {
            snap_name(c, "Link", "newQual");
            if ( c->mode == SNAP_MANIFEST ) continue;
            if ( !s->newQual ) { c->error = 1; return; }
            snap_d(c, &s->newQual[k]);
        }
        for (k = 0; k < SNAP_N(c, Nobjects[POLLUT]); k++)
        {
            snap_name(c, "Link", "totalLoad");
            if ( c->mode == SNAP_MANIFEST ) continue;
            if ( !s->totalLoad ) { c->error = 1; return; }
            snap_d(c, &s->totalLoad[k]);
        }
    }

    // --- Conduit[]: indexed by Nlinks[CONDUIT], NOT by Nobjects[LINK].
    if ( c->mode != SNAP_MANIFEST && Nlinks[CONDUIT] > 0 && !Conduit ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nlinks[CONDUIT]); i++)
    {
        TConduit* s = SNAP_P(c, Conduit, i, _snapDummyConduit);
        SNAP_D(c, "Conduit", *s, a1);
        SNAP_D(c, "Conduit", *s, q1);
        SNAP_D(c, "Conduit", *s, q2);
        SNAP_D(c, "Conduit", *s, evapLossRate);
        SNAP_D(c, "Conduit", *s, seepLossRate);
        SNAP_C(c, "Conduit", *s, capacityLimited);
        SNAP_C(c, "Conduit", *s, fullState);
    }

    // --- Outfall[]: wRouted is a per-pollutant array -- Nobjects[POLLUT] values
    //     per outfall, one manifest line. The count does NOT depend on routeTo:
    //     node.c allocates wRouted only when routeTo >= 0, and a route-less
    //     outfall emits placeholder zeros, because none of the twelve shape
    //     dimensions records routeTo and a routeTo-dependent length would pass
    //     every shape check and then mis-stride every later field.
    if ( c->mode != SNAP_MANIFEST && Nnodes[OUTFALL] > 0 && !Outfall ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nnodes[OUTFALL]); i++)
    {
        TOutfall* s = SNAP_P(c, Outfall, i, _snapDummyOutfallObj);
        SNAP_D(c, "Outfall", *s, vRouted);

        // Keyed on routeTo, which is what the allocation is keyed on: the
        // array is missing only where it should exist. Keying on the pollutant
        // count alone fired on every route-less outfall of a model carrying
        // pollutants and cut short every snapshot such a model wrote. continue,
        // not return: c->error is latched, so one outfall cannot end the
        // traversal for the whole file.
        if ( c->mode != SNAP_MANIFEST && Nobjects[POLLUT] > 0
             && s->routeTo >= 0 && !s->wRouted )
        { c->error = 1; continue; }

        for (k = 0; k < SNAP_N(c, Nobjects[POLLUT]); k++)
        {
            // Three-way selection: a route-less outfall reaches the placeholder.
            // The two-way form it replaces forms &NULL[k] there, and the guard
            // above no longer refuses that case.
            double* slot;
            snap_name(c, "Outfall", "wRouted");
            if      ( c->mode == SNAP_MANIFEST ) slot = &_snapDummyScalar;
            else if ( s->wRouted )               slot = &s->wRouted[k];
            else                                 slot = &wRoutedPlaceholder;
            snap_d(c, slot);
        }
    }

    // --- Storage[]: indexed by Nnodes[STORAGE].
    if ( c->mode != SNAP_MANIFEST && Nnodes[STORAGE] > 0 && !Storage ) { c->error = 1; return; }
    for (i = 0; i < SNAP_N(c, Nnodes[STORAGE]); i++)
    {
        TStorage* s = SNAP_P(c, Storage, i, _snapDummyStorageObj);
        SNAP_D(c, "Storage", *s, hrt);
        SNAP_D(c, "Storage", *s, evapLoss);
        SNAP_D(c, "Storage", *s, exfilLoss);
    }

    // --- Xnode[]: dynwave.c's extended nodal array, reached through accessors
    //     because TXnode is private to dynwave.c. Count is 0 unless routing is
    //     dynamic wave; the manifest still names both fields.
    for (i = 0; i < SNAP_N(c, dynwave_getSnapshotCount()); i++)
    {
        double* osa = &_snapDummyScalar;
        double* dyd = &_snapDummyScalar;
        if ( c->mode != SNAP_MANIFEST &&
             !dynwave_getSnapshotRefs(i, &osa, &dyd) ) { c->error = 1; return; }
        snap_name(c, "Xnode", "oldSurfArea"); snap_d(c, osa);
        snap_name(c, "Xnode", "dYdT");        snap_d(c, dyd);
    }

    // --- the volume-exact update's carried water and pipe end water. Named and
    //     written only with the update on, so a snapshot without it is unchanged;
    //     a snapshot and a run that differ in it have different manifests.
    if ( dynwave_getNodeStoreParts() )
    {
        for (i = 0; i < SNAP_N(c, Nobjects[NODE]); i++)
        {
            double* carry = &_snapDummyScalar;
            if ( c->mode != SNAP_MANIFEST &&
                 !dynwave_getNodeStoreRefs(i, &carry) ) { c->error = 1; return; }
            snap_name(c, "NodeStore", "carry");   snap_d(c, carry);
        }
        for (i = 0; i < SNAP_N(c, Nlinks[CONDUIT]); i++)
        {
            double* end1 = &_snapDummyScalar;
            double* end2 = &_snapDummyScalar;
            if ( c->mode != SNAP_MANIFEST &&
                 !dynwave_getPipeStoreRefs(i, &end1, &end2) ) { c->error = 1; return; }
            snap_name(c, "NodeStore", "pipe1");   snap_d(c, end1);
            snap_name(c, "NodeStore", "pipe2");   snap_d(c, end2);
        }
    }

    // --- the global routing clocks: singletons reset by the start path and
    //     read before the step writes them (NewRoutingTime/ReportTime are
    //     extern in globals.h; NewRuleTime/NextEvent are static in routing.c
    //     and reached through routing_getSnapshotRefs). swmm_step's elapsedTime
    //     out-param is not state -- it is zeroed and rewritten every call.
    {
        double* nrt = &_snapDummyScalar;
        int*    nev = &_snapDummyInt;
        int*    bev = &_snapDummyInt;
        double* vst = &_snapDummyScalar;
        double* dd;

        dd = (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : &NewRoutingTime;
        snap_name(c, "NewRoutingTime", "value"); snap_d(c, dd);
        dd = (c->mode == SNAP_MANIFEST) ? &_snapDummyScalar : &ReportTime;
        snap_name(c, "ReportTime", "value");     snap_d(c, dd);

        if ( c->mode != SNAP_MANIFEST ) routing_getSnapshotRefs(&nrt, &nev, &bev);
        snap_name(c, "NewRuleTime", "value");    snap_d(c, nrt);
        snap_name(c, "NextEvent", "value");      snap_i(c, nev);

        // --- the two routing sentinels: read as carried-over values before the
        //     step writes them, reset by the start path (BetweenEvents in
        //     routing.c, VariableStep in dynwave.c).
        snap_name(c, "BetweenEvents", "value");  snap_i(c, bev);

        if ( c->mode != SNAP_MANIFEST ) dynwave_getVariableStepRef(&vst);
        snap_name(c, "VariableStep", "value");   snap_d(c, vst);
    }

    // --- the output-period count (format V5). Nperiods is a globals.h long;
    //     output_open resets it to 0, so nothing but the snapshot carries it
    //     across a resume. It is load-bearing for the resumed run's period
    //     offsets (output_positionForResume), output_end's trailer and
    //     report.c's detail-table loops (period = 1..Nperiods read back from
    //     the .out).
    {
        long* np = (c->mode == SNAP_MANIFEST) ? &_snapDummyLong : &Nperiods;
        snap_name(c, "Nperiods", "value");       snap_l(c, np);
    }
}

//=============================================================================

char* snapshot_buildManifest(long* nFields)
//
//  Input:   nFields = receives the number of manifest entries (may be NULL)
//  Output:  returns a newly allocated NUL-terminated manifest string, or NULL
//  Purpose: the {object, field} names this serializer writes, in write order.
//           Generated by the same traversal as the payload, so the two cannot
//           describe different field sets.
//
{
    TSnapCtx c;
    memset(&c, 0, sizeof(c));
    c.mode = SNAP_MANIFEST;
    snapshot_traverse(&c, SNAPSHOT_MAX_STATS);
    if ( c.error ) { free(c.manifest); return NULL; }
    if ( nFields ) *nFields = c.count;
    return c.manifest;
}

//=============================================================================

// The number of double-width values the payload carries for the running model,
// or -1 when the traversal refuses. File-internal: snapshot_save's length check
// and snapshot_load's refusal are its only consumers, so funcs.h gains no
// declaration.
static long snapshot_expectedValueCount(int maxStats)
{
    TSnapCtx c;
    memset(&c, 0, sizeof(c));
    c.mode = SNAP_COUNT;
    snapshot_traverse(&c, maxStats);
    if ( c.error ) return -1;
    return c.count;
}

//=============================================================================

// Suffix of the temporary a snapshot is written to before it is published. Its
// extension is not ".snapshot", which is what keeps a partial write invisible to
// classify_missing_snapshot and to the retention prune in swmm_triton.h; that
// file's ".part" literal must match this one.
#define SNAPSHOT_PART_SUFFIX  ".part"

// Suffix of the marker snapshot_save leaves when its count pass refuses the
// model state (one text line) or its length check fails after the write (the
// temporary, renamed). Must match the ".failed" swmm_triton.h tests for; like
// ".part" it is never counted or pruned as a published snapshot.
#define SNAPSHOT_FAILED_SUFFIX  ".failed"

// The one line a count-pass refusal writes into its ".failed" marker.
#define SNAPSHOT_REFUSED_TEXT \
    "SNAPSHOT REFUSED BEFORE WRITE: a structural guard rejected the model state in the count pass"

int snapshot_save(const char* path)
//
//  Input:   path = snapshot file to create
//  Output:  returns 0 on success, non-zero on failure
//  Purpose: writes SWMM's statistics and mass-balance accumulators at full
//           double precision.
//
//  Writes "{path}.part", checks its value count against an independent count
//  pass, and only then publishes it by rename, so a resume never loads an
//  unusable file under the published name: a writer killed mid-traversal
//  leaves the temporary and no published file, a state the resume can name,
//  where a short published file was indistinguishable from a build mismatch.
//  No fsync: the failures this guards against are process kills, which a
//  userspace flush covers.
//
//  A refused or failed write leaves "{path}.failed" and the next resume at this
//  checkpoint STOPS on it (swmm_snapshot_failed_replay=1 replays instead).
//  This deliberately reverses the earlier policy that a failed write leaves
//  nothing and silently costs a replay: a write this build cannot complete is
//  a defect or a full disk, and a silent fallback hides it behind correct but
//  slow numbers.
//
{
    FILE*  f;
    TSnapCtx c;
    TSnapshotShape shape;
    int    hdr[4];
    int    shp[SNAPSHOT_SHAPE_FIELDS];
    char*  manifest;
    char*  part;
    size_t partLen;
    long   nFields = 0;
    long   expected;
    int    mlen;

    // A count-pass refusal can only be a structural guard rejecting the model
    // state (the pass touches no file), so it too leaves a ".failed", holding
    // one text line so an operator can tell it from a failed write. Created
    // exclusively ("wx"): an existing marker is evidence and is not overwritten.
    expected = snapshot_expectedValueCount(SNAPSHOT_MAX_STATS);
    if ( expected < 0 )
    {
        size_t refusedLen = strlen(path) + strlen(SNAPSHOT_FAILED_SUFFIX) + 1;
        char*  refused    = (char*) malloc(refusedLen);
        if ( refused )
        {
            FILE* rf;
            snprintf(refused, refusedLen, "%s%s", path, SNAPSHOT_FAILED_SUFFIX);
            rf = fopen(refused, "wx");
            if ( rf )
            {
                fputs(SNAPSHOT_REFUSED_TEXT "\n", rf);
                fclose(rf);
            }
            free(refused);
        }
        return 1;
    }

    manifest = snapshot_buildManifest(&nFields);
    if ( !manifest ) return 1;
    mlen = (int) strlen(manifest);

    partLen = strlen(path) + strlen(SNAPSHOT_PART_SUFFIX) + 1;
    part    = (char*) malloc(partLen);
    if ( !part ) { free(manifest); return 1; }
    snprintf(part, partLen, "%s%s", path, SNAPSHOT_PART_SUFFIX);

    f = fopen(part, "wb");
    if ( !f ) { free(manifest); free(part); return 1; }

    snapshot_currentShape(&shape, SNAPSHOT_MAX_STATS);
    hdr[0] = SNAPSHOT_MAGIC;
    hdr[1] = SNAPSHOT_VERSION;
    hdr[2] = (int) sizeof(double);
    hdr[3] = mlen;
    memcpy(shp, &shape, sizeof(shp));

    if ( fwrite(hdr, sizeof(int), 4, f) != 4 ||
         fwrite(shp, sizeof(int), SNAPSHOT_SHAPE_FIELDS, f) != SNAPSHOT_SHAPE_FIELDS ||
         (mlen > 0 && fwrite(manifest, 1, (size_t) mlen, f) != (size_t) mlen) )
    {
        fclose(f); remove(part); free(manifest); free(part); return 1;
    }
    free(manifest);

    memset(&c, 0, sizeof(c));
    c.mode = SNAP_WRITE;
    c.f    = f;
    snapshot_traverse(&c, SNAPSHOT_MAX_STATS);

    // The length-check arm (a failed fwrite or fclose, or a count disagreement)
    // KEEPS its temporary as "{path}.failed": c.error cannot say which cause it
    // was, so the bytes are the operator's evidence. Not ".killed", which the
    // resume writes for a cut-off write; one name per cause. If that rename
    // fails the temporary is removed, since a surviving ".part" would be read
    // as a cut-off write. A remove that fails is reported: the leftover is never
    // loaded but is never reclaimed either. The published name is never created.
    if ( fclose(f) != 0 || c.error || c.count != expected )
    {
        size_t failedLen = strlen(path) + strlen(SNAPSHOT_FAILED_SUFFIX) + 1;
        char*  failed    = (char*) malloc(failedLen);
        int    kept      = 0;
        if ( failed )
        {
            snprintf(failed, failedLen, "%s%s", path, SNAPSHOT_FAILED_SUFFIX);
            if ( rename(part, failed) == 0 ) kept = 1;
            else
                fprintf(stderr,
                    "WARNING: could not keep the failed SWMM snapshot %s as %s "
                    "(%s); removing it instead\n", part, failed, strerror(errno));
            free(failed);
        }
        if ( !kept && remove(part) != 0 )
            fprintf(stderr,
                "WARNING: could not remove the partial SWMM snapshot %s (%s); "
                "it will not be loaded but it will not be reclaimed either\n",
                part, strerror(errno));
        free(part);
        return 1;
    }

    // Publish. Its atomicity on the target filesystem is assumed, not measured.
    if ( rename(part, path) != 0 )
    {
        fprintf(stderr,
            "WARNING: could not publish the SWMM snapshot %s from its temporary "
            "%s (%s)\n", path, part, strerror(errno));
        if ( remove(part) != 0 )
            fprintf(stderr,
                "WARNING: could not remove the unpublished SWMM snapshot "
                "temporary %s (%s)\n", part, strerror(errno));
        free(part);
        return 1;
    }

    free(part);
    return SNAPSHOT_OK;
}

//=============================================================================

int snapshot_load(const char* path, char* errMsg, int errMsgLen)
//
//  Input:   path      = snapshot file to read
//           errMsg    = buffer receiving a human-readable refusal reason
//           errMsgLen = its size
//  Output:  returns 0 on success, non-zero on refusal
//  Purpose: restores SWMM's accumulators from a snapshot. Every refusal names
//           the mismatching quantity (version, precision, shape, field set).
//  send an operator to re-run from scratch without telling them which of the
//  .inp, the build precision or the solver version changed under them.
//
{
    FILE* f;
    TSnapCtx c;
    TSnapshotShape want, got;
    int   hdr[4];
    int   shp[SNAPSHOT_SHAPE_FIELDS];
    char* manifest = NULL;
    char* mine     = NULL;
    long  nFields  = 0;
    long  payloadStart = -1;
    long  expected     = -1;
    long  actual       = -1;
    int   rc = SNAPSHOT_UNREADABLE;

    if ( errMsg && errMsgLen > 0 ) errMsg[0] = '\0';

    f = fopen(path, "rb");
    if ( !f )
    {
        // ENOENT is the legitimate case the caller falls back on; any other
        // open failure is a defect and must not be laundered into a fallback.
        if ( errno == ENOENT )
        {
            if ( errMsg ) snprintf(errMsg, errMsgLen,
                "snapshot not found: %s", path);
            return SNAPSHOT_ABSENT;
        }
        if ( errMsg ) snprintf(errMsg, errMsgLen,
            "snapshot could not be opened (%s): %s", strerror(errno), path);
        return SNAPSHOT_UNREADABLE;
    }

    if ( fread(hdr, sizeof(int), 4, f) != 4 )
    {
        if ( errMsg ) snprintf(errMsg, errMsgLen,
            "snapshot header is short (file truncated): %s", path);
        fclose(f); return SNAPSHOT_UNREADABLE;
    }
    if ( hdr[0] != SNAPSHOT_MAGIC )
    {
        if ( errMsg ) snprintf(errMsg, errMsgLen,
            "snapshot has a bad magic (0x%08X, expected 0x%08X): %s",
            (unsigned) hdr[0], (unsigned) SNAPSHOT_MAGIC, path);
        fclose(f); return SNAPSHOT_UNREADABLE;
    }
    if ( hdr[1] != SNAPSHOT_VERSION )
    {
        if ( errMsg ) snprintf(errMsg, errMsgLen,
            "snapshot is version %d but this build reads version %d",
            hdr[1], SNAPSHOT_VERSION);
        fclose(f); return SNAPSHOT_UNREADABLE;
    }
    if ( hdr[2] != (int) sizeof(double) )
    {
        if ( errMsg ) snprintf(errMsg, errMsgLen,
            "snapshot stores %d-byte values but this build's double is %d bytes",
            hdr[2], (int) sizeof(double));
        fclose(f); return SNAPSHOT_UNREADABLE;
    }
    if ( fread(shp, sizeof(int), SNAPSHOT_SHAPE_FIELDS, f) != SNAPSHOT_SHAPE_FIELDS )
    {
        if ( errMsg ) snprintf(errMsg, errMsgLen,
            "snapshot shape block is short (file truncated): %s", path);
        fclose(f); return SNAPSHOT_UNREADABLE;
    }
    memcpy(&got, shp, sizeof(got));
    snapshot_currentShape(&want, SNAPSHOT_MAX_STATS);

#define SHAPE_CHECK(field, label)                                              \
    if ( got.field != want.field )                                             \
    {                                                                          \
        if ( errMsg ) snprintf(errMsg, errMsgLen,                              \
            "snapshot describes %d %s but this run has %d -- the .inp or the "  \
            "coupling changed between runs", got.field, label, want.field);    \
        fclose(f); return SNAPSHOT_UNREADABLE;                                                   \
    }
    SHAPE_CHECK(nNodes,      "node(s)")
    SHAPE_CHECK(nLinks,      "link(s)")
    SHAPE_CHECK(nSubcatch,   "subcatchment(s)")
    SHAPE_CHECK(nPollut,     "pollutant(s)")
    SHAPE_CHECK(nStorage,    "storage node(s)")
    SHAPE_CHECK(nOutfall,    "outfall node(s)")
    SHAPE_CHECK(nPump,       "pump(s)")
    SHAPE_CHECK(maxStats,    "critical-statistics slot(s)")
    SHAPE_CHECK(timeLevels,  "time-step level(s)")
    SHAPE_CHECK(flowClasses, "flow class(es)")
    SHAPE_CHECK(nConduit,    "conduit link(s)")
    SHAPE_CHECK(nXnode,      "dynamic-wave extended node(s)")
#undef SHAPE_CHECK

    // --- the manifest must match this build's serializer: this is what catches
    //     an upstream struct change the shape block cannot see.
    if ( hdr[3] > 0 )
    {
        manifest = (char*) malloc((size_t) hdr[3] + 1);
        if ( !manifest )
        {
            if ( errMsg ) snprintf(errMsg, errMsgLen, "out of memory reading snapshot manifest");
            fclose(f); return SNAPSHOT_UNREADABLE;
        }
        if ( fread(manifest, 1, (size_t) hdr[3], f) != (size_t) hdr[3] )
        {
            if ( errMsg ) snprintf(errMsg, errMsgLen,
                "snapshot manifest is short (file truncated): %s", path);
            free(manifest); fclose(f); return SNAPSHOT_UNREADABLE;
        }
        manifest[hdr[3]] = '\0';
    }
    mine = snapshot_buildManifest(&nFields);
    if ( !mine )
    {
        if ( errMsg ) snprintf(errMsg, errMsgLen, "could not build this build's snapshot manifest");
        free(manifest); fclose(f); return SNAPSHOT_UNREADABLE;
    }
    if ( !manifest || strcmp(manifest, mine) != 0 )
    {
        if ( errMsg ) snprintf(errMsg, errMsgLen,
            "snapshot field manifest does not match this build's serializer -- "
            "the vendored EPA structs changed between the writing and reading "
            "builds; re-run from a clean start (checkpoint_id=0)");
        free(manifest); free(mine); fclose(f); return SNAPSHOT_UNREADABLE;
    }
    free(manifest); free(mine);

    // Measure the payload extent before reading it, so a refusal carries the
    // two counts that disagree rather than a guessed cause: a file from an
    // older build, a corrupt file and a writer killed mid-traversal all read as
    // "short", and only expected-versus-actual tells them apart.
    payloadStart = ftell(f);
    expected     = snapshot_expectedValueCount(SNAPSHOT_MAX_STATS);
    if ( payloadStart >= 0 && fseek(f, 0, SEEK_END) == 0 )
    {
        const long fileEnd = ftell(f);
        if ( fileEnd >= payloadStart ) actual = (fileEnd - payloadStart) / (long) sizeof(double);
        if ( fseek(f, payloadStart, SEEK_SET) != 0 )
        {
            if ( errMsg ) snprintf(errMsg, errMsgLen,
                "snapshot payload could not be positioned for reading: %s", path);
            fclose(f); return SNAPSHOT_UNREADABLE;
        }
    }

    memset(&c, 0, sizeof(c));
    c.mode = SNAP_READ;
    c.f    = f;
    snapshot_traverse(&c, SNAPSHOT_MAX_STATS);
    rc = c.error ? SNAPSHOT_UNREADABLE : SNAPSHOT_OK;
    // States what disagreed and by how much, and no cause; -1 marks a figure
    // that could not be measured.
    if ( rc && errMsg ) snprintf(errMsg, errMsgLen,
        "snapshot payload holds %ld value(s) and this model requires %ld "
        "(values read before the traversal stopped: %ld): %s",
        actual, expected, c.count, path);

    fclose(f);
    return rc;
}
