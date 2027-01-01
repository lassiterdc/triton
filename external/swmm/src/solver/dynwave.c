//-----------------------------------------------------------------------------
//   dynwave.c
//
//   Project:  EPA SWMM5
//   Version:  5.2
//   Date:     07/13/23  (Build 5.2.4)
//   Author:   L. Rossman
//             M. Tryby (EPA)
//             R. Dickinson (CDM)
//
//   Dynamic wave flow routing functions.
//
//   This module solves the dynamic wave flow routing equations using
//   Picard Iterations (i.e., a method of successive approximations)
//   to solve the explicit form of the continuity and momentum equations
//   for conduits.
//
//   Update History
//   ==============
//   Build 5.1.002:
//   - Only non-ponded nodal surface area is saved for use in
//     surcharge algorithm.
//   Build 5.1.007:
//   - Node losses added to node outflow variable instead of treated
//     as a separate item when computing change in node flow volume.
//   Build 5.1.008:
//   - Module-specific constants moved here from project.c.
//   - Support added for user-specified minimum variable time step.
//   - Node crown elevations found here instead of in flowrout.c module.
//   - OpenMP use to parallelize findLinkFlows() & findNodeDepths().
//   - Bug in finding complete list of capacity limited links fixed.
//   Build 5.1.011:
//   - Added test for failed memory allocation.
//   - Fixed illegal array index bug for Ideal Pumps.
//   Build 5.1.013:
//   - Include omp.h protected against lack of compiler support for OpenMP.
//   - SurchargeMethod option used to decide how node surcharging is handled.
//   - Storage nodes allowed to pressurize if their surcharge depth > 0.
//   - Minimum flow needed to compute a Courant time step modified.
//   Build 5.1.014:
//   - updateNodeFlows() modified to subtract conduit evap. and seepage losses
//     from downstream node inflow instead of upstream node outflow.
//   Build 5.1.015:
//   - Roll back the 5.1.014 change for conduit losses in updateNodeFlows().
//   Build 5.2.0:
//   - Support added for reporting most frequent non-converging links.
//   Build 5.2.4:
//   - Conduit evap+seepage outflow split evenly between outflow from
//     conduit's upstream and non-outfall downstream nodes.
//-----------------------------------------------------------------------------
#define _CRT_SECURE_NO_DEPRECATE

#include <stdlib.h>
#include <math.h>
#include "headers.h"
#include "swmm5.h"                     // SWMM_NODE_STORE_* //TRITON

//-----------------------------------------------------------------------------
//     Constants 
//-----------------------------------------------------------------------------
static const double MINTIMESTEP         = 0.001;  // min. time step (sec)
static const double OMEGA               = 0.5;    // under-relaxation parameter
static const double DEFAULT_SURFAREA    = 12.566; // Min. nodal surface area (~4 ft diam.)
static const double DEFAULT_HEADTOL     = 0.005;  // Default head tolerance (ft)
static const double EXTRAN_CROWN_CUTOFF = 0.96;   // crown cutoff for EXTRAN
static const double SLOT_CROWN_CUTOFF   = 0.985257; // crown cutoff for SLOT
static const int    DEFAULT_MAXTRIALS   = 8;      // Max. trials per time step
static const double AGREEMENT_LIMIT_FT3 = 0.003 / 0.028316846592; // 0.003 m3 (ft3) //TRITON


//-----------------------------------------------------------------------------
//  Data Structures
//-----------------------------------------------------------------------------
typedef struct 
{
    char    converged;                 // TRUE if iterations for a node done
    char    storeUnmet;                // held ponded node off the store law (TRITON)
    double  newSurfArea;               // current surface area (ft2)
    double  oldSurfArea;               // previous surface area (ft2)
    double  sumdqdh;                   // sum of dqdh from adjoining links
    double  dYdT;                      // change in depth w.r.t. time (ft/sec)
} TXnode;

//-----------------------------------------------------------------------------
//  Shared Variables
//-----------------------------------------------------------------------------
static double  VariableStep;           // size of variable time step (sec)
static TXnode* Xnode;                  // extended nodal information

static double  Omega;                  // actual under-relaxation parameter
static int     Steps;                  // number of Picard iterations

// --- coupling-diagnostics capture state (TRITON). Capture only: no routing
//     statement reads any of these. Allocated and freed here, written by
//     setNodeDepth/getFloodedDepth and dynwave_execute/swmm_step, read by the
//     dynwave_get*StepDiagnostics functions after the step.
static double* DiagPath3;              // signed path-3 volume per node, last trial (ft3) //TRITON
static int     DiagStepRan;            // TRUE once dynwave_execute ran in the current swmm_step //TRITON
#ifdef TRITON_DIAG_TEST_OMP_REDUCTION
static double  DiagTestP3Pos;          // test-only: thread-order sum of positive path-3 (ft3) //TRITON
static double  DiagTestP3Neg;          // test-only: thread-order sum of negative path-3 (ft3) //TRITON
#endif

// --- sub-stepping (swmm_substep=1) state (TRITON). Written only when the option
//     is on, so the off path executes none of it. LastCrit* remember what the
//     one step-limit computation of a TRITON step credited, so the sub-steps
//     after the first can credit it again; the Diag*Sum/Any accumulators make
//     the capture getters describe the whole TRITON step. None is snapshot state.
static int     SubstepDiagOn = FALSE;  // TRUE when swmm_substep=1 //TRITON
static int     StockPonding = FALSE;   // TRUE when swmm_stock_ponding=1: canPond follows AllowPonding and pondedArea //TRITON

// --- averaged-area key (swmm_node_area_mean=1) (TRITON). Configuration, not
//     snapshot state. FirstSurfArea is per-node scratch of one routing step: the
//     first trial's surface area (the area at the start of the step), written by
//     findNodeDepths on that trial and read by setNodeDepth on the step's trials.
static int     NodeAreaMean = FALSE;    // TRUE when swmm_node_area_mean=1 //TRITON
static double* FirstSurfArea = NULL;    // per node: first-trial surface area (ft2) //TRITON
static double* LastAreaUsed = NULL;     // per node: the surface area setNodeDepth divided by in the last trial, or 0 when it divided by none (ft2) //TRITON

// --- M4 test switches (swmm_test_*; TRITON). Default off: every statement they guard is skipped
//     with all four FALSE, so the build reproduces the previous landing bitwise. Each changes one
//     term of setNodeDepth or getFloodedDepth. EffArea holds A_eff = pi d^2 / 4 (ft2) per coupling
//     node from its manhole diameter, 0 elsewhere. Configuration, not snapshot state.
static int     TestPondedConsistent = FALSE;  // (a) ponded depth = fullDepth + V_p / A_eff for a forced-ponded coupling node //TRITON
static int     TestStoreDropBooked = FALSE;   // (b) a ponded node's store drop leaves as a booked overflow //TRITON
static int     TestMinSurfAreaOff = FALSE;    // (c) MinSurfArea floor off where the link area is positive //TRITON
static int     TestRelaxConverged = FALSE;    // (d) no under-relaxation of the depth estimate //TRITON
static double* EffArea;                       // per node: A_eff (ft2), 0 where none //TRITON

// --- ponding and full-pipe repair switches (swmm_test_ponded_relaxed,
//     swmm_test_ponded_implicit, swmm_test_crown_area_off; TRITON). Default off: every
//     statement they guard is skipped. Configuration, not snapshot state.
static int     TestPondedRelaxed = FALSE;  // under-relaxed ponded depth in getFloodedDepth //TRITON
static int     TestPondedImplicit = 0;     // 0 off, 1 implicit ponded step, 2 the same with the engine's convergence test only //TRITON
static int     TestCrownAreaOff = FALSE;   // no oldSurfArea blend into the surcharge denominator //TRITON
static int     LastCritNode = -1;      // node credited by the last getVariableStep //TRITON
static int     LastCritLink = -1;      // link credited by the last getVariableStep //TRITON
static int     LastCritSet = FALSE;    // TRUE once getVariableStep credited since entry //TRITON
static double* DiagPath3Sum;           // per node, path-3 summed over the step's sub-steps (ft3) //TRITON
static int*    DiagNonConvAny;         // per node, TRUE if not converged at the end of any sub-step //TRITON
static int     DiagTrialsSum;          // trials summed over the step's sub-steps //TRITON
static int     DiagSubSteps;           // sub-steps that ran dynwave_execute //TRITON
static int     DiagNonConvSubSteps;    // sub-steps that ended with a non-outfall node not converged //TRITON

// --- per-sub-step capture (swmm_diag_substeps=1, which needs swmm_substep=1) (TRITON).
//     Capture only: no routing statement reads any of it. setNodeDepth records, per
//     node and on every trial, the branch it took; dynwave_execute folds the last
//     trial of each sub-step into the sub-step's record and into the per-node,
//     per-branch sums of the TRITON step. Allocated in dynwave_init, written only
//     while `on` is TRUE, read by the getters below. None is snapshot state.
typedef struct                                                            //TRITON
{
    int     on;                // TRUE when swmm_diag_substeps=1 //TRITON
    int*    surcharged;        // per node: setNodeDepth took the surcharge branch on the last trial //TRITON
    int*    flooded;           // per node: yNew exceeded yMax (getFloodedDepth ran) on the last trial //TRITON
    int*    pondClamped;       // per node: the newly-ponded clamp set yNew on the last trial //TRITON
    double* branchP3;          // 3 per node (normal, surcharged, flooded): path-3 summed over the step's sub-steps (ft3) //TRITON
    int     ran;               // TRUE while the last sub-step's record below has not been taken //TRITON
    int     trials;            // last sub-step: trials used //TRITON
    int     nonConv;           // last sub-step: non-outfall nodes not converged at its end //TRITON
    int     nSurcharged;       // last sub-step: nodes that took the surcharge branch on the last trial //TRITON
    int     nPondClamped;      // last sub-step: nodes the newly-ponded clamp set on the last trial //TRITON
    double  p3Pos;             // last sub-step: sum of the positive path-3 terms (ft3) //TRITON
    double  p3Neg;             // last sub-step: sum of the negative path-3 terms (ft3) //TRITON
} TSubCapture;
static TSubCapture SubCap;                                                //TRITON

// --- DNV2 per-node terms beyond the five of dynwave_getNodeVolumeStep (TRITON).
//     VolCap.trialTerms holds the last trial's values and VolCap.terms the
//     swmm_step's sums, VOL_TERMS doubles per node in this order (ft3):
//     q_lost (flooding outflow removeOutflows books, added by routing.c through
//     dynwave_addNodeLostVolume), d_drop (store the non-flooded branch released:
//     MAX(0, oldVolume + dV - newVolume)), c_floor (volume the flooded branch
//     created: MAX(0, fullVolume - (oldVolume + dV))), and the positive
//     component flows times dt: gind_link (link inflow plus link outflow),
//     gind_lateral (|lateral inflow excluding the exchange|) and gind_exchange
//     (|exchange applied|). Capture only.
#define VOL_TERMS   6                                                     //TRITON
#define VT_QLOST    0                                                     //TRITON
#define VT_DROP     1                                                     //TRITON
#define VT_FLOOR    2                                                     //TRITON
#define VT_GLINK    3                                                     //TRITON
#define VT_GLAT     4                                                     //TRITON
#define VT_GEX      5                                                     //TRITON

// --- per-node volume capture (swmm_diag_node_volume=1) (TRITON). Capture only:
//     no routing statement reads any of it. setNodeDepth records, on every
//     trial, the net inflow volume it solved with, the depth change it made,
//     the share of the node's surface area the attached links contributed, and
//     the branch it took; dynwave_execute folds the last trial of each routing
//     step into this swmm_step's per-node sums. Allocated in dynwave_init,
//     written only while `on` is TRUE, read by dynwave_getNodeVolume* below.
//     None is snapshot state: the sums describe one swmm_step and are zeroed at
//     its start.
typedef struct                                                            //TRITON
{
    int     on;                // TRUE when swmm_diag_node_volume=1 //TRITON
    double* ownArea;           // per node: its own surface area at the last trial (ft2) //TRITON
    double* trialDV;           // per node: the last trial's net inflow volume (ft3) //TRITON
    double* trialDY;           // per node: the last trial's depth change (ft) //TRITON
    double* trialShare;        // per node: the last trial's link share of newSurfArea (ft2) //TRITON
    int*    trialBranch;       // per node: 0 normal, 1 surcharged, 2 flooded, last trial //TRITON
    double* dV;                // per node: this swmm_step's sum of the net inflow volume (ft3) //TRITON
    double* dVolume;           // per node: this swmm_step's sum of the node volume change (ft3) //TRITON
    double* dLink;             // per node: this swmm_step's link-attributed storage (ft3) //TRITON
    double* grossIn;           // per node: this swmm_step's gross inflow volume (ft3) //TRITON
    double* grossOut;          // per node: this swmm_step's gross outflow volume (ft3) //TRITON
    int*    nNormal;           // per node: routing steps this swmm_step took the normal branch //TRITON
    int*    nSurcharged;       // per node: routing steps that took the surcharge branch //TRITON
    int*    nFlooded;          // per node: routing steps that flooded (getFloodedDepth ran) //TRITON
    double* trialTerms;        // VOL_TERMS per node: the last trial's DNV2 terms //TRITON
    double* terms;             // VOL_TERMS per node: this swmm_step's sums of them //TRITON
    double* trialAgree;        // per node: the last trial's |store - A_eff x ponded depth| (ft3) //TRITON
    double* agreeMax;          // per node: this swmm_step's largest of them over its routing steps (ft3) //TRITON
    int*    agreeOver;         // per node: routing steps above AGREEMENT_LIMIT_FT3 //TRITON
} TNodeVolCapture;
static TNodeVolCapture VolCap;                                            //TRITON

// --- per-node trace (swmm_diag_node_trace=<node list>) (TRITON). Capture only:
//     no routing statement reads any of it. For each traced node setNodeDepth
//     stores, on every trial, the terms of that trial; dynwave_execute copies
//     the last trial of each routing step into a per-swmm_step buffer, one
//     record per routing step (per sub-step when sub-stepping), which
//     dynwave_getNodeTrace hands out. The buffer is emptied at the top of every
//     swmm_step. None is snapshot state. Layout of one step's doubles:
//       [0] t_end (s, engine routing clock at the step's end), [1] dt (s),
//       [2] trials, [3] 0 (reserved), then per traced node in list order
//       TRACE_NODE_VALUES doubles: branch (0 normal, 1 surcharged, 2 flooded),
//       flags, dV, oldVolume, newVolume, yOld, yLast, yNew_before_clamps, yNew,
//       surfArea_S, newSurfArea, ownArea, overflow, q_lost, q_link_in,
//       q_link_out, q_lateral, q_exchange_applied, d_link_volume,
//       head_increment (volumes ft3, flows cfs, depths ft, areas ft2).
#define TRACE_HEADER_VALUES      4                                        //TRITON
#define TRACE_NODE_VALUES        20                                       //TRITON
#define TRACE_FLAG_CAN_POND      1   // bit0                              //TRITON
#define TRACE_FLAG_IS_PONDED     2   // bit1                              //TRITON
#define TRACE_FLAG_CONVERGED     4   // bit2 (set at the fold)            //TRITON
#define TRACE_FLAG_PONDED_DROP   8   // bit3 clamp_ponded_drop            //TRITON
#define TRACE_FLAG_CROWN         16  // bit4 clamp_crown                  //TRITON
#define TRACE_FLAG_NEWLY_PONDED  32  // bit5 clamp_newly_ponded           //TRITON
#define TRACE_FLAG_ZERO          64  // bit6 clamp_zero                   //TRITON
#define TRACE_FLAG_FLOOR_CREATED 128 // bit7 floor_created                //TRITON
typedef struct                                                            //TRITON
{
    int           on;          // TRUE when a node list is set //TRITON
    int           n;           // traced node count //TRITON
    int*          slotOf;      // per node: its position in the list, -1 if untraced //TRITON
    int*          nodeOf;      // per list position: the node index //TRITON
    double*       trial;       // per list position: the last trial's TRACE_NODE_VALUES //TRITON
    double*       steps;       // this swmm_step's records, back to back //TRITON
    int           nSteps;      // records in `steps` //TRITON
    int           capSteps;    // records `steps` has room for //TRITON
    const double* exchange;    // the exchange_q of the routing step being solved //TRITON
} TNodeTrace;
static TNodeTrace TraceCap;                                               //TRITON

static void freeNodeTrace(void)                                           //TRITON
{
    FREE(TraceCap.slotOf);
    FREE(TraceCap.nodeOf);
    FREE(TraceCap.trial);
    FREE(TraceCap.steps);
    TraceCap.on = FALSE;
    TraceCap.n = 0;
    TraceCap.nSteps = 0;
    TraceCap.capSteps = 0;
    TraceCap.exchange = NULL;
}

// --- per-conduit attribution (swmm_diag_conduit_attribution=1) (TRITON). Capture
//     only. For each true conduit (in link-index order) dynwave_execute adds,
//     per routing step, the depth change of each end node times the surface
//     area the conduit gave that end times its barrels, and |newFlow| * dt;
//     dwflow_findConduitFlow writes the end areas a1, a2 and the mid area it
//     solved with into `sink` (3 doubles per conduit sub-index). The getters
//     read snapshots of Link.newVolume and of each end's geometric half-volume
//     ((a_end + aMid) / 2) * length / 2 * barrels. None is snapshot state.
typedef struct                                                            //TRITON
{
    int     on;                // TRUE when swmm_diag_conduit_attribution=1 //TRITON
    int     n;                 // true conduits //TRITON
    int*    linkOf;            // per list position: the link index //TRITON
    double* attrib;            // 3 per list position: attrib_end1, attrib_end2, abs_q_dt, this swmm_step //TRITON
    double* sink;              // 3 per conduit sub-index: a1, a2, aMid of the last solve //TRITON
    int     nSteps;            // routing steps this swmm_step //TRITON
} TConduitAttr;
static TConduitAttr ConduitCap;                                           //TRITON

static void freeConduitAttr(void)                                         //TRITON
{
    dwflow_setEndAreaSink(NULL);
    FREE(ConduitCap.linkOf);
    FREE(ConduitCap.attrib);
    FREE(ConduitCap.sink);
    ConduitCap.on = FALSE;
    ConduitCap.n = 0;
    ConduitCap.nSteps = 0;
}

// --- volume-exact node update (swmm_node_volume_exact=1) (TRITON). NodeStore.parts
//     holds the SWMM_NODE_STORE_* parts that are on: the key switches all four, a driver
//     may switch each alone. 0 (default): every statement it guards is skipped.
//     Carried water (`carry`) and the pipe water at the end of the last routing
//     step (`pipe`) are routing state and are in the snapshot; the rest is scratch.
typedef struct                                                            //TRITON
{
    int     parts;             // SWMM_NODE_STORE_* bits, 0 when off //TRITON
    double* carry;             // per node: net inflow not yet stored (ft3) //TRITON
    double* carryTrial;        // per node: the same from the last trial, when pipe water is not charged (ft3) //TRITON
    double* carryMax;          // per node: this swmm_step's largest |carry| / surface area (ft) //TRITON
    double* netVolume;         // per node: the last trial's net inflow volume (ft3) //TRITON
    double* charge;            // per node: change of the pipe water charged to the node (ft3) //TRITON
    double* pipe;              // 2 per conduit sub-index: end water at the end of the last step (ft3) //TRITON
    double* pipeNow;           // 2 per conduit sub-index: end water at the present depths (ft3) //TRITON
    double* pipeSurf;          // 2 per conduit sub-index: end surface areas, set with pipeNow (ft2) //TRITON
    double* pipeCharge;        // 2 per conduit sub-index: change charged to each end node (ft3) //TRITON
} TNodeStore;
static TNodeStore NodeStore;                                              //TRITON

static void freeNodeStore(void)                                           //TRITON
{
    FREE(NodeStore.carry);
    FREE(NodeStore.carryTrial);
    FREE(NodeStore.carryMax);
    FREE(NodeStore.netVolume);
    FREE(NodeStore.charge);
    FREE(NodeStore.pipe);
    FREE(NodeStore.pipeNow);
    FREE(NodeStore.pipeSurf);
    FREE(NodeStore.pipeCharge);
    NodeStore.parts = 0;
}

// --- per-conduit momentum record (swmm_diag_conduit_momentum=1) (TRITON). Capture
//     only. Per true conduit, over one swmm_step: the time both ends were full,
//     the integrals over that time of the head difference and of q|q|, the flow
//     at the start and end of the step, and the largest miss of one routing step.
#define MOM_VALUES 6                                                      //TRITON
typedef struct                                                            //TRITON
{
    int     on;                // TRUE when swmm_diag_conduit_momentum=1 //TRITON
    int     n;                 // true conduits //TRITON
    int*    linkOf;            // per list position: the link index //TRITON
    double* v;                 // MOM_VALUES per list position, this swmm_step //TRITON
    int     nSteps;            // routing steps this swmm_step //TRITON
} TConduitMomentum;
static TConduitMomentum MomCap;                                           //TRITON

static void freeConduitMomentum(void)                                     //TRITON
{
    FREE(MomCap.linkOf);
    FREE(MomCap.v);
    MomCap.on = FALSE;
    MomCap.n = 0;
    MomCap.nSteps = 0;
}

//-----------------------------------------------------------------------------
//  Function declarations
//-----------------------------------------------------------------------------
static void   findPipeStores(void);                                       //TRITON
static void   chargeNodes(void);                                          //TRITON
static void   closeNodeStores(void);                                      //TRITON
static void   foldConduitMomentum(double dt);                             //TRITON
static double getOwnStore(int node, double y);                            //TRITON
static void   initRoutingStep(void);
static void   initNodeStates(void);
static void   findBypassedLinks();
static void   findLimitedLinks();

static void   findLinkFlows(double dt);
static int    isTrueConduit(int link);
static void   findNonConduitFlow(int link, double dt);
static void   findNonConduitSurfArea(int link);
static double getModPumpFlow(int link, double q, double dt);
static void   updateNodeFlows(int link);
static void   updateConvergenceStats();

static int    findNodeDepths(double dt);
static void   setNodeDepth(int node, double dt);
static double getFloodedDepth(int node, int canPond, double dV, double yNew,
              double yMax, double dt, double aEff);

static double getVariableStep(double maxStep);
static double getLinkStep(double tMin, int *minLink);
static double getNodeStep(double tMin, int *minNode);

//=============================================================================

int dynwave_getSnapshotCount()                                            //TRITON
//
//  Input:   none
//  Output:  returns the number of Xnode entries a snapshot should carry
//  Purpose: reports whether this file's extended nodal array is live, without
//           exposing TXnode. Zero is a correct answer (not an error): Xnode is
//           allocated by dynwave_init(), so a non-DYNWAVE run never has one.
//           The caller records the count in the snapshot's shape block.
//
{
    if ( Xnode == NULL ) return 0;
    return Nobjects[NODE];
}

//=============================================================================

int dynwave_getSnapshotRefs(int j, double** oldSurfArea, double** dYdT)   //TRITON
//
//  Input:   j = node index; pointers receiving the addresses of Xnode[j]'s
//           cross-step-live members
//  Output:  returns 1 if the addresses were handed out, 0 otherwise
//  Purpose: hands the snapshot serializer access to Xnode's cross-step-live
//           members. Xnode is `static` here and TXnode appears in no header,
//           so handing out double* per member is the only opening that does
//           not require publishing the struct.
//
{
    if ( Xnode == NULL ) return 0;
    if ( j < 0 || j >= Nobjects[NODE] ) return 0;
    if ( oldSurfArea ) *oldSurfArea = &Xnode[j].oldSurfArea;
    if ( dYdT )        *dYdT        = &Xnode[j].dYdT;
    return 1;
}

//=============================================================================

void dynwave_init()
//
//  Input:   none
//  Output:  none
//  Purpose: initializes dynamic wave routing method.
//
{
    int i, j;
    double z;

    VariableStep = 0.0;
    freeNodeStore();                                                      //TRITON
    freeConduitMomentum();                                                //TRITON
    dwflow_setNarrowSlot(FALSE);                                        //TRITON
    dwflow_setFullAreaFlow(FALSE);                                        //TRITON
    dwflow_setTestSlotWidth(0.0);                                         //TRITON
    Xnode = (TXnode *) calloc(Nobjects[NODE], sizeof(TXnode));
    if ( Xnode == NULL )
    {
        report_writeErrorMsg(ERR_MEMORY,
            " Not enough memory for dynamic wave routing.");
        return;
    }
    DiagPath3 = (double *) calloc(Nobjects[NODE], sizeof(double));       //TRITON
    FirstSurfArea = (double *) calloc(Nobjects[NODE], sizeof(double));   //TRITON
    LastAreaUsed = (double *) calloc(Nobjects[NODE], sizeof(double));    //TRITON
    DiagStepRan = FALSE;                                                  //TRITON
    if ( DiagPath3 == NULL || FirstSurfArea == NULL || LastAreaUsed == NULL ) //TRITON
    {
        report_writeErrorMsg(ERR_MEMORY,
            " Not enough memory for dynamic wave routing.");
        return;
    }
    DiagPath3Sum = (double *) calloc(Nobjects[NODE], sizeof(double));    //TRITON
    DiagNonConvAny = (int *) calloc(Nobjects[NODE], sizeof(int));        //TRITON
    if ( DiagPath3Sum == NULL || DiagNonConvAny == NULL )                //TRITON
    {
        report_writeErrorMsg(ERR_MEMORY,
            " Not enough memory for dynamic wave routing.");
        return;
    }
    SubCap.surcharged = (int *) calloc(Nobjects[NODE], sizeof(int));     //TRITON
    SubCap.flooded = (int *) calloc(Nobjects[NODE], sizeof(int));        //TRITON
    SubCap.pondClamped = (int *) calloc(Nobjects[NODE], sizeof(int));    //TRITON
    SubCap.branchP3 = (double *) calloc(3 * Nobjects[NODE], sizeof(double)); //TRITON
    SubCap.ran = FALSE;                                                   //TRITON
    if ( SubCap.surcharged == NULL || SubCap.flooded == NULL ||          //TRITON
         SubCap.pondClamped == NULL || SubCap.branchP3 == NULL )         //TRITON
    {
        report_writeErrorMsg(ERR_MEMORY,
            " Not enough memory for dynamic wave routing.");
        return;
    }
    VolCap.ownArea = (double *) calloc(Nobjects[NODE], sizeof(double));   //TRITON
    VolCap.trialDV = (double *) calloc(Nobjects[NODE], sizeof(double));   //TRITON
    VolCap.trialDY = (double *) calloc(Nobjects[NODE], sizeof(double));   //TRITON
    VolCap.trialShare = (double *) calloc(Nobjects[NODE], sizeof(double)); //TRITON
    VolCap.trialBranch = (int *) calloc(Nobjects[NODE], sizeof(int));     //TRITON
    VolCap.dV = (double *) calloc(Nobjects[NODE], sizeof(double));        //TRITON
    VolCap.dVolume = (double *) calloc(Nobjects[NODE], sizeof(double));   //TRITON
    VolCap.dLink = (double *) calloc(Nobjects[NODE], sizeof(double));     //TRITON
    VolCap.grossIn = (double *) calloc(Nobjects[NODE], sizeof(double));   //TRITON
    VolCap.grossOut = (double *) calloc(Nobjects[NODE], sizeof(double));  //TRITON
    VolCap.nNormal = (int *) calloc(Nobjects[NODE], sizeof(int));         //TRITON
    VolCap.nSurcharged = (int *) calloc(Nobjects[NODE], sizeof(int));     //TRITON
    VolCap.nFlooded = (int *) calloc(Nobjects[NODE], sizeof(int));        //TRITON
    VolCap.trialTerms = (double *) calloc((size_t)VOL_TERMS * Nobjects[NODE], sizeof(double)); //TRITON
    VolCap.terms = (double *) calloc((size_t)VOL_TERMS * Nobjects[NODE], sizeof(double));      //TRITON
    VolCap.trialAgree = (double *) calloc(Nobjects[NODE], sizeof(double)); //TRITON
    VolCap.agreeMax = (double *) calloc(Nobjects[NODE], sizeof(double));   //TRITON
    VolCap.agreeOver = (int *) calloc(Nobjects[NODE], sizeof(int));        //TRITON
    if ( VolCap.ownArea == NULL || VolCap.trialDV == NULL ||              //TRITON
         VolCap.trialDY == NULL || VolCap.trialShare == NULL ||           //TRITON
         VolCap.trialBranch == NULL || VolCap.dV == NULL ||               //TRITON
         VolCap.dVolume == NULL || VolCap.dLink == NULL ||                //TRITON
         VolCap.grossIn == NULL || VolCap.grossOut == NULL ||             //TRITON
         VolCap.nNormal == NULL || VolCap.nSurcharged == NULL ||          //TRITON
         VolCap.nFlooded == NULL || VolCap.trialTerms == NULL ||          //TRITON
         VolCap.terms == NULL || VolCap.trialAgree == NULL ||             //TRITON
         VolCap.agreeMax == NULL || VolCap.agreeOver == NULL )            //TRITON
    {
        report_writeErrorMsg(ERR_MEMORY,
            " Not enough memory for dynamic wave routing.");
        return;
    }
    
    // --- initialize node surface areas & crown elev.
    for (i = 0; i < Nobjects[NODE]; i++ )
    {
        Xnode[i].newSurfArea = 0.0;
        Xnode[i].oldSurfArea = 0.0;
        Node[i].crownElev = Node[i].invertElev;
        // --- before the first step, A is MinSurfArea (DR-7) //TRITON
        if ( LastAreaUsed != NULL ) LastAreaUsed[i] = MinSurfArea;        //TRITON
    }

    // --- initialize links & update node crown elevations
    for (i = 0; i < Nobjects[LINK]; i++)
    {
        j = Link[i].node1;
        z = Node[j].invertElev + Link[i].offset1 + Link[i].xsect.yFull;
        Node[j].crownElev = MAX(Node[j].crownElev, z);
        
        j = Link[i].node2;
        z = Node[j].invertElev + Link[i].offset2 + Link[i].xsect.yFull;
        Node[j].crownElev = MAX(Node[j].crownElev, z);
        Link[i].flowClass = DRY;
        Link[i].dqdh = 0.0;
    }

    // --- set crown cutoff for finding top width of closed conduits
    if ( SurchargeMethod == SLOT ) CrownCutoff = SLOT_CROWN_CUTOFF;
    else                           CrownCutoff = EXTRAN_CROWN_CUTOFF;
}

//=============================================================================

void  dynwave_close()
//
//  Input:   none
//  Output:  none
//  Purpose: frees memory allocated for dynamic wave routing method.
//
{
    FREE(Xnode);
    FREE(EffArea);                                                        //TRITON
    FREE(FirstSurfArea);                                                  //TRITON
    FREE(LastAreaUsed);                                                   //TRITON
    FREE(DiagPath3);                                                      //TRITON
    FREE(DiagPath3Sum);                                                   //TRITON
    FREE(DiagNonConvAny);                                                 //TRITON
    FREE(SubCap.surcharged);                                              //TRITON
    FREE(SubCap.flooded);                                                 //TRITON
    FREE(SubCap.pondClamped);                                             //TRITON
    FREE(SubCap.branchP3);                                                //TRITON
    FREE(VolCap.ownArea);                                                 //TRITON
    FREE(VolCap.trialDV);                                                 //TRITON
    FREE(VolCap.trialAgree);                                              //TRITON
    FREE(VolCap.agreeMax);                                                //TRITON
    FREE(VolCap.agreeOver);                                               //TRITON
    FREE(VolCap.trialDY);                                                 //TRITON
    FREE(VolCap.trialShare);                                              //TRITON
    FREE(VolCap.trialBranch);                                             //TRITON
    FREE(VolCap.dV);                                                      //TRITON
    FREE(VolCap.dVolume);                                                 //TRITON
    FREE(VolCap.dLink);                                                   //TRITON
    FREE(VolCap.grossIn);                                                 //TRITON
    FREE(VolCap.grossOut);                                                //TRITON
    FREE(VolCap.nNormal);                                                 //TRITON
    FREE(VolCap.nSurcharged);                                             //TRITON
    FREE(VolCap.nFlooded);                                                //TRITON
    FREE(VolCap.trialTerms);                                              //TRITON
    FREE(VolCap.terms);                                                   //TRITON
    freeConduitAttr();                                                    //TRITON
    freeNodeTrace();                                                      //TRITON
    freeNodeStore();                                                      //TRITON
    freeConduitMomentum();                                                //TRITON
}

//=============================================================================

void dynwave_validate()
//
//  Input:   none
//  Output:  none
//  Purpose: adjusts dynamic wave routing options.
//
{
    if ( MinRouteStep > RouteStep ) MinRouteStep = RouteStep;
    if ( MinRouteStep < MINTIMESTEP ) MinRouteStep = MINTIMESTEP;
    if ( MinSurfArea == 0.0 ) MinSurfArea = DEFAULT_SURFAREA;
    else MinSurfArea /= UCF(LENGTH) * UCF(LENGTH);
    if ( HeadTol == 0.0 ) HeadTol = DEFAULT_HEADTOL;
    else HeadTol /= UCF(LENGTH);
    if ( MaxTrials == 0 ) MaxTrials = DEFAULT_MAXTRIALS;
}

//=============================================================================

double dynwave_getRoutingStep(double fixedStep)
//
//  Input:   fixedStep = user-supplied fixed time step (sec)
//  Output:  returns routing time step (sec)
//  Purpose: computes variable routing time step if applicable.
//
{
    LastCritSet = FALSE;                                                  //TRITON

    // --- use user-supplied fixed step if variable step option turned off
    //     or if its smaller than the min. allowable variable time step
    if ( CourantFactor == 0.0 ) return fixedStep;
    if ( fixedStep < MINTIMESTEP ) return fixedStep;

    // --- at start of simulation (when current variable step is zero)
    //     use the minimum allowable time step
    if ( VariableStep == 0.0 )
    {
        VariableStep = MinRouteStep;
    }

    // --- otherwise compute variable step based on current flow solution
    else VariableStep = getVariableStep(fixedStep);

    // --- adjust step to be a multiple of a millisecond
    VariableStep = floor(1000.0 * VariableStep) / 1000.0;
    return VariableStep;
}

//=============================================================================

int dynwave_execute(double tStep)
//
//  Input:   links = array of topo sorted links indexes
//           tStep = time step (sec)
//  Output:  returns number of iterations used
//  Purpose: routes flows through drainage network over current time step.
//
{
    int converged;

    // --- initialize
    if ( ErrorCode ) return 0;
    DiagStepRan = TRUE;                                                   //TRITON
    Steps = 0;
    converged = FALSE;
    Omega = OMEGA;
    initRoutingStep();

    // --- keep iterating until convergence 
    while ( Steps < MaxTrials )
    {
        // --- execute a routing step & check for nodal convergence
        initNodeStates();
        findLinkFlows(tStep);
        converged = findNodeDepths(tStep);
        Steps++;
        if ( Steps > 1 )
        {
            if ( converged ) break;

            // --- check if link calculations can be skipped in next step
            findBypassedLinks();
        }
    }
    if ( !converged ) updateConvergenceStats();

    //  --- identify any capacity-limited conduits
    findLimitedLinks();

    // --- what this routing step stored, at the depths it ended with (TRITON)
    if ( NodeStore.parts ) closeNodeStores();                             //TRITON
    if ( MomCap.on && MomCap.v ) foldConduitMomentum(tStep);              //TRITON

    // --- per-node volume capture: fold this routing step's last trial into the
    //     swmm_step's per-node sums, so a sub-stepped step sums its sub-steps
    //     exactly as it sums its trials (TRITON)
    if ( VolCap.on && VolCap.dV && VolCap.trialBranch )                    //TRITON
    {
        int k;
        for ( k = 0; k < Nobjects[NODE]; k++ )
        {
            if ( Node[k].type == OUTFALL ) continue;
            VolCap.dV[k] += VolCap.trialDV[k];
            VolCap.dVolume[k] += Node[k].newVolume - Node[k].oldVolume;
            if ( NodeStore.parts & SWMM_NODE_STORE_CHARGE )                    //TRITON
                VolCap.dLink[k] += NodeStore.charge[k];
            else VolCap.dLink[k] += VolCap.trialDY[k] * VolCap.trialShare[k];
            VolCap.grossIn[k] += Node[k].inflow * tStep;
            VolCap.grossOut[k] += Node[k].outflow * tStep;
            if ( VolCap.trialBranch[k] == 2 )      VolCap.nFlooded[k]++;
            else if ( VolCap.trialBranch[k] == 1 ) VolCap.nSurcharged[k]++;
            else                                   VolCap.nNormal[k]++;
            VolCap.agreeMax[k] = MAX(VolCap.agreeMax[k], VolCap.trialAgree[k]);
            if ( VolCap.trialAgree[k] > AGREEMENT_LIMIT_FT3 ) VolCap.agreeOver[k]++;
            {
                int t;
                for ( t = 1; t < VOL_TERMS; t++ )
                    VolCap.terms[(size_t)VOL_TERMS * k + t] +=
                        VolCap.trialTerms[(size_t)VOL_TERMS * k + t];
            }
        }
    }

    // --- per-conduit attribution: this routing step's depth change of each end
    //     node times the surface area the conduit gave it, and the absolute
    //     throughput (TRITON)
    if ( ConduitCap.on && ConduitCap.attrib )                             //TRITON
    {
        int c;
        for ( c = 0; c < ConduitCap.n; c++ )
        {
            int    j = ConduitCap.linkOf[c];
            int    n1 = Link[j].node1, n2 = Link[j].node2;
            double barrels = Conduit[Link[j].subIndex].barrels;
            if ( NodeStore.parts & SWMM_NODE_STORE_CHARGE )                    //TRITON
            {
                int s = Link[j].subIndex;
                ConduitCap.attrib[3 * c] += NodeStore.pipeCharge[2 * s];
                ConduitCap.attrib[3 * c + 1] += NodeStore.pipeCharge[2 * s + 1];
            }
            else
            {
                ConduitCap.attrib[3 * c] += (Node[n1].newDepth - Node[n1].oldDepth) *
                                            Link[j].surfArea1 * barrels;
                ConduitCap.attrib[3 * c + 1] += (Node[n2].newDepth - Node[n2].oldDepth) *
                                                Link[j].surfArea2 * barrels;
            }
            ConduitCap.attrib[3 * c + 2] += fabs(Link[j].newFlow) * tStep;
        }
        ConduitCap.nSteps++;
    }

    // --- per-node trace: copy this routing step's last trial of each traced
    //     node into the swmm_step's record buffer (TRITON)
    if ( TraceCap.on && TraceCap.trial )                                   //TRITON
    {
        int k, j;
        const size_t stride = TRACE_HEADER_VALUES +
            (size_t)TraceCap.n * TRACE_NODE_VALUES;
        double* h;
        if ( TraceCap.nSteps == TraceCap.capSteps )
        {
            int cap = TraceCap.capSteps > 0 ? 2 * TraceCap.capSteps : 8;
            double* grown = (double *) realloc(TraceCap.steps,
                                               (size_t)cap * stride * sizeof(double));
            if ( grown == NULL )
            {
                report_writeErrorMsg(ERR_MEMORY,
                    " Not enough memory for the node trace.");
                return Steps;
            }
            TraceCap.steps = grown;
            TraceCap.capSteps = cap;
        }
        h = TraceCap.steps + (size_t)TraceCap.nSteps * stride;
        h[0] = NewRoutingTime / 1000.0;     // evaluateControlRules already advanced it by tStep
        h[1] = tStep;
        h[2] = (double)Steps;
        h[3] = 0.0;
        for ( k = 0; k < TraceCap.n; k++ )
        {
            double* r = h + TRACE_HEADER_VALUES + (size_t)k * TRACE_NODE_VALUES;
            for ( j = 0; j < TRACE_NODE_VALUES; j++ )
                r[j] = TraceCap.trial[(size_t)k * TRACE_NODE_VALUES + j];
            if ( Xnode[TraceCap.nodeOf[k]].converged )
                r[1] = (double)((int)r[1] | TRACE_FLAG_CONVERGED);
        }
        TraceCap.nSteps++;
    }

    // --- sub-stepping capture: fold this sub-step into the TRITON step's sums
    if ( SubstepDiagOn && DiagPath3Sum && DiagNonConvAny )                //TRITON
    {
        int nonConv = FALSE;
        int k;
        for ( k = 0; k < Nobjects[NODE]; k++ )
        {
            if ( Node[k].type == OUTFALL ) continue;
            DiagPath3Sum[k] += DiagPath3[k];
            if ( Xnode[k].converged == FALSE )
            {
                DiagNonConvAny[k] = TRUE;
                nonConv = TRUE;
            }
        }
        DiagTrialsSum += Steps;
        DiagSubSteps++;
        if ( nonConv ) DiagNonConvSubSteps++;

        // --- per-sub-step capture (swmm_diag_substeps=1): this sub-step's record and
        //     the per-node, per-branch path-3 sums, serial in node-index order
        if ( SubCap.on && SubCap.surcharged && SubCap.flooded &&
             SubCap.pondClamped && SubCap.branchP3 )
        {
            int    nonConvNodes = 0, nSurch = 0, nClamp = 0, b;
            double pos = 0.0, neg = 0.0, p;
            for ( k = 0; k < Nobjects[NODE]; k++ )
            {
                if ( Node[k].type == OUTFALL ) continue;
                p = DiagPath3[k];
                if ( p > 0.0 )      pos += p;
                else if ( p < 0.0 ) neg += p;
                b = SubCap.flooded[k] ? 2 : (SubCap.surcharged[k] ? 1 : 0);
                SubCap.branchP3[3 * k + b] += p;
                if ( Xnode[k].converged == FALSE ) nonConvNodes++;
                if ( SubCap.surcharged[k] ) nSurch++;
                if ( SubCap.pondClamped[k] ) nClamp++;
            }
            SubCap.trials = Steps;
            SubCap.nonConv = nonConvNodes;
            SubCap.nSurcharged = nSurch;
            SubCap.nPondClamped = nClamp;
            SubCap.p3Pos = pos;
            SubCap.p3Neg = neg;
            SubCap.ran = TRUE;
        }
    }
    return Steps;
}

//=============================================================================

void updateConvergenceStats()
{
    int i;
    NonConvergeCount++;
    for (i = 0; i < Nobjects[NODE]; i++)
        stats_updateConvergenceStats(i, Xnode[i].converged);
}

//=============================================================================

void   initRoutingStep()
{
    int i;
    for (i = 0; i < Nobjects[NODE]; i++)
    {
        Xnode[i].converged = FALSE;
        Xnode[i].dYdT = 0.0;
    }
    for (i = 0; i < Nobjects[LINK]; i++)
    {
        Link[i].bypassed = FALSE;
        Link[i].surfArea1 = 0.0;
        Link[i].surfArea2 = 0.0;
    }

    // --- a2 preserves conduit area from solution at last time step
    for ( i = 0; i < Nlinks[CONDUIT]; i++) Conduit[i].a2 = Conduit[i].a1;
}

//=============================================================================

void initNodeStates()
//
//  Input:   none
//  Output:  none
//  Purpose: initializes node's surface area, inflow & outflow
//
{
    int i;

    for (i = 0; i < Nobjects[NODE]; i++)
    {
        // --- initialize nodal surface area
        if ( AllowPonding )
        {
            Xnode[i].newSurfArea = node_getPondedArea(i, Node[i].newDepth);
        }
        else
        {
            Xnode[i].newSurfArea = node_getSurfArea(i, Node[i].newDepth);
        }
        if ( (NodeStore.parts & SWMM_NODE_STORE_SHAFT) && Node[i].type != STORAGE ) //TRITON
            Xnode[i].newSurfArea = 0.0;
        if ( (VolCap.on || TraceCap.on) && VolCap.ownArea ) VolCap.ownArea[i] = Xnode[i].newSurfArea; //TRITON

        // --- initialize nodal inflow & outflow
        Node[i].inflow = 0.0;
        Node[i].outflow = Node[i].losses;
        if ( Node[i].newLatFlow >= 0.0 )
        {    
            Node[i].inflow += Node[i].newLatFlow;
        }
        else
        {    
            Node[i].outflow -= Node[i].newLatFlow;
        }
        Xnode[i].sumdqdh = 0.0;
    }
}

//=============================================================================

void   findBypassedLinks()
{
    int i;
    for (i = 0; i < Nobjects[LINK]; i++)
    {
        if ( Xnode[Link[i].node1].converged &&
             Xnode[Link[i].node2].converged )
             Link[i].bypassed = TRUE;
        else Link[i].bypassed = FALSE;
    }
}

//=============================================================================

void  findLimitedLinks()
//
//  Input:   none
//  Output:  none
//  Purpose: determines if a conduit link is capacity limited.
//
{
    int    j, n1, n2, k;
    double h1, h2;

    for (j = 0; j < Nobjects[LINK]; j++)
    {
        // ---- check only non-dummy conduit links
        if ( !isTrueConduit(j) ) continue;

        // --- check that upstream end is full
        k = Link[j].subIndex;
        Conduit[k].capacityLimited = FALSE;
        if ( Conduit[k].a1 >= Link[j].xsect.aFull )
        {
            // --- check if HGL slope > conduit slope
            n1 = Link[j].node1;
            n2 = Link[j].node2;
            h1 = Node[n1].newDepth + Node[n1].invertElev;
            h2 = Node[n2].newDepth + Node[n2].invertElev;
            if ( (h1 - h2) > fabs(Conduit[k].slope) * Conduit[k].length )
                Conduit[k].capacityLimited = TRUE;
        }
    }
}

//=============================================================================

void findLinkFlows(double dt)
{
    int i;

    // --- find new flow in each non-dummy conduit
#pragma omp parallel num_threads(NumThreads)
{
    #pragma omp for
    for ( i = 0; i < Nobjects[LINK]; i++)
    {
        if ( isTrueConduit(i) && !Link[i].bypassed )
            dwflow_findConduitFlow(i, Steps, Omega, dt);
    }
}

    // --- update inflow/outflows for nodes attached to non-dummy conduits
    for ( i = 0; i < Nobjects[LINK]; i++)
    {
        if ( isTrueConduit(i) ) updateNodeFlows(i);
    }

    // --- find new flows for all dummy conduits, pumps & regulators
    for ( i = 0; i < Nobjects[LINK]; i++)
    {
        if ( !isTrueConduit(i) )
        {
            if ( !Link[i].bypassed ) findNonConduitFlow(i, dt);
            updateNodeFlows(i);
        }
    }
}

//=============================================================================

int isTrueConduit(int j)
{
    return ( Link[j].type == CONDUIT && Link[j].xsect.type != DUMMY );
}

//=============================================================================

void findNonConduitFlow(int i, double dt)
//
//  Input:   i = link index
//           dt = time step (sec)
//  Output:  none
//  Purpose: finds new flow in a non-conduit-type link
//
{
    double qLast;                      // previous link flow (cfs)
    double qNew;                       // new link flow (cfs)

    // --- get link flow from last iteration
    qLast = Link[i].newFlow;
    Link[i].dqdh = 0.0;

    // --- get new inflow to link from its upstream node
    //     (link_getInflow returns 0 if flap gate closed or pump is offline)
    qNew = link_getInflow(i);
    if ( Link[i].type == PUMP ) qNew = getModPumpFlow(i, qNew, dt);

    // --- find surface area at each end of link
    findNonConduitSurfArea(i);

    // --- apply under-relaxation with flow from previous iteration;
    // --- do not allow flow to change direction without first being 0
    if ( Steps > 0 && Link[i].type != PUMP ) 
    {
        qNew = (1.0 - Omega) * qLast + Omega * qNew;
        if ( qNew * qLast < 0.0 ) qNew = 0.001 * SGN(qNew);
    }
    Link[i].newFlow = qNew;
}

//=============================================================================

double getModPumpFlow(int i, double q, double dt)
//
//  Input:   i = link index
//           q = pump flow from pump curve (cfs)
//           dt = time step (sec)
//  Output:  returns modified pump flow rate (cfs)
//  Purpose: modifies pump curve pumping rate depending on amount of water
//           available at pump's inlet node.
//
{
    int    j = Link[i].node1;          // pump's inlet node index
    int    k = Link[i].subIndex;       // pump's index
    double newNetInflow;               // inflow - outflow rate (cfs)
    double netFlowVolume;              // inflow - outflow volume (ft3)
    double y;                          // node depth (ft)

    if ( q == 0.0 ) return q;

    // --- case where inlet node is a storage node: 
    //     prevent node volume from going negative
    if ( Node[j].type == STORAGE ) return node_getMaxOutflow(j, q, dt); 

    // --- case where inlet is a non-storage node
    switch ( Pump[k].type )
    {
      // --- for Type1 pump, a volume is computed for inlet node,
      //     so make sure it doesn't go negative
      case TYPE1_PUMP:
        return node_getMaxOutflow(j, q, dt);

      // --- for other types of pumps, if pumping rate would make depth
      //     at upstream node negative, then set pumping rate = inflow
      case TYPE2_PUMP:
      case TYPE4_PUMP:
      case TYPE3_PUMP:
         newNetInflow = Node[j].inflow - Node[j].outflow - q;
         netFlowVolume = 0.5 * (Node[j].oldNetInflow + newNetInflow ) * dt;
         y = Node[j].oldDepth + netFlowVolume / Xnode[j].newSurfArea;
         if ( y <= 0.0 ) return Node[j].inflow;
    }
    return q;
}

//=============================================================================

void  findNonConduitSurfArea(int i)
//
//  Input:   i = link index
//  Output:  none
//  Purpose: finds the surface area contributed by a non-conduit
//           link to its upstream and downstream nodes.
//
{
    if ( Link[i].type == ORIFICE )
    {
        Link[i].surfArea1 = Orifice[Link[i].subIndex].surfArea / 2.;
    }

    // --- no surface area for weirs to maintain SWMM 4 compatibility
    else Link[i].surfArea1 = 0.0;

    Link[i].surfArea2 = Link[i].surfArea1;
    if ( Link[i].flowClass == UP_CRITICAL ||
        Node[Link[i].node1].type == STORAGE ) Link[i].surfArea1 = 0.0;
    if ( Link[i].flowClass == DN_CRITICAL ||
        Node[Link[i].node2].type == STORAGE ) Link[i].surfArea2 = 0.0;
}

//=============================================================================

void updateNodeFlows(int i)
//
//  Input:   i = link index
//           q = link flow rate (cfs)
//  Output:  none
//  Purpose: updates cumulative inflow & outflow at link's end nodes.
//
{
    int    k;
    int    barrels = 1;
    int    n1 = Link[i].node1;
    int    n2 = Link[i].node2;
    double q = Link[i].newFlow;
    double conduitLossRate = 0.0;

    // --- update total inflow & outflow at upstream/downstream nodes
    if ( q >= 0.0 )
    {
        Node[n1].outflow += q;
        Node[n2].inflow  += q;
    }
    else
    {
        Node[n1].inflow   -= q;
        Node[n2].outflow  -= q;
    }
 
    // --- add any uniform evap & seepage loss from conduit link
    if ( Link[i].type == CONDUIT )
    {
        k = Link[i].subIndex;
        barrels = Conduit[k].barrels;
        conduitLossRate = (Conduit[k].evapLossRate + Conduit[k].seepLossRate) *
                          barrels;
        if (conduitLossRate > 0.0)
        {
            // --- outfall nodes do not share evap & seepage losses
            if (Node[n1].type != OUTFALL && Node[n2].type != OUTFALL)
                conduitLossRate /= 2.0;
            if (Node[n1].type != OUTFALL)
                Node[n1].outflow += conduitLossRate;
            if (Node[n2].type != OUTFALL)
                Node[n2].outflow += conduitLossRate;
        }
    }
    
    // --- add surf. area contributions to upstream/downstream nodes
    Xnode[Link[i].node1].newSurfArea += Link[i].surfArea1 * barrels;
    Xnode[Link[i].node2].newSurfArea += Link[i].surfArea2 * barrels;

    // --- update summed value of dqdh at each end node
    Xnode[Link[i].node1].sumdqdh += Link[i].dqdh;
    if ( Link[i].type == PUMP )
    {
        k = Link[i].subIndex;
        if ( Pump[k].type != TYPE4_PUMP )
        {
            Xnode[n2].sumdqdh += Link[i].dqdh;
        }
    }
    else Xnode[n2].sumdqdh += Link[i].dqdh;
}

//=============================================================================

int findNodeDepths(double dt)
//
//  Input:   dt = time step (sec)
//  Output:  returns TRUE if depth change at all non-Outfall nodes is 
//           within the convergence tolerance and FALSE otherwise
//  Purpose: finds new depth at all nodes and checks if convergence achieved.
//
{
    int i;
    double yOld = 0.0;       // previous node depth (ft)
#ifdef TRITON_DIAG_TEST_OMP_REDUCTION
    double diagPos = 0.0;    // test-only: thread-order sums of path-3 (ft3) //TRITON
    double diagNeg = 0.0;                                                 //TRITON
#endif

    // --- compute outfall depths based on flow in connecting link
    for ( i = 0; i < Nobjects[LINK]; i++ ) link_setOutfallDepth(i);

    // --- volume-exact update: the pipe water at this trial's depths (TRITON)
    if ( NodeStore.parts & SWMM_NODE_STORE_CHARGE )                            //TRITON
    {
        findPipeStores();
        chargeNodes();
    }

    // --- averaged-area key: keep this routing step's first-trial area, which is
    //     the area at the start of the step (TRITON)
    if ( NodeAreaMean && Steps == 0 && FirstSurfArea != NULL )             //TRITON
    {
        for ( i = 0; i < Nobjects[NODE]; i++ )
            FirstSurfArea[i] = Xnode[i].newSurfArea;
    }

    // --- compute new depth for all non-outfall nodes and determine if
    //     depth change from previous iteration is below tolerance
#ifdef TRITON_DIAG_TEST_OMP_REDUCTION
#pragma omp parallel num_threads(NumThreads) reduction(+:diagPos,diagNeg)
#else
#pragma omp parallel num_threads(NumThreads)
#endif
{
    #pragma omp for private(yOld)
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        yOld = Node[i].newDepth;
        setNodeDepth(i, dt);
#ifdef TRITON_DIAG_TEST_OMP_REDUCTION
        if ( DiagPath3[i] > 0.0 )      diagPos += DiagPath3[i];           //TRITON
        else if ( DiagPath3[i] < 0.0 ) diagNeg += DiagPath3[i];           //TRITON
#endif
        Xnode[i].converged = TRUE;
        if ( fabs(yOld - Node[i].newDepth) > HeadTol || Xnode[i].storeUnmet ) //TRITON
        {
            Xnode[i].converged = FALSE;
        }
    }
}
#ifdef TRITON_DIAG_TEST_OMP_REDUCTION
    DiagTestP3Pos = diagPos;                                              //TRITON
    DiagTestP3Neg = diagNeg;                                              //TRITON
#endif

   // --- return FALSE if any non-Outfall node failed to converge
    for (i = 0; i < Nobjects[NODE]; i++)
    {
        if ( Node[i].type == OUTFALL ) continue;
        if (Xnode[i].converged == FALSE) return FALSE;
    }
    return TRUE;
}

//=============================================================================

void setNodeDepth(int i, double dt)
//
//  Input:   i  = node index
//           dt = time step (sec)
//  Output:  none
//  Purpose: sets depth at non-outfall node after current time step.
//
{
    int     canPond;                   // TRUE if node can pond overflows
    int     isPonded;                  // TRUE if node is currently ponded 
    int     isSurcharged = FALSE;      // TRUE if node is surcharged
    double  dQ;                        // inflow minus outflow at node (cfs)
    double  dV;                        // change in node volume (ft3)
    double  dy;                        // change in node depth (ft)
    double  yMax;                      // max. depth at node (ft)
    double  yOld;                      // node depth at previous time step (ft)
    double  yLast;                     // previous node depth (ft)
    double  yNew;                      // new node depth (ft)
    double  yCrown;                    // depth to node crown (ft)
    double  surfArea;                  // node surface area (ft2)
    double  denom;                     // denominator term
    double  corr;                      // correction factor
    double  f;                         // relative surcharge depth
    double  areaMean = 0.0;            // capture: mean area with the floor (ft2) //TRITON
    double  areaMeanRaw = 0.0;         // capture: mean area without the floor (ft2) //TRITON
    double  areaUsed = 0.0;            // the area the normal branch divided by in this trial, 0 where none //TRITON
    int     useAreaMean = FALSE;       // capture: TRUE when the mean area is the denominator //TRITON
    int     volBranch = 0;             // capture: 0 normal, 1 surcharged, 2 flooded //TRITON
    int     trFlags = 0;               // capture: node trace flag bits //TRITON
    double  yPre = 0.0;                // capture: depth estimate before the clamps (ft) //TRITON
    double  dDrop = 0.0;               // capture: store the non-flooded branch released (ft3) //TRITON
    double  cFloor = 0.0;              // capture: volume the flooded branch created (ft3) //TRITON
    double  aEff = 0.0;                // A_eff of a forced-ponded coupling node when switch (a) is on (ft2) //TRITON
    int     isHeld;                    // TRUE when the implicit ponded step takes this trial //TRITON
    int     shaft;                     // TRUE when the node's own store is a function of depth //TRITON
    int     charged;                   // TRUE when the node answers for pipe water //TRITON
    double  dVsolve;                   // net inflow volume plus carried water (ft3) //TRITON

    // --- see if node can pond water above it
    canPond = (AllowPonding && Node[i].pondedArea > 0.0);
    if ( !StockPonding ) canPond = 1; // TRITON
	 // Setting canPond to 1 removes the restriction on the "new_depth" variable, allowing it to exceed the maximum depth defined by "max_depth" //TRITON 	 
    isPonded = (canPond && Node[i].newDepth > Node[i].fullDepth);
    if ( TestPondedConsistent && EffArea != NULL && canPond &&
         Node[i].pondedArea <= 0.0 ) aEff = EffArea[i];                   //TRITON

    // --- initialize values
    yCrown = Node[i].crownElev - Node[i].invertElev;
    yOld = Node[i].oldDepth;
    yLast = Node[i].newDepth;
    Node[i].overflow = 0.0;
    surfArea = Xnode[i].newSurfArea;
    shaft = (NodeStore.parts & SWMM_NODE_STORE_SHAFT) != 0;                    //TRITON
    charged = (NodeStore.parts & SWMM_NODE_STORE_CHARGE) != 0;                 //TRITON
    if ( shaft && Node[i].type != STORAGE )                               //TRITON
        surfArea += MinSurfArea;      // the shaft is added, not a floor
    else if ( !(TestMinSurfAreaOff && surfArea > 0.0) )                   //TRITON
        surfArea = MAX(surfArea, MinSurfArea);
    if ( aEff > 0.0 && isPonded ) surfArea = aEff;                        //TRITON
    Xnode[i].storeUnmet = FALSE;                                          //TRITON
    
    // --- determine average net flow volume into node over the time step
    dQ = Node[i].inflow - Node[i].outflow;
    dV = 0.5 * (Node[i].oldNetInflow + dQ) * dt;
    dVsolve = dV;                                                         //TRITON
    if ( NodeStore.parts & SWMM_NODE_STORE_CARRY ) dVsolve += NodeStore.carry[i]; //TRITON
    isHeld = (TestPondedImplicit && aEff > 0.0 &&                         //TRITON
              (Node[i].oldVolume > Node[i].fullVolume ||
               Node[i].newDepth > Node[i].fullDepth));

    // --- determine if node is EXTRAN surcharged
    if (SurchargeMethod == EXTRAN)
    {
        // --- ponded nodes don't surcharge
        if (isPonded) isSurcharged = FALSE;

        // --- closed storage units that are full are in surcharge
        else if (Node[i].type == STORAGE)
        {
            isSurcharged = (Node[i].surDepth > 0.0 &&
                            yLast > Node[i].fullDepth);
        }

        // --- surcharge occurs when node depth exceeds top of its highest link
        else isSurcharged = (yCrown > 0.0 && yLast > yCrown);
    }

    // --- the engine's own depth estimate, before any stop at the rim or the crown
    if ( !isHeld )                                                        //TRITON
    {
        // --- volume-exact update: move the level by the water not yet stored,
        //     from the present trial's level (TRITON)
        if ( !isSurcharged && charged )                                   //TRITON
        {
            double left = dVsolve - (Node[i].newVolume - Node[i].oldVolume) -
                          NodeStore.charge[i];
            double w = (Steps > 0 && !TestRelaxConverged) ? Omega : 1.0;
            areaUsed = surfArea;
            yNew = yLast + w * left / surfArea;
        }

        // --- if node not surcharged, base depth change on surface area
        else if (!isSurcharged)
        {
            // --- averaged-area key (swmm_node_area_mean=1): a junction at or below
            //     its rim at the start of the step and in the present trial divides
            //     the volume change by the mean of the first trial's area and the
            //     present trial's area, each raised to MinSurfArea as today (TRITON)
            if ( NodeAreaMean && Node[i].type != STORAGE &&             //TRITON
                 FirstSurfArea != NULL &&
                 yOld <= Node[i].fullDepth && yLast <= Node[i].fullDepth )
            {
                double a0 = FirstSurfArea[i];
                double a1 = Xnode[i].newSurfArea;
                double f0 = a0, f1 = a1;
                if ( !(TestMinSurfAreaOff && f0 > 0.0) ) f0 = MAX(f0, MinSurfArea);
                if ( !(TestMinSurfAreaOff && f1 > 0.0) ) f1 = MAX(f1, MinSurfArea);
                useAreaMean = TRUE;
                areaMean = 0.5 * (f0 + f1);
                areaMeanRaw = 0.5 * (a0 + a1);
            }
            areaUsed = useAreaMean ? areaMean : surfArea;            //TRITON
            dy = dVsolve / areaUsed;
            yNew = yOld + dy;

            // --- apply under-relaxation to new depth estimate
            if ( Steps > 0 && !TestRelaxConverged )
            {
                yNew = (1.0 - Omega) * yLast + Omega * yNew;
            }
        }

        // --- if node surcharged, base depth change on dqdh
        //     NOTE: depth change is w.r.t depth from previous
        //     iteration; also, do not apply under-relaxation.
        else
        {
            // --- apply correction factor for upstream terminal nodes
            corr = 1.0;
            if ( Node[i].degree < 0 ) corr = 0.6;

            // --- allow surface area from last non-surcharged condition
            //     to influence dqdh if depth close to crown depth
            denom = Xnode[i].sumdqdh;
            if ( yLast < 1.25 * yCrown && !TestCrownAreaOff )             //TRITON
            {
                f = (yLast - yCrown) / yCrown;
                denom += (Xnode[i].oldSurfArea/dt -
                          Xnode[i].sumdqdh) * exp(-15.0 * f);
            }

            // --- compute new estimate of node depth
            if ( denom == 0.0 ) dy = 0.0;
            else dy = corr * dQ / denom;
            yNew = yLast + dy;
        }
        yPre = yNew;                                                      //TRITON

        // --- entry: a trial whose estimate would take the node from at or below
        //     its rim to above it is held too
        if ( TestPondedImplicit && aEff > 0.0 &&                          //TRITON
             yLast <= Node[i].fullDepth && yNew > Node[i].fullDepth )
            isHeld = TRUE;
    }
    if ( isHeld ) isSurcharged = FALSE;     // a held node never takes the surcharge branch //TRITON

    if ( SubCap.on && SubCap.surcharged )                                 //TRITON
    {
        SubCap.surcharged[i] = isSurcharged;
        SubCap.flooded[i] = FALSE;
        SubCap.pondClamped[i] = FALSE;
    }

    // --- implicit ponded step: a held node solves the store equation with the link
    //     flows' response to depth, without under-relaxation, in place of the
    //     engine's estimate (TRITON)
    if ( isHeld )                                                         //TRITON
    {
        double store = Node[i].oldVolume + dV - Node[i].fullVolume;
        double y = yLast - Node[i].fullDepth;
        double H = dt * Xnode[i].sumdqdh / 2.0;
        double yNext = y;
        if ( y > 0.0 || store > 0.0 )
            yNext = y + (store - aEff * MAX(0.0, y)) / (aEff + H);
        else if ( H > 0.0 ) yNext = y + store / H;
        yPre = Node[i].fullDepth + yNext;
        // --- a trial that would cross the rim stops at it, on the side it was going to
        if ( y > 0.0 && yNext < 0.0 ) yNext = -FUDGE;
        else if ( y < 0.0 && yNext > 0.0 ) yNext = FUDGE;
        yNew = Node[i].fullDepth + yNext;
    }
    else if (!isSurcharged)
    {
        // --- save non-ponded surface area for use in surcharge algorithm
        if ( !isPonded ) Xnode[i].oldSurfArea = surfArea;

        // --- don't allow a ponded node to drop much below full depth
        if ( isPonded && yNew < Node[i].fullDepth && !shaft )             //TRITON
        {
            yNew = Node[i].fullDepth - FUDGE;
            trFlags |= TRACE_FLAG_PONDED_DROP;                            //TRITON
        }
    }

    else
    {
        if ( yNew < yCrown )
        {
            yNew = yCrown - FUDGE;
            trFlags |= TRACE_FLAG_CROWN;                                  //TRITON
        }

        // --- don't allow a newly ponded node to rise much above full depth
        if ( canPond && yNew > Node[i].fullDepth )
        {
            yNew = Node[i].fullDepth + FUDGE;
            trFlags |= TRACE_FLAG_NEWLY_PONDED;                           //TRITON
            if ( SubCap.on && SubCap.pondClamped ) SubCap.pondClamped[i] = TRUE;   //TRITON
        }
    }

    // --- depth cannot be negative
    if ( yNew < 0 )
    {
        yNew = 0.0;
        trFlags |= TRACE_FLAG_ZERO;                                       //TRITON
    }

    // --- determine max. non-flooded depth
    yMax = Node[i].fullDepth;
    if ( canPond == FALSE ) yMax += Node[i].surDepth;

    // --- find flooded depth & volume (a held node always takes this branch and keeps
    //     the depth of its own step: it is handed A_eff = 0)
    // --- shaft store: one law below and above the rim (TRITON)
    if ( shaft )                                                          //TRITON
    {
        Node[i].newVolume = getOwnStore(i, yNew);
        Node[i].overflow = (Node[i].newVolume -
                            MAX(Node[i].oldVolume, Node[i].fullVolume)) / dt;
        if ( Node[i].overflow < FUDGE ) Node[i].overflow = 0.0;
        DiagPath3[i] = 0.0;
        if ( yNew > yMax )
        {
            volBranch = 2;
            if ( SubCap.on && SubCap.flooded ) SubCap.flooded[i] = TRUE;
        }
    }
    else if ( yNew > yMax || isHeld )                                     //TRITON
    {
        yNew = getFloodedDepth(i, canPond,
                               charged ? dVsolve - NodeStore.charge[i] : dVsolve,
                               yNew, yMax, dt, isHeld ? 0.0 : aEff);      //TRITON
        volBranch = 2;                                                    //TRITON
        if ( SubCap.on && SubCap.flooded ) SubCap.flooded[i] = TRUE;      //TRITON
        if ( canPond && Node[i].oldVolume + dV < Node[i].fullVolume )
            trFlags |= TRACE_FLAG_FLOOR_CREATED;                          //TRITON
        cFloor = MAX(0.0, Node[i].fullVolume - (Node[i].oldVolume + dV)); //TRITON
    }
    else
    {
        Node[i].newVolume = node_getVolume(i, yNew);
        DiagPath3[i] = Node[i].newVolume - (Node[i].oldVolume + dV);      //TRITON
        dDrop = MAX(0.0, (Node[i].oldVolume + dV) - Node[i].newVolume);   //TRITON
        if ( charged ) DiagPath3[i] = dDrop = 0.0;                        //TRITON
        if ( TestStoreDropBooked && dDrop > 0.0 &&                        //TRITON
             (isPonded || yOld > Node[i].fullDepth) )
        {
            Node[i].overflow = dDrop / dt;
            if ( Node[i].overflow < FUDGE ) Node[i].overflow = 0.0;
        }
    }

    // --- volume-exact update: what a trial leaves over. Without the pipe charge
    //     the stored water is taken to be area times depth change (TRITON)
    if ( NodeStore.parts )                                                //TRITON
    {
        NodeStore.netVolume[i] = dV;
        NodeStore.carryTrial[i] =
            (charged || volBranch == 2 || !(NodeStore.parts & SWMM_NODE_STORE_CARRY))
            ? 0.0 : dVsolve - areaUsed * (yNew - yOld);
    }

    // --- compute change in depth w.r.t. time
    Xnode[i].dYdT = fabs(yNew - yOld) / dt;

    // --- save new depth for node
    Node[i].newDepth = yNew;
    // --- coupling export (DR-7): the area SWMM divided by in this last trial, or 0
    //     where it divided by none (the surcharge or held branch) //TRITON
    if ( LastAreaUsed != NULL )                                           //TRITON
        LastAreaUsed[i] = (isHeld || isSurcharged) ? 0.0 : areaUsed;      //TRITON
    // --- implicit ponded step, value 1: a held node converges only when its store
    //     also agrees with its depth (TRITON)
    if ( isHeld && TestPondedImplicit == 1 )                              //TRITON
    {
        double store = Node[i].oldVolume + dV - Node[i].fullVolume;
        Xnode[i].storeUnmet = fabs(store - aEff * MAX(0.0, yNew - Node[i].fullDepth))
                              > aEff * HeadTol;
    }

    // --- per-node volume capture: this trial's values, overwritten by the next
    //     trial and folded into the step's sums by dynwave_execute (TRITON)
    if ( VolCap.on && VolCap.trialBranch )                                //TRITON
    {
        VolCap.trialDV[i] = dV;
        VolCap.trialDY[i] = yNew - yOld;
        VolCap.trialShare[i] = Xnode[i].newSurfArea - VolCap.ownArea[i];
        VolCap.trialAgree[i] = aEff > 0.0 ?
            fabs(MAX(0.0, Node[i].newVolume - Node[i].fullVolume) -
                 aEff * MAX(0.0, yNew - Node[i].fullDepth)) : 0.0;
        VolCap.trialBranch[i] = (volBranch == 2) ? 2 : (isSurcharged ? 1 : 0);
        {
            double  latv = Node[i].newLatFlow;
            double  qxv = 0.0;
            int     cs = routing_nodeCouplingSlot(i);
            double* tt = VolCap.trialTerms + (size_t)VOL_TERMS * i;
            if ( TraceCap.exchange && cs >= 0 ) qxv = TraceCap.exchange[cs];
            tt[VT_QLOST] = 0.0;
            tt[VT_DROP] = dDrop;
            tt[VT_FLOOR] = cFloor;
            tt[VT_GLINK] = ((Node[i].inflow - (latv >= 0.0 ? latv : 0.0)) +
                            (Node[i].outflow - Node[i].losses -
                             (latv < 0.0 ? -latv : 0.0))) * dt;
            tt[VT_GLAT] = fabs(latv - qxv) * dt;
            tt[VT_GEX] = fabs(qxv) * dt;
        }
    }

    // --- per-node trace: this trial's terms for a traced node, overwritten by
    //     the next trial and copied into the step's records by dynwave_execute
    //     (TRITON)
    if ( TraceCap.on && TraceCap.slotOf && TraceCap.slotOf[i] >= 0 )      //TRITON
    {
        double* r = TraceCap.trial + (size_t)TraceCap.slotOf[i] * TRACE_NODE_VALUES;
        double  lat = Node[i].newLatFlow;
        double  qx = 0.0;
        int     cslot = routing_nodeCouplingSlot(i);
        if ( TraceCap.exchange && cslot >= 0 ) qx = TraceCap.exchange[cslot];
        if ( canPond ) trFlags |= TRACE_FLAG_CAN_POND;
        if ( isPonded ) trFlags |= TRACE_FLAG_IS_PONDED;
        r[0] = (volBranch == 2) ? 2.0 : (isSurcharged ? 1.0 : 0.0);
        r[1] = (double)trFlags;
        r[2] = dV;
        r[3] = Node[i].oldVolume;
        r[4] = Node[i].newVolume;
        r[5] = yOld;
        r[6] = yLast;
        r[7] = yPre;
        r[8] = yNew;
        r[9] = useAreaMean ? areaMean : surfArea;
        r[10] = useAreaMean ? areaMeanRaw : Xnode[i].newSurfArea;
        r[11] = VolCap.ownArea[i];
        r[12] = Node[i].overflow;
        r[13] = (Node[i].newVolume <= Node[i].fullVolume) ? Node[i].overflow : 0.0;
        r[14] = Node[i].inflow - (lat >= 0.0 ? lat : 0.0);
        r[15] = Node[i].outflow - Node[i].losses - (lat < 0.0 ? -lat : 0.0);
        r[16] = lat - qx;
        r[17] = qx;
        r[18] = charged ? NodeStore.charge[i]
                        : (yNew - yOld) * (Xnode[i].newSurfArea - VolCap.ownArea[i]);
        r[19] = yNew - yLast;
    }
}

//=============================================================================

double getOwnStore(int i, double y)                                       //TRITON
//
//  Input:   i = node index; y = depth (ft)
//  Output:  returns the water standing in the node itself (ft3)
//  Purpose: the shaft law of the volume-exact update. A junction stores
//           MinSurfArea x depth, above the rim too; a storage node its curve, and
//           above the rim its area at the rim.
//
{
    if ( Node[i].type != STORAGE ) return MinSurfArea * y;
    if ( y <= Node[i].fullDepth || Node[i].fullDepth <= 0.0 )
        return node_getVolume(i, y);
    return Node[i].fullVolume +
           (y - Node[i].fullDepth) * node_getSurfArea(i, Node[i].fullDepth);
}

//=============================================================================

void findPipeStores(void)                                                 //TRITON
//
//  Purpose: each true conduit's end water and end surface areas at the present
//           node depths.
//
{
    int i;

#pragma omp parallel for num_threads(NumThreads)
    for ( i = 0; i < Nobjects[LINK]; i++ )
    {
        if ( isTrueConduit(i) )
        {
            int k = Link[i].subIndex;
            dwflow_getEndStores(i, &NodeStore.pipeNow[2 * k],
                &NodeStore.pipeNow[2 * k + 1], &NodeStore.pipeSurf[2 * k],
                &NodeStore.pipeSurf[2 * k + 1]);
        }
    }
}

//=============================================================================

void chargeNodes(void)                                                    //TRITON
//
//  Purpose: charges each conduit's change of water since the last step to its end
//           nodes: each end its own half, or the whole change to the end that has
//           all the surface area. The two charges add up to the true change.
//
{
    int i;

    for ( i = 0; i < Nobjects[NODE]; i++ ) NodeStore.charge[i] = 0.0;
    for ( i = 0; i < Nobjects[LINK]; i++ )
    {
        double c1, c2;
        int    k;
        if ( !isTrueConduit(i) ) continue;
        k = Link[i].subIndex;
        c1 = NodeStore.pipeNow[2 * k] - NodeStore.pipe[2 * k];
        c2 = NodeStore.pipeNow[2 * k + 1] - NodeStore.pipe[2 * k + 1];
        if ( NodeStore.pipeSurf[2 * k] == 0.0 && NodeStore.pipeSurf[2 * k + 1] > 0.0 )
        {
            c2 += c1;
            c1 = 0.0;
        }
        else if ( NodeStore.pipeSurf[2 * k + 1] == 0.0 && NodeStore.pipeSurf[2 * k] > 0.0 )
        {
            c1 += c2;
            c2 = 0.0;
        }
        NodeStore.pipeCharge[2 * k] = c1;
        NodeStore.pipeCharge[2 * k + 1] = c2;
        NodeStore.charge[Link[i].node1] += c1;
        NodeStore.charge[Link[i].node2] += c2;
    }
}

//=============================================================================

void closeNodeStores(void)                                                //TRITON
//
//  Purpose: at the end of a routing step, finds what was really stored at the
//           final depths and carries the rest of the net inflow to the next step.
//
{
    int i;
    int charged = (NodeStore.parts & SWMM_NODE_STORE_CHARGE) != 0;
    int carried = (NodeStore.parts & SWMM_NODE_STORE_CARRY) != 0;

    if ( charged )
    {
        findPipeStores();
        chargeNodes();
    }
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        double c;
        if ( Node[i].type == OUTFALL ) continue;
        c = NodeStore.carryTrial[i];
        if ( charged && carried )
            c = NodeStore.netVolume[i] + NodeStore.carry[i] -
                (Node[i].newVolume - Node[i].oldVolume) - NodeStore.charge[i];
        NodeStore.carry[i] = c;
        if ( LastAreaUsed[i] > 0.0 )
            NodeStore.carryMax[i] = MAX(NodeStore.carryMax[i], fabs(c) / LastAreaUsed[i]);
    }
    if ( !charged ) return;
    for ( i = 0; i < Nobjects[LINK]; i++ )
    {
        int k;
        if ( !isTrueConduit(i) ) continue;
        k = Link[i].subIndex;
        NodeStore.pipe[2 * k] = NodeStore.pipeNow[2 * k];
        NodeStore.pipe[2 * k + 1] = NodeStore.pipeNow[2 * k + 1];
        Link[i].newVolume = NodeStore.pipe[2 * k] + NodeStore.pipe[2 * k + 1];
    }
}

//=============================================================================

void foldConduitMomentum(double dt)                                       //TRITON
//
//  Input:   dt = the routing step just solved (sec)
//  Purpose: adds the step to the momentum record of every conduit. The miss of a
//           step with both ends full is |head difference - friction - change of
//           flow| (ft), each from the full pipe's geometry.
//
{
    int c;

    for ( c = 0; c < MomCap.n; c++ )
    {
        int     j = MomCap.linkOf[c];
        int     k = Link[j].subIndex;
        int     n1 = Link[j].node1, n2 = Link[j].node2;
        double  z1 = Node[n1].invertElev + Link[j].offset1;
        double  z2 = Node[n2].invertElev + Link[j].offset2;
        double  h1 = MAX(Node[n1].newDepth + Node[n1].invertElev, z1);
        double  h2 = MAX(Node[n2].newDepth + Node[n2].invertElev, z2);
        double  q = Conduit[k].q1;
        double  qOld = Link[j].oldFlow / Conduit[k].barrels;
        double  aFull = Link[j].xsect.aFull;
        double* v = MomCap.v + MOM_VALUES * c;
        double  miss;

        if ( MomCap.nSteps == 0 ) v[3] = qOld;
        v[4] = q;
        if ( h1 - z1 < Link[j].xsect.yFull || h2 - z2 < Link[j].xsect.yFull ) continue;
        v[0] += dt;
        v[1] += (h1 - h2) * dt;
        v[2] += q * fabs(q) * dt;
        miss = fabs((h1 - h2) - Conduit[k].modLength *
            (Conduit[k].roughFactor * q * fabs(q) /
                 (aFull * aFull * pow(Link[j].xsect.rFull, 1.33333)) +
             (q - qOld) / (aFull * dt)) / GRAVITY);
        v[5] = MAX(v[5], miss);
    }
    MomCap.nSteps++;
}

//=============================================================================

int dynwave_setNodeVolumeExact(int parts)                                 //TRITON
//
//  Input:   parts = SWMM_NODE_STORE_* bits, 0 for today's node update
//  Output:  returns 0, 1 if the surcharge method is not SLOT, 2 with stock
//           ponding or a ponding test switch on, 3 for a Type1 pump drawing on a
//           junction, 4 if memory ran out
//  Purpose: switches the volume-exact node update and sets its state at the start
//           depths, the water then standing in the pipes and shafts included.
//           Called by swmm_setNodeVolumeParts before the first step.
//
{
    int    i, k, nNodes = Nobjects[NODE], nPipes;

    freeNodeStore();
    dwflow_setNarrowSlot(FALSE);
    if ( (parts & 15) == 0 ) return 0;
    if ( SurchargeMethod != SLOT ) return 1;
    if ( StockPonding || TestPondedConsistent || TestStoreDropBooked ||
         TestPondedRelaxed || TestPondedImplicit ) return 2;
    for ( i = 0; i < Nobjects[LINK]; i++ )
        if ( Link[i].type == PUMP && Pump[Link[i].subIndex].type == TYPE1_PUMP &&
             Node[Link[i].node1].type != STORAGE ) return 3;

    nPipes = Nlinks[CONDUIT] > 0 ? Nlinks[CONDUIT] : 1;
    NodeStore.carry = (double *) calloc(nNodes, sizeof(double));
    NodeStore.carryTrial = (double *) calloc(nNodes, sizeof(double));
    NodeStore.carryMax = (double *) calloc(nNodes, sizeof(double));
    NodeStore.netVolume = (double *) calloc(nNodes, sizeof(double));
    NodeStore.charge = (double *) calloc(nNodes, sizeof(double));
    NodeStore.pipe = (double *) calloc(2 * (size_t)nPipes, sizeof(double));
    NodeStore.pipeNow = (double *) calloc(2 * (size_t)nPipes, sizeof(double));
    NodeStore.pipeSurf = (double *) calloc(2 * (size_t)nPipes, sizeof(double));
    NodeStore.pipeCharge = (double *) calloc(2 * (size_t)nPipes, sizeof(double));
    if ( !NodeStore.carry || !NodeStore.carryTrial || !NodeStore.carryMax ||
         !NodeStore.netVolume || !NodeStore.charge || !NodeStore.pipe ||
         !NodeStore.pipeNow || !NodeStore.pipeSurf || !NodeStore.pipeCharge )
    {
        freeNodeStore();
        return 4;
    }
    NodeStore.parts = parts & 15;
    dwflow_setNarrowSlot((parts & SWMM_NODE_STORE_SLOT) != 0);

    for ( i = 0; i < Nobjects[LINK]; i++ ) link_setOutfallDepth(i);
    if ( NodeStore.parts & SWMM_NODE_STORE_SHAFT )
    {
        for ( i = 0; i < nNodes; i++ )
        {
            if ( Node[i].type == OUTFALL ) continue;
            if ( Node[i].type != STORAGE )
                Node[i].fullVolume = MinSurfArea * Node[i].fullDepth;
            Node[i].newVolume = getOwnStore(i, Node[i].newDepth);
            Node[i].oldVolume = Node[i].newVolume;
        }
    }
    if ( NodeStore.parts & SWMM_NODE_STORE_CHARGE )
    {
        findPipeStores();
        for ( i = 0; i < Nobjects[LINK]; i++ )
        {
            if ( !isTrueConduit(i) ) continue;
            k = Link[i].subIndex;
            NodeStore.pipe[2 * k] = NodeStore.pipeNow[2 * k];
            NodeStore.pipe[2 * k + 1] = NodeStore.pipeNow[2 * k + 1];
            Link[i].newVolume = NodeStore.pipe[2 * k] + NodeStore.pipe[2 * k + 1];
            Link[i].oldVolume = Link[i].newVolume;
        }
    }
    return 0;
}

//=============================================================================

int dynwave_getNodeCarry(double* out, int capacity)                       //TRITON
//
//  Output:  returns the non-outfall node count written, or -1 if the update is
//           off, the buffer is NULL or shorter than 2 values per node
//  Purpose: per non-outfall node, node-major: the water carried now (ft3) and the
//           largest carried water of any routing step of the swmm_step that just
//           returned, as a level (ft).
//
{
    int i, k = 0, n = dynwave_getNonOutfallNodeCount();

    if ( !NodeStore.parts || out == NULL || capacity < 2 * n ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        out[k++] = NodeStore.carry[i];
        out[k++] = DiagStepRan ? NodeStore.carryMax[i] : 0.0;
    }
    return n;
}

//=============================================================================

int dynwave_getNodeStoreRefs(int node, double** carry)                    //TRITON
//
//  Output:  returns 1 if the address was handed out, 0 otherwise
//  Purpose: the snapshot's access to a node's carried water.
//
{
    if ( !NodeStore.parts || node < 0 || node >= Nobjects[NODE] ) return 0;
    *carry = &NodeStore.carry[node];
    return 1;
}

int dynwave_getPipeStoreRefs(int k, double** end1, double** end2)         //TRITON
//
//  Output:  returns 1 if the addresses were handed out, 0 otherwise
//  Purpose: the snapshot's access to a conduit's end water (sub-index k).
//
{
    if ( !NodeStore.parts || k < 0 || k >= Nlinks[CONDUIT] ) return 0;
    *end1 = &NodeStore.pipe[2 * k];
    *end2 = &NodeStore.pipe[2 * k + 1];
    return 1;
}

int dynwave_getNodeStoreParts(void)                                       //TRITON
{
    return NodeStore.parts;
}

//=============================================================================

int dynwave_setConduitMomentum(int on)                                    //TRITON
//
//  Input:   on = TRUE when swmm_diag_conduit_momentum=1
//  Output:  returns 0, or 1 if memory ran out
//  Purpose: switches the momentum record. Capture only.
//
{
    int j, c = 0, n = 0;

    freeConduitMomentum();
    if ( !on ) return 0;
    for ( j = 0; j < Nobjects[LINK]; j++ )
        if ( isTrueConduit(j) ) n++;
    MomCap.linkOf = (int *) calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    MomCap.v = (double *) calloc((size_t)(n > 0 ? MOM_VALUES * n : 1), sizeof(double));
    if ( MomCap.linkOf == NULL || MomCap.v == NULL )
    {
        freeConduitMomentum();
        return 1;
    }
    for ( j = 0; j < Nobjects[LINK]; j++ )
        if ( isTrueConduit(j) ) MomCap.linkOf[c++] = j;
    MomCap.n = n;
    MomCap.on = TRUE;
    return 0;
}

//=============================================================================

int dynwave_getConduitMomentumLinks(int* out, int capacity)               //TRITON
//
//  Output:  returns the conduit count written, or -1 if the capture is off or
//           the buffer is NULL or shorter than the count
//  Purpose: the SWMM link index of each recorded conduit, in record order.
//
{
    int c;

    if ( !MomCap.on || out == NULL || capacity < MomCap.n ) return -1;
    for ( c = 0; c < MomCap.n; c++ ) out[c] = MomCap.linkOf[c];
    return MomCap.n;
}

//=============================================================================

int dynwave_getConduitMomentum(double* out, int capacity)                 //TRITON
//
//  Output:  returns the conduit count written, 0 if dynwave_execute did not run
//           in the swmm_step that just returned, or -1 if the capture is off or
//           the buffer is NULL or shorter than MOM_VALUES per conduit
//  Purpose: per conduit, node-major: full_time (s), head_diff_time (ft s),
//           flow_sq_time (cfs2 s), q_start, q_end (cfs per barrel), max_miss (ft).
//
{
    int c;

    if ( !MomCap.on || out == NULL || capacity < MOM_VALUES * MomCap.n ) return -1;
    if ( !DiagStepRan ) return 0;
    for ( c = 0; c < MOM_VALUES * MomCap.n; c++ ) out[c] = MomCap.v[c];
    return MomCap.n;
}

//=============================================================================

double getFloodedDepth(int i, int canPond, double dV, double yNew,
                       double yMax, double dt, double aEff)
//
//  Input:   i  = node index
//           canPond = TRUE if water can pond over node
//           isPonded = TRUE if water is currently ponded
//           dV = change in volume over time step (ft3)
//           yNew = current depth at node (ft)
//           yMax = max. depth at node before ponding (ft)
//           dt = time step (sec)
//           aEff = A_eff (ft2) when swmm_test_ponded_state_consistent applies, else 0
//  Output:  returns depth at node when flooded (ft)
//  Purpose: computes depth, volume and overflow for a flooded node.
//
{
    if ( canPond == FALSE )
    {
        Node[i].overflow = dV / dt;
        Node[i].newVolume = Node[i].fullVolume;
        DiagPath3[i] = MAX(0.0, Node[i].fullVolume -
                           (Node[i].oldVolume + dV));                     //TRITON
        yNew = yMax;
    }
    else
    {
        Node[i].newVolume = MAX((Node[i].oldVolume+dV), Node[i].fullVolume);
        DiagPath3[i] = MAX(0.0, Node[i].fullVolume -
                           (Node[i].oldVolume + dV));                     //TRITON
        Node[i].overflow = (Node[i].newVolume - 
            MAX(Node[i].oldVolume, Node[i].fullVolume)) / dt;
    }
    if ( canPond && aEff > 0.0 )                                          //TRITON
    {
        yNew = Node[i].fullDepth + (Node[i].newVolume - Node[i].fullVolume) / aEff;
        // --- relaxed ponded step: from the second trial on; newDepth still holds
        //     the last trial's depth here
        if ( TestPondedRelaxed && Steps > 0 )
            yNew = (1.0 - Omega) * Node[i].newDepth + Omega * yNew;
    }
    if ( Node[i].overflow < FUDGE ) Node[i].overflow = 0.0;
    return yNew;

}

//=============================================================================

double getVariableStep(double maxStep)
//
//  Input:   maxStep = user-supplied max. time step (sec)
//  Output:  returns time step (sec)
//  Purpose: finds time step that satisfies stability criterion but
//           is no greater than the user-supplied max. time step.
//
{
    int    minLink = -1;                // index of link w/ min. time step
    int    minNode = -1;                // index of node w/ min. time step
    double tMin;                        // allowable time step (sec)
    double tMinLink;                    // allowable time step for links (sec)
    double tMinNode;                    // allowable time step for nodes (sec)

    // --- find stable time step for links & then nodes
    tMin = maxStep;
    tMinLink = getLinkStep(tMin, &minLink);
    tMinNode = getNodeStep(tMinLink, &minNode);

    // --- use smaller of the link and node time step
    tMin = tMinLink;
    if ( tMinNode < tMin )
    {
        tMin = tMinNode ;
        minLink = -1;
    }

    // --- update count of times the minimum node or link was critical
    stats_updateCriticalTimeCount(minNode, minLink);
    LastCritNode = minNode;                                               //TRITON
    LastCritLink = minLink;                                               //TRITON
    LastCritSet = TRUE;                                                   //TRITON

    // --- don't let time step go below an absolute minimum
    if ( tMin < MinRouteStep ) tMin = MinRouteStep;
    return tMin;
}

//=============================================================================

double getLinkStep(double tMin, int *minLink)
//
//  Input:   tMin = critical time step found so far (sec)
//  Output:  minLink = index of link with critical time step;
//           returns critical time step (sec)
//  Purpose: finds critical time step for conduits based on Courant criterion.
//
{
    int    i;                           // link index
    int    k;                           // conduit index
    double q;                           // conduit flow (cfs)
    double t;                           // time step (sec)
    double tLink = tMin;                // critical link time step (sec)

    // --- examine each conduit link
    for ( i = 0; i < Nobjects[LINK]; i++ )
    {
        if ( Link[i].type == CONDUIT )
        {
            // --- skip conduits with negligible flow, area or Fr
            k = Link[i].subIndex;
            q = fabs(Link[i].newFlow) / Conduit[k].barrels;
            if ( q <= FUDGE 
            ||   Conduit[k].a1 <= FUDGE
            ||   Link[i].froude <= 0.01 
               ) continue;

            // --- compute time step to satisfy Courant condition
            t = Link[i].newVolume / Conduit[k].barrels / q;
            t = t * Conduit[k].modLength / link_getLength(i);
            t = t * Link[i].froude / (1.0 + Link[i].froude) * CourantFactor;

            // --- update critical link time step
            if ( t < tLink )
            {
                tLink = t;
                *minLink = i;
            }
        }
    }
    return tLink;
}

//=============================================================================

double getNodeStep(double tMin, int *minNode)
//
//  Input:   tMin = critical time step found so far (sec)
//  Output:  minNode = index of node with critical time step;
//           returns critical time step (sec)
//  Purpose: finds critical time step for nodes based on max. allowable
//           projected change in depth.
//
{
    int    i;                           // node index
    double maxDepth;                    // max. depth allowed at node (ft)
    double dYdT;                        // change in depth per unit time (ft/sec)
    double t1;                          // time needed to reach depth limit (sec)
    double tNode = tMin;                // critical node time step (sec)

    // --- find smallest time so that estimated change in nodal depth
    //     does not exceed safety factor * maxdepth
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        // --- see if node can be skipped
        if ( Node[i].type == OUTFALL ) continue;
        if ( Node[i].newDepth <= FUDGE) continue;
        if ( Node[i].newDepth  + FUDGE >=
             Node[i].crownElev - Node[i].invertElev ) continue;

        // --- define max. allowable depth change using crown elevation
        maxDepth = (Node[i].crownElev - Node[i].invertElev) * 0.25;
        if ( maxDepth < FUDGE ) continue;
        dYdT = Xnode[i].dYdT;
        if (dYdT < FUDGE ) continue;

        // --- compute time to reach max. depth & compare with critical time
        t1 = maxDepth / dYdT;
        if ( t1 < tNode )
        {
            tNode = t1;
            *minNode = i;
        }
    }
    return tNode;
}

//=============================================================================

void dynwave_getVariableStepRef(double** variableStep)                    //TRITON
//
//  Input:   variableStep = pointer receiving the address of VariableStep
//  Output:  none
//  Purpose: hands the snapshot serializer access to VariableStep, a `static`
//           first-call sentinel read at the top of dynwave_getRoutingStep
//           before the step writes it. Restored as 0.0, the first post-resume
//           call would take the MinRouteStep branch, skip getVariableStep and
//           silently lose one step's timeCourantCritical tally.
//
{
    if ( variableStep ) *variableStep = &VariableStep;
}

//=============================================================================

void dynwave_resetStepDiagnostics(void)                                   //TRITON
//
//  Input:   none
//  Output:  none
//  Purpose: marks the capture state as "dynwave_execute has not run in this
//           swmm_step". Called at the top of every swmm_step so that a step
//           which skips dynamic wave routing (steady state, past the routing
//           duration) reads as zero trials and zero volume rather than as the
//           previous step's values. Writes DiagStepRan and zeroes the per-step
//           capture sums.
//
{
    int i;

    DiagStepRan = FALSE;
    if ( SubstepDiagOn && DiagPath3Sum && DiagNonConvAny )
    {
        for ( i = 0; i < Nobjects[NODE]; i++ )
        {
            DiagPath3Sum[i] = 0.0;
            DiagNonConvAny[i] = FALSE;
        }
        DiagTrialsSum = 0;
        DiagSubSteps = 0;
        DiagNonConvSubSteps = 0;
        if ( SubCap.on && SubCap.branchP3 )
        {
            for ( i = 0; i < 3 * Nobjects[NODE]; i++ ) SubCap.branchP3[i] = 0.0;
            SubCap.ran = FALSE;
        }
    }
    if ( VolCap.on && VolCap.trialAgree )                                  //TRITON
    {
        for ( i = 0; i < Nobjects[NODE]; i++ )
        {
            VolCap.trialAgree[i] = 0.0;
            VolCap.agreeMax[i] = 0.0;
            VolCap.agreeOver[i] = 0;
        }
    }
    if ( VolCap.on && VolCap.dV && VolCap.trialBranch )                    //TRITON
    {
        for ( i = 0; i < Nobjects[NODE]; i++ )
        {
            VolCap.dV[i] = 0.0;
            VolCap.dVolume[i] = 0.0;
            VolCap.dLink[i] = 0.0;
            VolCap.grossIn[i] = 0.0;
            VolCap.grossOut[i] = 0.0;
            VolCap.nNormal[i] = 0;
            VolCap.nSurcharged[i] = 0;
            VolCap.nFlooded[i] = 0;
            VolCap.trialDV[i] = 0.0;
            VolCap.trialDY[i] = 0.0;
            VolCap.trialShare[i] = 0.0;
            VolCap.trialBranch[i] = 0;
            {
                int t;
                for ( t = 0; t < VOL_TERMS; t++ )
                {
                    VolCap.terms[(size_t)VOL_TERMS * i + t] = 0.0;
                    VolCap.trialTerms[(size_t)VOL_TERMS * i + t] = 0.0;
                }
            }
        }
    }
    if ( ConduitCap.on && ConduitCap.attrib )                             //TRITON
    {
        int c;
        for ( c = 0; c < 3 * ConduitCap.n; c++ ) ConduitCap.attrib[c] = 0.0;
        ConduitCap.nSteps = 0;
    }
    TraceCap.nSteps = 0;                                                  //TRITON
    if ( NodeStore.parts )                                                //TRITON
        for ( i = 0; i < Nobjects[NODE]; i++ ) NodeStore.carryMax[i] = 0.0;
    if ( MomCap.on && MomCap.v )                                          //TRITON
    {
        for ( i = 0; i < MOM_VALUES * MomCap.n; i++ ) MomCap.v[i] = 0.0;
        MomCap.nSteps = 0;
    }
}

//=============================================================================

void dynwave_setSubstepDiagnostics(int on)                                //TRITON
//
//  Input:   on = TRUE when swmm_substep=1
//  Output:  none
//  Purpose: switches the per-TRITON-step accumulators on or off. Called by
//           swmm_setCoupledSubstep on every open, before any step.
//
{
    SubstepDiagOn = on ? TRUE : FALSE;
}

//=============================================================================

void dynwave_setStockPonding(int on)                                      //TRITON
//
//  Input:   on = TRUE when swmm_stock_ponding=1
//  Output:  none
//  Purpose: switches setNodeDepth between the fork's forced canPond (FALSE,
//           the default) and stock SWMM's canPond = AllowPonding && pondedArea
//           > 0 (TRUE). Called by swmm_setStockPonding on every open, before
//           any step. Configuration, not snapshot state.
//
{
    StockPonding = on ? TRUE : FALSE;
}

//=============================================================================

void dynwave_setNodeAreaMean(int on)                                      //TRITON
//
//  Input:   on = TRUE when swmm_node_area_mean=1
//  Output:  none
//  Purpose: switches the averaged-area rule in setNodeDepth. Called by
//           swmm_setNodeAreaMean after every swmm_open, before any step.
//           Configuration, not snapshot state.
//
{
    NodeAreaMean = on ? TRUE : FALSE;
}

//=============================================================================

int dynwave_exportCouplingCoeffs(double *areaM2, double *reactionM2s,     //TRITON
                                 int capacity)
//
//  Input:   areaM2 = buffer receiving each coupling node's A in m2, in slot order
//           reactionM2s = buffer receiving each coupling node's S in m2/s, in slot order
//           capacity = entries available in each buffer
//  Output:  returns the number of coupling nodes written, or -1 (NULL buffer,
//           negative capacity, or capacity smaller than the coupling-node count)
//  Purpose: DR-7. Hands the host A and S of every coupling junction after its
//           step, in the way routing_exportInflowNodeDepths hands out depths.
//           A is the surface area setNodeDepth divided by in the last trial, or
//           0 where it divided by none; S is the reaction of the pipes to the
//           level (Xnode[].sumdqdh). Both are in SI units, as depths are.
//
{
    int i, slot, count = 0;
    if ( areaM2 == NULL || reactionM2s == NULL || capacity < 0 ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        slot = routing_nodeCouplingSlot(i);
        if ( slot < 0 ) continue;
        if ( slot >= capacity ) return -1;
        areaM2[slot] = (LastAreaUsed != NULL)
                     ? LastAreaUsed[i] * MperFT * MperFT : 0.0;
        reactionM2s[slot] = (Xnode != NULL)
                     ? Xnode[i].sumdqdh * MperFT * MperFT : 0.0;
        count++;
    }
    return count;
}

//=============================================================================

void dynwave_setTestSwitches(int pondedConsistent, int storeDropBooked,   //TRITON
                             int minSurfAreaOff, int relaxConverged)
//
//  Input:   the four swmm_test_* switches (0 or 1)
//  Output:  none
//  Purpose: M4 test switches, each changing one term of setNodeDepth or
//           getFloodedDepth. Called by swmm_setTestSwitches on every open,
//           before any step. Configuration, not snapshot state.
//
{
    TestPondedConsistent = pondedConsistent ? TRUE : FALSE;
    TestStoreDropBooked = storeDropBooked ? TRUE : FALSE;
    TestMinSurfAreaOff = minSurfAreaOff ? TRUE : FALSE;
    TestRelaxConverged = relaxConverged ? TRUE : FALSE;
}

//=============================================================================

void dynwave_setRepairSwitches(int pondedRelaxed, int pondedImplicit,    //TRITON
                               int crownAreaOff)
//
//  Input:   pondedRelaxed, crownAreaOff = 0 or 1; pondedImplicit = 0, 1 or 2
//  Output:  none
//  Purpose: the ponding and full-pipe repair test switches. The two ponding
//           switches act only on a node with A_eff, so under
//           swmm_test_ponded_state_consistent. Called by
//           swmm_setRepairSwitches on every open, before any step.
//           Configuration, not snapshot state.
//
{
    TestPondedRelaxed = pondedRelaxed ? TRUE : FALSE;
    TestPondedImplicit = pondedImplicit;
    TestCrownAreaOff = crownAreaOff ? TRUE : FALSE;
}

//=============================================================================

int dynwave_setNodeEffectiveArea(const int* nodeIndex, const double* areaFt2,
                                 int n)                                   //TRITON
//
//  Input:   nodeIndex = SWMM node indices of the coupling nodes; areaFt2 =
//           their A_eff = pi d^2 / 4 (ft2); n = their count (0 clears)
//  Output:  returns 0, or 1 if a list is NULL, names an index that is no
//           node or an outfall, or an area that is not above zero, or memory
//           ran out (no area is then held)
//  Purpose: hands the engine each coupling node's effective ponded area, read
//           only under swmm_test_ponded_state_consistent. Called by
//           swmm_setNodeEffectiveArea after every open, before any step.
//
{
    int k;

    FREE(EffArea);
    if ( n <= 0 ) return 0;
    if ( nodeIndex == NULL || areaFt2 == NULL || Node == NULL ) return 1;
    EffArea = (double *) calloc(Nobjects[NODE], sizeof(double));
    if ( EffArea == NULL ) return 1;
    for ( k = 0; k < n; k++ )
    {
        int j = nodeIndex[k];
        if ( j < 0 || j >= Nobjects[NODE] || Node[j].type == OUTFALL ||
             !(areaFt2[k] > 0.0) )
        {
            FREE(EffArea);
            return 1;
        }
        EffArea[j] = areaFt2[k];
    }
    return 0;
}

//=============================================================================

void dynwave_creditCriticalElement(int times)                             //TRITON
//
//  Input:   times = extra credits to give
//  Output:  none
//  Purpose: credits the element the step-limit computation of this TRITON step
//           found critical `times` more times, so a step of n sub-steps credits
//           it n times, as n SWMM-only routing steps would. Does nothing when
//           that computation credited no element (fixed-step or MinRouteStep
//           branch). Consumes the record, so a later step never reuses it.
//
{
    int k;
    if ( LastCritSet == TRUE )
    {
        for ( k = 0; k < times; k++ )
            stats_updateCriticalTimeCount(LastCritNode, LastCritLink);
    }
    LastCritSet = FALSE;
}

//=============================================================================

void dynwave_getSubstepCounts(int* nSub, int* nNonConvSub)                //TRITON
//
//  Input:   pointers receiving the outputs
//  Output:  none
//  Purpose: the number of sub-steps of the swmm_step that just returned that
//           ran the dynamic wave solve, and how many of them ended with a
//           non-outfall node not converged. Zero when the option is off or no
//           solve ran.
//
{
    *nSub = 0;
    *nNonConvSub = 0;
    if ( !SubstepDiagOn || !DiagStepRan ) return;
    *nSub = DiagSubSteps;
    *nNonConvSub = DiagNonConvSubSteps;
}

//=============================================================================

int dynwave_getStepDiagnostics(int* trials, int* nNonConverged,
                               double* p3Pos, double* p3Neg,
                               double* linkVolume)                        //TRITON
//
//  Input:   pointers receiving the outputs (all required)
//  Output:  returns 0 on success, 1 if routing is not dynamic wave
//  Purpose: reads the capture state of the swmm_step that just returned.
//           Reads solver state and writes only the caller's variables.
//           trials        = trials used (Steps), 0 if dynwave_execute did not run
//           nNonConverged = non-outfall nodes left non-converged after the
//                           last trial, 0 if dynwave_execute did not run
//           p3Pos, p3Neg  = domain sums of the signed path-3 volume (ft3),
//                           the positive and the negative terms, taken
//                           SERIALLY in node-index order here (never by an
//                           OpenMP reduction), so the bytes do not depend on
//                           NumThreads. Under the test-only switch
//                           TRITON_DIAG_TEST_OMP_REDUCTION they are instead the
//                           thread-order sums taken inside findNodeDepths.
//           linkVolume    = sum of Link[j].newVolume over all links (ft3),
//                           serial in link-index order
//
{
    int    i;
    int    nc = 0;
    double pos = 0.0, neg = 0.0, lv = 0.0;
    const double* p3 = SubstepDiagOn ? DiagPath3Sum : DiagPath3;

    *trials = 0;
    *nNonConverged = 0;
    *p3Pos = 0.0;
    *p3Neg = 0.0;
    *linkVolume = 0.0;
    if ( Xnode == NULL || DiagPath3 == NULL ) return 1;

    for ( i = 0; i < Nobjects[LINK]; i++ ) lv += Link[i].newVolume;
    *linkVolume = lv;
    if ( !DiagStepRan ) return 0;

    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        if ( p3[i] > 0.0 )      pos += p3[i];
        else if ( p3[i] < 0.0 ) neg += p3[i];
        if ( SubstepDiagOn ? DiagNonConvAny[i] : Xnode[i].converged == FALSE ) nc++;
    }
#ifdef TRITON_DIAG_TEST_OMP_REDUCTION
    if ( !SubstepDiagOn )
    {
        pos = DiagTestP3Pos;
        neg = DiagTestP3Neg;
    }
#endif
    *trials = SubstepDiagOn ? DiagTrialsSum : Steps;
    *nNonConverged = nc;
    *p3Pos = pos;
    *p3Neg = neg;
    return 0;
}

//=============================================================================

int dynwave_getNodeStepDiagnostics(double* path3, int capacity)           //TRITON
//
//  Input:   path3 = caller buffer; capacity = its length
//  Output:  returns the number of non-outfall nodes written, or -1 if routing
//           is not dynamic wave or the buffer is NULL or shorter than that
//           count (nothing is written then)
//  Purpose: copies the signed path-3 volume (ft3) of the last trial of the
//           swmm_step that just returned, one value per NON-OUTFALL node in
//           SWMM node-index order; all zero if dynwave_execute did not run.
//
{
    int i, k = 0;
    const double* p3 = SubstepDiagOn ? DiagPath3Sum : DiagPath3;

    if ( Xnode == NULL || DiagPath3 == NULL || path3 == NULL ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
        if ( Node[i].type != OUTFALL ) k++;
    if ( capacity < k ) return -1;
    k = 0;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        path3[k++] = DiagStepRan ? p3[i] : 0.0;
    }
    return k;
}

//=============================================================================

int dynwave_getNonConvergedNodes(int* ordinals, int capacity)             //TRITON
//
//  Input:   ordinals = caller buffer; capacity = its length
//  Output:  returns the number of non-converged non-outfall nodes written, or
//           -1 if routing is not dynamic wave, the buffer is NULL or it is
//           shorter than that count (nothing is written then)
//  Purpose: lists the non-outfall nodes left non-converged after the last
//           trial of the swmm_step that just returned, as ORDINALS in the
//           non-outfall node numbering (the k-th non-outfall node in SWMM
//           node-index order), ascending; empty if dynwave_execute did not run.
//
{
    int i, k = 0, n = 0;

    if ( Xnode == NULL || DiagPath3 == NULL || ordinals == NULL ) return -1;
    if ( !DiagStepRan ) return 0;
    for ( i = 0; i < Nobjects[NODE]; i++ )
        if ( Node[i].type != OUTFALL &&
             (SubstepDiagOn ? DiagNonConvAny[i] : Xnode[i].converged == FALSE) ) n++;
    if ( capacity < n ) return -1;
    n = 0;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        if ( SubstepDiagOn ? DiagNonConvAny[i] : Xnode[i].converged == FALSE ) ordinals[n++] = k;
        k++;
    }
    return n;
}

//=============================================================================

int dynwave_getNonOutfallNodeCount(void)                                  //TRITON
//
//  Input:   none
//  Output:  returns the number of non-outfall nodes, 0 if none are open
//  Purpose: the length of the per-node reads above.
//
{
    int i, k = 0;
    for ( i = 0; i < Nobjects[NODE]; i++ )
        if ( Node[i].type != OUTFALL ) k++;
    return k;
}

//=============================================================================

void dynwave_setSubstepCapture(int on)                                    //TRITON
//
//  Input:   on = TRUE when swmm_diag_substeps=1
//  Output:  none
//  Purpose: switches the per-sub-step capture on or off. Called by
//           swmm_setSubstepCapture after every open, before any step.
//
{
    SubCap.on = on ? TRUE : FALSE;
}

//=============================================================================

int dynwave_takeSubstepRecord(int* trials, int* nNonConv, double* p3Pos,
                              double* p3Neg, int* nSurcharged,
                              int* nPondClamped)                          //TRITON
//
//  Input:   pointers receiving the outputs (all required)
//  Output:  returns TRUE and fills them when the sub-step that just ran the
//           solve left a record, FALSE (outputs untouched) otherwise
//  Purpose: the per-sub-step part of the capture record. Consumes the record,
//           so a sub-step that ran no solve never reads the previous one's.
//
{
    if ( !SubCap.on || !SubCap.ran ) return FALSE;
    *trials = SubCap.trials;
    *nNonConv = SubCap.nonConv;
    *p3Pos = SubCap.p3Pos;
    *p3Neg = SubCap.p3Neg;
    *nSurcharged = SubCap.nSurcharged;
    *nPondClamped = SubCap.nPondClamped;
    SubCap.ran = FALSE;
    return TRUE;
}

//=============================================================================

int dynwave_getSubstepNodeP3(double* out, int capacity)                   //TRITON
//
//  Input:   out = caller buffer; capacity = its length
//  Output:  returns the number of non-outfall nodes written, or -1 if the
//           capture is off, routing is not dynamic wave, or the buffer is NULL
//           or shorter than 3 values per node (nothing is written then)
//  Purpose: per NON-OUTFALL node in SWMM node-index order, the path-3 volume
//           (ft3) of the swmm_step that just returned, summed over its
//           sub-steps and split by the branch setNodeDepth last took in each:
//           normal, surcharged, flooded (3 values per node, in that order).
//           All zero if dynwave_execute did not run.
//
{
    int i, k = 0, n = 0;

    if ( !SubCap.on || Xnode == NULL || SubCap.branchP3 == NULL || out == NULL ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
        if ( Node[i].type != OUTFALL ) n++;
    if ( capacity < 3 * n ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        out[k++] = DiagStepRan ? SubCap.branchP3[3 * i] : 0.0;
        out[k++] = DiagStepRan ? SubCap.branchP3[3 * i + 1] : 0.0;
        out[k++] = DiagStepRan ? SubCap.branchP3[3 * i + 2] : 0.0;
    }
    return n;
}

//=============================================================================

void dynwave_setNodeVolumeCapture(int on)                                 //TRITON
//
//  Input:   on = TRUE when swmm_diag_node_volume=1
//  Output:  none
//  Purpose: switches the per-node volume capture on or off. Called by
//           swmm_setNodeVolumeCapture after every open, before any step.
//
{
    VolCap.on = on ? TRUE : FALSE;
}

//=============================================================================

int dynwave_getNodeVolumeStep(double* out, int capacity)                  //TRITON
//
//  Input:   out = caller buffer; capacity = its length
//  Output:  returns the number of non-outfall nodes written, or -1 if the
//           capture is off, routing is not dynamic wave, or the buffer is NULL
//           or shorter than 5 values per node (nothing is written then)
//  Purpose: per NON-OUTFALL node in SWMM node-index order, the five volumes of
//           the swmm_step that just returned (ft3): the summed net inflow
//           volume dV; the summed node volume change; the summed
//           link-attributed storage (each step's depth change times the share
//           of the node's surface area its attached links contributed); the
//           gross inflow volume and the gross outflow volume. The first three
//           close locally (dV - volume change - link storage), which is what
//           the capture is for. All zero if dynwave_execute did not run.
//
{
    int i, k = 0, n = 0;

    if ( !VolCap.on || Xnode == NULL || VolCap.dV == NULL || out == NULL ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
        if ( Node[i].type != OUTFALL ) n++;
    if ( capacity < 5 * n ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        out[k++] = DiagStepRan ? VolCap.dV[i] : 0.0;
        out[k++] = DiagStepRan ? VolCap.dVolume[i] : 0.0;
        out[k++] = DiagStepRan ? VolCap.dLink[i] : 0.0;
        out[k++] = DiagStepRan ? VolCap.grossIn[i] : 0.0;
        out[k++] = DiagStepRan ? VolCap.grossOut[i] : 0.0;
    }
    return n;
}

//=============================================================================

int dynwave_getNodeVolumeBranches(int* out, int capacity)                 //TRITON
//
//  Input:   out = caller buffer; capacity = its length
//  Output:  returns the number of non-outfall nodes written, or -1 if the
//           capture is off, routing is not dynamic wave, or the buffer is NULL
//           or shorter than 3 values per node (nothing is written then)
//  Purpose: per NON-OUTFALL node in SWMM node-index order, the routing steps of
//           the swmm_step that just returned that took each branch of
//           setNodeDepth: normal, surcharged, flooded (3 values per node, in
//           that order). A flooded step counts once, under flooded. All zero if
//           dynwave_execute did not run.
//
{
    int i, k = 0, n = 0;

    if ( !VolCap.on || Xnode == NULL || VolCap.nNormal == NULL || out == NULL ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
        if ( Node[i].type != OUTFALL ) n++;
    if ( capacity < 3 * n ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        out[k++] = DiagStepRan ? VolCap.nNormal[i] : 0;
        out[k++] = DiagStepRan ? VolCap.nSurcharged[i] : 0;
        out[k++] = DiagStepRan ? VolCap.nFlooded[i] : 0;
    }
    return n;
}

//=============================================================================

int dynwave_getNodeVolumeAgreement(double* maxFt3, int* nOver,            //TRITON
                                   int capacity)
//
//  Input:   maxFt3, nOver = caller buffers; capacity = their length
//  Output:  returns the number of non-outfall nodes written, or -1 if the
//           capture is off, routing is not dynamic wave, or a buffer is NULL or
//           shorter than that count (nothing is written then)
//  Purpose: per NON-OUTFALL node in SWMM node-index order, over the routing
//           steps of the swmm_step that just returned: the largest |stored
//           volume above full - A_eff x depth above the rim| (ft3) of an accepted
//           step, and the number of steps above 0.003 m3. Zero at a node without
//           A_eff, and if dynwave_execute did not run.
//
{
    int i, k = 0, n = 0;

    if ( !VolCap.on || Xnode == NULL || VolCap.agreeMax == NULL ||
         maxFt3 == NULL || nOver == NULL ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
        if ( Node[i].type != OUTFALL ) n++;
    if ( capacity < n ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        maxFt3[k] = DiagStepRan ? VolCap.agreeMax[i] : 0.0;
        nOver[k] = DiagStepRan ? VolCap.agreeOver[i] : 0;
        k++;
    }
    return n;
}

//=============================================================================

int dynwave_setNodeTrace(const int* nodeIndex, int n)                     //TRITON
//
//  Input:   nodeIndex = SWMM node indices to trace, in the order their
//           records list them; n = their count (0 switches the trace off)
//  Output:  returns 0, or 1 if the list is NULL, names an index that is no
//           node or an outfall, names one twice, or memory ran out (the trace
//           is then off)
//  Purpose: configures the per-node trace. Called by swmm_setNodeTrace after
//           every open, before any step. Configuration, not snapshot state.
//
{
    int k;

    freeNodeTrace();
    if ( n <= 0 ) return 0;
    if ( nodeIndex == NULL || Node == NULL ) return 1;
    TraceCap.slotOf = (int *) malloc(Nobjects[NODE] * sizeof(int));
    TraceCap.nodeOf = (int *) malloc((size_t)n * sizeof(int));
    TraceCap.trial = (double *) calloc((size_t)n * TRACE_NODE_VALUES, sizeof(double));
    if ( TraceCap.slotOf == NULL || TraceCap.nodeOf == NULL || TraceCap.trial == NULL )
    {
        freeNodeTrace();
        return 1;
    }
    for ( k = 0; k < Nobjects[NODE]; k++ ) TraceCap.slotOf[k] = -1;
    for ( k = 0; k < n; k++ )
    {
        int j = nodeIndex[k];
        if ( j < 0 || j >= Nobjects[NODE] || Node[j].type == OUTFALL ||
             TraceCap.slotOf[j] >= 0 )
        {
            freeNodeTrace();
            return 1;
        }
        TraceCap.slotOf[j] = k;
        TraceCap.nodeOf[k] = j;
    }
    TraceCap.n = n;
    TraceCap.on = TRUE;
    return 0;
}

//=============================================================================

void dynwave_setTraceExchange(const double* exchange)                     //TRITON
//
//  Input:   exchange = the exchange_q the next routing step is solved with
//           (NULL when there is none)
//  Output:  none
//  Purpose: lets setNodeDepth read the exchange applied at a traced node.
//           Called by swmm5.c before every routing step; the pointer is read
//           only inside that step.
//
{
    TraceCap.exchange = exchange;
}

//=============================================================================

int dynwave_getNodeTraceSteps(void)                                       //TRITON
//
//  Input:   none
//  Output:  returns the routing steps recorded in the swmm_step that just
//           returned (0 if dynamic wave routing did not run), or -1 if no
//           trace is configured
//
{
    if ( !TraceCap.on ) return -1;
    return TraceCap.nSteps;
}

//=============================================================================

int dynwave_getNodeTrace(double* out, int capacity)                       //TRITON
//
//  Input:   out = caller buffer; capacity = its length in doubles
//  Output:  returns the routing steps written, or -1 if no trace is
//           configured, the buffer is NULL or shorter than the steps need
//           (nothing is written then)
//  Purpose: the records of the swmm_step that just returned, one per routing
//           step, each TRACE_HEADER_VALUES + n * TRACE_NODE_VALUES doubles in
//           the layout documented at TraceCap.
//
{
    size_t need, j;

    if ( !TraceCap.on || out == NULL ) return -1;
    need = (size_t)TraceCap.nSteps *
           (TRACE_HEADER_VALUES + (size_t)TraceCap.n * TRACE_NODE_VALUES);
    if ( capacity < 0 || (size_t)capacity < need ) return -1;
    for ( j = 0; j < need; j++ ) out[j] = TraceCap.steps[j];
    return TraceCap.nSteps;
}

//=============================================================================

void dynwave_addNodeLostVolume(int j, double vol)                         //TRITON
//
//  Input:   j = node index; vol = the flooding outflow volume removeOutflows
//           booked at it this routing step (ft3)
//  Output:  none
//  Purpose: adds it to the node's q_lost sum of this swmm_step (DNV2).
//
{
    if ( !VolCap.on || VolCap.terms == NULL ) return;
    if ( j < 0 || j >= Nobjects[NODE] ) return;
    VolCap.terms[(size_t)VOL_TERMS * j + VT_QLOST] += vol;
}

//=============================================================================

int dynwave_getNodeVolumeTerms(double* out, int capacity)                 //TRITON
//
//  Input:   out = caller buffer; capacity = its length
//  Output:  returns the number of non-outfall nodes written, or -1 if the
//           capture is off, routing is not dynamic wave, or the buffer is NULL
//           or shorter than VOL_TERMS values per node (nothing is written then)
//  Purpose: per NON-OUTFALL node in SWMM node-index order, the six DNV2 terms
//           of the swmm_step that just returned, node-major: q_lost, d_drop,
//           c_floor, gind_link, gind_lateral, gind_exchange (ft3). All zero if
//           dynwave_execute did not run.
//
{
    int i, t, n = 0;
    size_t k = 0;

    if ( !VolCap.on || Xnode == NULL || VolCap.terms == NULL || out == NULL ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
        if ( Node[i].type != OUTFALL ) n++;
    if ( capacity < VOL_TERMS * n ) return -1;
    for ( i = 0; i < Nobjects[NODE]; i++ )
    {
        if ( Node[i].type == OUTFALL ) continue;
        for ( t = 0; t < VOL_TERMS; t++ )
            out[k++] = DiagStepRan ? VolCap.terms[(size_t)VOL_TERMS * i + t] : 0.0;
    }
    return n;
}

//=============================================================================

int dynwave_setConduitAttribution(int on)                                 //TRITON
//
//  Input:   on = TRUE when swmm_diag_conduit_attribution=1
//  Output:  returns 0, or 1 if memory ran out
//  Purpose: switches the per-conduit attribution capture and allocates its
//           buffers. Called by swmm_setConduitAttribution after every open,
//           before any step.
//
{
    int j, c = 0, n = 0;

    freeConduitAttr();
    if ( !on ) return 0;
    for ( j = 0; j < Nobjects[LINK]; j++ )
        if ( isTrueConduit(j) ) n++;
    ConduitCap.linkOf = (int *) calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    ConduitCap.attrib = (double *) calloc((size_t)(n > 0 ? 3 * n : 1), sizeof(double));
    ConduitCap.sink = (double *) calloc((size_t)(3 * (Nlinks[CONDUIT] > 0 ? Nlinks[CONDUIT] : 1)),
                                        sizeof(double));
    if ( ConduitCap.linkOf == NULL || ConduitCap.attrib == NULL || ConduitCap.sink == NULL )
    {
        freeConduitAttr();
        return 1;
    }
    for ( j = 0; j < Nobjects[LINK]; j++ )
        if ( isTrueConduit(j) ) ConduitCap.linkOf[c++] = j;
    ConduitCap.n = n;
    ConduitCap.on = TRUE;
    dwflow_setEndAreaSink(ConduitCap.sink);
    return 0;
}

//=============================================================================

int dynwave_getConduitCount(void)                                         //TRITON
//
//  Output:  returns the true-conduit count of the attribution capture, or -1
//           if it is off
//
{
    if ( !ConduitCap.on ) return -1;
    return ConduitCap.n;
}

//=============================================================================

int dynwave_getConduitLinks(int* out, int capacity)                       //TRITON
//
//  Output:  returns the count written, or -1 if the capture is off, the
//           buffer is NULL or shorter than the count
//  Purpose: the SWMM link index of each attributed conduit, in record order.
//
{
    int c;

    if ( !ConduitCap.on || out == NULL || capacity < ConduitCap.n ) return -1;
    for ( c = 0; c < ConduitCap.n; c++ ) out[c] = ConduitCap.linkOf[c];
    return ConduitCap.n;
}

//=============================================================================

int dynwave_getConduitSnapshot(double* out, int capacity)                 //TRITON
//
//  Output:  returns the conduit count written, or -1 if the capture is off,
//           the buffer is NULL or shorter than 3 values per conduit
//  Purpose: per attributed conduit, node-major, the state now (ft3): v =
//           Link.newVolume, h1 and h2 = the geometric half-volume at each end,
//           ((a_end + aMid) / 2) * length / 2 * barrels, from the end areas and
//           the mid area of the last solve. Before a conduit's first solve the
//           areas are zero and v is reported as zero (SWMM's initLinks seeds
//           Link.newVolume with the dry-bed area times the length, a residual
//           the capture does not carry).
//
{
    int c;

    if ( !ConduitCap.on || out == NULL || capacity < 3 * ConduitCap.n ) return -1;
    for ( c = 0; c < ConduitCap.n; c++ )
    {
        int     j = ConduitCap.linkOf[c];
        int     k = Link[j].subIndex;
        double  half = link_getLength(j) / 2.0 * Conduit[k].barrels;
        const double* s = ConduitCap.sink + 3 * k;
        int     solved = (s[0] != 0.0 || s[1] != 0.0 || s[2] != 0.0);
        if ( NodeStore.parts & SWMM_NODE_STORE_CHARGE )                        //TRITON
        {
            out[3 * c] = Link[j].newVolume;
            out[3 * c + 1] = NodeStore.pipe[2 * k];
            out[3 * c + 2] = NodeStore.pipe[2 * k + 1];
            continue;
        }
        out[3 * c] = solved ? Link[j].newVolume : 0.0;
        out[3 * c + 1] = ((s[0] + s[2]) / 2.0) * half;
        out[3 * c + 2] = ((s[1] + s[2]) / 2.0) * half;
    }
    return ConduitCap.n;
}

//=============================================================================

int dynwave_getConduitAttribution(double* out, int capacity)              //TRITON
//
//  Output:  returns the conduit count written, or -1 if the capture is off,
//           the buffer is NULL or shorter than 3 values per conduit
//  Purpose: per attributed conduit, node-major, the sums over the swmm_step
//           that just returned: attrib_end1 and attrib_end2 (ft3), abs_q_dt
//           (ft3). All zero if dynwave_execute did not run.
//
{
    int c;

    if ( !ConduitCap.on || out == NULL || capacity < 3 * ConduitCap.n ) return -1;
    for ( c = 0; c < 3 * ConduitCap.n; c++ )
        out[c] = DiagStepRan ? ConduitCap.attrib[c] : 0.0;
    return ConduitCap.n;
}

//=============================================================================

int dynwave_getConduitSteps(void)                                         //TRITON
//
//  Output:  returns the routing steps of the swmm_step that just returned
//           (0 if dynwave_execute did not run), or -1 if the capture is off
//
{
    if ( !ConduitCap.on ) return -1;
    return DiagStepRan ? ConduitCap.nSteps : 0;
}
