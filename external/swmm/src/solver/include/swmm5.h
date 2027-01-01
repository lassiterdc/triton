//-----------------------------------------------------------------------------
//   swmm5.h
//
//   Project: EPA SWMM5
//   Version: 5.2
//   Date:    11/01/21  (Build 5.2.0)
//   Author:  L. Rossman
//
//   Prototypes for SWMM5 API functions.
//
//-----------------------------------------------------------------------------

#ifndef SWMM5_H
#define SWMM5_H

// --- define WINDOWS

#undef WINDOWS
#ifdef _WIN32
  #define WINDOWS
#endif
#ifdef __WIN32__
  #define WINDOWS
#endif

// --- define DLLEXPORT

#ifdef WINDOWS
    #define DLLEXPORT __declspec(dllexport) __stdcall
#else
    #define DLLEXPORT
#endif

// --- use "C" linkage for C++ programs

#ifdef __cplusplus
extern "C" { 
#endif

typedef enum {
    swmm_GAGE     = 0,
    swmm_SUBCATCH = 1,
    swmm_NODE     = 2,
    swmm_LINK     = 3,
    swmm_SYSTEM   = 100
} swmm_Object;

typedef enum {
    swmm_JUNCTION = 0,
    swmm_OUTFALL  = 1,
    swmm_STORAGE  = 2,
    swmm_DIVIDER  = 3
} swmm_NodeType;

typedef enum {
    swmm_CONDUIT = 0,
    swmm_PUMP    = 1,
    swmm_ORIFICE = 2,
    swmm_WEIR    = 3,
    swmm_OUTLET  = 4
} swmm_LinkType;

typedef enum {
    swmm_GAGE_RAINFALL = 100
} swmm_GageProperty;

typedef enum {
    swmm_SUBCATCH_AREA      = 200,
    swmm_SUBCATCH_RAINGAGE  = 201,
    swmm_SUBCATCH_RAINFALL  = 202,
    swmm_SUBCATCH_EVAP      = 203,
    swmm_SUBCATCH_INFIL     = 204,
    swmm_SUBCATCH_RUNOFF    = 205,
    swmm_SUBCATCH_RPTFLAG   = 206
} swmm_SubcatchProperty;

typedef enum {
    swmm_NODE_TYPE     = 300,
    swmm_NODE_ELEV     = 301,
    swmm_NODE_MAXDEPTH = 302,
    swmm_NODE_DEPTH    = 303,
    swmm_NODE_HEAD     = 304,
    swmm_NODE_VOLUME   = 305,
    swmm_NODE_LATFLOW  = 306,
    swmm_NODE_INFLOW   = 307,
    swmm_NODE_OVERFLOW = 308,
    swmm_NODE_RPTFLAG  = 309
} swmm_NodeProperty;

typedef enum {
    swmm_LINK_TYPE       = 400,
    swmm_LINK_NODE1      = 401,
    swmm_LINK_NODE2      = 402,
    swmm_LINK_LENGTH     = 403,
    swmm_LINK_SLOPE      = 404,
    swmm_LINK_FULLDEPTH  = 405,
    swmm_LINK_FULLFLOW   = 406,
    swmm_LINK_SETTING    = 407,
    swmm_LINK_TIMEOPEN   = 408,
    swmm_LINK_TIMECLOSED = 409,
    swmm_LINK_FLOW       = 410,
    swmm_LINK_DEPTH      = 411,
    swmm_LINK_VELOCITY   = 412,
    swmm_LINK_TOPWIDTH   = 413,
    swmm_LINK_RPTFLAG    = 414,
    swmm_LINK_MODLENGTH  = 415
} swmm_LinkProperty;

typedef enum {
    swmm_STARTDATE    = 0,
    swmm_CURRENTDATE  = 1,
    swmm_ELAPSEDTIME  = 2,
    swmm_ROUTESTEP    = 3,
    swmm_MAXROUTESTEP = 4,
    swmm_REPORTSTEP   = 5,
    swmm_TOTALSTEPS   = 6,
    swmm_NOREPORT     = 7,
    swmm_FLOWUNITS    = 8
} swmm_SystemProperty;

typedef enum {
    swmm_CFS = 0,  // cubic feet per second
    swmm_GPM = 1,  // gallons per minute
    swmm_MGD = 2,  // million gallons per day
    swmm_CMS = 3,  // cubic meters per second
    swmm_LPS = 4,  // liters per second
    swmm_MLD = 5   // million liters per day
} swmm_FlowUnitsProperty;

int    DLLEXPORT swmm_run(const char *f1, const char *f2, const char *f3);
int    DLLEXPORT swmm_open(const char *f1, const char *f2, const char *f3);
int    DLLEXPORT swmm_start(int saveFlag);
int    DLLEXPORT swmm_step(double *elapsedTime, double *exchange_q, double *swmm_newDepth, const double dt2D); //TRITON
int    DLLEXPORT swmm_stride(int strideStep, double *elapsedTime);
int    DLLEXPORT swmm_end(void);
int    DLLEXPORT swmm_report(const char *f1); //TRITON
int    DLLEXPORT swmm_close(void);

// --- coupling-diagnostics getters (TRITON); see swmm5.c for the contract.
//     Call after swmm_step and before the next one; SWMM-native units (ft3).
//     swmm_getStepDiagnostics returns 0 ok, 1 no dynamic wave solution, 2 NULL
//     argument. The per-node functions index the NON-OUTFALL nodes in SWMM
//     node-index order ("non-outfall ordinal") and return the count written
//     or -1 (nothing written).
int    DLLEXPORT swmm_getStepDiagnostics(int *trials, int *nNonConverged,
                 double *p3Pos, double *p3Neg, double *linkVolume); //TRITON
int    DLLEXPORT swmm_getNonOutfallNodeCount(void);                 //TRITON
int    DLLEXPORT swmm_getNodeStepDiagnostics(double *path3, int capacity); //TRITON
int    DLLEXPORT swmm_getNonConvergedNodes(int *ordinals, int capacity);   //TRITON
int    DLLEXPORT swmm_setCoupledSubstep(int on);                    //TRITON
int    DLLEXPORT swmm_setStockPonding(int on);                      //TRITON
int    DLLEXPORT swmm_setNodeAreaMean(int on);                      //TRITON

// --- volume-exact node update (TRITON; cfg swmm_node_volume_exact and
//     swmm_slot_full_area_flow; SLOT only). Set after every swmm_open and after the
//     ponding switches, before any step, replay or snapshot restore. Both return 0 or:
//     1 not SLOT, 2 stock ponding or a ponding test switch is on, 3 a Type1 pump draws
//     on a junction, 4 out of memory, 5 no project started or a step already taken.
//     swmm_setNodeVolumeParts switches the four parts of the update one by one and is
//     for test drivers only; the key is all four (swmm_setNodeVolumeExact).
//     swmm_getNodeCarry writes 2 values per non-outfall node: the water carried now
//     (ft3) and the largest carried water of any routing step of the swmm_step that
//     just returned, as a level (ft).
#define SWMM_NODE_STORE_CHARGE 1   // the node answers for its pipes' change of water
#define SWMM_NODE_STORE_SLOT   2   // a slot 0.1 percent of the pipe width, stored as its integral
#define SWMM_NODE_STORE_SHAFT  4   // the shaft stores water, below and above the rim
#define SWMM_NODE_STORE_CARRY  8   // what a step leaves over goes into the next
int    DLLEXPORT swmm_setNodeVolumeExact(int on);                   //TRITON
int    DLLEXPORT swmm_setNodeVolumeParts(int parts);                //TRITON
int    DLLEXPORT swmm_setSlotFullAreaFlow(int on);                  //TRITON
int    DLLEXPORT swmm_setTestSlotWidth(double ratio);               //TRITON (test drivers only)
int    DLLEXPORT swmm_getNodeCarry(double *out, int capacity);      //TRITON

// --- per-conduit momentum record (TRITON; cfg swmm_diag_conduit_momentum). Capture
//     only. swmm_getConduitMomentum writes, per true conduit in link-index order, 6
//     values of the swmm_step that just returned: time with both ends full (s), the
//     time integrals over it of the head difference (ft s) and of q|q| (cfs2 s), the
//     flow per barrel at the step's start and end (cfs) and the largest miss of a
//     routing step, |head difference - friction - change of flow| (ft). It returns
//     the conduit count, 0 if no routing ran, or -1.
int    DLLEXPORT swmm_setConduitMomentum(int on);                   //TRITON
int    DLLEXPORT swmm_getConduitMomentum(double *out, int capacity); //TRITON
int    DLLEXPORT swmm_getConduitMomentumLinks(int *out, int capacity); //TRITON
int    DLLEXPORT swmm_setExchangeEndOfStep(int on);                 //TRITON
int    DLLEXPORT swmm_getNodeCouplingCoeffs(double *areaM2, double *reactionM2s,
                 int capacity);                                     //TRITON
int    DLLEXPORT swmm_setTestSwitches(int pondedConsistent, int storeDropBooked,
                 int minSurfAreaOff, int relaxConverged);           //TRITON
// --- ponding and full-pipe repair switches, set like swmm_setTestSwitches.
//     relaxed and crownAreaOff are 0 or 1, implicit 0, 1 or 2; the host refuses
//     bad values and combinations.
int    DLLEXPORT swmm_setRepairSwitches(int pondedRelaxed, int pondedImplicit,
                 int crownAreaOff);                                 //TRITON
int    DLLEXPORT swmm_setNodeEffectiveArea(const int *nodeIndex,
                 const double *areaM2, int n);                      //TRITON

// --- lengthening report (TRITON). swmm_setLengtheningStep, called BEFORE swmm_open,
//     replaces the input's LENGTHENING_STEP (sec) between reading and validating it; a
//     negative value restores the input's own. swmm_LINK_MODLENGTH reads a conduit's
//     length after that modification, in the project's length unit (0 for a non-conduit).
int    DLLEXPORT swmm_setLengtheningStep(double seconds);           //TRITON
int    DLLEXPORT swmm_getSubstepDiagnostics(int *nSub, int *nNonConvSub,
                 double *clockSec);                                 //TRITON
int    DLLEXPORT swmm_setSurfaceFloodBooking(int on);               //TRITON

// --- driven-outfall volume and per-sub-step capture (TRITON). All are configuration
//     the host sets after every swmm_open, before any step, replay or snapshot restore.
//     swmm_setTrackedLinks registers the links whose flow volume the engine accumulates
//     over the sub-steps of each swmm_step (swmm_substep=1 only; returns 0, 1 if no project
//     is open or an index is out of range, 2 for a NULL list with n > 0, 3 out of memory);
//     swmm_getTrackedLinkVolumes copies, in registration order, the volume that went
//     through each link over the swmm_step that just returned, in the model's flow unit
//     times seconds (0 for a step that routed nothing; 0 ok, 2 NULL or n differs).
//     swmm_setSubstepCapture switches the per-sub-step capture; swmm_setSubstepCallback
//     registers the function the engine calls after each sub-step that ran the solve
//     (NULL unsets it). The callback receives the sub-step's end clock and length (sec),
//     the trials used, the non-outfall nodes not converged at its end, the sums of its
//     positive and negative path-3 terms (ft3), the nodes that took the surcharge branch
//     and the nodes the newly-ponded clamp set on the last trial, and the flow volume of
//     each tracked link over the sub-step (model flow unit times seconds).
//     swmm_getSubstepNodeP3 writes, per non-outfall node, the path-3 volume (ft3) of
//     the swmm_step that just returned split by branch (normal, surcharged, flooded),
//     summed over its sub-steps; it returns the node count or -1 (nothing written).
typedef void (*swmm_SubstepCallback)(void *user, double clockSec, double stepSec,
                 int trials, int nNonConv, double p3Pos, double p3Neg,
                 int nSurcharged, int nPondClamped,
                 const double *trackedVolume, int nTracked);        //TRITON
int    DLLEXPORT swmm_setTrackedLinks(const int *linkIndex, int n); //TRITON
int    DLLEXPORT swmm_getTrackedLinkVolumes(double *volume, int n); //TRITON
int    DLLEXPORT swmm_setSubstepCapture(int on);                    //TRITON
int    DLLEXPORT swmm_setSubstepCallback(swmm_SubstepCallback callback, void *user); //TRITON
int    DLLEXPORT swmm_getSubstepNodeP3(double *out, int capacity);  //TRITON

// --- per-node volume capture (TRITON; cfg swmm_diag_node_volume). Configuration the
//     host sets after every swmm_open, before any step, replay or snapshot restore;
//     the getters read the swmm_step that just returned and index the NON-OUTFALL
//     nodes in SWMM node-index order, returning the count written or -1 (nothing
//     written). swmm_getNodeVolumeStep writes 5 values per node, all ft3: the summed
//     net inflow volume, the summed node volume change, the summed link-attributed
//     storage, the gross inflow volume and the gross outflow volume.
//     swmm_getNodeVolumeBranches writes 3 counts per node: the routing steps that
//     took the normal, surcharged and flooded branches.
int    DLLEXPORT swmm_setNodeVolumeCapture(int on);                 //TRITON
int    DLLEXPORT swmm_getNodeVolumeStep(double *out, int capacity); //TRITON
int    DLLEXPORT swmm_getNodeVolumeBranches(int *out, int capacity); //TRITON
// --- the ponded agreement columns: per non-outfall node, over the routing steps of
//     the swmm_step that just returned, the largest |stored volume above full -
//     A_eff x depth above the rim| (ft3) and the number of steps above 0.003 m3.
int    DLLEXPORT swmm_getNodeVolumeAgreement(double *maxFt3, int *nOver,
                 int capacity);                                     //TRITON

// --- DNV2 node-volume terms and the per-conduit attribution capture (TRITON). The
//     host calls swmm_setConduitAttribution after every swmm_open, before any step.
//     swmm_getNodeVolumeTerms writes 6 values per non-outfall node, node-major, all
//     ft3, of the swmm_step that just returned: q_lost, d_drop, c_floor, gind_link,
//     gind_lateral, gind_exchange. swmm_getConduitCount and swmm_getConduitLinks give
//     the attributed true conduits and their link indices in record order.
//     swmm_getConduitSnapshot writes 3 values per conduit, ft3, of the state now:
//     v (Link.newVolume), h1 and h2 (the geometric half-volume at each end).
//     swmm_getConduitAttribution writes 3 values per conduit summed over the
//     swmm_step that just returned: attrib_end1, attrib_end2, abs_q_dt (ft3);
//     swmm_getConduitSteps is its routing-step count. Each getter returns the count
//     written or -1 (nothing written).
int    DLLEXPORT swmm_getNodeVolumeTerms(double *out, int capacity);     //TRITON
int    DLLEXPORT swmm_setConduitAttribution(int on);                     //TRITON
int    DLLEXPORT swmm_getConduitCount(void);                             //TRITON
int    DLLEXPORT swmm_getConduitLinks(int *out, int capacity);           //TRITON
int    DLLEXPORT swmm_getConduitSnapshot(double *out, int capacity);     //TRITON
int    DLLEXPORT swmm_getConduitAttribution(double *out, int capacity);  //TRITON
int    DLLEXPORT swmm_getConduitSteps(void);                             //TRITON

// --- per-node trace (TRITON; cfg swmm_diag_node_trace). swmm_setNodeTrace takes the
//     traced node indices (non-outfall, no repeats; n = 0 switches it off) after every
//     swmm_open, before any step, and returns 0 or nonzero for a bad list. After a
//     swmm_step, swmm_getNodeTraceSteps gives the number of routing steps it ran (one,
//     or one per sub-step) and swmm_getNodeTrace writes that many records, each
//     SWMM_NODE_TRACE_HEADER_VALUES + n * SWMM_NODE_TRACE_NODE_VALUES doubles:
//     t_end (s, the engine's routing clock at the routing step's end), dt (s), trials,
//     0; then per traced node in list order: branch (0 normal, 1 surcharged, 2 flooded),
//     flags (bit0 canPond, bit1 isPonded, bit2 converged, bit3 clamp_ponded_drop, bit4
//     clamp_crown, bit5 clamp_newly_ponded, bit6 clamp_zero, bit7 floor_created), then
//     dV, oldVolume, newVolume, yOld, yLast, yNew_before_clamps, yNew, surfArea_S,
//     newSurfArea, ownArea, overflow, q_lost, q_link_in, q_link_out, q_lateral,
//     q_exchange_applied, d_link_volume, head_increment (volumes ft3, flows cfs,
//     depths ft, areas ft2). The last trial's values. Capture only.
#define SWMM_NODE_TRACE_HEADER_VALUES 4
#define SWMM_NODE_TRACE_NODE_VALUES   20
int    DLLEXPORT swmm_setNodeTrace(const int *nodeIndex, int n);    //TRITON
int    DLLEXPORT swmm_getNodeTraceSteps(void);                      //TRITON
int    DLLEXPORT swmm_getNodeTrace(double *out, int capacity);      //TRITON

int    DLLEXPORT swmm_getMassBalErr(float *runoffErr, float *flowErr, float *qualErr);
int    DLLEXPORT swmm_getVersion(void);
int    DLLEXPORT swmm_getError(char *errMsg, int msgLen);
int    DLLEXPORT swmm_getWarnings(void);

int    DLLEXPORT swmm_getCount(int objType);
void   DLLEXPORT swmm_getName(int objType, int index, char *name, int size);
int    DLLEXPORT swmm_getIndex(int objType, const char *name);
double DLLEXPORT swmm_getValue(int property, int index);
void   DLLEXPORT swmm_setValue(int property, int index,  double value);
double DLLEXPORT swmm_getSavedValue(int property, int index, int period);
void   DLLEXPORT swmm_writeLine(const char *line);
void   DLLEXPORT swmm_decodeDate(double date, int *year, int *month, int *day,
                 int *hour, int *minute, int *second, int *dayOfWeek);

#ifdef __cplusplus 
}   // matches the linkage specification from above */ 
#endif

#endif //SWMM5_H
