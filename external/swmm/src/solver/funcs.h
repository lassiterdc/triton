//-----------------------------------------------------------------------------
//   funcs.h
//
//   Project:  EPA SWMM5
//   Version:  5.2
//   Date:     06/12/23 (Build 5.2.4)
//   Author:   L. Rossman
//             M. Tryby (EPA)
//
//   Global interfacing functions.
//
//   Update History
//   ==============
//   Build 5.1.007:
//   - climate_readAdjustments() added.
//   Build 5.1.008:
//   - Function list was re-ordered and blank lines added for readability.
//   - Pollutant buildup/washoff functions for the new surfqual.c module added.
//   - Several other functions added, re-named or have modified arguments.
//   Build 5.1.010:
//   - New roadway_getInflow() function added.
//   Build 5.1.013:
//   - Additional arguments added to function stats_updateSubcatchStats.
//   Build 5.1.014:
//   - Arguments to link_getLossRate function changed.
//   Build 5.2.0:
//   - Support added for Streets and Inlets.
//   - Support added for reporting most frequent non-converging links.
//   - Support added for named variables & math expressions in control rules.
//   - Support added for tracking a gage's prior n-hour rainfall total.
//   - Refactored external inflow code.
//   Build 5.2.4:
//   - Additional arguments added to function link_getLossRate.
//-----------------------------------------------------------------------------

#ifndef FUNCS_H
#define FUNCS_H

//-----------------------------------------------------------------------------
//   Project Methods
//-----------------------------------------------------------------------------
void     project_open(const char *f1, const char *f2, const char *f3);
void     project_close(void);

void     project_readInput(void);
int      project_readOption(char* s1, char* s2);
void     project_validate(void);
int      project_init(void);

int      project_addObject(int type, char* id, int n);
int      project_findObject(int type, const char* id);
char*    project_findID(int type, char* id);

double** project_createMatrix(int nrows, int ncols);
void     project_freeMatrix(double** m);

//-----------------------------------------------------------------------------
//   Input Reader Methods
//-----------------------------------------------------------------------------
int     input_countObjects(void);
int     input_readData(void);

//-----------------------------------------------------------------------------
//   Report Writer Methods
//-----------------------------------------------------------------------------
int     report_readOptions(char* tok[], int ntoks);

void    report_writeLine(const char* line);
void    report_writeSysTime(void);
void    report_writeLogo(void);
void    report_writeTitle(void);
void    report_writeOptions(void);
void    report_writeReport(const char *f1); //TRITON

void    report_writeRainStats(int gage, TRainStats* rainStats);
void    report_writeRdiiStats(double totalRain, double totalRdii);

void    report_writeControlActionsHeading(void);
void    report_writeControlAction(DateTime aDate, char* linkID, double value,
        char* ruleID);

void    report_writeRunoffError(TRunoffTotals* totals, double area);
void    report_writeLoadingError(TLoadingTotals* totals);
void    report_writeGwaterError(TGwaterTotals* totals, double area);
void    report_writeFlowError(TRoutingTotals* totals);
void    report_writeQualError(TRoutingTotals* totals);

void    report_writeMaxStats(TMaxStats massBalErrs[], TMaxStats CourantCrit[],
        int nMaxStats);
void    report_writeMaxFlowTurns(TMaxStats flowTurns[], int nMaxStats);
void    report_writeNonconvergedStats(TMaxStats maxNonconverged[],
        int nMaxStats);
void    report_writeTimeStepStats(TTimeStepStats* timeStepStats);

void    report_writeErrorMsg(int code, char* msg);
void    report_writeErrorCode(void);
void    report_writeInputErrorMsg(int k, int sect, char* line, long lineCount);
void    report_writeWarningMsg(char* msg, char* id); 
void    report_writeTseriesErrorMsg(int code, TTable *tseries);

void    inputrpt_writeInput(void);
void    statsrpt_writeReport(void);

//-----------------------------------------------------------------------------
//   Temperature/Evaporation Methods
//-----------------------------------------------------------------------------
int      climate_readParams(char* tok[], int ntoks);
int      climate_readEvapParams(char* tok[], int ntoks);
int      climate_readAdjustments(char* tok[], int ntoks);
void     climate_validate(void);
void     climate_openFile(void);
void     climate_initState(void);
void     climate_setState(DateTime aDate);
DateTime climate_getNextEvapDate(void);

//-----------------------------------------------------------------------------
//   Rainfall Processing Methods
//-----------------------------------------------------------------------------
void    rain_open(void);
void    rain_close(void);

//-----------------------------------------------------------------------------
//   Snowmelt Processing Methods
//-----------------------------------------------------------------------------
int     snow_readMeltParams(char* tok[], int ntoks);
int     snow_createSnowpack(int subcacth, int snowIndex);

void    snow_validateSnowmelt(int snowIndex);
void    snow_initSnowpack(int subcatch);
void    snow_initSnowmelt(int snowIndex);

void    snow_getState(int subcatch, int subArea, double x[]);
void    snow_setState(int subcatch, int subArea, double x[]);

void    snow_setMeltCoeffs(int snowIndex, double season);
void    snow_plowSnow(int subcatch, double tStep);
double  snow_getSnowMelt(int subcatch, double rainfall, double snowfall,
        double tStep, double netPrecip[]);
double  snow_getSnowCover(int subcatch);

//-----------------------------------------------------------------------------
//   Runoff Analyzer Methods
//-----------------------------------------------------------------------------
int     runoff_open(void);
void    runoff_execute(void);
void    runoff_close(void);

//-----------------------------------------------------------------------------
//   Conveyance System Routing Methods
//-----------------------------------------------------------------------------
int     routing_open(void);
double  routing_getRoutingStep(int routingModel, double fixedStep);
void    routing_execute(int routingModel, double routingStep, double *exchange_q, double *swmm_newDepth); //TRITON
void    routing_close(int routingModel);

//-----------------------------------------------------------------------------
//   Output Filer Methods
//-----------------------------------------------------------------------------
int     output_open(void);
void    output_end(void);
void    output_close(void);
void    output_saveResults(double reportTime);
void    output_updateAvgResults(void);
void    output_readDateTime(long period, DateTime *aDate);
void    output_readSubcatchResults(long period, int index);
void    output_readNodeResults(int long, int index);
void    output_readLinkResults(int long, int index);

//-----------------------------------------------------------------------------
//   Groundwater Methods
//-----------------------------------------------------------------------------
int     gwater_readAquiferParams(int aquifer, char* tok[], int ntoks);
int     gwater_readGroundwaterParams(char* tok[], int ntoks);
int     gwater_readFlowExpression(char* tok[], int ntoks);
void    gwater_deleteFlowExpression(int subcatch);

void    gwater_validateAquifer(int aquifer);
void    gwater_validate(int subcatch);

void    gwater_initState(int subcatch);
void    gwater_getState(int subcatch, double x[]);
void    gwater_setState(int subcatch, double x[]);

void    gwater_getGroundwater(int subcatch, double evap, double infil,
        double tStep);
double  gwater_getVolume(int subcatch);

//-----------------------------------------------------------------------------
//   RDII Methods
//-----------------------------------------------------------------------------
int     rdii_readRdiiInflow(char* tok[], int ntoks);
void    rdii_deleteRdiiInflow(int node);
void    rdii_initUnitHyd(int unitHyd);
int     rdii_readUnitHydParams(char* tok[], int ntoks);
void    rdii_openRdii(void);
void    rdii_closeRdii(void);
int     rdii_getNumRdiiFlows(DateTime aDate);
void    rdii_getRdiiFlow(int index, int* node, double* q);

//-----------------------------------------------------------------------------
//   Landuse Methods
//-----------------------------------------------------------------------------
int     landuse_readParams(int landuse, char* tok[], int ntoks);
int     landuse_readPollutParams(int pollut, char* tok[], int ntoks);
int     landuse_readBuildupParams(char* tok[], int ntoks);
int     landuse_readWashoffParams(char* tok[], int ntoks);

void    landuse_getInitBuildup(TLandFactor* landFactor,  double* initBuildup,
	    double area, double curb);
double  landuse_getBuildup(int landuse, int pollut, double area, double curb,
        double buildup, double tStep);

double  landuse_getWashoffLoad(int landuse, int p, double area,
        TLandFactor landFactor[], double runoff, double vOutflow);
double  landuse_getAvgBmpEffic(int j, int p);
double  landuse_getCoPollutLoad(int p, double washoff[]);

//-----------------------------------------------------------------------------
//   Flow/Quality Routing Methods
//-----------------------------------------------------------------------------
void    flowrout_init(int routingModel);
void    flowrout_close(int routingModel);
double  flowrout_getRoutingStep(int routingModel, double fixedStep);
int     flowrout_execute(int links[], int routingModel, double tStep);

void    toposort_sortLinks(int links[]);
int     kinwave_execute(int link, double* qin, double* qout, double tStep);

void    dynwave_validate(void);
void    dynwave_init(void);
void    dynwave_close(void);
double  dynwave_getRoutingStep(double fixedStep);
int     dynwave_execute(double tStep);
void    dwflow_findConduitFlow(int j, int steps, double omega, double dt);
void    dwflow_setNarrowSlot(int on);                                     //TRITON
void    dwflow_setFullAreaFlow(int on);                                   //TRITON
void    dwflow_setTestSlotWidth(double ratio);                            //TRITON
void    dwflow_getEndStores(int j, double* v1, double* v2, double* surf1,
                            double* surf2);                                //TRITON

void    qualrout_init(void);
void    qualrout_execute(double tStep);

//-----------------------------------------------------------------------------
//   Treatment Methods
//-----------------------------------------------------------------------------
int     treatmnt_open(void);
void    treatmnt_close(void);
int     treatmnt_readExpression(char* tok[], int ntoks);
void    treatmnt_delete(int node);
void    treatmnt_treat(int node, double q, double v, double tStep);
void    treatmnt_setInflow(double qIn, double wIn[]);

//-----------------------------------------------------------------------------
//   Mass Balance Methods
//-----------------------------------------------------------------------------
int     massbal_open(void);
void    massbal_close(void);
void    massbal_report(void);

void    massbal_updateRunoffTotals(int type, double v);
void    massbal_updateLoadingTotals(int type, int pollut, double w);
void    massbal_updateGwaterTotals(double vInfil, double vUpperEvap,
        double vLowerEvap, double vLowerPerc, double vGwater);
void    massbal_updateRoutingTotals(double tStep);


void    massbal_initTimeStepTotals(void);
void    massbal_addInflowFlow(int type, double q);
void    massbal_addInflowQual(int type, int pollut, double w);
void    massbal_addOutflowFlow(double q, int isFlooded);
void    massbal_addOutflowQual(int pollut, double mass, int isFlooded);
void    massbal_addNodeLosses(double evapLoss, double infilLoss);
void    massbal_addLinkLosses(double evapLoss, double infilLoss);
void    massbal_addReactedMass(int pollut, double mass);
void    massbal_addSeepageLoss(int pollut, double seepLoss);
void    massbal_addToFinalStorage(int pollut, double mass);
double  massbal_getStepFlowError(void);
double  massbal_getRunoffError(void);
double  massbal_getFlowError(void);
void    massbal_checkFloodingConsistency(void);  // TRITON-SWMM debug

//-----------------------------------------------------------------------------
//   Simulation Statistics Methods
//-----------------------------------------------------------------------------
int     stats_open(void);
void    stats_close(void);
void    stats_report(void);

//-----------------------------------------------------------------------------
//   Coupled-resume state snapshot (TRITON-owned; see snapshot.c)
//-----------------------------------------------------------------------------
// C linkage: swmm_triton.h and the unit tests are C++ TUs that include this
// header while the definitions compile as C; without this block the C++ callers
// emit mangled references that fail at link.
#ifdef __cplusplus
extern "C" {
#endif

// Addresses of the report-bearing accumulators that are `static` in stats.c;
// maxStatsLen carries that file's private MAX_STATS out.
void    stats_getSnapshotRefs(TTimeStepStats** tss, TMaxStats** maxMassBalErrs,
        TMaxStats** maxCourantCrit, TMaxStats** maxFlowTurns,
        TMaxStats** maxNonConverged, double** sysOutfallFlow,
        int* maxStatsLen);                                                //TRITON

// dynwave.c's static extended nodal array: count is 0 unless routing is
// dynamic wave; TXnode appears in no header, so per-member double* is the only
// opening that does not publish the struct.
int     dynwave_getSnapshotCount(void);                                   //TRITON
int     dynwave_getSnapshotRefs(int j, double** oldSurfArea,
        double** dYdT);                                                   //TRITON

// Addresses of three scalar statics in routing.c.
void    routing_getSnapshotRefs(double** newRuleTime, int** nextEvent,
        int** betweenEvents);                                             //TRITON

// Address of dynwave.c's static VariableStep sentinel.
void    dynwave_getVariableStepRef(double** variableStep);                //TRITON

// Coupling-diagnostics capture (dynwave.c). Read-only views of what the step
// just taken left behind; Xnode is `static` and TXnode appears in no header, so
// these functions are the only opening. dynwave_resetStepDiagnostics is called
// at the top of every swmm_step; the others are called by the swmm5.c getters.
void    dynwave_resetStepDiagnostics(void);                               //TRITON
int     dynwave_getStepDiagnostics(int* trials, int* nNonConverged,
        double* p3Pos, double* p3Neg, double* linkVolume);                //TRITON
int     dynwave_getNodeStepDiagnostics(double* path3, int capacity);      //TRITON
int     dynwave_getNonConvergedNodes(int* ordinals, int capacity);        //TRITON
int     dynwave_getNonOutfallNodeCount(void);                             //TRITON

// Sub-stepping (swmm_substep=1; see swmm_setCoupledSubstep). The setter switches
// the per-TRITON-step capture accumulators; the credit function gives the element
// the step-limit computation found critical `times` more credits; the counts
// are the sub-steps that ran the solve and those that ended non-converged.
void    dynwave_setSubstepDiagnostics(int on);                            //TRITON
void    dynwave_creditCriticalElement(int times);                         //TRITON
void    dynwave_getSubstepCounts(int* nSub, int* nNonConvSub);            //TRITON

// Ponding rule (swmm_stock_ponding). 0 (default) keeps the fork's forced canPond=1 in
// setNodeDepth; 1 gives stock SWMM's canPond = AllowPonding && pondedArea > 0.
void    dynwave_setStockPonding(int on);                                  //TRITON

// Averaged-area key (swmm_node_area_mean). 0 (default) divides in setNodeDepth by
// the present trial's area; 1 divides by the mean of the first trial's and the
// present trial's areas (each raised to MinSurfArea) at a junction at or below its
// rim at the start of the step and in the present trial.
void    dynwave_setNodeAreaMean(int on);                                  //TRITON

// Volume-exact node update (swmm_node_volume_exact; swmm5.h NODE_STORE_* parts), its
// state for the snapshot, the full-area flow key and the conduit momentum record.
int     dynwave_setNodeVolumeExact(int parts);                            //TRITON
int     dynwave_getNodeStoreParts(void);                                  //TRITON
int     dynwave_getNodeCarry(double* out, int capacity);                  //TRITON
int     dynwave_getNodeStoreRefs(int node, double** carry);               //TRITON
int     dynwave_getPipeStoreRefs(int k, double** end1, double** end2);    //TRITON
int     dynwave_setConduitMomentum(int on);                               //TRITON
int     dynwave_getConduitMomentum(double* out, int capacity);            //TRITON
int     dynwave_getConduitMomentumLinks(int* out, int capacity);          //TRITON

// End-of-step exchange key (swmm_exchange_end_of_step): DR-6's booking in
// routeFlow and DR-7's A and S export, in slot order and SI units.
int     routing_setExchangeEndOfStep(int on);                             //TRITON
int     dynwave_exportCouplingCoeffs(double *areaM2, double *reactionM2s,
                                     int capacity);                       //TRITON

// M4 test switches (swmm_test_*), each default off and each changing one term of
// setNodeDepth or getFloodedDepth; the effective-area call hands the engine A_eff =
// pi d^2 / 4 (ft2) per coupling node, read only under the ponded-state switch.
void    dynwave_setTestSwitches(int pondedConsistent, int storeDropBooked,
                                int minSurfAreaOff, int relaxConverged);  //TRITON

// Ponding and full-pipe repair switches (swmm_test_ponded_relaxed, _implicit,
// swmm_test_crown_area_off), each default off; and the two ponded agreement columns
// (largest store-law gap, accepted steps above 0.003 m3) per non-outfall node.
void    dynwave_setRepairSwitches(int pondedRelaxed, int pondedImplicit,
                                  int crownAreaOff);                      //TRITON
int     dynwave_getNodeVolumeAgreement(double* maxFt3, int* nOver,
                                       int capacity);                     //TRITON
int     dynwave_setNodeEffectiveArea(const int* nodeIndex,
                                     const double* areaFt2, int n);       //TRITON

// Per-sub-step capture (swmm_diag_substeps=1, which needs swmm_substep=1). The setter
// switches it; the take function hands swmm5.c the record of the sub-step that just ran
// the solve (TRUE) or nothing (FALSE); the node getter reads the per-node, per-branch
// path-3 sums of the swmm_step that just returned.
void    dynwave_setSubstepCapture(int on);                                //TRITON
int     dynwave_takeSubstepRecord(int* trials, int* nNonConv, double* p3Pos,
        double* p3Neg, int* nSurcharged, int* nPondClamped);              //TRITON
int     dynwave_getSubstepNodeP3(double* out, int capacity);              //TRITON

// Per-node volume capture (swmm_diag_node_volume=1). The setter switches it; the
// two getters read the per-node volumes and branch counts of the swmm_step that
// just returned, 5 and 3 values per NON-OUTFALL node in SWMM node-index order.
void    dynwave_setNodeVolumeCapture(int on);                             //TRITON
int     dynwave_getNodeVolumeStep(double* out, int capacity);             //TRITON
int     dynwave_getNodeVolumeBranches(int* out, int capacity);            //TRITON
// DNV2: the six further per-node terms (6 values per non-outfall node), the flooding
// outflow volume routing.c's removeOutflows books at a node, and the per-conduit
// attribution capture (swmm_diag_conduit_attribution=1) with dwflow.c's end-area sink.
void    dynwave_addNodeLostVolume(int j, double vol);                     //TRITON
int     dynwave_getNodeVolumeTerms(double* out, int capacity);            //TRITON
int     dynwave_setConduitAttribution(int on);                            //TRITON
int     dynwave_getConduitCount(void);                                    //TRITON
int     dynwave_getConduitLinks(int* out, int capacity);                  //TRITON
int     dynwave_getConduitSnapshot(double* out, int capacity);            //TRITON
int     dynwave_getConduitAttribution(double* out, int capacity);         //TRITON
int     dynwave_getConduitSteps(void);                                    //TRITON
void    dwflow_setEndAreaSink(double* sink);                              //TRITON

// Per-node trace (swmm_diag_node_trace). The setter takes the traced SWMM node indices
// (0 for none) and returns nonzero for a bad list; swmm5.c hands the step's exchange_q
// to setNodeDepth through dynwave_setTraceExchange before every routing step; the
// getters read the records, one per routing step, of the swmm_step that just returned.
int     dynwave_setNodeTrace(const int* nodeIndex, int n);                //TRITON
void    dynwave_setTraceExchange(const double* exchange);                 //TRITON
int     dynwave_getNodeTraceSteps(void);                                  //TRITON
int     dynwave_getNodeTrace(double* out, int capacity);                  //TRITON

// Booking of the coupled surface exchange (swmm_book_surface_flood=1). The flag is
// routing.c's; stats.c reads it, the coupling slot and the per-node flood rate.
int     routing_setSurfaceFloodBooking(int on);                           //TRITON
int     routing_surfaceFloodBookingOn(void);                              //TRITON
double  routing_couplingFloodRate(int j);                                 //TRITON
int     routing_nodeCouplingSlot(int j);                                  //TRITON

// Write/restore SWMM's state at full double precision; snapshot_load refuses
// with a reason naming the mismatching quantity. Caller frees the manifest.
// SNAPSHOT_ABSENT is the legitimate fall-back-to-replay case; anything else
// means the file exists but is unusable.
#define SNAPSHOT_OK          0                                            //TRITON
#define SNAPSHOT_ABSENT      1  // no such file -- fall back to the replay //TRITON
#define SNAPSHOT_UNREADABLE  2  // present but unusable -- ABORT           //TRITON
int     snapshot_save(const char* path);                                  //TRITON
int     snapshot_load(const char* path, char* errMsg, int errMsgLen);     //TRITON
char*   snapshot_buildManifest(long* nFields);                            //TRITON

// Binary-output (.out) series continuity across a resume: flush the stdio
// buffer at each checkpoint, and position the file at the payload end the
// snapshot's Nperiods implies (refusing if the file holds fewer periods).
void    output_flush(void);                                               //TRITON
int     output_positionForResume(char* errMsg, int errMsgLen);            //TRITON

// The only writer of swmm_newDepth[]: factored out of routing_execute so the
// snapshot-restore path can reuse the loop that defines TRITON's inflow-node
// index space instead of duplicating it.
void    routing_exportInflowNodeDepths(double *swmm_newDepth);            //TRITON

#ifdef __cplusplus
}
#endif

void    stats_updateCriticalTimeCount(int node, int link);
void    stats_updateFlowStats(double tStep, DateTime aDate);
void    stats_updateTimeStepStats(double tStep, int trialsCount, int steadyState);

void    stats_updateSubcatchStats(int subcatch, double rainVol, 
        double runonVol, double evapVol, double infilVol,
        double impervVol, double pervVol, double runoffVol, double runoff);
void    stats_updateGwaterStats(int j, double infil, double evap,
        double latFlow, double deepFlow, double theta, double waterTable,
        double tStep);
void    stats_updateMaxRunoff(void);
void    stats_updateMaxNodeDepth(int node, double depth);
void    stats_updateConvergenceStats(int node, int converged);


//-----------------------------------------------------------------------------
//   Raingage Methods
//-----------------------------------------------------------------------------
int      gage_readParams(int gage, char* tok[], int ntoks);
void     gage_validate(int gage);
void     gage_initState(int gage);
void     gage_setState(int gage, DateTime aDate);
double   gage_getPrecip(int gage, double *rainfall, double *snowfall);
void     gage_setReportRainfall(int gage, DateTime aDate);
DateTime gage_getNextRainDate(int gage, DateTime aDate);
void     gage_updatePastRain(int j, int tStep);
double   gage_getPastRain(int gage, int hrs);

//-----------------------------------------------------------------------------
//   Subcatchment Methods
//-----------------------------------------------------------------------------
int     subcatch_readParams(int subcatch, char* tok[], int ntoks);
int     subcatch_readSubareaParams(char* tok[], int ntoks);
int     subcatch_readLanduseParams(char* tok[], int ntoks);
int     subcatch_readInitBuildup(char* tok[], int ntoks);

void    subcatch_validate(int subcatch);
void    subcatch_initState(int subcatch);
void    subcatch_setOldState(int subcatch);

double  subcatch_getFracPerv(int subcatch);
double  subcatch_getStorage(int subcatch);
double  subcatch_getDepth(int subcatch);

void    subcatch_getRunon(int subcatch);
void    subcatch_addRunonFlow(int subcatch, double flow);
double  subcatch_getRunoff(int subcatch, double tStep);

double  subcatch_getWtdOutflow(int subcatch, double wt);
void    subcatch_getResults(int subcatch, double wt, float x[]);

//-----------------------------------------------------------------------------
//  Surface Pollutant Buildup/Washoff Methods
//-----------------------------------------------------------------------------
void    surfqual_initState(int subcatch);
void    surfqual_getWashoff(int subcatch, double runoff, double tStep);
void    surfqual_getBuildup(int subcatch, double tStep);
void    surfqual_sweepBuildup(int subcatch, DateTime aDate);
double  surfqual_getWtdWashoff(int subcatch, int pollut, double wt);

//-----------------------------------------------------------------------------
//   Conveyance System Node Methods
//-----------------------------------------------------------------------------
int     node_readParams(int node, int type, int subIndex, char* tok[], int ntoks);
void    node_validate(int node);

void    node_initState(int node);
void    node_initFlows(int node, double tStep);
void    node_setOldHydState(int node);
void    node_setOldQualState(int node);
void    node_setOutletDepth(int node, double yNorm, double yCrit, double z);

double  node_getSurfArea(int node, double depth);
double  node_getDepth(int node, double volume);
double  node_getVolume(int node, double depth);
double  node_getPondedArea(int node, double depth);

double  node_getOutflow(int node, int link);
double  node_getLosses(int node, double tStep);
double  node_getMaxOutflow(int node, double q, double tStep);
double  node_getSystemOutflow(int node, int *isFlooded);
void    node_getResults(int node, double wt, float x[]);

//-----------------------------------------------------------------------------
//   Conveyance System Inflow Methods
//-----------------------------------------------------------------------------
int     inflow_readExtInflow(char* tok[], int ntoks);
int     inflow_readDwfInflow(char* tok[], int ntoks);
int     inflow_readDwfPattern(char* tok[], int ntoks);
int     inflow_setExtInflow(int j, int param, int type, int tSeries,
        int basePat, double cf, double baseline, double sf);
						
void    inflow_initDwfInflow(TDwfInflow* inflow);
void    inflow_initDwfPattern(int pattern);

double  inflow_getExtInflow(TExtInflow* inflow, DateTime aDate);
double  inflow_getDwfInflow(TDwfInflow* inflow, int m, int d, int h);

void    inflow_deleteExtInflows(int node);
void    inflow_deleteDwfInflows(int node);

//-----------------------------------------------------------------------------
//   Routing Interface File Methods
//-----------------------------------------------------------------------------
int     iface_readFileParams(char* tok[], int ntoks);
void    iface_openRoutingFiles(void);
void    iface_closeRoutingFiles(void);
int     iface_getNumIfaceNodes(DateTime aDate);
int     iface_getIfaceNode(int index);
double  iface_getIfaceFlow(int index);
double  iface_getIfaceQual(int index, int pollut);
void    iface_saveOutletResults(DateTime reportDate, FILE* file);

//-----------------------------------------------------------------------------
//   Hot Start File Methods
//-----------------------------------------------------------------------------
int     hotstart_open(void);
void    hotstart_close(void);

//-----------------------------------------------------------------------------
//   Conveyance System Link Methods
//-----------------------------------------------------------------------------
int     link_readParams(int link, int type, int subIndex, char* tok[], int ntoks);
int     link_readXsectParams(char* tok[], int ntoks);
int     link_readLossParams(char* tok[], int ntoks);

void    link_validate(int link);
void    link_initState(int link);
void    link_setOldHydState(int link);
void    link_setOldQualState(int link);

void    link_setTargetSetting(int j);
void    link_setSetting(int j, double tstep);
int     link_setFlapGate(int link, int n1, int n2, double q);

double  link_getInflow(int link);
void    link_setOutfallDepth(int link);
double  link_getLength(int link);
double  link_getYcrit(int link, double q);
double  link_getYnorm(int link, double q);
double  link_getVelocity(int link, double q, double y);
double  link_getFroude(int link, double v, double y);
double  link_getPower(int link);
double  link_getLossRate(int link, int routeModel, double q, double tstep);
char    link_getFullState(double a1, double a2, double aFull);

void    link_getResults(int link, double wt, float x[]);

//-----------------------------------------------------------------------------
//   Link Cross-Section Methods
//-----------------------------------------------------------------------------
int     xsect_isOpen(int type);
int     xsect_setParams(TXsect *xsect, int type, double p[], double ucf);
void    xsect_setIrregXsectParams(TXsect *xsect);
void    xsect_setCustomXsectParams(TXsect *xsect);
void    xsect_setStreetXsectParams(TXsect *xsect);
double  xsect_getAmax(TXsect* xsect);

double  xsect_getSofA(TXsect* xsect, double area);
double  xsect_getYofA(TXsect* xsect, double area);
double  xsect_getRofA(TXsect* xsect, double area);
double  xsect_getAofS(TXsect* xsect, double sFactor);
double  xsect_getdSdA(TXsect* xsect, double area);
double  xsect_getAofY(TXsect* xsect, double y);
double  xsect_getRofY(TXsect* xsect, double y);
double  xsect_getWofY(TXsect* xsect, double y);
double  xsect_getYcrit(TXsect* xsect, double q);

//-----------------------------------------------------------------------------
//   Culvert/Roadway Methods
//-----------------------------------------------------------------------------
double  culvert_getInflow(int link, double q, double h);
double  roadway_getInflow(int link, double dir, double hcrest, double h1,
        double h2);

//-----------------------------------------------------------------------------
//   Force Main Methods
//-----------------------------------------------------------------------------
double  forcemain_getEquivN(int j, int k);
double  forcemain_getRoughFactor(int j, double lengthFactor);
double  forcemain_getFricSlope(int j, double v, double hrad);

//-----------------------------------------------------------------------------
//   Cross-Section Transect Methods
//-----------------------------------------------------------------------------
int     transect_create(int n);
void    transect_delete(void);
int     transect_readParams(int* count, char* tok[], int ntoks);
void    transect_validate(int j);
void    transect_createStreetTransect(TStreet* street);

//-----------------------------------------------------------------------------
//   Street Cross-Section Methods
//-----------------------------------------------------------------------------
int     street_create(int nStreets);
void    street_delete();
int     street_readParams(char* tok[], int ntoks);
double  street_getExtentFilled(int link);

//-----------------------------------------------------------------------------
//   Custom Shape Cross-Section Methods
//-----------------------------------------------------------------------------
int     shape_validate(TShape *shape, TTable *curve);

//-----------------------------------------------------------------------------
//   Control Rule Methods
//-----------------------------------------------------------------------------
int     controls_create(int n);
void    controls_delete(void);
void    controls_init(void);
void    controls_addToCount(char* s);
int     controls_addVariable(char* tok[], int ntoks);
int     controls_addExpression(char* tok[], int ntoks);
int     controls_addRuleClause(int rule, int keyword, char* Tok[], int nTokens);
int     controls_evaluate(DateTime currentTime, DateTime elapsedTime, 
        double tStep);

//-----------------------------------------------------------------------------
//   Table & Time Series Methods
//-----------------------------------------------------------------------------
int     table_readCurve(char* tok[], int ntoks);
int     table_readTimeseries(char* tok[], int ntoks);

int     table_addEntry(TTable* table, double x, double y);
int     table_getFirstEntry(TTable* table, double* x, double* y);
int     table_getNextEntry(TTable* table, double* x, double* y);
void    table_deleteEntries(TTable* table);

void    table_init(TTable* table);
int     table_validate(TTable* table);

double  table_lookup(TTable* table, double x);
double  table_lookupEx(TTable* table, double x);
double  table_intervalLookup(TTable* table, double x);
double  table_inverseLookup(TTable* table, double y);

double  table_getSlope(TTable *table, double x);
double  table_getMaxY(TTable *table, double x);
double  table_getStorageVolume(TTable* table, double x);
double  table_getStorageDepth(TTable* table, double v);

void    table_tseriesInit(TTable *table);
double  table_tseriesLookup(TTable* table, double t, char extend);

//-----------------------------------------------------------------------------
//   Utility Methods
//-----------------------------------------------------------------------------
double   UCF(int quantity);                   // units conversion factor
int      getInt(char *s, int *y);             // get integer from string
int      getFloat(char *s, float *y);         // get float from string
int      getDouble(char *s, double *y);       // get double from string
char*    getTempFileName(char *s);            // get temporary file name
int      findmatch(char *s, char *keyword[]); // search for matching keyword
int      match(char *str, char *substr);      // true if substr matches part of str
int      strcomp(const char *s1, const char *s2); // case insensitive string compare
size_t   sstrncpy(char *dest, const char *src,
         size_t n);                           // safe string copy
size_t   sstrcat(char* dest, const char* src,
         size_t destsize);                    // safe string concatenation 
void     writecon(const char *s);             // writes string to console
DateTime getDateTime(double elapsedMsec);     // convert elapsed time to date
void     getElapsedTime(DateTime aDate,       // convert elapsed date
         int* days, int* hrs, int* mins);
char*    addAbsolutePath(char *fname);        // add full path to a file name

#endif //FUNCS_H
