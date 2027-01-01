//-----------------------------------------------------------------------------
//   swmm5.c
//
//   Project:  EPA SWMM5
//   Version:  5.2
//   Date:     11/01/21  (Build 5.2.0)
//   Author:   L. Rossman
//
//   This is the main module of the computational engine for Version 5 of
//   the U.S. Environmental Protection Agency's Storm Water Management Model
//   (SWMM). It contains functions that control the flow of computations.
//
//   This engine should be compiled into a shared object library whose API
//   functions are listed in swmm5.h.
//
//   Update History
//   ==============
//   Build 5.1.008:
//   - Support added for the MinGW compiler.
//   - Reporting of project options moved to swmm_start. 
//   - Hot start file now read before routing system opened.
//   - Final routing step adjusted so that total duration not exceeded.
//   Build 5.1.011:
//   - Made sure that MS exception handling only used with MS C compiler.
//   - Added name of module handling an exception to error report.
//   - Elapsed simulation time now saved to new global variable ElaspedTime.
//   - Added swmm_getError() function that retrieves error code and message.
//   - Changed WarningCode to Warnings (# warnings issued).
//   - Added swmm_getWarnings() function to retrieve value of Warnings.
//   - Fixed error code returned on swmm_xxx functions.
//   Build 5.1.012:
//   - #include <direct.h> only used when compiled for Windows.
//   Build 5.1.013:
//   - Support added for saving average results within a reporting period.
//   - SWMM engine now always compiled to a shared object library.
//   Build 5.1.015:
//   - Fixes bug in summary statistics when Report Start date > Start Date.
//   Build 5.2.0:
//   - Added additional API functions.
//   - Set max. number of open files to 8192.
//   - Changed getElapsedTime function to use report start as base date/time.
//   - Prevented possible infinite loop if swmm_step() called when ErrorCode > 0.
//   - Prevented early exit from swmm_end() when ErrorCode > 0.
//   - Support added for relative file names.
//-----------------------------------------------------------------------------
#define _CRT_SECURE_NO_DEPRECATE

// --- define WINDOWS
#undef WINDOWS
#ifdef _WIN32
  #define WINDOWS
#endif
#ifdef __WIN32__
  #define WINDOWS
#endif

// --- define EXH (MS Windows exception handling)
#undef EXH         // indicates if exception handling included
#ifdef WINDOWS
  #ifdef _MSC_VER
  #define EXH
  #endif
#endif

// --- include Windows & exception handling headers
#ifdef WINDOWS
  #include <windows.h>
  #include <direct.h>
  #include <errno.h>
#else
  #include <unistd.h>
#endif
#ifdef EXH
  #include <excpt.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <float.h>

//-----------------------------------------------------------------------------
//  SWMM's header files
//
//  Note: the directives listed below are also contained in headers.h which
//        is included at the start of most of SWMM's other code modules.
//-----------------------------------------------------------------------------
#include "macros.h"                    // macros used throughout SWMM
#include "objects.h"                   // definitions of SWMM's data objects
#define  EXTERN                        // defined as 'extern' in headers.h
#include "globals.h"                   // declaration of all global variables
#include "funcs.h"                     // declaration of all global functions
#include "error.h"                     // error message codes
#include "text.h"                      // listing of all text strings 

#include "swmm5.h"                     // declaration of SWMM's API functions

#define  MAX_EXCEPTIONS 100            // max. number of exceptions handled

//-----------------------------------------------------------------------------
//  Unit conversion factors
//-----------------------------------------------------------------------------
const double Ucf[10][2] = 
      {//  US      SI
      {43200.0,   1097280.0 },         // RAINFALL (in/hr, mm/hr --> ft/sec)
      {12.0,      304.8     },         // RAINDEPTH (in, mm --> ft)
      {1036800.0, 26334720.0},         // EVAPRATE (in/day, mm/day --> ft/sec)
      {1.0,       0.3048    },         // LENGTH (ft, m --> ft)
      {2.2956e-5, 0.92903e-5},         // LANDAREA (ac, ha --> ft2)
      {1.0,       0.02832   },         // VOLUME (ft3, m3 --> ft3)
      {1.0,       1.608     },         // WINDSPEED (mph, km/hr --> mph)
      {1.0,       1.8       },         // TEMPERATURE (deg F, deg C --> deg F)
      {2.203e-6,  1.0e-6    },         // MASS (lb, kg --> mg)
      {43560.0,   3048.0    }          // GWFLOW (cfs/ac, cms/ha --> ft/sec)
      };
const double Qcf[6] =                  // Flow Conversion Factors:
    {1.0,     448.831, 0.64632,        // cfs, gpm, mgd --> cfs
     0.02832, 28.317,  2.4466 };       // cms, lps, mld --> cfs

//-----------------------------------------------------------------------------
//  Shared variables
//-----------------------------------------------------------------------------
static int    IsOpenFlag;           // TRUE if a project has been opened
static int    IsStartedFlag;        // TRUE if a simulation has been started
static int    SaveResultsFlag;      // TRUE if output to be saved to binary file
static int    ExceptionCount;       // number of exceptions handled
static int    DoRunoff;             // TRUE if runoff is computed
static int    DoRouting;            // TRUE if flow routing is computed
static double RoutingDuration;      // duration of a set of routing steps (msecs)
static int    CoupledSubstep = FALSE; // TRUE if swmm_step advances dt2D as sub-steps (swmm_substep=1) //TRITON

// --- sub-step observation (TRITON): the volume that went through each tracked link over
//     the current swmm_step (swmm_substep=1 only) and the per-sub-step capture callback.
//     Configuration and per-step sums, none of it snapshot state: the host sets it after
//     every swmm_open and the sums restart at the top of every swmm_step.
typedef struct                                                            //TRITON
{
    int     n;                 // tracked links registered (0: none) //TRITON
    int*    idx;               // their SWMM link indexes //TRITON
    double* vol;               // per link: volume over the swmm_step so far (model flow unit * sec) //TRITON
    double* last;              // per link: volume over the last sub-step (model flow unit * sec) //TRITON
    swmm_SubstepCallback callback;   // per-sub-step capture callback, NULL when unset //TRITON
    void*   user;              // handed back to the callback //TRITON
} TSubObserver;
static TSubObserver SubObs;                                               //TRITON
static double LengtheningOverride = -1.0;                                 //TRITON: swmm_setLengtheningStep, applied by swmm_open between reading and validating the input

//-----------------------------------------------------------------------------
//  External API functions (prototyped in swmm5.h)
//-----------------------------------------------------------------------------
//  swmm_run
//  swmm_open
//  swmm_start
//  swmm_step
//  swmm_end
//  swmm_report
//  swmm_close
//  swmm_getMassBalErr
//  swmm_getVersion
//  swmm_getError
//  swmm_getWarnings
//  swmm_getCount
//  swmm_getIDname
//  swmm_getIndex
//  swmm_getStartNode
//  swmm_getEndNode
//  swmm_getValue
//  swmm_setValue
//  swmm_getSavedValue
//  swmm_writeLine
//  swmm_decodeDate

//-----------------------------------------------------------------------------
//  Local functions
//-----------------------------------------------------------------------------
static void   execRouting(double *exchange_q, double *swmm_newDepth, const double dt2D); //TRITON
static void   execRoutingStep(double *exchange_q, double *swmm_newDepth, const double step); //TRITON
static void   execRoutingSubsteps(double *exchange_q, double *swmm_newDepth, const double dt2D); //TRITON
static void   resetTrackedLinks(void); //TRITON
static void   observeSubstep(double clock0); //TRITON
static void   saveResults(void);
static double getGageValue(int index, int property);
static double getSubcatchValue(int index, int property);
static double getNodeValue(int index, int property);
static double getLinkValue(int index, int property);
static double getSavedDate(int period);
static double getSavedSubcatchValue(int index, int property, int period);
static double getSavedNodeValue(int index, int property, int period);
static double getSavedLinkValue(int index, int property, int period);
static double getSystemValue(int property);
static double getMaxRouteStep();
static void   setNodeLatFlow(int index, double value);
static void   setOutfallStage(int index, double value);
static void   setLinkSetting(int index, double value);
static void   setRoutingStep(double value);
static void   getAbsolutePath(const char* fname, char* absPath, size_t size);

// Exception filtering function
#ifdef EXH
static int  xfilter(int xc, char* module, double elapsedTime, long step);
#endif

//=============================================================================
int DLLEXPORT  swmm_run(const char *f1, const char *f2, const char *f3) //TRITON
{
	return 0;
}
/*int DLLEXPORT  swmm_run(const char *f1, const char *f2, const char *f3)
//
//  Input:   f1 = name of input file
//           f2 = name of report file
//           f3 = name of binary output file
//  Output:  returns error code
//  Purpose: runs a SWMM simulation.
//
{
    long newHour, oldHour = 0;
    long theDay, theHour;
    double elapsedTime = 0.0;

    // --- initialize flags
    IsOpenFlag = FALSE;
    IsStartedFlag = FALSE;
    SaveResultsFlag = TRUE;

    // --- open the files & read input data
    ErrorCode = 0;
    writecon("\n o  Retrieving project data");
    swmm_open(f1, f2, f3);

    // --- run the simulation if input data OK
    if ( !ErrorCode )
    {
        // --- initialize values
        swmm_start(TRUE);

        // --- execute each time step until elapsed time is re-set to 0
        if ( !ErrorCode )
        {
            writecon("\n o  Simulating day: 0     hour:  0");
            do
            {
                swmm_step(&elapsedTime);
                newHour = (long)(elapsedTime * 24.0);
                if ( newHour > oldHour )
                {
                    theDay = (long)elapsedTime;
                    theHour = (long)((elapsedTime - floor(elapsedTime)) * 24.0);
                    writecon("\b\b\b\b\b\b\b\b\b\b\b\b\b\b");
                    snprintf(Msg, MAXMSG, "%-5ld hour: %-2ld", theDay, theHour);
                    writecon(Msg);
                    oldHour = newHour;
                }
            } while ( elapsedTime > 0.0 && !ErrorCode );
            writecon("\b\b\b\b\b\b\b\b\b\b\b\b\b\b"
                     "\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b\b");
            writecon("Simulation complete           ");
        }

        // --- clean up
        swmm_end();
    }

    // --- report results
    if ( !ErrorCode && Fout.mode == SCRATCH_FILE )
    {
        writecon("\n o  Writing output report");
        swmm_report();
    }

    // --- close the system
    swmm_close();
    return ErrorCode;
}*/

//=============================================================================

int DLLEXPORT swmm_open(const char *f1, const char *f2, const char *f3)
//
//  Input:   f1 = name of input file
//           f2 = name of report file
//           f3 = name of binary output file
//  Output:  returns error code
//  Purpose: opens a SWMM project.
//
{
// --- to be safe, reset the state of the floating point unit
#ifdef WINDOWS
    _fpreset();
    _setmaxstdio(8192);
#endif

#ifdef EXH
    // --- begin exception handling here
    __try
#endif
    {
        // --- initialize error & warning codes
        datetime_setDateFormat(M_D_Y);
        ErrorCode = 0;
        ErrorMsg[0] = '\0';
        Warnings = 0;
        IsOpenFlag = FALSE;
        IsStartedFlag = FALSE;
        ExceptionCount = 0;

        // --- open a SWMM project
        strcpy(InpDir, "");
        project_open(f1, f2, f3);
        getAbsolutePath(f1, InpDir, sizeof(InpDir));
        if ( ErrorCode ) return ErrorCode;
        IsOpenFlag = TRUE;
        report_writeLogo();

        // --- retrieve project data from input file
        project_readInput();
        if ( !ErrorCode && LengtheningOverride >= 0.0 )                   //TRITON
            LengtheningStep = LengtheningOverride;                        //TRITON
        if ( ErrorCode ) return ErrorCode;

        // --- write project title to report file & validate data
        report_writeTitle();
        project_validate();
    }

#ifdef EXH
    // --- end of try loop; handle exception here
    __except(xfilter(GetExceptionCode(), "swmm_open", 0.0, 0))
    {
        ErrorCode = ERR_SYSTEM;
    }
#endif
    return ErrorCode;
}

//=============================================================================

int DLLEXPORT swmm_start(int saveResults)
//
//  Input:   saveResults = TRUE if simulation results saved to binary file 
//  Output:  returns an error code
//  Purpose: starts a SWMM simulation.
//
{
    // --- check that a project is open & no run started
    if ( ErrorCode ) return ErrorCode;
    if ( !IsOpenFlag )
        return (ErrorCode = ERR_API_NOT_OPEN);
    if ( IsStartedFlag )
        return (ErrorCode = ERR_API_NOT_ENDED);

    // --- write input summary & project options to report file if requested
    if (!RptFlags.disabled)
    {
        if (RptFlags.input)
            inputrpt_writeInput();
        report_writeOptions();
    }

    // --- save saveResults flag to global variable
    SaveResultsFlag = saveResults;
    ExceptionCount = 0;

#ifdef EXH
    // --- begin exception handling loop here
    __try
#endif
    {
        // --- initialize elapsed time in decimal days
        ElapsedTime = 0.0;
        RoutingDuration = TotalDuration;

        // --- initialize runoff, routing & reporting time (in milliseconds)
        NewRunoffTime = 0.0;
        NewRoutingTime = 0.0;
        ReportTime = 1000 * (double)ReportStep;
        TotalStepCount = 0;
        ReportStepCount = 0;
        NonConvergeCount = 0;
        IsStartedFlag = TRUE;

        // --- initialize global continuity errors
        RunoffError = 0.0;
        GwaterError = 0.0;
        FlowError = 0.0;
        QualError = 0.0;

        // --- open rainfall processor (creates/opens a rainfall
        //     interface file and generates any RDII flows)
        if ( !IgnoreRainfall ) rain_open();
        if ( ErrorCode ) return ErrorCode;

        // --- initialize state of each major system component
        project_init();
		  
		  Nobjects[SUBCATCH]=0; //TRITON
        //it is imposed to 0 to replace the SWMM's runoff computation by the TRITON model 

		  // --- see if runoff & routing needs to be computed
        if ( Nobjects[SUBCATCH] > 0 ) DoRunoff = TRUE;
        else DoRunoff = FALSE;
        if ( Nobjects[NODE] > 0 && !IgnoreRouting ) DoRouting = TRUE;
        else DoRouting = FALSE;

        // --- open binary output file
        output_open();

        // --- open runoff processor
        if ( DoRunoff ) runoff_open();

        // --- open & read hot start file if present
        if ( !hotstart_open() ) return ErrorCode;

        // --- open routing processor
        if ( DoRouting ) routing_open();

        // --- open mass balance and statistics processors
        massbal_open();
        stats_open();

        // --- write heading for control actions listing 
	    if (!RptFlags.disabled && RptFlags.controls)
                report_writeControlActionsHeading();
    }

#ifdef EXH
    // --- end of try loop; handle exception here
    __except(xfilter(GetExceptionCode(), "swmm_start", 0.0, 0))
    {
        ErrorCode = ERR_SYSTEM;
    }
#endif
    return ErrorCode;
}
//=============================================================================

int DLLEXPORT swmm_step(double *elapsedTime, double *exchange_q, double *swmm_newDepth, const double dt2D) //TRITON
//
//  Input:   elapsedTime = current elapsed time in decimal days
//  Output:  updated value of elapsedTime,
//           returns error code
//  Purpose: advances the simulation by one routing time step.
//
{
    int substepped = FALSE;            // TRUE once the sub-step loop has saved its results //TRITON
    // --- check that simulation can proceed
    *elapsedTime = 0.0; dynwave_resetStepDiagnostics(); resetTrackedLinks(); //TRITON: capture reads "no solve" until dynwave_execute runs; tracked-link volumes restart (same line: no cited line moves)
    if ( ErrorCode ) 
        return ErrorCode;
    if ( !IsOpenFlag )
        return (ErrorCode = ERR_API_NOT_OPEN);
    if ( !IsStartedFlag )
        return (ErrorCode = ERR_API_NOT_STARTED);

#ifdef EXH
    // --- begin exception handling loop here
    __try
#endif
    {
        // --- if routing time has not exceeded total duration
        if ( NewRoutingTime < RoutingDuration )
        {
            // --- route flow & WQ through drainage system
            //     (runoff will be calculated as needed)
            //     (NewRoutingTime is updated)
				//
            if ( CoupledSubstep && DoRouting )                          //TRITON
            {
                execRoutingSubsteps(exchange_q, swmm_newDepth, dt2D);   //TRITON
                substepped = TRUE;                                      //TRITON
            }
            else execRouting(exchange_q, swmm_newDepth, dt2D); //TRITON
        }

        // --- if saving results to the binary file (the sub-step loop has
        //     already saved after each sub-step)
        if ( SaveResultsFlag && !substepped )
            saveResults();

        // --- update elapsed time (days)
        if ( NewRoutingTime < RoutingDuration )
            ElapsedTime = NewRoutingTime / MSECperDAY;

        // --- otherwise end the simulation
        else ElapsedTime = 0.0;
        *elapsedTime = ElapsedTime;
    }

#ifdef EXH
    // --- end of try loop; handle exception here
    __except(xfilter(GetExceptionCode(), "swmm_step", ElapsedTime, TotalStepCount))
    {
        ErrorCode = ERR_SYSTEM;
    }
#endif
    return ErrorCode;
}

//=============================================================================

int  DLLEXPORT swmm_stride(int strideStep, double *elapsedTime)
//
//  Input:   strideStep = number of seconds to advance the simulation
//           elapsedTime = current elapsed time in decimal days
//  Output:  updated value of elapsedTime,
//           returns error code
//  Purpose: advances the simulation by a fixed number of seconds.
{
    double realRouteStep = RouteStep;
	 double *trash1, *trash2; //TRITON

    // --- check that simulation can proceed
    *elapsedTime = 0.0;
    if (ErrorCode)
        return ErrorCode;
    if (!IsOpenFlag)
        return (ErrorCode = ERR_API_NOT_OPEN);
    if (!IsStartedFlag)
        return (ErrorCode = ERR_API_NOT_STARTED);

    // --- modify total duration to be strideStep seconds after current time
    RoutingDuration = NewRoutingTime + 1000.0 * strideStep;
    RoutingDuration = MIN(TotalDuration, RoutingDuration);

    // --- modify routing step to not exceed stride time step
    if (strideStep < RouteStep) RouteStep = strideStep;

    // --- step through simulation until next stride step is reached
    do
    {
        swmm_step(elapsedTime,trash1,trash2,0.0); //TRITON. Just to make it compile
    } while (*elapsedTime > 0.0 && !ErrorCode);

    // --- restore original routing step and routing duration
    RouteStep = realRouteStep;
    RoutingDuration = TotalDuration;

    // --- restore actual elapsed time (days)
    if (NewRoutingTime < TotalDuration)
    {
        ElapsedTime = NewRoutingTime / MSECperDAY;
    }
    else ElapsedTime = 0.0;
    *elapsedTime = ElapsedTime;
    return ErrorCode;
}

//=============================================================================

void execRouting(double *exchange_q, double *swmm_newDepth, const double dt2D) //TRITON 
//
//  Input:   none
//  Output:  none
//  Purpose: routes flow & WQ through drainage system over a single time step.
//
{
    double   routingStep;              // routing time step (sec)

#ifdef EXH
    // --- begin exception handling loop here
    __try
#endif
    {
        // --- determine when next routing time occurs
        TotalStepCount++;
        if ( !DoRouting ) routingStep = MIN(WetStep, ReportStep);
        else routingStep = routing_getRoutingStep(RouteModel, RouteStep);
        if ( routingStep <= 0.0 )
        {
            ErrorCode = ERR_TIMESTEP;
            return;
        }
        execRoutingStep(exchange_q, swmm_newDepth, dt2D); //TRITON: the step is TRITON's, not the limit just computed
    }

#ifdef EXH
    // --- end of try loop; handle exception here
    __except(xfilter(GetExceptionCode(), "execRouting",
                     ElapsedTime, TotalStepCount))
    {
        ErrorCode = ERR_SYSTEM;
        return;
    }
#endif
}

//=============================================================================

void execRoutingStep(double *exchange_q, double *swmm_newDepth, const double step) //TRITON
//
//  Input:   step = routing step to take (sec), given, never computed here
//  Output:  none
//  Purpose: routes flow & WQ through the drainage system over `step`: clamps
//           it to the routing duration, catches runoff up, runs the routing.
//
{
    double   nextRoutingTime;          // updated elapsed routing time (msec)
    double   routingStep = step;       // routing time step (sec)

    nextRoutingTime = NewRoutingTime + 1000.0 * routingStep;

    // --- adjust routing step so that total duration not exceeded
    if ( nextRoutingTime > RoutingDuration )
    {
        routingStep = (RoutingDuration - NewRoutingTime) / 1000.0;
        routingStep = MAX(routingStep, 1. / 1000.0);
        nextRoutingTime = RoutingDuration;
    }

    // --- compute runoff until next routing time reached or exceeded
    if ( DoRunoff ) while ( NewRunoffTime < nextRoutingTime)
    {
        runoff_execute();
        if ( ErrorCode ) return;
    }

    // --- if no runoff analysis, update climate state (for evaporation)
    else climate_setState(getDateTime(NewRoutingTime));

    // --- the exchange this routing step is solved with, for the node trace
    dynwave_setTraceExchange(exchange_q);                                //TRITON

    // --- route flows & pollutants through drainage system
    //     (while updating NewRoutingTime)
    if ( DoRouting )
        routing_execute(RouteModel, routingStep, exchange_q, swmm_newDepth); //TRITON
    else
        NewRoutingTime = nextRoutingTime;
}

//=============================================================================

void execRoutingSubsteps(double *exchange_q, double *swmm_newDepth, const double dt2D) //TRITON
//
//  Input:   dt2D = the TRITON step (sec)
//  Output:  none
//  Purpose: swmm_substep=1. Advances SWMM's routing clock by dt2D as n routing
//           sub-steps, n = ceil(dt2D / s), s being the step limit computed once
//           here (routing_getRoutingStep). Sub-steps are dt2D / n, the last one
//           landing the clock exactly on the TRITON step's end. Every sub-step
//           receives the same exchange_q, so SWMM books q * dt2D in total. The
//           step-limiting element is credited once per sub-step. Written fresh:
//           swmm_stride is not used.
//
{
    double   target;                   // routing clock at the end of the TRITON step (msec)
    double   s;                        // step limit (sec)
    double   step;                     // this sub-step (sec)
    int      n, k;

    target = MIN(NewRoutingTime + 1000.0 * dt2D, RoutingDuration);
    s = routing_getRoutingStep(RouteModel, RouteStep);
    if ( s <= 0.0 )
    {
        ErrorCode = ERR_TIMESTEP;
        return;
    }
    n = (int)ceil(dt2D / s);
    if ( n < 1 ) n = 1;
    dynwave_creditCriticalElement(n - 1);

    for ( k = 0; k < n && NewRoutingTime < target; k++ )
    {
        double clock0 = NewRoutingTime;                                 //TRITON
        TotalStepCount++;
        if ( k == n - 1 ) step = (target - NewRoutingTime) / 1000.0;
        else              step = dt2D / n;
        execRoutingStep(exchange_q, swmm_newDepth, step);
        if ( ErrorCode ) return;
        if ( SubObs.n > 0 || SubObs.callback ) observeSubstep(clock0);  //TRITON
        if ( SaveResultsFlag ) saveResults();
    }
}

//=============================================================================

void resetTrackedLinks(void) //TRITON
//
//  Input:   none
//  Output:  none
//  Purpose: restarts the tracked-link volumes at the top of a swmm_step.
//
{
    int k;
    for ( k = 0; k < SubObs.n; k++ ) SubObs.vol[k] = 0.0;
}

//=============================================================================

void observeSubstep(double clock0) //TRITON
//
//  Input:   clock0 = routing clock before the sub-step (msec)
//  Output:  none
//  Purpose: after one sub-step: adds each tracked link's flow times the sub-step
//           actually routed to the step's volume (the integrand removeOutflows books,
//           at the sub-step's end-of-step flow, signed as swmm_getValue(swmm_LINK_FLOW)
//           signs it), and hands the capture callback the sub-step's record when the
//           sub-step ran the solve.
//
{
    int    k, trials, nonConv, nSurcharged, nPondClamped;
    double p3Pos, p3Neg;
    double dt = (NewRoutingTime - clock0) / 1000.0;

    for ( k = 0; k < SubObs.n; k++ )
    {
        SubObs.last[k] = Link[SubObs.idx[k]].newFlow * UCF(FLOW) *
                         (double)Link[SubObs.idx[k]].direction * dt;
        SubObs.vol[k] += SubObs.last[k];
    }
    if ( SubObs.callback &&
         dynwave_takeSubstepRecord(&trials, &nonConv, &p3Pos, &p3Neg,
                                   &nSurcharged, &nPondClamped) )
        SubObs.callback(SubObs.user, NewRoutingTime / 1000.0, dt, trials, nonConv,
                        p3Pos, p3Neg, nSurcharged, nPondClamped,
                        SubObs.last, SubObs.n);
}

//=============================================================================

int DLLEXPORT swmm_setTrackedLinks(const int *linkIndex, int n) //TRITON
//
//  Input:   linkIndex = SWMM indexes of the links to track; n = their count
//  Output:  returns 0, 1 (no project open or an index out of range), 2 (NULL list
//           with n > 0) or 3 (out of memory); nothing is tracked after a nonzero return
//  Purpose: registers the links whose flow volume swmm_getTrackedLinkVolumes reports
//           (swmm_substep=1). Called by the host after every swmm_open, before any
//           step, replay or snapshot restore. Replaces any earlier list.
//
{
    int k;

    FREE(SubObs.idx);
    FREE(SubObs.vol);
    FREE(SubObs.last);
    SubObs.n = 0;
    if ( n <= 0 ) return 0;
    if ( !IsOpenFlag ) return 1;
    if ( linkIndex == NULL ) return 2;
    for ( k = 0; k < n; k++ )
        if ( linkIndex[k] < 0 || linkIndex[k] >= Nobjects[LINK] ) return 1;
    SubObs.idx = (int *) calloc(n, sizeof(int));
    SubObs.vol = (double *) calloc(n, sizeof(double));
    SubObs.last = (double *) calloc(n, sizeof(double));
    if ( SubObs.idx == NULL || SubObs.vol == NULL || SubObs.last == NULL )
    {
        FREE(SubObs.idx);
        FREE(SubObs.vol);
        FREE(SubObs.last);
        return 3;
    }
    for ( k = 0; k < n; k++ ) SubObs.idx[k] = linkIndex[k];
    SubObs.n = n;
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_getTrackedLinkVolumes(double *volume, int n) //TRITON
//
//  Input:   volume = caller buffer of n values; n = the registered link count
//  Output:  returns 0, or 2 if the buffer is NULL or n is not the registered count
//  Purpose: the volume that went through each tracked link over the swmm_step that
//           just returned (sum of flow times sub-step over its sub-steps), in the
//           model's flow unit times seconds, signed as swmm_getValue(swmm_LINK_FLOW).
//           All zero for a step that routed nothing.
//
{
    int k;
    if ( volume == NULL || n != SubObs.n ) return 2;
    for ( k = 0; k < n; k++ ) volume[k] = SubObs.vol[k];
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_setSubstepCapture(int on) //TRITON
//
//  Input:   on = 1 to capture every sub-step (swmm_diag_substeps)
//  Output:  returns 0
//  Purpose: switches the per-sub-step capture. Called by the host after every
//           swmm_open, before any step, replay or snapshot restore. Configuration.
//
{
    dynwave_setSubstepCapture(on);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_setSubstepCallback(swmm_SubstepCallback callback, void *user) //TRITON
//
//  Input:   callback = function called after each sub-step that ran the solve
//           (NULL unsets it); user = handed back to it
//  Output:  returns 0
//  Purpose: registers the per-sub-step capture's consumer. Configuration.
//
{
    SubObs.callback = callback;
    SubObs.user = user;
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_getSubstepNodeP3(double *out, int capacity) //TRITON
//
//  Input:   out = caller buffer; capacity = its length
//  Output:  the count of non-outfall nodes written (3 values each), or -1
//  Purpose: the per-node, per-branch path-3 sums of the swmm_step that just
//           returned; see dynwave_getSubstepNodeP3.
//
{
    return dynwave_getSubstepNodeP3(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_setNodeVolumeCapture(int on) //TRITON
//
//  Input:   on = 1 to capture the per-node volume terms (swmm_diag_node_volume)
//  Output:  returns 0
//  Purpose: switches the per-node volume capture. Called by the host after every
//           swmm_open, before any step, replay or snapshot restore. Configuration.
//
{
    dynwave_setNodeVolumeCapture(on);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_getNodeVolumeStep(double *out, int capacity) //TRITON
//
//  Input:   out = caller buffer; capacity = its length (>= 5 per node)
//  Output:  the count of non-outfall nodes written (5 values each), or -1
//  Purpose: the five per-node volumes (ft3) of the swmm_step that just returned;
//           see dynwave_getNodeVolumeStep.
//
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNodeVolumeStep(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_getNodeVolumeBranches(int *out, int capacity) //TRITON
//
//  Input:   out = caller buffer; capacity = its length (>= 3 per node)
//  Output:  the count of non-outfall nodes written (3 values each), or -1
//  Purpose: the per-node normal, surcharged and flooded step counts of the
//           swmm_step that just returned; see dynwave_getNodeVolumeBranches.
//
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNodeVolumeBranches(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_getNodeVolumeTerms(double *out, int capacity) //TRITON
//
//  Input:   out = caller buffer; capacity = its length (>= 6 per node)
//  Output:  the count of non-outfall nodes written (6 values each), or -1
//  Purpose: the six further per-node DNV2 terms (ft3) of the swmm_step that
//           just returned; see dynwave_getNodeVolumeTerms.
//
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNodeVolumeTerms(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_getNodeVolumeAgreement(double *maxFt3, int *nOver,
                                          int capacity) //TRITON
//
//  Input:   maxFt3, nOver = caller buffers; capacity = their length (>= 1 per node)
//  Output:  the count of non-outfall nodes written, or -1
//  Purpose: the two ponded agreement columns of the swmm_step that just
//           returned; see dynwave_getNodeVolumeAgreement.
//
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNodeVolumeAgreement(maxFt3, nOver, capacity);
}

//=============================================================================

int DLLEXPORT swmm_setConduitAttribution(int on) //TRITON
//
//  Input:   on = 1 to capture the per-conduit attribution
//           (swmm_diag_conduit_attribution)
//  Output:  returns 0, or nonzero if memory ran out or no model is open
//  Purpose: switches the per-conduit attribution capture. Called by the host
//           after every swmm_open, before any step. Configuration.
//
{
    if ( !IsOpenFlag ) return 1;
    return dynwave_setConduitAttribution(on);
}

//=============================================================================

int DLLEXPORT swmm_getConduitCount(void) //TRITON
{
    if ( !IsOpenFlag ) return -1;
    return dynwave_getConduitCount();
}

//=============================================================================

int DLLEXPORT swmm_getConduitLinks(int *out, int capacity) //TRITON
{
    if ( !IsOpenFlag ) return -1;
    return dynwave_getConduitLinks(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_getConduitSnapshot(double *out, int capacity) //TRITON
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getConduitSnapshot(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_getConduitAttribution(double *out, int capacity) //TRITON
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getConduitAttribution(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_getConduitSteps(void) //TRITON
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getConduitSteps();
}

//=============================================================================

int DLLEXPORT swmm_setNodeTrace(const int *nodeIndex, int n) //TRITON
//
//  Input:   nodeIndex = SWMM node indices to trace (non-outfall, no repeats);
//           n = their count, 0 for no trace
//  Output:  returns 0, 1 for a bad list, or an API error code
//  Purpose: configures the per-node trace (swmm_diag_node_trace). Called by the
//           host after every swmm_open, before any step. Configuration.
//
{
    if ( !IsOpenFlag ) return ERR_API_NOT_OPEN;
    return dynwave_setNodeTrace(nodeIndex, n);
}

//=============================================================================

int DLLEXPORT swmm_getNodeTraceSteps(void) //TRITON
//
//  Input:   none
//  Output:  the routing steps recorded by the swmm_step that just returned
//           (0 if routing did not run), or -1 with no trace configured
//
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNodeTraceSteps();
}

//=============================================================================

int DLLEXPORT swmm_getNodeTrace(double *out, int capacity) //TRITON
//
//  Input:   out = caller buffer; capacity = its length in doubles, at least
//           steps * (SWMM_NODE_TRACE_HEADER_VALUES + n * SWMM_NODE_TRACE_NODE_VALUES)
//  Output:  the routing steps written, or -1 (nothing written)
//  Purpose: the per-routing-step node trace of the swmm_step that just
//           returned; see dynwave_getNodeTrace.
//
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNodeTrace(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_setCoupledSubstep(int on) //TRITON
//
//  Input:   on = 1 to advance each swmm_step as routing sub-steps, 0 for the
//           single forced step
//  Output:  returns 0
//  Purpose: swmm_substep. Called by the host after every swmm_open, before any
//           step, replay or snapshot restore. Configuration, not snapshot state.
//
{
    CoupledSubstep = on ? TRUE : FALSE;
    dynwave_setSubstepDiagnostics(CoupledSubstep);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_setSurfaceFloodBooking(int on) //TRITON
//
//  Input:   on = 1 to book the exchange at a coupled node by its direction
//  Output:  returns 0
//  Purpose: swmm_book_surface_flood. Called by the host after every swmm_open,
//           before any step, replay or snapshot restore. Configuration, not
//           snapshot state; the flag lives in routing.c, where it is read.
//
{
    return routing_setSurfaceFloodBooking(on);
}

//=============================================================================

int DLLEXPORT swmm_setStockPonding(int on) //TRITON
//
//  Input:   on = 1 for stock SWMM's ponding rule, 0 for the fork's forced canPond
//  Output:  returns 0
//  Purpose: swmm_stock_ponding. Called by the host after every swmm_open, before
//           any step, replay or snapshot restore. Configuration, not snapshot
//           state; the flag lives in dynwave.c, where it is read.
//
{
    dynwave_setStockPonding(on);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_setNodeAreaMean(int on) //TRITON
//
//  Input:   on = 1 for the averaged-area rule in setNodeDepth, 0 for today's rule
//  Output:  returns 0
//  Purpose: swmm_node_area_mean. Called by the host after every swmm_open, before
//           any step, replay or snapshot restore. Configuration, not snapshot
//           state; the flag lives in dynwave.c, where it is read.
//
{
    dynwave_setNodeAreaMean(on);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_setNodeVolumeParts(int parts) //TRITON
//
//  Input:   parts = SWMM_NODE_STORE_* bits, 0 for today's node update
//  Output:  returns 0, or the refusal code swmm5.h lists
//  Purpose: switches the parts of the volume-exact node update and counts the
//           water then in the pipes and shafts as initial storage. With parts 0
//           nothing is touched. Configuration; its state is in the snapshot.
//
{
    int rc;

    if ( !IsOpenFlag || !IsStartedFlag || NewRoutingTime > 0.0 ) return 5;
    if ( parts == 0 && !dynwave_getNodeStoreParts() ) return 0;
    rc = dynwave_setNodeVolumeExact(parts);
    if ( rc == 0 )
    {
        // --- the initial storage totals were taken at swmm_start
        massbal_close();
        massbal_open();
    }
    return rc;
}

//=============================================================================

int DLLEXPORT swmm_setNodeVolumeExact(int on) //TRITON
//
//  Input:   on = 1 for swmm_node_volume_exact=1
//  Output:  returns 0, or the refusal code swmm5.h lists
//
{
    return swmm_setNodeVolumeParts(on ? (SWMM_NODE_STORE_CHARGE |
        SWMM_NODE_STORE_SLOT | SWMM_NODE_STORE_SHAFT | SWMM_NODE_STORE_CARRY) : 0);
}

//=============================================================================

int DLLEXPORT swmm_setSlotFullAreaFlow(int on) //TRITON
//
//  Input:   on = 1 for swmm_slot_full_area_flow=1
//  Output:  returns 0, 1 if the surcharge method is not SLOT, 5 if not started
//  Purpose: the momentum equation uses at most the full pipe area.
//
{
    if ( !IsOpenFlag || !IsStartedFlag ) return on ? 5 : 0;
    if ( on && SurchargeMethod != SLOT ) return 1;
    dwflow_setFullAreaFlow(on);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_setTestSlotWidth(double ratio) //TRITON
//
//  Input:   ratio = constant slot width / max. pipe width above the crown cutoff,
//           0 for the run's own width (Sjoberg, or the narrow one of the slot part)
//  Output:  returns 0, 1 if the ratio lies outside [0, 1), 5 if not started or a
//           step was already taken
//  Purpose: test drivers only; no cfg key sets it. Set before the node volume
//           parts, whose start state reads the slot area.
//
{
    if ( !IsOpenFlag || !IsStartedFlag || NewRoutingTime > 0.0 ) return 5;
    if ( !(ratio >= 0.0 && ratio < 1.0) ) return 1;
    dwflow_setTestSlotWidth(ratio);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_getNodeCarry(double *out, int capacity) //TRITON
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNodeCarry(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_setConduitMomentum(int on) //TRITON
{
    if ( !IsOpenFlag || !IsStartedFlag ) return on ? 5 : 0;
    return dynwave_setConduitMomentum(on);
}

//=============================================================================

int DLLEXPORT swmm_getConduitMomentum(double *out, int capacity) //TRITON
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getConduitMomentum(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_getConduitMomentumLinks(int *out, int capacity) //TRITON
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getConduitMomentumLinks(out, capacity);
}

//=============================================================================

int DLLEXPORT swmm_setExchangeEndOfStep(int on) //TRITON
//
//  Input:   on = 1 for swmm_exchange_end_of_step=1 (DR-6's booking in routeFlow)
//  Output:  returns 0
//  Purpose: swmm_exchange_end_of_step. Called by the host after every swmm_open,
//           before any step. Configuration, not snapshot state; the flag lives
//           in routing.c, where routeFlow reads it.
//
{
    routing_setExchangeEndOfStep(on);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_getNodeCouplingCoeffs(double *areaM2, double *reactionM2s,
                                         int capacity) //TRITON
//
//  Input:   areaM2 = buffer receiving A (m2) of each coupling node, by slot
//           reactionM2s = buffer receiving S (m2/s) of each coupling node, by slot
//           capacity = entries available in each buffer
//  Output:  returns the number of coupling nodes written, or -1 (no project
//           open, NULL buffer, negative capacity, or capacity too small)
//  Purpose: DR-7. Hands the host A and S of each coupling junction after its
//           step, in the way swmm_step writes new depths: same slots, SI units.
//           Before the first step A is MinSurfArea and S is 0.
//
{
    if ( !IsOpenFlag ) return -1;
    if ( areaM2 == NULL || reactionM2s == NULL || capacity < 0 ) return -1;
    return dynwave_exportCouplingCoeffs(areaM2, reactionM2s, capacity);
}

//=============================================================================

int DLLEXPORT swmm_setTestSwitches(int pondedConsistent, int storeDropBooked,
                                   int minSurfAreaOff, int relaxConverged) //TRITON
//
//  Input:   the four swmm_test_* switches (0 or 1)
//  Output:  returns 0, or an API error code
//  Purpose: M4 test switches. Called by the host after every swmm_open, before
//           any step, replay or snapshot restore. Configuration, not snapshot
//           state; the flags live in dynwave.c, where they are read.
//
{
    if ( !IsOpenFlag ) return ERR_API_NOT_OPEN;
    dynwave_setTestSwitches(pondedConsistent, storeDropBooked, minSurfAreaOff,
                            relaxConverged);
    return 0;
}

int DLLEXPORT swmm_setRepairSwitches(int pondedRelaxed, int pondedImplicit,
                                     int crownAreaOff) //TRITON
//
//  Input:   swmm_test_ponded_relaxed (0 or 1), swmm_test_ponded_implicit (0, 1
//           or 2) and swmm_test_crown_area_off (0 or 1)
//  Output:  returns 0, or an API error code
//  Purpose: the ponding and full-pipe repair test switches. Called by the host
//           after every swmm_open, before any step, replay or snapshot restore.
//           Configuration, not snapshot state; the flags live in dynwave.c.
//
{
    if ( !IsOpenFlag ) return ERR_API_NOT_OPEN;
    dynwave_setRepairSwitches(pondedRelaxed, pondedImplicit, crownAreaOff);
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_setNodeEffectiveArea(const int *nodeIndex,
                                        const double *areaM2, int n) //TRITON
//
//  Input:   nodeIndex = SWMM node indices of the coupling nodes (non-outfall);
//           areaM2 = their A_eff = pi d^2 / 4 in m2 from the manhole diameters;
//           n = their count, 0 to clear
//  Output:  returns 0, 1 for a bad list, or an API error code
//  Purpose: hands the engine each coupling node's effective ponded area. Called
//           by the host after every swmm_open, before any step. Configuration.
//
{
    double  *ft2;
    int     k, rc;

    if ( !IsOpenFlag ) return ERR_API_NOT_OPEN;
    if ( n <= 0 ) return dynwave_setNodeEffectiveArea(NULL, NULL, 0);
    if ( nodeIndex == NULL || areaM2 == NULL ) return 1;
    ft2 = (double *) malloc((size_t)n * sizeof(double));
    if ( ft2 == NULL ) return 1;
    for ( k = 0; k < n; k++ ) ft2[k] = areaM2[k] / (0.3048 * 0.3048);
    rc = dynwave_setNodeEffectiveArea(nodeIndex, ft2, n);
    free(ft2);
    return rc;
}

//=============================================================================

int DLLEXPORT swmm_setLengtheningStep(double seconds) //TRITON
//
//  Input:   seconds = LENGTHENING_STEP to use in place of the input file's, or
//           a negative value to use the input file's again
//  Output:  returns 0
//  Purpose: lets the standalone runner's lengthening report open a project at a
//           chosen LENGTHENING_STEP. Called BEFORE swmm_open; swmm_open applies
//           it between reading the input and validating it, where conduit
//           lengths are modified. Configuration, not snapshot state.
//
{
    LengtheningOverride = seconds;
    return 0;
}

//=============================================================================

int DLLEXPORT swmm_getSubstepDiagnostics(int *nSub, int *nNonConvSub, double *clockSec) //TRITON
//
//  Input:   pointers receiving the outputs (all required)
//  Output:  nSub        = sub-steps of the last swmm_step that ran the solve
//           nNonConvSub = those that ended with a non-outfall node not converged
//           clockSec    = SWMM's routing clock at the end of the step (sec)
//           returns 0, 1 if no project is started (outputs zero), 2 on NULL
//  Purpose: the sub-step part of the DSP2 capture record.
//
{
    if ( nSub == NULL || nNonConvSub == NULL || clockSec == NULL ) return 2;
    *nSub = 0; *nNonConvSub = 0; *clockSec = 0.0;
    if ( !IsOpenFlag || !IsStartedFlag ) return 1;
    dynwave_getSubstepCounts(nSub, nNonConvSub);
    *clockSec = NewRoutingTime / 1000.0;
    return 0;
}

//=============================================================================

void saveResults()
//
//  Input:   none
//  Output:  none
//  Purpose: saves current results to binary output file.
{

    //if (NewRoutingTime >= ReportTime)
    if (fabs(NewRoutingTime - ReportTime)<1e-8 || NewRoutingTime >= ReportTime) //TRITON (change due to machine accuracy problems)
    {
        // --- if user requested that average results be saved:
        if (RptFlags.averages)
        {
            // --- include latest results in current averages
            //     if current time equals the reporting time
            if (NewRoutingTime == ReportTime) output_updateAvgResults();

            // --- save current average results to binary file
            //     (which will re-set averages to 0)
            output_saveResults(ReportTime);

            // --- if current time exceeds reporting period then
            //     start computing averages for next period
            if (NewRoutingTime > ReportTime) output_updateAvgResults();
        }

        // --- otherwise save interpolated point results
        else output_saveResults(ReportTime);

        // --- advance to next reporting period
        ReportTime = ReportTime + 1000 * (double)ReportStep;
    }

    // --- not a reporting period so update average results if applicable
    else if (RptFlags.averages) output_updateAvgResults();

}


//=============================================================================

int DLLEXPORT swmm_end(void)
//
//  Input:   none
//  Output:  none
//  Purpose: ends a SWMM simulation.
//
{
    // --- check that project opened and run started
    if ( !IsOpenFlag )
        return (ErrorCode = ERR_API_NOT_OPEN);

    if ( IsStartedFlag )
    {
        // --- write ending records to binary output file
        if ( Fout.file ) output_end();

        // --- report mass balance results and system statistics
        if ( !ErrorCode && RptFlags.disabled == 0 )
        {
            massbal_report();
            stats_report();
        }

        // --- close all computing systems
        stats_close();
        massbal_close();
        if ( !IgnoreRainfall ) rain_close();
        if ( DoRunoff ) runoff_close();
        if ( DoRouting ) routing_close(RouteModel);
        hotstart_close();
        IsStartedFlag = FALSE;
    }
    return ErrorCode;
}

//=============================================================================

int DLLEXPORT swmm_report(const char *f1) //TRITON
//
//  Input:   none
//  Output:  returns an error code
//  Purpose: writes simulation results to the report file.
//
{
    if ( !ErrorCode )
        report_writeReport(f1); //TRITON
    return ErrorCode;
}

//=============================================================================

void  DLLEXPORT swmm_writeLine(const char *line)
//
//  Input:   line = a character string
//  Output:  returns an error code
//  Purpose: writes a line of text to the report file.
//
{
    if (IsOpenFlag)
        report_writeLine(line);
}

//=============================================================================

int DLLEXPORT swmm_close()
//
//  Input:   none
//  Output:  returns an error code
//  Purpose: closes a SWMM project.
//
{
    if ( Fout.file ) output_close();
    if ( IsOpenFlag ) project_close();
    report_writeSysTime();
    if ( Finp.file != NULL )
        fclose(Finp.file);
    if ( Frpt.file != NULL )
        fclose(Frpt.file);
    if ( Fout.file != NULL )
    {
        fclose(Fout.file);
        if ( Fout.mode == SCRATCH_FILE ) remove(Fout.name);
    }
    IsOpenFlag = FALSE;
    FREE(SubObs.idx);                                                     //TRITON
    FREE(SubObs.vol);                                                     //TRITON
    FREE(SubObs.last);                                                    //TRITON
    SubObs.n = 0;                                                         //TRITON
    SubObs.callback = NULL;                                               //TRITON
    SubObs.user = NULL;                                                   //TRITON
    IsStartedFlag = FALSE;
    return 0;
}

//=============================================================================

int  DLLEXPORT swmm_getMassBalErr(float *runoffErr, float *flowErr,
                                  float *qualErr)
//
//  Input:   none
//  Output:  runoffErr = runoff mass balance error (percent)
//           flowErr   = flow routing mass balance error (percent)
//           qualErr   = quality routing mass balance error (percent)
//           returns an error code
//  Purpose: reports a simulation's mass balance errors.
//
{
    *runoffErr = 0.0;
    *flowErr   = 0.0;
    *qualErr   = 0.0;

    if ( IsOpenFlag && !IsStartedFlag)
    {
        *runoffErr = (float)RunoffError;
        *flowErr   = (float)FlowError;
        *qualErr   = (float)QualError;
    }
    return 0;
}

//=============================================================================

int  DLLEXPORT swmm_getVersion()
//
//  Input:   none
//  Output:  returns SWMM engine version number
//  Purpose: retrieves version number of current SWMM engine which
//           uses a format of xyzzz where x = major version number,
//           y = minor version number, and zzz = build number.
//
//  NOTE: Each New Release should be updated in consts.h
{
    return VERSION;
}

//=============================================================================

int DLLEXPORT swmm_getWarnings()
//
//  Input:  none
//  Output: returns number of warning messages issued.
//  Purpose: retrieves number of warning messages issued during an analysis.
{
    return Warnings;
}

//=============================================================================

int  DLLEXPORT swmm_getError(char *errMsg, int msgLen)
//
//  Input:   errMsg = character array to hold error message text
//           msgLen = maximum size of errMsg
//  Output:  returns error message code number and text of error message.
//  Purpose: retrieves the code number and text of the error condition that
//           caused SWMM to abort its analysis.
{
    // --- copy text of last error message into errMsg
    if (ErrorCode > 0 && strlen(ErrorMsg) == 0)
        error_getMsg(ErrorCode, ErrorMsg);
    sstrncpy(errMsg, ErrorMsg, msgLen);

    // --- remove leading line feed from errMsg
    if ( msgLen > 0 && errMsg[0] == '\n' ) errMsg[0] = ' ';
    return ErrorCode;
}

//=============================================================================

int  DLLEXPORT swmm_getCount(int objType)
//
//  Input:   objType = a type of SWMM object
//  Output:  returns the number of objects;
//  Purpose: retrieves the number of objects of a specific type.
{
    if (!IsOpenFlag)
        return 0;
    if (objType < swmm_GAGE || objType > swmm_LINK)
        return 0;
    return Nobjects[objType];
}

//=============================================================================

void  DLLEXPORT swmm_getName(int objType, int index, char *name, int size)
//
//  Input:   objType = a type of SWMM object
//           index = the object's index in the array of objects
//           name = a character array
//           size = size of the name array
//  Output:  name = the object's ID name;
//  Purpose: retrieves the ID name of an object.
{
    char *idName = NULL;

    name[0] = '\0';
    if (!IsOpenFlag)
        return;
    if (objType < swmm_GAGE || objType > swmm_LINK)
        return;
    if (index < 0 || index >= Nobjects[objType])
        return;
    switch (objType)
    {
        case GAGE:     idName = Gage[index].ID;     break;
        case SUBCATCH: idName = Subcatch[index].ID; break;
        case NODE:     idName = Node[index].ID;     break;
        case LINK:     idName = Link[index].ID;     break;
    }
    if (idName)
        sstrncpy(name, idName, size);
}

//=============================================================================

int  DLLEXPORT swmm_getIndex(int objType, const char *name)
//
//  Input:   objType = a type of SWMM object
//           name = the object's ID name
//  Output:  returns the object's position in the array of like objects;
//  Purpose: retrieves the index of a named object.
{
    if (!IsOpenFlag)
        return -1;
    if (objType < swmm_GAGE || objType > swmm_LINK)
        return -1;
    return project_findObject(objType, name);
}

//=============================================================================

double  DLLEXPORT swmm_getValue(int property, int index)
//
//  Input:   property = an object's property code
//           index = the object's index in the array of like objects
//           
//  Output:  returns the property's current value
//  Purpose: retrieves the value of an object's property.
{
    if (!IsOpenFlag)
        return 0;
    if (property < 100)
        return getSystemValue(property);
    if (property < 200)
        return getGageValue(property, index);
    if (property < 300)
        return getSubcatchValue(property, index);
    if (property < 400)
        return getNodeValue(property, index);
    if (property < 500)
        return getLinkValue(property, index);
    return 0;
}

//=============================================================================

void  DLLEXPORT swmm_setValue(int property, int index, double value)
//
//  Input:   property = an object's property code
//           index = the object's index in the array of like objects
//           value = the property's new value
//  Output:  none
//  Purpose: sets the value of an object's property.
{
    if (!IsOpenFlag)
        return;
    switch (property)
    {
    case swmm_GAGE_RAINFALL:
        if (index < 0 || index >= Nobjects[GAGE])
            return;
        if (value >= 0.0)
            Gage[index].apiRainfall = value;
        return;
    case swmm_SUBCATCH_RPTFLAG:
        if (!IsStartedFlag && index >= 0 && index < Nobjects[SUBCATCH])
            Subcatch[index].rptFlag = (value > 0.0);
        return;            
    case swmm_NODE_LATFLOW:
        setNodeLatFlow(index, value);
        return;
    case swmm_NODE_HEAD:
        setOutfallStage(index, value);
        return;
    case swmm_NODE_RPTFLAG:
        if (!IsStartedFlag && index >= 0 && index < Nobjects[NODE])
            Node[index].rptFlag = (value > 0.0);
        return;            
    case swmm_LINK_SETTING:
        setLinkSetting(index, value);
        return;
    case swmm_LINK_RPTFLAG:
        if (!IsStartedFlag && index >= 0 && index < Nobjects[LINK])
            Link[index].rptFlag = (value > 0.0);
        return;            
    case swmm_ROUTESTEP:
        setRoutingStep(value);
        return;
    case swmm_REPORTSTEP:
        if (!IsStartedFlag && value > 0)
            ReportStep = (int)value;                
        return;
    case swmm_NOREPORT:
        if (!IsStartedFlag)
            RptFlags.disabled = (value > 0.0);
        return;
    }
}

//=============================================================================

double  DLLEXPORT swmm_getSavedValue(int property, int index, int period)
//
//  Input:   property = an object's property code
//           index = the object's index in the array of like objects
//           period = a reporting time period (starting from 1) 
//  Output:  returns the property's saved value 
//  Purpose: retrieves an object's computed value at a specific reporting time period.
{
    if (!IsOpenFlag)
        return 0;
    if (IsStartedFlag)
        return 0;
    if (period < 1 || period > Nperiods)
        return 0;
    if (property == swmm_CURRENTDATE)
        return getSavedDate(period);
    if (property >= 200 && property < 300)
        return getSavedSubcatchValue(property, index, period);
    if (property < 400)
        return getSavedNodeValue(property, index, period);
    if (property < 500)
        return getSavedLinkValue(property, index, period);
    return 0;
}

//=============================================================================

void  DLLEXPORT swmm_decodeDate(double date, int *year, int *month, int *day,
      int *hour, int *minute, int *second, int *dayOfWeek)
//
//  Input:  date = an encoded date in decimal days
//  Output: date's year, month of year, day of month, time of day (hour,
//           minute, second), and day of weeek
//  Purpose: retrieves the calendar date and clock time of an encoded date.
{
    datetime_decodeDate(date, year, month, day);
    datetime_decodeTime(date, hour, minute, second);
    *dayOfWeek = datetime_dayOfWeek(date);
}

//=============================================================================
//   Coupling-diagnostics getters (TRITON)
//
//   Read-only views of the dynamic wave solution left by the swmm_step that
//   just returned. They write only the caller's variables. All SWMM-native
//   units (volumes in ft3). Call them after swmm_step and before the next one.
//   A step in which dynamic wave routing did not run (steady-state skip, or a
//   step past the routing duration) reads as 0 trials, 0 non-converged nodes
//   and zero path-3 volume.
//
//   "Non-outfall ordinal" k = the position of a node among the non-outfall
//   nodes in SWMM node-index order (the numbering of a sidecar that lists the
//   non-outfall node names in node-index order). To list those names: loop
//   i over swmm_getCount(swmm_NODE), skip nodes whose
//   swmm_getValue(swmm_NODE_TYPE, i) == swmm_OUTFALL, and take swmm_getName.
//=============================================================================

int DLLEXPORT swmm_getStepDiagnostics(int *trials, int *nNonConverged,
              double *p3Pos, double *p3Neg, double *linkVolume) //TRITON
//
//  Input:   pointers receiving the outputs (all required)
//  Output:  trials        = trials used by the last dynwave_execute
//           nNonConverged = non-outfall nodes left non-converged after the
//                           last trial
//           p3Pos, p3Neg  = domain sums (ft3) of the signed path-3 volume:
//                           the sum of its positive terms and the sum of its
//                           negative terms (p3Neg <= 0), summed serially in
//                           node-index order
//           linkVolume    = sum of Link[].newVolume over all links (ft3)
//           returns 0 on success, 1 if no dynamic wave solution is open
//           (outputs zero), 2 if an argument is NULL
//  Purpose: step diagnostics for coupling-diagnostics capture T1a.
//  path-3 volume of a non-outfall node = newVolume - (oldVolume + dV), the
//  volume SWMM adds or removes at the node beyond what its inflow minus
//  outflow gave it (dV), at the last trial of the step.
{
    if ( trials == NULL || nNonConverged == NULL || p3Pos == NULL ||
         p3Neg == NULL || linkVolume == NULL ) return 2;
    if ( !IsOpenFlag || !IsStartedFlag )
    {
        *trials = 0; *nNonConverged = 0;
        *p3Pos = 0.0; *p3Neg = 0.0; *linkVolume = 0.0;
        return 1;
    }
    return dynwave_getStepDiagnostics(trials, nNonConverged, p3Pos, p3Neg,
                                      linkVolume);
}

//=============================================================================

int DLLEXPORT swmm_getNonOutfallNodeCount(void) //TRITON
//
//  Input:   none
//  Output:  returns the number of non-outfall nodes, 0 if no project is open
//  Purpose: the length of the buffer swmm_getNodeStepDiagnostics fills.
{
    if ( !IsOpenFlag ) return 0;
    return dynwave_getNonOutfallNodeCount();
}

//=============================================================================

int DLLEXPORT swmm_getNodeStepDiagnostics(double *path3, int capacity) //TRITON
//
//  Input:   path3 = caller buffer; capacity = its length (>= the count above)
//  Output:  path3[k] = signed path-3 volume (ft3) of non-outfall ordinal k at
//           the last trial of the step; returns the count written, or -1
//           (nothing written) if no dynamic wave solution is open, path3 is
//           NULL or capacity is too small
//  Purpose: per-node capture T1b and T1c.
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNodeStepDiagnostics(path3, capacity);
}

//=============================================================================

int DLLEXPORT swmm_getNonConvergedNodes(int *ordinals, int capacity) //TRITON
//
//  Input:   ordinals = caller buffer; capacity = its length
//  Output:  ordinals[0..n-1] = non-outfall ordinals of the nodes left
//           non-converged after the last trial, ascending; returns n, or -1
//           (nothing written) if no dynamic wave solution is open, ordinals
//           is NULL or capacity is too small. n equals nNonConverged of
//           swmm_getStepDiagnostics, so a buffer of that length always fits.
//  Purpose: which nodes failed to converge, for capture T1a.
{
    if ( !IsOpenFlag || !IsStartedFlag ) return -1;
    return dynwave_getNonConvergedNodes(ordinals, capacity);
}

//=============================================================================
//   Object property getters and setters
//=============================================================================

double getGageValue(int property, int index)
//
//  Input:   property = a rain gage property code
//           index = the index of a rain gage
//  Output:  returns current property value
//  Purpose: retrieves current value of a rain gage property.
{
    if (index < 0 || index >= Nobjects[GAGE])
        return 0;
    if (property == swmm_GAGE_RAINFALL)
        return Gage[index].reportRainfall;
    return 0;
}

//=============================================================================

double getSubcatchValue(int property, int index)
//
//  Input:   property = a subcatchment property code
//           index = the index of a subcatchment
//  Output:  returns current property value
//  Purpose: retrieves current value of a subcatchment's property.
{
    TSubcatch* subcatch;
    if (index < 0 || index >= Nobjects[SUBCATCH])
        return 0;
    subcatch = &Subcatch[index];
    switch (property)
    {
        case swmm_SUBCATCH_AREA:
          return subcatch->area * UCF(LANDAREA);
        case swmm_SUBCATCH_RAINGAGE:
          return subcatch->gage;
        case swmm_SUBCATCH_RAINFALL:
            if ( subcatch->gage >= 0 )
                return Gage[subcatch->gage].reportRainfall;
            else
                return 0.0;
        case swmm_SUBCATCH_EVAP:
          return subcatch->evapLoss * UCF(EVAPRATE);
        case swmm_SUBCATCH_INFIL:
          return subcatch->infilLoss * UCF(RAINFALL);
        case swmm_SUBCATCH_RUNOFF:
          return subcatch->newRunoff * UCF(FLOW);
        case swmm_SUBCATCH_RPTFLAG:
          return (subcatch->rptFlag > 0);
        default:
          return 0;
    }
}

//=============================================================================

double getNodeValue(int property, int index)
//
//  Input:   property = a node property code
//           index = the index of a node
//  Output:  returns current property value
//  Purpose: retrieves current value of a node's property.
{
    TNode* node;
    if (index < 0 || index >= Nobjects[NODE])
        return 0;
    node = &Node[index];
    switch (property)
    {
        case swmm_NODE_TYPE:
          return node->type;
        case swmm_NODE_ELEV:
          return node->invertElev * UCF(LENGTH);
        case swmm_NODE_MAXDEPTH:
          return node->fullDepth * UCF(LENGTH);
        case swmm_NODE_DEPTH:
          return node->newDepth * UCF(LENGTH);
        case swmm_NODE_HEAD:
          return (node->newDepth + node->invertElev) * UCF(LENGTH); 
        case swmm_NODE_VOLUME:
          return node->newVolume * UCF(VOLUME);
        case swmm_NODE_LATFLOW:
          return node->newLatFlow * UCF(FLOW);
        case swmm_NODE_INFLOW:
          return node->inflow * UCF(FLOW);
        case swmm_NODE_OVERFLOW:
          return node->overflow * UCF(FLOW);
        case swmm_NODE_RPTFLAG:
          return (node->rptFlag > 0);
        default:
          return 0;
    }
}

//=============================================================================

double getLinkValue(int property, int index)
//
//  Input:   property = a link property code
//           index = the index of a link
//  Output:  returns current property value
//  Purpose: retrieves current value of a link's property.
{
    TLink* link;
    if (index < 0 || index >= Nobjects[LINK])
        return 0;
    link = &Link[index];
    switch (property)
    {
        case swmm_LINK_TYPE:
          return link->type;
        case swmm_LINK_NODE1:
          return link->node1;
        case swmm_LINK_NODE2:
          return link->node2;
        case swmm_LINK_LENGTH:
          if (link->type == CONDUIT)
              return Conduit[link->subIndex].length * UCF(LENGTH);
          else
              return 0;
        case swmm_LINK_SLOPE:
          if (link->type == CONDUIT)
              return Conduit[link->subIndex].slope;
          else
              return 0;
          break;
        case swmm_LINK_FULLDEPTH:
          return link->xsect.yFull * UCF(LENGTH);
        case swmm_LINK_FULLFLOW:
          return link->qFull * UCF(FLOW);
        case swmm_LINK_FLOW:
          return link->newFlow * UCF(FLOW) * (double)link->direction;
        case swmm_LINK_VELOCITY:
          return link_getVelocity(index, fabs(link->newFlow), link->newDepth)
              * UCF(LENGTH);
        case swmm_LINK_DEPTH:
          return link->newDepth * UCF(LENGTH);
        case swmm_LINK_TOPWIDTH:
          if (link->type == CONDUIT)
              return xsect_getWofY(&link->xsect, link->newDepth) * UCF(LENGTH);
          else
              return 0;
        case swmm_LINK_SETTING:
          return link->setting;
        case swmm_LINK_TIMEOPEN:
          if (link->setting > 0.0)
              return (getDateTime(NewRoutingTime) - link->timeLastSet) * 24.;
          else
              return 0;
        case swmm_LINK_TIMECLOSED:
          if (link->setting == 0.0)
              return (getDateTime(NewRoutingTime) - link->timeLastSet) * 24.;
          else
              return 0;
        case swmm_LINK_RPTFLAG:
          return (link->rptFlag > 0);

        case swmm_LINK_MODLENGTH:                                         //TRITON
          if (link->type == CONDUIT)
              return Conduit[link->subIndex].modLength * UCF(LENGTH);
          else
              return 0;
        default:
          return 0;
    }
}

//=============================================================================

double getSystemValue(int property)
//
//  Input:   property = a system property code
//  Output:  returns current property value
//  Purpose: retrieves current value of a system property.
{
    switch (property)
    {
        case swmm_STARTDATE:
          return StartDateTime;
        case swmm_CURRENTDATE:
          return StartDateTime + ElapsedTime;
        case swmm_ELAPSEDTIME:
          return ElapsedTime;
        case swmm_ROUTESTEP:
          return RouteStep;
        case swmm_MAXROUTESTEP:
          return getMaxRouteStep();
        case swmm_REPORTSTEP:
          return ReportStep;
        case swmm_TOTALSTEPS:
          return Nperiods;
        case swmm_NOREPORT:
          return RptFlags.disabled;
        case swmm_FLOWUNITS:
          return FlowUnits;
        default:
          return 0;
    }
}

//=============================================================================

void  setNodeLatFlow(int index, double value)
//
//  Input:   index = the index of a node
//           value = the node's external inflow value
//  Output:  none
//  Purpose: sets the value of a node's external inflow.
{
    if (index < 0 || index >= Nobjects[NODE])
        return;
    Node[index].apiExtInflow = value / UCF(FLOW);
}

//=============================================================================

void  setOutfallStage(int index, double value)
//
//  Input:   index = the index of an outfall node
//           value = the outfall's fixed stage elevation
//  Output:  none
//  Purpose: sets the value of an outfall node's fixed stage.
{
    TNode* node;
    if (index < 0 || index >= Nobjects[NODE])
        return;
    node = &Node[index];
    if (node->type != OUTFALL)
        return;
    Outfall[node->subIndex].fixedStage = value / UCF(LENGTH);
    Outfall[node->subIndex].type = FIXED_OUTFALL;
}

//=============================================================================

void  setLinkSetting(int index, double value)
//
//  Input:   index = the index of a link
//           value = the link's new setting
//  Output:  node
//  Purpose: sets the value of a link's setting.
{
    TLink* link;
    if (index < 0 || index >= Nobjects[LINK])
        return;
    link = &Link[index];
    if (value < 0.0  || link->type == CONDUIT)
        return;
    if (link->type != PUMP && value > 1.0)
        value = 1.0;
    if (link->targetSetting == value)
        return;
    link->targetSetting = value;
    if (link->targetSetting * link->setting == 0.0)
        link->timeLastSet = StartDateTime + ElapsedTime;
    link_setSetting(index, 0.0);
}

//=============================================================================

double getSavedDate(int period)
//
//  Input:   period = a reporting period (starting at 1)
//  Output:  returns the date/time of the reporting period in decimal days
//  Purpose: retrieves the date/time of a reporting period. 
{
    double days;
    output_readDateTime(period, &days);
    return days;
}

//=============================================================================

double  getSavedSubcatchValue(int property, int index, int period)
//
//  Input:   property = index of a computed property
//           index = index of a subcatchment
//           period = a reporting period (starting at 1)
//  Output:  returns the property's value at the recording period
//  Purpose: retrieves the computed value of a subcatchment property at a
//           specific reporting period.
{
    // --- SubcatchResults array is defined in output.c and contains
    //     computed results in user's units
    extern float* SubcatchResults;

    // --- order in which subcatchment was saved to output results file
    int outIndex = Subcatch[index].rptFlag - 1;
    if (outIndex < 0) return 0;

    output_readSubcatchResults(period, outIndex);
    switch (property)
    {
        case swmm_SUBCATCH_RAINFALL:
          return SubcatchResults[SUBCATCH_RAINFALL];
        case swmm_SUBCATCH_EVAP:
          return SubcatchResults[SUBCATCH_EVAP];
        case swmm_SUBCATCH_INFIL:
          return SubcatchResults[SUBCATCH_INFIL];
        case swmm_SUBCATCH_RUNOFF:
          return SubcatchResults[SUBCATCH_RUNOFF];
        default:
          return 0;
    }
}

//=============================================================================

double  getSavedNodeValue(int property, int index, int period)
//
//  Input:   property = index of a computed property
//           index = index of a node
//           period = a reporting period (starting at 1)
//  Output:  returns the property's value at the recording period
//  Purpose: retrieves the computed value of a node property at a
//           specific reporting period.
{
    // --- NodeResults array is defined in output.c and contains
    //     computed results in user's units
    extern float* NodeResults;

    // --- order in which node was saved to output results file
    int outIndex = Node[index].rptFlag - 1;
    if (outIndex < 0) return 0;

    output_readNodeResults(period, outIndex);
    switch (property)
    {
    case swmm_NODE_DEPTH:
        return NodeResults[NODE_DEPTH];
    case swmm_NODE_HEAD:
        return NodeResults[NODE_HEAD];
    case swmm_NODE_VOLUME:
        return NodeResults[NODE_VOLUME];
    case swmm_NODE_LATFLOW:
        return NodeResults[NODE_LATFLOW];
    case swmm_NODE_INFLOW:
        return NodeResults[NODE_INFLOW];
    case swmm_NODE_OVERFLOW:
        return NodeResults[NODE_OVERFLOW];
    default:
        return 0;
    }
}

//=============================================================================

double  getSavedLinkValue(int property, int index, int period)
//
//  Input:   property = index of a computed property
//           index = index of a link
//           period = a reporting period (starting at 1)
//  Output:  returns the property's value at the recording period
//  Purpose: retrieves the computed value of a link property at a
//           specific reporting period.
{
    double y, w;

    // --- LinkResults array is defined in output.c and contains
    //     computed results in user's units
    extern float* LinkResults;

    // --- order in which link was saved to output results file
    int    outIndex = Link[index].rptFlag - 1;
    if (outIndex < 0) return 0;

    output_readLinkResults(period, outIndex);
    switch (property)
    {
    case swmm_LINK_FLOW:
        return LinkResults[LINK_FLOW];
    case swmm_LINK_DEPTH:
        return LinkResults[LINK_DEPTH];
    case swmm_LINK_VELOCITY:
        return LinkResults[LINK_VELOCITY];
    case swmm_LINK_TOPWIDTH:
        y = LinkResults[LINK_DEPTH] / UCF(LENGTH);
        w = xsect_getWofY(&Link[index].xsect, y);
        return w * UCF(LENGTH);
    case swmm_LINK_SETTING:
        return LinkResults[LINK_CAPACITY];
    default:
        return 0;
    }
}

//=============================================================================

double getMaxRouteStep()
{
    double tmpCourantFactor = CourantFactor;
    double result = RouteStep;

    if (!IsStartedFlag || RouteModel != DW)
        return result;
    CourantFactor = 1.0;
    result = routing_getRoutingStep(RouteModel, MinRouteStep);
    CourantFactor = tmpCourantFactor;
    return result;
}

//=============================================================================

void  setRoutingStep(double value)
//
//  Input:   value = a routing time step (in decimal seconds)
//  Output:  none
//  Purpose: sets the value of the current flow routing time step.
{
    if (value <= 0.0)
        return;
    if (value <= MinRouteStep)
        value = MinRouteStep;
    CourantFactor = 0.0;
    RouteStep = value;
}

//=============================================================================
//   General purpose functions
//=============================================================================

double UCF(int u)
//
//  Input:   u = integer code of quantity being converted
//  Output:  returns a units conversion factor
//  Purpose: computes a conversion factor from SWMM's internal
//           units to user's units
//
{
    if ( u < FLOW ) return Ucf[u][UnitSystem];
    else            return Qcf[FlowUnits];
}

//=============================================================================

size_t sstrncpy(char *dest, const char *src, size_t n)
//
//  Input:   dest = string to be copied to
//           src = string to be copied from
//           n = number of bytes to copy
//  Output:  returns the size of dest
//  Purpose: better version of standard strncpy function
//
{
    int offset = 0;
    if (n > 0)
    {
        while (*(src + offset) != '\0')
        {
            if (offset == n)
                break;
            *(dest + offset) = *(src + offset);
            offset++;
        }
    }
    *(dest + offset) = '\0';
    return strlen(dest);
}

//=============================================================================

size_t sstrcat(char* dest, const char* src, size_t size)
//
//  Input:   dest = string to be appended
//           src = string to append to dest
//           size = allocated size of dest (including nul terminator)
//  Output:  returns new size of dest
//  Purpose: safe version of standard strcat function
//
{
    size_t dest_len, src_len, offset, src_index;

    // obtain initial sizes
    dest_len = strlen(dest);
    src_len = strlen(src);

    // get the end of dest
    offset = dest_len;

    // append src
    src_index = 0;
    while (*(src + src_index) != '\0')
    {
        *(dest + offset) = *(src + src_index);
        offset++;
        src_index++;
        // don't copy more than size - dest_len - 1 characters
        if (offset == size - 1)
            break;
    }
    *(dest + offset) = '\0';
    return strlen(dest);
}

//=============================================================================

int  strcomp(const char *s1, const char *s2)
//
//  Input:   s1 = a character string
//           s2 = a character string
//  Output:  returns 1 if s1 is same as s2, 0 otherwise
//  Purpose: does a case insensitive comparison of two strings.
//
{
    int i;
    for (i = 0; UCHAR(s1[i]) == UCHAR(s2[i]); i++)
    {
        if (!s1[i+1] && !s2[i+1]) return(1);
    }
    return(0);
}

//=============================================================================

char* getTempFileName(char* fname)
//
//  Input:   fname = file name string (with max size of MAXFNAME)
//  Output:  returns pointer to file name
//  Purpose: creates a temporary file name with path prepended to it.
//
{
// For Windows systems:
#ifdef WINDOWS

    char* name = NULL;
    char* dir = NULL;

    // --- set dir to user's choice of a temporary directory
    if (strlen(TempDir) > 0)
    {
        if (_mkdir(TempDir) == 0 || errno == EEXIST)
            dir = TempDir;
    }

    // --- use _tempnam to get a pointer to an unused file name
    name = _tempnam(dir, "swmm");
    if (name == NULL) return NULL;

    // --- copy the file name to fname
    if (strlen(name) <= MAXFNAME) sstrncpy(fname, name, MAXFNAME);
    else fname = NULL;

    // --- free the pointer returned by _tempnam
    free(name);

    // --- return the new contents of fname
    return fname;

// For non-Windows systems:
#else

    // --- use system function mkstemp() to create a temporary file name
    sstrncpy(fname, "swmmXXXXXX", MAXFNAME);
    mkstemp(fname);
    return fname;

#endif
}

//=============================================================================

void getElapsedTime(DateTime aDate, int* days, int* hrs, int* mins)
//
//  Input:   aDate = simulation calendar date + time
//  Output:  days, hrs, mins = elapsed days, hours & minutes for aDate
//  Purpose: finds elapsed simulation time for a given calendar date
//
{
    DateTime x;
    int secs;
    x = aDate - ReportStart;
    if ( x <= 0.0 )
    {
        *days = 0;
        *hrs  = 0;
        *mins = 0;
    }
    else
    {
        *days = (int)x;
        datetime_decodeTime(x, hrs, mins, &secs);
    }
}

//=============================================================================

DateTime getDateTime(double elapsedMsec)
//
//  Input:   elapsedMsec = elapsed milliseconds
//  Output:  returns date/time value
//  Purpose: finds calendar date/time value for elapsed milliseconds of
//           simulation time.
//
{
    return datetime_addSeconds(StartDateTime, (elapsedMsec+1)/1000.0);
}

//=============================================================================

int  isRelativePath(const char* fname)
//
//  Input:   fname = a file name
//  Output:  returns 1 if fname's path is relative or 0 if absolute
//  Purpose: determines if a file name contains a relative or absolute path.
//
{
    if (strchr(fname, ':')) return 0;
    if (fname[0] == '\\') return 0;
    if (fname[0] == '/') return 0;
    return 1;
}

//=============================================================================

void getAbsolutePath(const char* fname, char* absPath, size_t size)
//
//  Input:   fname = a file name
//           absPath = string to hold the absolute path
//           size = max. size of absPath
//  Output:  absPath = string containing absolute path of fname
//                     (including ending path delimiter)
//  Purpose: finds the full path of the directory for file fname
//
{
    char* endOfDir;

    // --- case of empty file anme
    if (fname == NULL || strlen(fname) == 0)
        return;

    // --- if fname has a relative path then retrieve its full path
    if (isRelativePath(fname))
    {
        #ifdef WINDOWS
            GetFullPathName((LPCSTR)fname, (DWORD)size, (LPSTR)absPath, NULL);
        #else
            realpath(fname, absPath);
        #endif
    }

    // --- otherwise copy fname to absPath
    else
    {
        sstrncpy(absPath, fname, strlen(fname));
    }

    // --- trim file name portion of absPath
    #ifdef WINDOWS
        endOfDir = strrchr(absPath, '\\');
    #else
        endOfDir = strrchr(absPath, '/');
    #endif
    if (endOfDir)
    {
        *(endOfDir+1) =  '\0';
    }
}

//=============================================================================

char* addAbsolutePath(char* fname)
//
//  Input:   fname = a file name
//  Output:  returns fname with a full path prepended to it
//  Purpose: adds an absolute path name to a file name.
//  Note:    fname must have been dimensioned to accept MAXFNAME characters.
//
{
    size_t  n;
    char buffer[MAXFNAME];
    if (isRelativePath(fname))
    {
        n = snprintf(buffer, MAXFNAME, "%s%s", InpDir, fname);
        if (n > 0)
            sstrncpy(fname, buffer, MAXFNAME);
    }
    return fname;
}

//=============================================================================

void  writecon(const char *s)
//
//  Input:   s = a character string
//  Output:  none
//  Purpose: writes string of characters to the console.
//
{
    fprintf(stdout,"%s",s);
    fflush(stdout);
}

//=============================================================================

#ifdef EXH
int xfilter(int xc, char* module, double elapsedTime, long step)
//
//  Input:   xc          = exception code
//           module      = name of code module where exception was handled
//           elapsedTime = simulation time when exception occurred (days)
//           step        = step count at time when exception occurred
//  Output:  returns an exception handling code
//  Purpose: exception filtering routine for operating system exceptions
//           under Windows and the Microsoft C compiler.
//
{
    int  rc;                           // result code
    long hour;                         // current hour of simulation
    char msg[40];                      // exception type text
    char xmsg[240];                    // error message text
    switch (xc)
    {
    case EXCEPTION_ACCESS_VIOLATION:
        sprintf(msg, "\n  Access violation ");
        rc = EXCEPTION_EXECUTE_HANDLER;
        break;
    case EXCEPTION_FLT_DENORMAL_OPERAND:
        sprintf(msg, "\n  Illegal floating point operand ");
        rc = EXCEPTION_CONTINUE_EXECUTION;
        break;
    case EXCEPTION_FLT_DIVIDE_BY_ZERO:
        sprintf(msg, "\n  Floating point divide by zero ");
        rc = EXCEPTION_CONTINUE_EXECUTION;
        break;
    case EXCEPTION_FLT_INVALID_OPERATION:
        sprintf(msg, "\n  Illegal floating point operation ");
        rc = EXCEPTION_CONTINUE_EXECUTION;
        break;
    case EXCEPTION_FLT_OVERFLOW:
        sprintf(msg, "\n  Floating point overflow ");
        rc = EXCEPTION_CONTINUE_EXECUTION;
        break;
    case EXCEPTION_FLT_STACK_CHECK:
        sprintf(msg, "\n  Floating point stack violation ");
        rc = EXCEPTION_EXECUTE_HANDLER;
        break;
    case EXCEPTION_FLT_UNDERFLOW:
        sprintf(msg, "\n  Floating point underflow ");
        rc = EXCEPTION_CONTINUE_EXECUTION;
        break;
    case EXCEPTION_INT_DIVIDE_BY_ZERO:
        sprintf(msg, "\n  Integer divide by zero ");
        rc = EXCEPTION_CONTINUE_EXECUTION;
        break;
    case EXCEPTION_INT_OVERFLOW:
        sprintf(msg, "\n  Integer overflow ");
        rc = EXCEPTION_CONTINUE_EXECUTION;
        break;
    default:
        sprintf(msg, "\n  Exception %d ", xc);
        rc = EXCEPTION_EXECUTE_HANDLER;
    }
    hour = (long)(elapsedTime / 1000.0 / 3600.0);
    sprintf(xmsg, "%sin module %s at step %ld, hour %ld",
            msg, module, step, hour);
    if ( rc == EXCEPTION_EXECUTE_HANDLER ||
         ++ExceptionCount >= MAX_EXCEPTIONS )
    {
        strcat(xmsg, " --- execution halted.");
        rc = EXCEPTION_EXECUTE_HANDLER;
    }
    report_writeLine(xmsg);
    return rc;
}
#endif
