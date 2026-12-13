//-----------------------------------------------------------------------------
//   main.c
//
//   Project:  EPA SWMM5
//   Version:  5.2
//   Date:     03/24/2021
//   Author:   L. Rossman

//   Main stub for the command line version of EPA SWMM 5.2
//   to be run with swmm5.dll.

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "swmm5.h"

int  main(int argc, char *argv[])
//
//  Input:   argc = number of command line arguments
//           argv = array of command line arguments
//  Output:  returns error status
//  Purpose: runs the command line version of EPA SWMM 5.2.
//
//  Command line is: runswmm f1  f2  f3
//  where f1 = name of input file, f2 = name of report file, and
//  f3 = name of binary output file if saved (or blank if not saved).
//
//  Lengthening report (TRITON): runswmm --lengthening-report f1 f2 [step]
//  opens the project without running it and prints one line per conduit,
//  CONDUIT <TAB> name <TAB> input length <TAB> modified length (project length
//  unit), with the LENGTHENING_STEP (sec) replaced by [step] when given.
//
{
    char *inputFile;
    char *reportFile;
    char *binaryFile;
    char *arg1;
    char blank[] = "";
    int  version, vMajor, vMinor, vRelease;
    char errMsg[128];
    int  msgLen = 127;
    int  i, nLinks;                                        //TRITON
    char name[128];                                        //TRITON
    time_t start;
    double runTime;
    
    version = swmm_getVersion();
    vMajor = version / 10000;
    vMinor = (version - 10000 * vMajor) / 1000;
    vRelease = (version - 10000 * vMajor - 1000 * vMinor);
    start = time(0);

    // --- check for proper number of command line arguments
    if (argc == 1)
    {
        printf("\nNot Enough Arguments (See Help --help)\n\n");
    }
    else if (argc >= 4 && argc <= 5 && strcmp(argv[1], "--lengthening-report") == 0) //TRITON
    {
        // --- open the project at the requested LENGTHENING_STEP and print each
        //     conduit's length after the lengthening rule has been applied
        if (argc == 5)
        {
            char *end;
            double step = strtod(argv[4], &end);
            if (*end != '\0' || step < 0.0)
            {
                printf("\nLENGTHENING_STEP must be a number of seconds >= 0\n\n");
                return 1;
            }
            swmm_setLengtheningStep(step);
        }
        if (swmm_open(argv[2], argv[3], "") > 0)
        {
            swmm_getError(errMsg, msgLen);
            printf("\n%s\n", errMsg);
            swmm_close();
            return 1;
        }
        nLinks = swmm_getCount(swmm_LINK);
        for (i = 0; i < nLinks; i++)
        {
            if ((int)swmm_getValue(swmm_LINK_TYPE, i) != swmm_CONDUIT) continue;
            swmm_getName(swmm_LINK, i, name, sizeof(name));
            printf("CONDUIT\t%s\t%.17g\t%.17g\n", name,
                swmm_getValue(swmm_LINK_LENGTH, i),
                swmm_getValue(swmm_LINK_MODLENGTH, i));
        }
        swmm_close();
        return 0;
    }
    else if (argc == 2)
    {
        // --- extract first argument
        arg1 = argv[1];

        if (strcmp(arg1, "--help") == 0 || strcmp(arg1, "-h") == 0)
        {
            // Help
            printf("\n\nSTORMWATER MANAGEMENT MODEL (SWMM) HELP\n\n");
            printf("COMMANDS:\n");
            printf("\t--help (-h)       SWMM Help\n");
            printf("\t--version (-v)    Build Version\n");
            printf("\nRUNNING A SIMULATION:\n");
            printf("\t runswmm <input file> <report file> <optional output file>\n");
            printf("\nLENGTHENING REPORT (conduit lengths after lengthening):\n");
            printf("\t runswmm --lengthening-report <input file> <report file> <optional LENGTHENING_STEP in sec>\n\n");
        }
        else if (strcmp(arg1, "--version") == 0 || strcmp(arg1, "-v") == 0)
        {
            // Output version number
            printf("\n%d.%d.%0d\n\n", vMajor, vMinor, vRelease);
        }
        else
        {
            printf("\nUnknown Argument (See Help --help)\n\n");
        }
    }
    else
    {
        // --- extract file names from command line arguments
        inputFile = argv[1];
        reportFile = argv[2];
        if (argc > 3) binaryFile = argv[3];
        else          binaryFile = blank;
        printf("\n... EPA SWMM %d.%d (Build %d.%d.%0d)\n", vMajor, vMinor,
            vMajor, vMinor, vRelease);

        // --- run SWMM
        swmm_run(inputFile, reportFile, binaryFile);

        // Display closing status on console
        runTime = difftime(time(0), start);
        printf("\n\n... EPA SWMM completed in %.2f seconds.", runTime);
        if      ( swmm_getError(errMsg, msgLen) > 0 ) printf(" There are errors.\n");
        else if ( swmm_getWarnings() > 0 ) printf(" There are warnings.\n");
        else printf("\n");
    }

// --- Use the code below if you need to keep the console window visible
/* 
    printf("    Press Enter to continue...");
    getchar();
*/

    return 0;
}