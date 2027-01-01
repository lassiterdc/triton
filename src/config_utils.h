/** @file config_utils.h
 *  @brief Header containing the ConfigUtils class
 *
 *  This contains the subroutines and eventually any
 *  macros, constants, etc. needed for ConfigUtils class
 *
 *  @author Mario Morales Hernandez
 *  @author Sudershan Gangrade
 *  @author Shih-Chieh Kao
 *  @author Michael Kelleher
 *  @author Matthew R. Norman
 *  @author Youngsung Kim
 *  @author Juan Manuel Perez Garcia de Carellan
 *  @author Ganesh Ghimire
 *  @bug No known bugs.
 */


#ifndef CONFIG_UTILS_H
#define CONFIG_UTILS_H

#include "string_utils.h"

namespace ConfigUtils
{
	template<typename T>
	struct arguments	/**< Structure to contain all arguments extracted from configuration (cfg) file. */
	{
		bool
		time_increment_fixed,	/**< Flag to indicate time step size characteristics. True = Constant time step size, False = Variable time step size. */
		time_series_flag,	/**< Flag to allow time series output. True = Output time series, False = Don't output time series. */
		gpu_direct_flag,	/**< Flag to allow GPU-Direct use. True = Use GPU-Direct, False = Don't use GPU-Direct. */
		open_boundaries; /**<Flag to impose open or closed boundaries. By default, open_boundaries=0*/ 

		int
		checkpoint_id,	/**< Use for hot start. If 0 then that means a clean start. Greater than 0 means start from that specific checkpoint. */
		num_sources,	/**< The total number of flow locations in Hygrograph. If there are no flow locations then 0 is allowed. */
		num_runoffs,	/**< The total number of Runoffs. */
		num_extbc,	/**< The total number of External boundary cells group. Each group can contain one or multiple cells. */
		it_count,	/**< The total number of iterations up to a specific point. 0 in case of a clean start, greater than 0 otherwise. */
		it_print,	/**< The number of iterations how often the simulation values are printed on the screen. */
		factor_interval_domain_decomposition;	/**< Factor applied to the print interval time to check for domain decomposition. */

		T
		time_step,	/**< Indicates the time step size. Time step size determines the time for the next computation. */
		sim_start_time,	/**< Starting time point of a simulation. Usually 0 for a new simulation. */
		sim_duration,	/**< Finishing time point of a simulation. Regardless of the starting point, simulation always ends at this point. */
		print_interval,	/**< Use for outputting files. After every defined print interval time, the program will save outputs in an external file. */
		print_observation,	/**< Use for outputting files. After every defined print interval time, the program will save outputs in an external file. */
		courant,	/**< Represents Courant number. */
		const_mann,	/**< Constant manning value to use in every cell in case of no external manning file is provided. */
		hextra;	/**< Represents a the minimum water depth tolerance */

#ifdef TRITON_SWMM
		T
		manhole_diameter,	/**< A constant characteristic length for manholes in SWMM (either diameter or width) */
		manhole_loss;	/**< Loss coefficient for manholes in SWMM links */

		/**< Disable the SWMM state snapshot: resumes deterministically take the
		*   exchange-replay fallback. Additive (absent key = false). */
		bool
		swmm_snapshot_disable;

		/**< Keep every per-checkpoint snapshot instead of the default keep-2
		*   retention (under keep-2, which route a resume takes depends on how
		*   far the run advanced before the interruption). Additive. */
		bool
		swmm_snapshot_keep_all;

		/**< Clean-start retention: rename the earlier run's snapshot artifacts
		*   to "{name}.prev{k}" and keep them, instead of the default removal
		*   (a surviving earlier-run snapshot could be loaded by a later resume
		*   of the new run whose own write at that checkpoint failed). Additive. */
		bool
		swmm_snapshot_keep_previous;

		/**< Failed-write replay override: a resume at a checkpoint whose snapshot
		*   write was refused or failed (the writer left "{path}.failed" and
		*   published nothing) takes the full exchange replay from t=0 instead of
		*   stopping, and keeps the marker. Governs only that outcome; a ".part"
		*   or ".killed" is routed the same way either way. Additive (absent key
		*   = false = the stop). */
		bool
		swmm_snapshot_failed_replay;

		/**< Coupled-node rim source: when true, triton.h sets each coupled node's
		*   rim to its DEM cell's elevation minus the node's invert, so the exchange
		*   law keys on the ground TRITON models; when false (absent key), the rim
		*   is SWMM's own full depth. Additive. */
		bool
		swmm_node_rim_from_dem;

		/**< Per-node exemption from the DEM-rim route: a path names a one-column file of
		*   coupling node names (read like swmm_coupling_nodes: one name per line, ';'
		*   comments, no header). A listed node is skipped by the swmm_node_rim_from_dem
		*   loop in triton.h and keeps SWMM's own full depth as its rim. Empty (absent
		*   key), or a file that lists no name, exempts nothing, as every earlier build
		*   did. A nonempty list while swmm_node_rim_from_dem is off is refused, since
		*   the key has an effect only under the DEM-rim route. Additive. */
		std::string
		swmm_dem_rim_exempt_nodes;

		/**< Coupling nodes: a path names a one-column file of SWMM node names,
		*   each a coupling node; ALL_JUNCTIONS couples every [JUNCTIONS] node;
		*   empty (absent key) derives them from the [INFLOWS] FLOW lines as every
		*   earlier build did. Additive. */
		std::string
		swmm_coupling_nodes;

		/**< Per-node manhole table: a path names a file with one coupling node per
		*   line, the node name, the diameter in metres and the dimensionless loss
		*   coefficient, whitespace separated. With a table the two constants
		*   manhole_diameter and manhole_loss are not read for any node and the
		*   table must cover the coupling nodes 1:1. Empty (absent key) gives every
		*   node the two constants, as every earlier build did. Additive. */
		std::string
		swmm_manhole_table;

		/**< Driven-stage open-water outfalls: a path names a one-column file of SWMM
		*   OUTFALL node names (type FIXED), one name per line, `;` comments, no
		*   header, read like swmm_coupling_nodes. A listed outfall stays an outfall
		*   (it is not a coupling node); before every SWMM step TRITON sets its fixed
		*   stage to the water-surface elevation of the cell holding it, z_cell + h,
		*   or to the outfall's invert where the cell is drier than hextra. Water the
		*   stage pushes into the sewer is taken from that cell; water the sewer
		*   discharges there leaves the domain. Empty (absent key) lists no outfall
		*   and every earlier build's code path is the one that runs. Additive. */
		std::string
		swmm_driven_outfalls;

		/**< TRITON steps per SWMM step. 1 (absent key) steps SWMM every TRITON
		*   step as every earlier build did; N > 1 sums each node's exchange over N
		*   steps and steps SWMM once with the summed dt and the mean exchange. A
		*   forced SWMM step at each print instant keeps checkpoints whole. Additive. */
		int
		swmm_coupling_interval;

		/**< 0 (absent key) applies SWMM's depths from the next TRITON step; 1 applies
		*   them from the second step after the SWMM step. Additive. */
		int
		swmm_coupling_lag;

		/**< 0 (absent key) forces each SWMM routing step to the TRITON step as every
		*   earlier build did; 1 lets SWMM take as many routing sub-steps as its own
		*   step limit asks inside each TRITON step. Any other value stops the run at
		*   startup. Additive; a resume must use the value the run started with. */
		int
		swmm_substep;

		/**< 0 (absent key) leaves setNodeDepth's normal branch dividing by the
		*   present trial's area as every earlier build did; 1 divides by the mean
		*   of the first trial's area and the present trial's area, each raised to
		*   MinSurfArea as today, at a junction at or below its rim at the start of
		*   the step and in the present trial. Any other value stops the run at
		*   startup. Additive; a resume must use the value the run started with. */
		int
		swmm_node_area_mean;

		/**< 0 (absent key) keeps today's exchange law, computed from the level at the
		*   start of the step (DR-5); 1 computes the exchange from the levels at the end
		*   of the step: all junctions of a cell are solved together for the cell depth
		*   h1, the sewer level at the end of the step is y + R(q + P) with R =
		*   dt/(A + S dt/2) (R = 1/S for a full EXTRAN junction, A = 0), and SWMM books
		*   the exchange as flow times step (DR-6). Any other value stops the run at
		*   startup. Refused together with a coupling interval above 1, a coupling lag,
		*   swmm_substep=1 and a start from a checkpoint. Additive. */
		int
		swmm_exchange_end_of_step;

		/**< 0 (absent key) keeps today's node update. 1 (SLOT only) conserves the water a node
		*   stores: each trial moves the level by (net inflow of the step + water left over from
		*   the last step - change of the node's own store - change of the pipe water charged to
		*   the node) over the surface area, and what is left when the trials stop is carried into
		*   the next step. A junction stores MinSurfArea x depth below and above the rim, the slot narrows
		*   from Sjoberg's width at the crown cutoff to 0.001 of the pipe width (Sjoberg's stores
		*   water a full pipe does not) and stores the integral of that width, and the pipe water at the start is counted.
		*   swmm_node_area_mean does not act under it. Refused with any value but 0 or 1, without
		*   SLOT, with swmm_stock_ponding=1 or a ponding test switch, and with a Type1 pump drawing
		*   on a junction. A resume must use the value the run started with. */
		int
		swmm_node_volume_exact;

		/**< 0 (absent key) keeps today's momentum equation. 1 (SLOT only) uses at most the full
		*   pipe area at both ends and in the middle of a conduit; the slot still stores water. Any
		*   other value, or another surcharge method, stops the run at startup. */
		int
		swmm_slot_full_area_flow;

		/**< Per-conduit momentum record (rank 0): 1 writes swmm_conduit_momentum.bin (DCM1) and
		*   swmm_conduit_momentum.links, one record per print interval: time with both ends full,
		*   the time integrals over it of head difference and q|q|, the flow at the interval's
		*   start and end, and the largest miss of a routing step. 0 (absent key) writes no file.
		*   Changes no result. */
		int
		swmm_diag_conduit_momentum;

		/**< 0 (absent key) books the surface exchange at a coupled node as every earlier
		*   build did (water sent to the surface is External Outflow, and with ponding
		*   the Flooding Loss line stays zero); 1 books it by direction, water sent to
		*   the surface as Flooding Loss and water drained from it as External Inflow.
		*   Changes no hydraulic value. Any other value stops the run at startup. Additive. */
		int
		swmm_book_surface_flood;

		/**< 0 (absent key) keeps the fork's forced ponding rule at every SWMM node (canPond
		*   is always on, so a node's depth is not capped at its rim); 1 gives stock SWMM's
		*   rule, canPond = AllowPonding and a nonzero ponded area. Any other value stops
		*   the run at startup. Additive; a resume must use the value the run started with. */
		int
		swmm_stock_ponding;

		/**< T1 capture of the SWMM step (rank 0): 1 writes swmm_step_diag.bin (per
		*   coupled SWMM step: trials, non-converged nodes, domain path-3 volume sums,
		*   link volume) and swmm_node_path3.bin (per print interval, per node). 0
		*   (absent key) writes neither. Additive. */
		int
		swmm_diag_steps;

		/**< Pre-exchange depth capture: 1 writes exchange_hold.bin (per TRITON step, per
		*   coupling node: the cell depth before the exchange, the node depth the exchange
		*   used and the outflow scale). 1 needs swmm_coupling_interval 1, swmm_coupling_lag
		*   0 and a clean start (checkpoint_id 0); the run stops at startup otherwise.
		*   0 (absent key) writes no file. Additive. */
		int
		swmm_diag_exchange_hold;

		/**< T1c: 1 also writes swmm_node_path3_step.bin, the per-step per-node
		*   path-3 volume (about 9 KB per step on a 1,100-node model). Independent of
		*   swmm_diag_steps. 0 (absent key) writes no file. Additive. */
		int
		swmm_diag_node_path3_per_step;

		/**< T1d: the links whose flow is written every SWMM step to
		*   swmm_link_flow_diag.bin. A path names a one-column file of SWMM link
		*   names; ALL lists every link; empty (absent key) writes no file. Resolved
		*   like swmm_coupling_nodes. Additive. */
		std::string
		swmm_diag_links;

		/**< Per-sub-step capture (rank 0): 1 writes swmm_substep_diag.bin, one record per
		*   SWMM sub-step (clock, length, trials, non-converged nodes, path-3 sums, nodes on
		*   the surcharge branch and on the pond clamp, and the volume through each driven
		*   outfall's link). Needs swmm_substep=1: any other pairing stops the run at
		*   startup. 0 (absent key) writes no file. Additive. */
		int
		swmm_diag_substeps;

		/**< With swmm_diag_substeps=1, the nodes whose path-3 volume is written per TRITON
		*   step, split by the branch each sub-step took, to swmm_substep_node_p3.bin. A
		*   path names a one-column file of SWMM node names; ALL lists every non-outfall
		*   node; empty (absent key) writes no file. Resolved like swmm_diag_links.
		*   Refused without swmm_diag_substeps=1. Additive. */
		std::string
		swmm_diag_substep_nodes;

		/**< Per-node volume capture (rank 0): 1 writes swmm_node_volume.bin (DNV2), one record
		*   per print interval and one row per non-outfall node: the net inflow volume,
		*   the node volume change, the link-attributed storage, the gross inflow and
		*   outflow volumes, the flooding outflow volume booked as system outflow, the
		*   store released by the non-flooded branch, the volume created by the flooded
		*   branch and the positive link, lateral and exchange component volumes (all ft3,
		*   summed over the interval's routing steps) and the counts of steps that took
		*   the normal, surcharged and flooded branches. 0 (absent key) writes no file,
		*   and the routing path then executes no statement of the capture. Additive. */
		int
		swmm_diag_node_volume;

		/**< Per-conduit attribution capture (rank 0): 1 writes swmm_conduit_attribution.bin
		*   (DCA1) and swmm_conduit_attribution.links, one record per print interval and one
		*   row per true conduit: snapshots of its volume and of each end's half-volume at the
		*   interval's start and end, the depth change times surface area attributed to each
		*   end, and the absolute throughput (all ft3). 0 (absent key) writes no file, and the
		*   routing path then executes no statement of the capture. Additive. */
		int
		swmm_diag_conduit_attribution;

		/**< Per-node trace (rank 0): a path to a file of SWMM node names, one per line, writes
		*   swmm_node_trace.bin and swmm_node_trace.nodes: for those nodes only, one record per
		*   routing step (per sub-step when sub-stepping) holding the terms of the step's last
		*   trial and its clamp flags. Names an outfall or a repeated node: refused. Empty
		*   (absent key) writes no file, and the routing path then executes no statement of the
		*   capture. Additive. */
		std::string
		swmm_diag_node_trace;

		/**< M4 test switches (coupled model only), each 0 (absent key) or 1; any other value
		*   stops the run at startup. Each changes one term of the SWMM engine's setNodeDepth or
		*   getFloodedDepth, for diagnosis only: swmm_test_ponded_state_consistent (a forced-ponded
		*   coupling node's ponded depth = full depth + V_p / A_eff, A_eff = pi d^2 / 4 from its
		*   manhole diameter), swmm_test_store_drop_booked (a ponded node's store drop leaves as a
		*   booked overflow), swmm_test_min_surfarea_off (the MinSurfArea floor is off where the
		*   link area is positive) and swmm_test_relaxation_converged (no under-relaxation of the
		*   depth estimate). All 0 reproduces the previous build bitwise. A resume must use the
		*   values the run started with. */
		int
		swmm_test_ponded_state_consistent,
		swmm_test_store_drop_booked,
		swmm_test_min_surfarea_off,
		swmm_test_relaxation_converged;

		/**< Ponding and full-pipe repair test switches (coupled model only), 0 (absent key) is off;
		*   any value outside the listed ones stops the run at startup. swmm_test_ponded_relaxed
		*   (0 or 1): under-relaxed ponded depth. swmm_test_ponded_implicit (0, 1 or 2): implicit
		*   ponded step; 2 keeps the engine's own convergence test and is for the test case only.
		*   Both need swmm_test_ponded_state_consistent=1 and exclude each other.
		*   swmm_test_crown_area_off (0 or 1): no old surface area in the surcharge denominator
		*   just above the crown. A resume must use the values the run started with. */
		int
		swmm_test_ponded_relaxed,
		swmm_test_ponded_implicit,
		swmm_test_crown_area_off;
#endif

		/**< Surface diagnostics captures (diagnostics.h). Each is off unless its key is 1;
		*   the keys exist in every build configuration because the capture files do. */
		int diag_dt_limiter;	/**< 1 writes dt_limiter.bin: per step, the cell whose step size is the global minimum. */
		int diag_domain_balance;	/**< 1 writes edge_flux.bin and domain_balance.csv: the open-edge fluxes and the per-interval mass balance. */
		int diag_wet_cells;	/**< 1 writes wet_cells.csv: per rank and print interval, the mean and the print-instant count of wet cells. */
		int test_print_step_shared;	/**< 1 splits the time left to the next print instant into two equal steps when it is between one and two steps. 0 (absent key) off; refused with time_increment_fixed=1. */

#ifdef TRITON_DIAG_TEST_BUSYWAIT
		double diag_test_busywait_us;	/**< TEST-ONLY: microseconds each step's T2 bracket spins (shape row T-B). */
#endif
#ifdef TRITON_DIAG_TEST_SKEW
		double diag_test_skew_us;	/**< TEST-ONLY: microseconds rank 0 spins after update_cells each step (shape row T-S). */
#endif
#ifdef TRITON_DIAG_TEST_PAUSE_AFTER_FLUSH
		int diag_test_pause_id;	/**< TEST-ONLY: the print id at which the run pauses (shape row T-P). */
		double diag_test_pause_s;	/**< TEST-ONLY: the pause length in seconds. */
		std::string diag_test_pause_at;	/**< TEST-ONLY: flush_to_cfg or after_cfg, the position of the pause. */
#endif

		std::string
		outfile_pattern,	/**< Output file directory and name pattern. */
		hydrograph_filename,	/**< Directory of the Hygrograph file to use. */
		runoff_filename,	/**< Directory of the Runoff file to use. */
		print_option,	/**< Use to determine output types. h to output just the h (depth), huv to output all h (depth),u and v (velocities). */
		max_value_print_option,	/**< Use to determine maximum value of each cells output types. h to output just the h (depth). */
		input_format,	/**< Expected input file format. BIN for binary file or ASC for ascii file. */
		input_option,	/**< Strategy to use for input files. PAR for parallel input or SEQ for sequential inp. PAR reads each MPI partitions subdomain in separate files and SEQ reads the whole domain from one file. Applied to all raster formats. By default, SEQ is considered.*/
		output_format,	/**< Expected output file format. BIN for binary file or ASC for ascii file or GTIFF for GeoTIFF file. */
		output_option,	/**< Strategy to use for outputting into files. PAR for parallel outputs or SEQ for sequential outputs. PAR saves each MPI partitions subdomain in separate files and SEQ saves the whole domain into one file. */
		projection,	    /**< Projection system to use. */
		dem_filename,	/**< Directory of the DEM file to use. */
		header_filename,	/**< Directory of the header file to use (in case of parallel reading). */
		src_loc_file,	/**< Directory of the file that contains the information of all flow locations. */
		runoff_map,	/**< Directory of the Runoff map to use. */
		observation_loc_file,	/**< Directory of the file that contains the information of all cells to observe and generate time series output. */
		extbc_file,	/**< Directory of the External boundary condition file to use. */
		extbc_dir,	/**< Parent directory of the External boundary condition files. */
		h_infile,	/**< Initial water depth file directory. */
		qx_infile,	/**< Initial flux in x direction file directory. */
		qy_infile,	/**< Initial flux in y direction file directory. */
		n_infile,	/**< Directory of the manning file to use. */
		input_folder,	/**< Directory of the input folder. */
		output_folder,	/**< Directory of the output folder. */
		domain_decomposition,	/**< Domain decomposition. Options are static or dynamic. Static by default*/
		print_interval_string;	/**< Print interval as a string. Used to assign default value to print_observation. */

#ifdef TRITON_SWMM
		std::string inp_filename;	/**< inp filename for SWMM model*/
#endif


		std::vector<T>
		src_x_loc,	/**< Vector to hold all the Longitude value of all the flow locations serially. */
		src_y_loc,	/**< Vector to hold all the Latitude value of all the flow locations serially. */
		observation_x_loc,	/**< Vector to hold all the Longitude value of all the observation cells. */
		observation_y_loc,	/**< Vector to hold all the Latitude value of all the observation cells. */
		extbc_x1_loc,	/**< Vector to hold all the Longitude value of the starting cell of an external boundary condition. */
		extbc_y1_loc,	/**< Vector to hold all the Latitude value of the starting cell of an external boundary condition. */
		extbc_x2_loc,	/**< Vector to hold all the Longitude value of the ending cell of an external boundary condition. */
		extbc_y2_loc;	/**< Vector to hold all the Latitude value of the ending cell of an external boundary condition. */

		std::vector<int> extbc_bctype;	/**< Contains all external boundary condition type serially. */
		std::vector<std::string> extbc_fname;	/**< Contains all external boundary condition file name serially. */

	};


/** @brief It calculates the corresponding value of each attribute name from the contents of the configuration (cfg) file.
*
*  @param x attibute name
*  @param y contents of cfg file
*  @param d default value
*  @return The corresponding value
*/
	std::string argsd(std::string x, std::map<std::string, std::string> y, std::string d);


/** @brief It calculates the corresponding value of each attribute name from the contents of the configuration (cfg) file without any default value.
*
*  @param x attibute name
*  @param y contents of cfg file
*  @return The corresponding value
*/
	std::string args(std::string x, std::map<std::string, std::string> y);


/** @brief It extracts the whole configuration string and constructs an attribute key-value mapping.
*
*  @param cfg_content cfg file content
*  @return Attribute key value mapping
*/
	std::map<std::string, std::string> parse_cfg(std::string cfg_content);


/** @brief It extracts each flow location and observation cells Longitude and Latitude value and constructs a (x,y) location mapping.
*
*  @param filename file to parse
*  @param type determine flow location of observation
*  @return (x,y) location mapping
*/
	std::map<std::string, std::string> parse_src_location(std::string filename, int type);


/** @brief It extracts each external boundary condition file and constructs an attribute key-value mapping.
*
*  @param filename file to parse
*  @param dir parent directory of filename
*  @return Attribute key value mapping
*/
	std::map<std::string, std::string> parse_extbc_file(std::string filename, std::string dir);


/** @brief It calculates all argument values and constructs struct arguments object.
*
*  @param cfg file to parse
*  @return The arguments object contating all argument
*/
	template<typename T>
	arguments<T> get_args(std::string cfg);


/** @brief It reads a configuration (cfg) file and constructs a string of the whole file.
*
*  @param filepath file to read
*  @return Contents as a string
*/
	std::string file_content_to_string(std::string filepath);


/** @brief It computes the root directory from the full path, shortening it out when a backslash is found.
*
*  @param path The full path
*  @return A string with the project directory
*/
	std::string get_root_dir(const char* path);

/** @brief It reads the number of rows from the output file when checkpoint is enabled.
*
*  @param project_dir String containing the project directory
*  @param dyn_rows Array of size "number of ranks" that will contain the number of rows
*  @param checkpoint_id Checkpoint id
*/
	void read_and_parse_checkpoint_partition(std::string project_dir, std::string output_folder, int *dyn_rows, int checkpoint_id);


	std::string argsd(std::string x, std::map<std::string, std::string> y, std::string d)
	{
		if(y.find(x) != y.end())
		{
			return (y.find(x))->second;
		}
		else
		{
			return d;
		}
	}


	std::string args(std::string x, std::map<std::string, std::string> y)
	{
		return argsd(x, y, "");
	}


	std::map<std::string, std::string> parse_cfg(std::string cfg_content)
	{
		std::map<std::string, std::string> arglist;
		std::istringstream ifs(cfg_content.c_str());
		std::string line;

		if (!ifs.good())
		{
			std::cerr << "Error parsing configuration content." << std::endl;
			exit(EXIT_FAILURE);
		}

		while (std::getline(ifs, line))
		{
			line = StringUtils::trim(line);

			if (line.size() > 0 && line[0] != '#')
			{
				size_t incomm = line.find('#');
				if ((incomm != std::string::npos) && (line[incomm - 1] != '\'') && (line[incomm - 1] != '\"'))
				{
					line.erase(line.begin() + incomm);
				}
				std::vector<std::string> kv = StringUtils::split(line, '=');
				std::string key = kv[0];
				std::string value = kv[1];

				if (value[0] == '"' && value[value.size() - 1] == '"')
				{
					value.erase(value.begin());
					value.erase(value.end() - 1);
				}

				if (kv.size() > 2)
				{
					std::vector<std::string>::iterator it = kv.begin() + 2;
					for (; it != kv.end(); it++)
					{
						value += (*it);
					}
				}
				arglist.insert(std::pair<std::string, std::string>(key, value));
			}
		}

		return arglist;
	}


	std::map<std::string, std::string> parse_src_location(std::string filename, int type)
	{
		std::map<std::string, std::string> arglist;
		std::ifstream ifs(filename.c_str());
		std::string line;

		if (!ifs.good())
		{
			std::cerr << ERROR "Error reading file: " << filename << std::endl;
			exit(EXIT_FAILURE);
		}
		std::string src_x_loc = "", src_y_loc = "";

		while (std::getline(ifs, line))
		{
			line = StringUtils::trim(line);

			if (line.size() > 0 && line[0] != '%')
			{
				size_t incomm = line.find('#');
				if ((incomm != std::string::npos) && (line[incomm - 1] != '\'') && (line[incomm - 1] != '\"'))
				{
					line.erase(line.begin() + incomm);
				}
				std::vector<std::string> kv = StringUtils::split(line, ',');
				std::string x_value = kv[0];
				std::string y_value = kv[1];

				if (x_value[0] == '"' && x_value[x_value.size() - 1] == '"')
				{
					x_value.erase(x_value.begin());
					x_value.erase(x_value.end() - 1);
				}
				if (y_value[0] == '"' && y_value[y_value.size() - 1] == '"')
				{
					y_value.erase(y_value.begin());
					y_value.erase(y_value.end() - 1);
				}

				src_x_loc = src_x_loc + "," + x_value;
				src_y_loc = src_y_loc + "," + y_value;
			}
		}

		src_x_loc = src_x_loc.substr(1);
		src_y_loc = src_y_loc.substr(1);

		if (type == SRC_LOCATION)
		{
			arglist.insert(std::pair<std::string, std::string>("src_x_loc", src_x_loc));
			arglist.insert(std::pair<std::string, std::string>("src_y_loc", src_y_loc));
		}
		else if (type == OBSERVATION_LOCATION)
		{
			arglist.insert(std::pair<std::string, std::string>("observation_x_loc", src_x_loc));
			arglist.insert(std::pair<std::string, std::string>("observation_y_loc", src_y_loc));
		}

		ifs.close();

		return arglist;
	}


	std::map<std::string, std::string> parse_extbc_file(std::string filename, std::string dir)
	{
		std::map<std::string, std::string> arglist;
		std::ifstream ifs(filename.c_str());
		std::string line;

		if (!ifs.good())
		{
			std::cerr << ERROR "Error reading file: " << filename << std::endl;
			exit(EXIT_FAILURE);
		}

		std::string bctype = "";
		std::string src_x1_loc = "", src_y1_loc = "";
		std::string src_x2_loc = "", src_y2_loc = "";
		std::string bcfname = "";

		while (std::getline(ifs, line))
		{
			line = StringUtils::trim(line);

			if (line.size() > 0 && line[0] != '%')
			{
				size_t incomm = line.find('#');
				if ((incomm != std::string::npos) && (line[incomm - 1] != '\'') && (line[incomm - 1] != '\"'))
				{
					line.erase(line.begin() + incomm);
				}
				std::vector<std::string> kv = StringUtils::split(line, ',');
				std::string bctype_value = kv[0];
				std::string x1_value = kv[1];
				std::string y1_value = kv[2];
				std::string x2_value = kv[3];
				std::string y2_value = kv[4];

				int auxtype=std::stoi(kv[0]);
				std::string bcfname_value ="";
				if(auxtype!=0)
				{
					bcfname_value = kv[5];
				}
				else
				{
					bcfname_value = "0.0";
				}

				if (bctype_value[0] == '"' && bctype_value[bctype_value.size() - 1] == '"')
				{
					bctype_value.erase(bctype_value.begin());
					bctype_value.erase(bctype_value.end() - 1);
				}

				if (x1_value[0] == '"' && x1_value[x1_value.size() - 1] == '"')
				{
					x1_value.erase(x1_value.begin());
					x1_value.erase(x1_value.end() - 1);
				}
				if (y1_value[0] == '"' && y1_value[y1_value.size() - 1] == '"')
				{
					y1_value.erase(y1_value.begin());
					y1_value.erase(y1_value.end() - 1);
				}

				if (x2_value[0] == '"' && x2_value[x2_value.size() - 1] == '"')
				{
					x2_value.erase(x2_value.begin());
					x2_value.erase(x2_value.end() - 1);
				}
				if (y2_value[0] == '"' && y2_value[y2_value.size() - 1] == '"')
				{
					y2_value.erase(y2_value.begin());
					y2_value.erase(y2_value.end() - 1);
				}

				if (bcfname_value[0] == '"' && bcfname_value[bcfname_value.size() - 1] == '"')
				{
					bcfname_value.erase(bcfname_value.begin());
					bcfname_value.erase(bcfname_value.end() - 1);
				}

				bctype = bctype + "," + bctype_value;
				src_x1_loc = src_x1_loc + "," + x1_value;
				src_y1_loc = src_y1_loc + "," + y1_value;
				src_x2_loc = src_x2_loc + "," + x2_value;
				src_y2_loc = src_y2_loc + "," + y2_value;

				if(auxtype==1)
				{
					bcfname = bcfname + "," + dir + "/" + bcfname_value;
				}
				else   //case 0, 2, 3
				{
					bcfname = bcfname + "," + bcfname_value;
				}
			}
		}

		bctype = bctype.substr(1);
		src_x1_loc = src_x1_loc.substr(1);
		src_y1_loc = src_y1_loc.substr(1);
		src_x2_loc = src_x2_loc.substr(1);
		src_y2_loc = src_y2_loc.substr(1);
		bcfname = bcfname.substr(1);

		arglist.insert(std::pair<std::string, std::string>("extbc_bctype", bctype));
		arglist.insert(std::pair<std::string, std::string>("extbc_x1_loc", src_x1_loc));
		arglist.insert(std::pair<std::string, std::string>("extbc_y1_loc", src_y1_loc));
		arglist.insert(std::pair<std::string, std::string>("extbc_x2_loc", src_x2_loc));
		arglist.insert(std::pair<std::string, std::string>("extbc_y2_loc", src_y2_loc));
		arglist.insert(std::pair<std::string, std::string>("extbc_fname", bcfname));

		ifs.close();

		return arglist;
	}


	template<typename T>
	arguments<T> get_args(std::string cfg)
	{
		std::map<std::string, std::string> argmap = parse_cfg(cfg);

		arguments<T> arglist;

		arglist.open_boundaries=0; //by default
		arglist.input_option = "SEQ"; //by default

		arglist.outfile_pattern = argsd("outfile_pattern", argmap, "");
		arglist.hydrograph_filename = args("hydrograph_filename", argmap);
		arglist.runoff_filename = args("runoff_filename", argmap);
		arglist.dem_filename = args("dem_filename", argmap); //in the case of PAR input, the dem file should include only the name (without extension and _)
		arglist.src_loc_file = argsd("src_loc_file", argmap, "");
		arglist.runoff_map = argsd("runoff_map", argmap, ""); //in the case of PAR input, the rmap file should include only the name (without extension and _)
		arglist.observation_loc_file = argsd("observation_loc_file", argmap, "");
		arglist.extbc_file = argsd("extbc_file", argmap, "");
		arglist.extbc_dir = argsd("extbc_dir", argmap, "");

		arglist.const_mann = atof((args("const_mann", argmap)).c_str());
		arglist.time_step = atof((args("time_step", argmap)).c_str());
		arglist.time_increment_fixed = atoi((args("time_increment_fixed", argmap)).c_str());
		arglist.time_series_flag = atoi((args("time_series_flag", argmap)).c_str());
		arglist.courant = atof((args("courant", argmap)).c_str());
		arglist.hextra = atof((args("hextra", argmap)).c_str());
		arglist.gpu_direct_flag = atoi((args("gpu_direct_flag", argmap)).c_str());
		arglist.open_boundaries = atoi((args("open_boundaries", argmap)).c_str());

		arglist.num_sources = atoi((args("num_sources", argmap)).c_str());
		arglist.num_runoffs = atoi((args("num_runoffs", argmap)).c_str());
		arglist.num_extbc = atoi((args("num_extbc", argmap)).c_str());
		arglist.checkpoint_id = atoi((argsd("checkpoint_id", argmap, "0")).c_str());
		arglist.it_count = atoi((argsd("it_count", argmap, "0")).c_str());
		arglist.it_print = atoi((argsd("it_print", argmap, "10000")).c_str());
		arglist.print_option = StringUtils::tolower(args("print_option", argmap));
		arglist.max_value_print_option = argsd("max_value_print_option", argmap, "");
		arglist.input_format = args("input_format", argmap);
		arglist.input_option = args("input_option", argmap);
		arglist.output_format = args("output_format", argmap);
		arglist.output_option = args("output_option", argmap);
		arglist.projection = argsd("projection", argmap, DEFAULT_PROJECTION);

		arglist.h_infile = argsd("h_infile", argmap, "");
		arglist.qx_infile = argsd("qx_infile", argmap, "");
		arglist.qy_infile = argsd("qy_infile", argmap, "");
		arglist.n_infile = argsd("n_infile", argmap, "");  //in the case of PAR input, the n_infile file should include only the name (without extension and _)

		arglist.domain_decomposition = args("domain_decomposition", argmap);
		arglist.factor_interval_domain_decomposition = atoi((args("factor_interval_domain_decomposition", argmap)).c_str());

#ifdef TRITON_SWMM
		arglist.inp_filename = args("inp_filename", argmap);
		arglist.manhole_diameter = atof((args("manhole_diameter", argmap)).c_str());
		arglist.manhole_loss = atof((args("manhole_loss", argmap)).c_str());
		arglist.swmm_snapshot_disable = atoi((argsd("swmm_snapshot_disable", argmap, "0")).c_str());
		arglist.swmm_snapshot_keep_all = atoi((argsd("swmm_snapshot_keep_all", argmap, "0")).c_str());
		arglist.swmm_snapshot_keep_previous = atoi((argsd("swmm_snapshot_keep_previous", argmap, "0")).c_str());
		arglist.swmm_snapshot_failed_replay = atoi((argsd("swmm_snapshot_failed_replay", argmap, "0")).c_str());
		arglist.swmm_node_rim_from_dem = atoi((argsd("swmm_node_rim_from_dem", argmap, "0")).c_str());
		arglist.swmm_coupling_nodes = argsd("swmm_coupling_nodes", argmap, "");
		arglist.swmm_dem_rim_exempt_nodes = argsd("swmm_dem_rim_exempt_nodes", argmap, "");
		arglist.swmm_manhole_table = argsd("swmm_manhole_table", argmap, "");
		arglist.swmm_driven_outfalls = argsd("swmm_driven_outfalls", argmap, "");
		arglist.swmm_coupling_interval = atoi((argsd("swmm_coupling_interval", argmap, "1")).c_str());
		arglist.swmm_coupling_lag = atoi((argsd("swmm_coupling_lag", argmap, "0")).c_str());
		arglist.swmm_substep = atoi((argsd("swmm_substep", argmap, "0")).c_str());
		arglist.swmm_node_area_mean = atoi((argsd("swmm_node_area_mean", argmap, "0")).c_str());
		arglist.swmm_exchange_end_of_step = atoi((argsd("swmm_exchange_end_of_step", argmap, "0")).c_str());
		arglist.swmm_node_volume_exact = atoi((argsd("swmm_node_volume_exact", argmap, "0")).c_str());
		arglist.swmm_slot_full_area_flow = atoi((argsd("swmm_slot_full_area_flow", argmap, "0")).c_str());
		arglist.swmm_diag_conduit_momentum = atoi((argsd("swmm_diag_conduit_momentum", argmap, "0")).c_str());
		arglist.swmm_book_surface_flood = atoi((argsd("swmm_book_surface_flood", argmap, "0")).c_str());
		arglist.swmm_stock_ponding = atoi((argsd("swmm_stock_ponding", argmap, "0")).c_str());
		arglist.swmm_diag_steps = atoi((argsd("swmm_diag_steps", argmap, "0")).c_str());
		arglist.swmm_diag_exchange_hold = atoi((argsd("swmm_diag_exchange_hold", argmap, "0")).c_str());
		arglist.swmm_diag_node_path3_per_step = atoi((argsd("swmm_diag_node_path3_per_step", argmap, "0")).c_str());
		arglist.swmm_diag_links = argsd("swmm_diag_links", argmap, "");
		arglist.swmm_diag_substeps = atoi((argsd("swmm_diag_substeps", argmap, "0")).c_str());
		arglist.swmm_diag_substep_nodes = argsd("swmm_diag_substep_nodes", argmap, "");
		arglist.swmm_diag_node_volume = atoi((argsd("swmm_diag_node_volume", argmap, "0")).c_str());
		arglist.swmm_diag_node_trace = argsd("swmm_diag_node_trace", argmap, "");
		arglist.swmm_diag_conduit_attribution = atoi((argsd("swmm_diag_conduit_attribution", argmap, "0")).c_str());
		arglist.swmm_test_ponded_state_consistent = atoi((argsd("swmm_test_ponded_state_consistent", argmap, "0")).c_str());
		arglist.swmm_test_store_drop_booked = atoi((argsd("swmm_test_store_drop_booked", argmap, "0")).c_str());
		arglist.swmm_test_min_surfarea_off = atoi((argsd("swmm_test_min_surfarea_off", argmap, "0")).c_str());
		arglist.swmm_test_relaxation_converged = atoi((argsd("swmm_test_relaxation_converged", argmap, "0")).c_str());
		arglist.swmm_test_ponded_relaxed = atoi((argsd("swmm_test_ponded_relaxed", argmap, "0")).c_str());
		arglist.swmm_test_ponded_implicit = atoi((argsd("swmm_test_ponded_implicit", argmap, "0")).c_str());
		arglist.swmm_test_crown_area_off = atoi((argsd("swmm_test_crown_area_off", argmap, "0")).c_str());
#endif

		arglist.diag_dt_limiter = atoi((argsd("diag_dt_limiter", argmap, "0")).c_str());
		arglist.diag_domain_balance = atoi((argsd("diag_domain_balance", argmap, "0")).c_str());
		arglist.diag_wet_cells = atoi((argsd("diag_wet_cells", argmap, "0")).c_str());
		arglist.test_print_step_shared = atoi((argsd("test_print_step_shared", argmap, "0")).c_str());
#ifdef TRITON_DIAG_TEST_BUSYWAIT
		arglist.diag_test_busywait_us = atof((argsd("diag_test_busywait_us", argmap, "0")).c_str());
#endif
#ifdef TRITON_DIAG_TEST_SKEW
		arglist.diag_test_skew_us = atof((argsd("diag_test_skew_us", argmap, "0")).c_str());
#endif
#ifdef TRITON_DIAG_TEST_PAUSE_AFTER_FLUSH
		arglist.diag_test_pause_id = atoi((argsd("diag_test_pause_id", argmap, "-1")).c_str());
		arglist.diag_test_pause_s = atof((argsd("diag_test_pause_s", argmap, "0")).c_str());
		arglist.diag_test_pause_at = argsd("diag_test_pause_at", argmap, "after_cfg");
#endif

		arglist.sim_start_time = atof((args("sim_start_time", argmap)).c_str());
		arglist.sim_duration = atof((args("sim_duration", argmap)).c_str());
		arglist.print_interval_string = args("print_interval", argmap);
		arglist.print_observation = atof((argsd("print_observation", argmap, arglist.print_interval_string)).c_str()); // in case print_observation is not in the cfg file, it will be set to print_interval value
		arglist.print_interval = atof(arglist.print_interval_string.c_str());

		arglist.input_folder = argsd("input_folder", argmap, "input");
		arglist.output_folder = argsd("output_folder", argmap, "output");

		if(arglist.num_sources > 0)
		{
			std::map<std::string, std::string> src_map = parse_src_location(arglist.src_loc_file, SRC_LOCATION);
			arglist.src_x_loc = StringUtils::vecstr_to_vecflt<T>(StringUtils::split((args("src_x_loc", src_map)), ','));
			arglist.src_y_loc = StringUtils::vecstr_to_vecflt<T>(StringUtils::split((args("src_y_loc", src_map)), ','));
		}

		if (arglist.time_series_flag)
		{
			std::map<std::string, std::string> observation_loc_map = parse_src_location(arglist.observation_loc_file, OBSERVATION_LOCATION);
			arglist.observation_x_loc = StringUtils::vecstr_to_vecflt<T>(StringUtils::split((args("observation_x_loc", observation_loc_map)), ','));
			arglist.observation_y_loc = StringUtils::vecstr_to_vecflt<T>(StringUtils::split((args("observation_y_loc", observation_loc_map)), ','));
		}

		//external BC
		if (arglist.num_extbc > 0)
		{
			std::map<std::string, std::string> extbc_map = parse_extbc_file(arglist.extbc_file,arglist.extbc_dir);
			arglist.extbc_bctype = StringUtils::vecstr_to_vecint(StringUtils::split((args("extbc_bctype", extbc_map)), ','));
			arglist.extbc_x1_loc = StringUtils::vecstr_to_vecflt<T>(StringUtils::split((args("extbc_x1_loc", extbc_map)), ','));
			arglist.extbc_y1_loc = StringUtils::vecstr_to_vecflt<T>(StringUtils::split((args("extbc_y1_loc", extbc_map)), ','));
			arglist.extbc_x2_loc = StringUtils::vecstr_to_vecflt<T>(StringUtils::split((args("extbc_x2_loc", extbc_map)), ','));
			arglist.extbc_y2_loc = StringUtils::vecstr_to_vecflt<T>(StringUtils::split((args("extbc_y2_loc", extbc_map)), ','));
			arglist.extbc_fname = StringUtils::split((args("extbc_fname", extbc_map)), ',');
		}
		
		if(strcmp(arglist.input_option.c_str(), "")==0){ //no input_option provided (for legacy version)
			arglist.input_option = "SEQ"; //by default
		}

		if(strcmp(arglist.input_option.c_str(), "PAR")==0){
			arglist.header_filename = args("header_filename", argmap);
		}

		return arglist;
	}


	std::string file_content_to_string(std::string filepath)
	{
		std::string file_content;
		std::ifstream input(filepath);
		if (input.is_open())
		{
			input.seekg(0, std::ios::end);
			file_content.reserve(input.tellg());
			input.seekg(0, std::ios::beg);
			file_content.assign((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
			input.close();
		}
		else
		{
			std::cerr << ERROR "Error reading file: " << filepath << std::endl;
			exit(EXIT_FAILURE);
		}

		return file_content;
	}


    std::string get_root_dir(const char* input_path)
    {
        // Handle empty or null path
        if (input_path == NULL || *input_path == '\0') {
            char cwd[PATH_MAX];
            if (getcwd(cwd, sizeof(cwd)) != NULL)
                return std::string(cwd);
            else
                return ".";
        }

        // Start from input
        std::string path(input_path);

        // If not absolute, prepend current working directory
        if (path[0] != '/') {
            char cwd[PATH_MAX];
            if (getcwd(cwd, sizeof(cwd)) != NULL)
                path = std::string(cwd) + "/" + path;
        }

        // Normalize path manually: remove trailing '/'
        while (path.size() > 1 && path[path.size() - 1] == '/')
            path.erase(path.size() - 1);

        // Go up two levels
        for (int i = 0; i < 2; ++i) {
            size_t pos = path.find_last_of('/');
            if (pos == std::string::npos || pos == 0)
                break;
            path = path.substr(0, pos);
        }

        // If resulting path is empty, use "."
        if (path.empty())
            path = ".";

        return path;
    }


	void read_and_parse_checkpoint_partition(std::string project_dir, std::string output_folder, int *dyn_rows, int checkpoint_id)
	{
		
		std::string outdir = project_dir + "/" + output_folder + "/domain_decomposition/";
		std::string filename = outdir + "domain_decomposition" + std::to_string(checkpoint_id) + ".txt";
		
		std::ifstream ifs(filename.c_str());
		std::string line;

		if (!ifs.good())
		{
			std::cerr << ERROR "Error reading file: " << filename << std::endl;
			exit(EXIT_FAILURE);
		}

		while (std::getline(ifs, line))
		{
			line = StringUtils::trim(line);

			if (line.size() > 0 && line[0] != '%')
			{
				std::vector<std::string> kv = StringUtils::split(line, ',');
				std::string rank_id = kv[0];
				std::string nrows = kv[1];
				std::string ncols = kv[2];
				int rank_int=std::stoi(kv[0]);
				dyn_rows[rank_int]=std::stoi(kv[1]);
			}
		}

		ifs.close();

	}

}

#endif
