/** @file triton.h
 *  @brief The Triton class: one TRITON flood simulation, from its cfg file to
 *         its output rasters, run across MPI ranks on a GPU or CPU backend.
 *
 *  Reads the cfg and input rasters, splits the grid into row strips across MPI
 *  ranks, builds the host and device arrays, advances the time-stepping loop and
 *  its halo exchange, and writes outputs and checkpoints; a resume from a
 *  checkpoint must reproduce the state an uninterrupted run would hold there.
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


#ifndef TRITON_H
#define TRITON_H
#include "kokkos_utils.h"
#include "kernels.h"
#include "output.h"
#include "mpi_utils.h"
#include "diag_log.h"
#include "diagnostics.h"

#ifdef TRITON_SWMM
#include <set>
#include "swmm_triton.h"
#endif

#ifdef TRITON_SWMM
// host_vec / device_vec slots of the end-of-step exchange key's per-node arrays
// (swmm_exchange_end_of_step=1). They are appended after SWMM_Q only when the key is
// on, so the key-off vector layout is unchanged; src/constants.h owns the fixed slots.
#define SWMM_COUPLING_A 28
#define SWMM_COUPLING_S 29
#define SWMM_COUPLING_P 30

// TEST-ONLY T-D2 (TRITON_DIAG_TEST_NO_END_DRAIN, undefined by default): 1 keeps the
// end-of-run SWMM step of the coupling interval/lag block, 0 removes only that step,
// so a run whose duration is not a whole number of print intervals leaves its last
// partial interval's exchange unsent. A macro rather than an #ifdef inside the block,
// so the block's one compile-time split stays TRITON_DIAG_TEST_NO_DRAIN.
#ifdef TRITON_DIAG_TEST_NO_END_DRAIN
#define TRITON_T3_END_DRAIN 0
#else
#define TRITON_T3_END_DRAIN 1
#endif
#endif

#include "Ensify.h"

namespace Triton
{
  template<class T>
  class triton  /**< Main class to perform the simulation. */
  {
  public:
    
/** @brief Constructor.
*
*  @param argc Number of arguments
*  @param argv Arguments
*/  
    triton<T>(int argc, char* argv[]);
    
    
/** @brief Destructor. Releases any allocated memory.
*
*/
    ~triton<T>();


/** @brief It initializes the simulation.
*
*  @param rank_ Subdomain id
*  @param size_ Number of subdomain
*/
    void initialize(int rank_, int size_);
    
    
/** @brief It starts the simulation. It is the main simulation fuction.
*
*/
    void simulate();


/** @brief Gets the project directory path.
*
*  @return The project directory path
*/
    std::string get_project_dir() const { return project_dir; }


/** @brief Gets the simulation time from the timer.
*
*  @return The simulation time in seconds
*/
    double get_simulation_time() { return st.get_custom_time(SIMULATION_TIME); }


/** @brief Gets the output folder path from config.
*
*  @return The output folder path
*/
    std::string get_output_folder() const { return arglist.output_folder; }


  private:
    int rank; /**< Current subdomain id */
    int size; /**< Total sumber of subdomains */
    int rows; /**< Number of rows in current subdomain */
    int cols; /**< Number of columns in current subdomain */
    T xll;	/**< X coordinate of the origin */
    T yll;	/**< Y coordinate of the origin */
    T cellsize;	/**< Size of a cell */
    int org_rows; /**< Number of rows in original domain without ghost cells */
    int org_cols; /**< Number of columns in original domain without ghost cells */
    int num_of_src; /**< Number of flow locations in current subdomain */
    int num_of_obs_points;  /**< Number of observations points in current subdomain */
    int num_of_extbc; /**< Number of external boundary conditions */
    int num_extbc_cells;  /**< Number of cells in all external boundary conditions */
    int index_row_runoff; /**< Index to keep track current runoff row id */
    int idx_low = 0;  /**< Index to keep track lower index id when updating flow locations */
    int checkpoint_id;  /**< Current checkpoint id */
    
    int host_src_pos_arr_size;  /**< Flow locations position container array size */
    int host_hyg_time_arr_size; /**< Hydrograph time values container array size */
    int host_hyg_val_arr_size;  /**< Hydrograph flow values container array size */
    int host_bc_cells_size; /**< Boundary condition cells container array size */
    int host_bc_vars_arr_size;  /**< Boundary condition variables container array size */
    int host_runoff_intensity_arr_size; /**< Runoff intensity container array size */
    int host_reduce_dt_arr_sz;  /**< Time step size per cell container array size */
    int host_halo_arr_size; /**< Halo cells container array size (water depth and discharges)*/
    int host_obs_cells_size;	/**< Observation cells container array size */
    int nbytes; /**< Subdomain size in bytes */
    int nbytes_halo;  /**< Halo cells bundle size in bytes */
    int nbytes_obs;	/**< Observation cells bundle size in bytes */
    
    std::vector<int> relative_obs_index;  /**< Relative index position of observation cells per subdomain wrt to the global domain*/

    T simtime;  /**< Current simulation time */
    T cell_size;  /**< Cell size of the grid */
    T local_dt; /**< Time step size in current subdomain */
    T global_dt;  /**< Time step size in the whole domain */
    T average_dt; /**< Average time step size dince the last output */
    T init_dt;  /**< Time step size in case the domain is dry and the time step size is chosen dynamically*/
    
    std::string project_dir;  /**< Project directory */
    std::string cfg_content;  /**< Content of the input cfg file */
    std::string cfg_dir;  /**< Directory of input cfg file */

    SuperTimer::super_timer st; /**< Time object to keep truct every custom timer */
    ConfigUtils::arguments<T> arglist;  /**< Object that holds all arguments and values from input cfg file */
    Hydrograph::hydrograph<T> hyg;  /**< Object that hold flow locations update data from hydrograph input file */
    Hydrograph::hydrograph<T> roff; /**< Object that hold runoff input data */
    Constants::sources_list_t observation_cells;  /**< Local cell index information of all observation cells */
    Constants::sources_list_t observation_cells_global; /**< Global cell index information of all observation cells */
    MpiUtils::partition_data_t pd;  /**< Partition information of all subdomains */
    MpiUtils::partition_data_t pd_aux;  /**< Auxuliar partition information of all subdomains in case of dynamic decomposition and parallel input */
    DemFile::dem_file<T> dem; /**< Main domain's DEM file information and data */
    DemFile::dem_file<T> sub_dem; /**< Current subdomain's DEM file information and data */
    Matrix::matrix<T> hin;  /**< Main domain's initial depth file data */
    Matrix::matrix<T> uin;  /**< Main domain's initial flux X data */
    Matrix::matrix<T> vin;  /**< Main domain's initial flux Y data */
    Matrix::matrix<T> nin;  /**< Main domain's initial manning data */
    Matrix::matrix<T> hot_hin;  /**< Main domain's water depth checkpoint data */
    Matrix::matrix<T> hot_qxin; /**< Main domain's flux X checkpoint data */
    Matrix::matrix<T> hot_qyin; /**< Main domain's flux Y checkpoint data */
    Matrix::matrix<T> sub_hin;  /**< Current subdomain's water depth data */
    Matrix::matrix<T> sub_qxin; /**< Current subdomain's flux X data */
    Matrix::matrix<T> sub_qyin; /**< Current subdomain's flux Y data */
    Matrix::matrix<T> sub_nin;  /**< Crrent subdomain's manning data */
    Matrix::matrix<T> sub_hot_hin;  /**< Current subdomain's water depth checkpoint data */
    Matrix::matrix<T> sub_hot_qxin; /**< Current subdomain's discharge X checkpoint data */
    Matrix::matrix<T> sub_hot_qyin; /**< Current subdomain's discharge Y checkpoint data */
    Matrix::matrix<T> sub_max_value_h;  /**< Current subdomain's max water depth of each cell */
    Matrix::matrix<T> hot_max_value_h;  /**< Main domain's max water depth checkpoint data */
    
    Matrix::matrix<int> rin;  /**< Main domain's runoff data */
    Matrix::matrix<int> sub_rin;  /**< Current subdomain's runoff data */
    
    int* host_src_pos_arr;  /**< Current subdomains flow locations position array */
    int* host_relative_bc_index;  /**< Boundary condition cells relative positions in current subdomain */
    int* host_bc_type;  /**< Boundary condition types of each boundary cells */
    int* host_bc_start_index; /**< Separate boundary condition start indexes */
    int* host_bc_nrows_vars;  /**< Boundary condition variable of every rows */
    int* host_runoff_id_arr;  /**< Array that contains runoff ids */
    int* host_relative_obs_index;	/**< Observation data relative positions in current subdomain */
    
    T* host_hyg_time_arr; /**< Hydrograph time values container array */
    T* host_hyg_val_arr;  /**< Hydrograph flow values container array */
    T* host_extbc_var1_arr; /**< Boundary condition variables container array */
    T* host_extbc_var2_arr; /**< Boundary condition variables container array*/
    T* host_runoff_intensity_arr; /**< Runoff intensity container array*/
    T* host_halo_arr; /**< Halo cells container array*/
    T* host_sqrth_arr;  /**< Square root value array of every cells water depth */
    T* host_dt_values_arr;  /**< Time step size array of every cells */
    T* host_rhsh0;  /**< Intermediate raster array to hold partial water depth */
    T* host_rhsh1;  /**< Intermediate raster array to hold partial water depth */
    T* host_rhsqx0; /**< Intermediate raster array to hold partial flux X */
    T* host_rhsqx1; /**< Intermediate raster array to hold partial flux X */
    T* host_rhsqy0; /**< Intermediate raster array to hold partial flux Y */
    T* host_rhsqy1; /**< Intermediate raster array to hold partial flux Y */
    T* host_obs_h;	/**< Observation point water depth values */
    T* host_obs_qx;	/**< Observation point flux X values */
    T* host_obs_qy;	/**< Observation point flux Y values */

    std::vector<T*> host_vec; /**< Vector that contains all floating point array to use in simulation. */
    std::vector<int*> host_vec_int; /**< Vector that contains all integer array to use in simulation. */

    Output::output<T> out; /**Object to manage output files. */

    diagnostics::surface_t diag_surface; /**< State of the surface diagnostics captures T2, T5 and T6 (diagnostics.h). */

#ifdef TRITON_SWMM
    SWMM_triton::swmm_triton swmm_model; /**< SWMM coupling model object */
    T swmm_local_elapsedTime; /**< Local elapsed time for SWMM */
    int swmm_print_id = 0; /**< The step loop's print_id for the step in progress, read by the interval/lag coupling block to tell whether the step ends a print interval */

    // Driven-stage open-water outfalls (cfg swmm_driven_outfalls). The list and its per-step
    // values are swmm_model.driven; these are the owner's device-side pieces of the backflow
    // kernel (one slot per outfall this rank owns), kept apart from device_vec because the
    // coupled nodes' arrays are too and a dynamic repartition rebuilds device_vec.
    std::vector<int> driven_owned_i_;   /**< The list indices of the outfalls whose cell this rank holds */
    int* driven_dev_pos_ = nullptr;     /**< Their flat indices into the depth array, on the device */
    T* driven_dev_q_ = nullptr;         /**< Requested backflow rates (m3/s), on the device */
    T* driven_dev_applied_ = nullptr;   /**< Applied backflow rates (m3/s) the kernel writes, on the device */
    std::vector<T> driven_h_host_, driven_q_host_, driven_applied_host_;

    // Pre-exchange depth capture (swmm_model.exchange_hold_active): the three arrays the exchange
    // kernel fills beside exchange_q, one slot per coupled node this rank owns. Allocated only on a
    // rank that owns one and only with the capture active; nullptr otherwise, which keeps the
    // kernel's capture branch off.
    T* cap_dev_hold_ = nullptr;         /**< Depth of each node's cell before the exchange, on the device */
    T* cap_dev_new_depth_ = nullptr;    /**< Node depth the exchange used, on the device */
    T* cap_dev_scale_ = nullptr;        /**< Outflow scale the exchange applied, on the device */
#endif

    gpuStream_t streams;  /**< Cuda stream */
    std::vector<T*> device_vec; /**< Device vector that contains all floating point array to use in simulation. */
    std::vector<int*> device_vec_int; /**< Device vector that contains all integer array to use in simulation. */

/** @brief Computes the time step used while the domain is dry and the dynamic CFL condition is set: 0.01 times the smallest of the print interval, the observation-output interval (when time series are written), the first interval of the runoff series (when runoff is given) and the first interval of the hydrograph series (when flow sources are given), then the minimum of that value across ranks.
* 
*/
    void compute_init_dt();



/** @brief This function is used to calculate minimum time step size for each sub domain.
*
*/
    void compute_local_dt();
    
    
/** @brief This function is used to calculate minimum time step size between all sub domain.
*
*  @param print_id Current checkpoint id
*/    
    void compute_global_dt(int print_id);
    
    
/** @brief This function is used to compute next state. All main computation is done inside this function.
*
*/    
    void compute_new_state();

/** @brief Interior rows held by the ranks before this one: the offset that turns a local row index into a global one.
*
*/
    int diag_row_offset() const;

/** @brief The print-instant row of the surface captures: the interval's reductions and writes. Collective.
*
*  @param print_id Id of the print or checkpoint that closes the interval
*  @param t_end End time of the interval
*/
    void diag_print_row(int print_id, T t_end);

#ifdef TRITON_SWMM
/** @brief Driven-stage outfalls, once at start: DEM elevation of each owned cell, the backflow kernel's device arrays, the held rate of a resume. Collective.
*/
    void driven_outfall_init();

/** @brief Driven-stage outfalls: the owner reads each outfall cell's depth and forms its stage. Rank-local.
*/
    void driven_outfall_read_stage();

/** @brief Driven-stage outfalls: the stages and depths reach rank 0 (one reduction, every rank) and rank 0 sets the stages through the engine.
*/
    void driven_outfall_set_stage();

/** @brief Driven-stage outfalls: the requested backflow rates reach every rank (one broadcast from rank 0) and are held until the next SWMM step.
*/
    void driven_outfall_scatter_backflow();

/** @brief Driven-stage outfalls: the backflow kernel, on the owners, every TRITON step.
*/
    void driven_outfall_apply_backflow();

/** @brief Driven-stage outfalls: this step's backflow terms for the T2 balance.
*/
    void diag_driven_outfall_ledger();
#endif

/** @brief This function is used to get observation data to host. 
*
*/		
		void get_observation_data_to_host();
    
    
/** @brief It calculates a cell's column index.
*
*  @param src_x X location
*  @param xllc X coordinate of the origin
*  @param cell_size_ Cell size
*  @return The corresponding value
*/    
    int calc_src_col(T src_x, T xllc, T cell_size_);
    
    
/** @brief It calculates a cell's row index.
*
*  @param src_y Y location
*  @param yllc Y coordinate of the origin
*  @param cell_size_ Cell size
*  @param nrows Number of rows
*  @return The corresponding value
*/    
    int calc_src_row(T src_y, T yllc, T cell_size_, int nrows);
    
    
/** @brief This function reads from configuration file, process it for further use.
*
*  @param cfg_dir Cfg file directory
*  @param checkpoint_id Current checkpoint id
*/    
    void read_configuration(std::string cfg_dir, int checkpoint_id);
    
    
/** @brief This function reads all flow locations information.
*
*/      
    void read_inflows();


/** @brief This function reads the header of the dem files
*
*/    
    void read_header_dem_files();
    
    
/** @brief This function reads all matrix type data file in sequential mode.
*
*/    
    void read_matrix_files_sequential();

/** @brief This function reads all matrix type data file in parallel mode.
*
*/    
    void read_matrix_files_parallel();
    

/** @brief This function processes all flow locations and partition them in different subdomain.
*
*/    
    void process_source_locations();
    
    
/** @brief This function reads all observation cells information.
*
*/    
    void process_observation_cells();
    
    
/** @brief This function reads all boundary conditions and allow different subdomain capability.
*
*/
    void process_boundary_condition();
    
    
/** @brief This function processes all the matrix file and partition them into different sub domain.
*
*/    
    void partition_matrix_files();
    
    
/** @brief This function processes runoff if available.
*
*/    
    void process_runoff();
    
    
/** @brief This function creates additional arrays needed for simulation.
*
*/    
    void create_host_aux_vectors();
    
    
/** @brief This function creates host vector for simulation combining all needed arrays.
*
*/    
    void create_host_vectors();
    
    
/** @brief This function creates device vector for simulation combining all needed arrays.
*
*/    
    void create_device_vectors();


/** @brief This function creates new load balance domain decomposition.
*
*/    
    void new_domain_decomposition();

    /** @brief This function gathers all the information from dynamic partition, creates the new partition based on previous MPI times and broadcasts the information from process 0 to the rest of the processes.
*
*/    
    int MPI_time_based_domain_decomposition();

    /** @brief This function resets previous arrays.
*
*/    
    void reset_arrays();


/** @brief This function processes all the matrix file and partition them into different sub domain for dynamic balancing
*
*/    
    void partition_matrix_files_dynamic();



  };


  template<class T>
  triton<T>::triton(int argc, char* argv[])
  {
    st = SuperTimer::super_timer();
    st.start(TOTAL_TIME);
    project_dir = ConfigUtils::get_root_dir(argv[0]);
    if(argc > 1)
    {
      cfg_dir = std::string(argv[1]);
    }
    
    
    checkpoint_id = 0;
    if(argc > 3)
    {
      checkpoint_id = atoi(argv[3]);
    }

  }


  template<typename T>
  void triton<T>::initialize(int rank_, int size_)
  {
    rank = rank_;
    size = size_;

    read_configuration(cfg_dir, checkpoint_id);
    simtime = arglist.sim_start_time;
    
#ifdef TRITON_SWMM
    // End-of-step exchange key (DR-5..DR-7): refuse any value but 0 or 1, and when 1
    // refuse the settings it cannot be used with (a coupling interval above 1, a
    // coupling lag, swmm_substep=1, a start from a checkpoint and the pre-exchange
    // depth capture, which the end-of-step kernel does not fill), with a message on
    // every rank. Checked here, before any checkpoint file is read.
    {
      std::string eos_cfg_err = SWMM_triton::exchange_end_of_step_cfg_error(
          arglist.swmm_exchange_end_of_step, arglist.swmm_coupling_interval,
          arglist.swmm_coupling_lag, arglist.swmm_substep, arglist.checkpoint_id);
      if (eos_cfg_err.empty() && arglist.swmm_exchange_end_of_step == 1 && arglist.swmm_diag_exchange_hold == 1)
        eos_cfg_err = "swmm_diag_exchange_hold=1 cannot be used with swmm_exchange_end_of_step=1: "
                      "exchange_hold.bin records the depths of the start-of-step law, which this key replaces";
      if (!eos_cfg_err.empty())
      {
        std::cerr << ERROR << eos_cfg_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
    }
#endif

    read_inflows();

    read_header_dem_files();
    
    if(strcmp(arglist.input_option.c_str(), "SEQ")==0){
      read_matrix_files_sequential();
    }

    //the first partitioning at the beginning of the simulation is homogeneous (static) unless there is checkpoint, more than 1 processes and dynamic partition
    pd = MpiUtils::partition_data_t(size, org_rows, org_cols);
    if (arglist.checkpoint_id > 0 && size > 1 && strcmp(arglist.domain_decomposition.c_str(), TYPE_DYNAMIC)==0){
      int *dyn_rows = new int[size];
      if(rank==0){
		ConfigUtils::read_and_parse_checkpoint_partition(project_dir, arglist.output_folder, dyn_rows, arglist.checkpoint_id);
      }
      MPI_Bcast(dyn_rows, size, MPI_INT, 0, ENSIFY_COMM_WORLD); 
      for(int i=0;i<pd.size;i++){
        pd.part_dims[i].first=dyn_rows[i]+2*GHOST_CELL_PADDING;
      }
    }

    process_source_locations();
    process_observation_cells();
    
    process_boundary_condition();

    if(strcmp(arglist.input_option.c_str(), "SEQ")==0){
      partition_matrix_files();
    }else{
      //we need pd_aux to read the dem, the rmap and the mann files with a "regular" decomposition and then convert them to the dynamic 
      pd_aux = MpiUtils::partition_data_t(size, org_rows, org_cols);
      read_matrix_files_parallel();
    } 

    process_runoff();
    // Shared short steps (test switch): refused unless 0 or 1, and with a fixed step, where
    // compute_global_dt is never called and the switch would be silently ignored.
    {
      std::string shared_err;
      if (arglist.test_print_step_shared != 0 && arglist.test_print_step_shared != 1)
        shared_err = "test_print_step_shared must be 0 or 1, read " + std::to_string(arglist.test_print_step_shared);
      else if (arglist.test_print_step_shared == 1 && arglist.time_increment_fixed)
        shared_err = "test_print_step_shared=1 needs time_increment_fixed=0: a fixed step is never shortened or shared";
      if (!shared_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << shared_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD); // every cfg refusal: no rank aborts before rank 0 has printed why
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
    }


#ifdef TRITON_SWMM
    // Initialize SWMM coupling. A coupled build running a non-coupled cfg (no
    // inp_filename; args() returns an empty string for an absent key) is a
    // supported configuration: without this test, read_inp_file("") fails and
    // exits before the simulation starts. The node counts are zero-initialised
    // at their declarations, so every downstream node-count guard correctly
    // takes its uncoupled branch.
    swmm_local_elapsedTime = 0.0;

    // Coupling interval and lag: refuse an out-of-range value before the heavy
    // SWMM start-up, then hand the pair to the bookkeeping. At the defaults
    // (1, 0) the bookkeeping stays inactive and the coupling block below runs
    // exactly as it always has.
    {
      const std::string coupling_cfg_err =
          SWMM_triton::coupling_interval_cfg_error(arglist.swmm_coupling_interval, arglist.swmm_coupling_lag);
      if (!coupling_cfg_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << coupling_cfg_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
      swmm_model.coupling_interval.configure(arglist.swmm_coupling_interval, arglist.swmm_coupling_lag);
      if (rank == 0 && (arglist.swmm_coupling_interval != 1 || arglist.swmm_coupling_lag != 0))
        std::cerr << INFO << "SWMM coupling interval " << arglist.swmm_coupling_interval << " TRITON step(s) per SWMM step, lag "
                  << arglist.swmm_coupling_lag << " (SWMM also steps at every print instant and at the last step)." << std::endl;
    }

    // Sub-stepping: refuse any value but 0 or 1 before the SWMM start-up, then hand
    // it to the model, which gives it to the engine before any step.
    {
      const std::string substep_cfg_err = SWMM_triton::substep_cfg_error(arglist.swmm_substep);
      if (!substep_cfg_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << substep_cfg_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
      swmm_model.coupled_substep = arglist.swmm_substep;
    }

    // Averaged-area key: refuse any value but 0 or 1 before the SWMM start-up, then
    // hand it to the model, which gives it to the engine before any step.
    {
      const std::string area_mean_cfg_err = SWMM_triton::node_area_mean_cfg_error(arglist.swmm_node_area_mean);
      if (!area_mean_cfg_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << area_mean_cfg_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
      swmm_model.coupled_node_area_mean = arglist.swmm_node_area_mean;
    }

    swmm_model.coupled_exchange_end_of_step = arglist.swmm_exchange_end_of_step;

    // Volume-exact node update, full-area flow and the momentum record: each refused unless
    // 0 or 1, and the node update with the ponding settings it cannot be used with. The
    // engine refuses another surcharge method than SLOT once the model is open.
    {
      std::string nv_err = SWMM_triton::test_switch_cfg_error("swmm_node_volume_exact", arglist.swmm_node_volume_exact);
      if (nv_err.empty())
        nv_err = SWMM_triton::test_switch_cfg_error("swmm_slot_full_area_flow", arglist.swmm_slot_full_area_flow);
      if (nv_err.empty())
        nv_err = SWMM_triton::test_switch_cfg_error("swmm_diag_conduit_momentum", arglist.swmm_diag_conduit_momentum);
      if (nv_err.empty() && arglist.swmm_node_volume_exact == 1)
        nv_err = SWMM_triton::node_volume_exact_cfg_error(arglist.swmm_stock_ponding,
            arglist.swmm_test_ponded_state_consistent, arglist.swmm_test_store_drop_booked,
            arglist.swmm_test_ponded_relaxed, arglist.swmm_test_ponded_implicit);
      if (!nv_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << nv_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
      swmm_model.coupled_node_volume_exact = arglist.swmm_node_volume_exact;
      swmm_model.coupled_slot_full_area_flow = arglist.swmm_slot_full_area_flow;
    }

    // Surface-flood booking: refuse any value but 0 or 1 before the SWMM start-up, then
    // hand it to the model, which gives it to the engine before any step.
    {
      const std::string book_cfg_err = SWMM_triton::book_surface_flood_cfg_error(arglist.swmm_book_surface_flood);
      if (!book_cfg_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << book_cfg_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
      swmm_model.coupled_book_surface_flood = arglist.swmm_book_surface_flood;
    }

    // Ponding rule: refuse any value but 0 or 1 before the SWMM start-up, then hand it to
    // the model, which gives it to the engine before any step.
    {
      const std::string ponding_cfg_err = SWMM_triton::stock_ponding_cfg_error(arglist.swmm_stock_ponding);
      if (!ponding_cfg_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << ponding_cfg_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
      swmm_model.coupled_stock_ponding = arglist.swmm_stock_ponding;
    }

    // M4 and repair test switches: each refused outside its values (0 or 1; 0, 1 or 2 for
    // the implicit step) and in the combinations that would do nothing or conflict, then
    // handed to the model, which gives them to the engine before any step.
    {
      const std::pair<const char*, int> test_switches[] = {
          {"swmm_test_ponded_state_consistent", arglist.swmm_test_ponded_state_consistent},
          {"swmm_test_store_drop_booked", arglist.swmm_test_store_drop_booked},
          {"swmm_test_min_surfarea_off", arglist.swmm_test_min_surfarea_off},
          {"swmm_test_relaxation_converged", arglist.swmm_test_relaxation_converged},
          {"swmm_test_ponded_relaxed", arglist.swmm_test_ponded_relaxed},
          {"swmm_test_crown_area_off", arglist.swmm_test_crown_area_off}};
      std::string sw_err = SWMM_triton::test_switch_cfg_error("swmm_test_ponded_implicit",
                                                              arglist.swmm_test_ponded_implicit, 2);
      for (const auto& sw : test_switches)
      {
        if (!sw_err.empty()) break;
        sw_err = SWMM_triton::test_switch_cfg_error(sw.first, sw.second);
      }
      if (sw_err.empty())
        sw_err = SWMM_triton::ponding_switch_cfg_error(arglist.swmm_test_ponded_state_consistent,
                                                       arglist.swmm_test_ponded_relaxed,
                                                       arglist.swmm_test_ponded_implicit);
      if (!sw_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << sw_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
      if (arglist.swmm_test_ponded_state_consistent == 1 && arglist.swmm_stock_ponding == 1)
      {
        if (rank == 0) std::cerr << ERROR << "swmm_test_ponded_state_consistent acts on a node the fork forces to pond "
                                             "(pondedArea 0); swmm_stock_ponding=1 gives stock SWMM's rule, under which no "
                                             "such node exists, so the switch would change nothing. Use one or the other." << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
      swmm_model.coupled_test_ponded_state_consistent = arglist.swmm_test_ponded_state_consistent;
      swmm_model.coupled_test_store_drop_booked = arglist.swmm_test_store_drop_booked;
      swmm_model.coupled_test_min_surfarea_off = arglist.swmm_test_min_surfarea_off;
      swmm_model.coupled_test_relaxation_converged = arglist.swmm_test_relaxation_converged;
      swmm_model.coupled_test_ponded_relaxed = arglist.swmm_test_ponded_relaxed;
      swmm_model.coupled_test_ponded_implicit = arglist.swmm_test_ponded_implicit;
      swmm_model.coupled_test_crown_area_off = arglist.swmm_test_crown_area_off;
    }

    // Per-sub-step capture: refused unless swmm_diag_substeps is 0 or 1, and unless it is
    // paired with swmm_substep=1 (a run that never sub-steps has no sub-step to capture).
    // A node list needs the capture on.
    {
      const std::string diag_sub_cfg_err = SWMM_triton::diag_substeps_cfg_error(
          arglist.swmm_diag_substeps, arglist.swmm_substep, !arglist.swmm_diag_substep_nodes.empty());
      if (!diag_sub_cfg_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << diag_sub_cfg_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
    }

    // Pre-exchange depth capture (cfg swmm_diag_exchange_hold=1, exchange_hold.bin): the file holds
    // one record per TRITON step, so it pairs with the exchange side-file only while that file does
    // (interval 1, lag 0), and it does not position itself at a resume. Both refusals stop every
    // rank before the heavy SWMM start-up. Off unless the key is 1: a diagnostics-only run
    // (swmm_diag_steps=1 at any interval) is never refused on this account.
    if (arglist.swmm_diag_exchange_hold == 1 && !arglist.inp_filename.empty())
    {
      std::string hold_err;
      if (arglist.swmm_coupling_interval != 1)
        hold_err = "swmm_diag_exchange_hold=1 with swmm_coupling_interval=" + std::to_string(arglist.swmm_coupling_interval) +
                   ": exchange_hold.bin holds one record per TRITON step, but the exchange side-file then holds one "
                   "interval-mean record per SWMM step. Set swmm_coupling_interval=1 or swmm_diag_exchange_hold=0.";
      else if (arglist.swmm_coupling_lag != 0)
        hold_err = "swmm_diag_exchange_hold=1 with swmm_coupling_lag=" + std::to_string(arglist.swmm_coupling_lag) +
                   ": exchange_hold.bin records the depth read at every TRITON step, but with a lag the node depth "
                   "the exchange reads is not the one SWMM last returned. Set swmm_coupling_lag=0 or swmm_diag_exchange_hold=0.";
      else if (arglist.checkpoint_id > 0)
        hold_err = "swmm_diag_exchange_hold=1 with checkpoint_id=" + std::to_string(arglist.checkpoint_id) +
                   ": a resumed run does not position exchange_hold.bin, so its records would not continue the "
                   "earlier leg's. Run from a clean start, or set swmm_diag_exchange_hold=0.";
      if (!hold_err.empty())
      {
        if (rank == 0) std::cerr << ERROR << hold_err << std::endl;
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
      }
    }

    if (!arglist.inp_filename.empty())
    {
      swmm_model.initialize(rank, size, arglist.inp_filename, project_dir, arglist.output_folder, dem.get_xll_corner(),
                            dem.get_yll_corner(), cell_size, org_rows, org_cols, pd,
                            arglist.manhole_diameter, arglist.manhole_loss,
                            arglist.swmm_snapshot_disable,
                            arglist.swmm_snapshot_keep_all,
                            arglist.swmm_snapshot_keep_previous,
                            arglist.swmm_node_rim_from_dem,
                            arglist.swmm_coupling_nodes,
                            arglist.swmm_snapshot_failed_replay,
                            arglist.swmm_manhole_table,
                            arglist.swmm_driven_outfalls);
    }
    else if (rank == 0)
    {
      std::cerr << WARN "No inp_filename in the cfg -- running uncoupled in a coupled build." << std::endl;
    }

    // The capture's per-rank arrays, sized by every rank under the one global condition the
    // exchange_q gather uses (the refusals above leave only interval 1, lag 0 and a clean start).
    if (arglist.swmm_diag_exchange_hold == 1 && !arglist.inp_filename.empty() && swmm_model.global_num_of_swmm_links > 0)
      swmm_model.prepare_exchange_hold();

    // Hotstart-resume support: on a clean start open a fresh exchange-replay side-file;
    // on a resume, rebuild SWMM's state for 0..t_k so its .out/stats cover the full
    // window before the live segment runs. On a resume the full-precision state
    // snapshot is tried first (constant-time restore). Only an ABSENT snapshot falls
    // back to the exchange replay (exact, but its cost grows with t_k and the GPU sits
    // idle for its whole duration) -- a checkpoint written before snapshots existed
    // or pruned by retention; a snapshot that is unusable, or whose write was cut off
    // or failed, stops the run (a failed write replays instead under
    // swmm_snapshot_failed_replay=1).
    // Guard on the GLOBAL node count: num_of_swmm_links is rank 0's *local* (subdomain) count, so
    // at rank counts where rank 0's top strip holds no manhole the replay/side-file path would be
    // skipped entirely (silent: no side-file on a clean start; SWMM re-initialized from t=0 on a
    // resume with a truncated .rpt/.out whose header still shows the full window).
    if (rank == 0 && swmm_model.global_num_of_swmm_links > 0) {
      // T1 capture files (cfg swmm_diag_steps, swmm_diag_node_path3_per_step,
      // swmm_diag_links): declared here so the clean start below and both resume routes
      // open and position them with the exchange side-file. Declares nothing when all
      // three keys are at their defaults.
      swmm_model.declare_step_diag(arglist.swmm_diag_steps != 0, arglist.swmm_diag_node_path3_per_step != 0,
                                   arglist.swmm_diag_links);
      // Per-sub-step capture (cfg swmm_diag_substeps, swmm_diag_substep_nodes): declared
      // beside the T1 files, for the same reason. Declares nothing with the key at 0.
      swmm_model.declare_substep_diag(arglist.swmm_diag_substeps != 0, arglist.swmm_diag_substep_nodes);
      // Per-node volume capture (cfg swmm_diag_node_volume): declared beside them, for the
      // same reason. Declares nothing with the key at 0.
      swmm_model.declare_node_volume(arglist.swmm_diag_node_volume != 0);
      // Per-conduit attribution capture (cfg swmm_diag_conduit_attribution): declared beside it,
      // for the same reason. Declares nothing with the key at 0.
      swmm_model.declare_conduit_attribution(arglist.swmm_diag_conduit_attribution != 0);
      // Momentum record (cfg swmm_diag_conduit_momentum): declared beside it, for the same reason.
      swmm_model.declare_conduit_momentum(arglist.swmm_diag_conduit_momentum != 0);
      // Per-node trace (cfg swmm_diag_node_trace): declared beside it, for the same reason.
      // Declares nothing with the key empty.
      swmm_model.declare_node_trace(arglist.swmm_diag_node_trace);
      if (arglist.checkpoint_id > 0) {
        using SR = SWMM_triton::swmm_triton::SnapshotRestore;
        const SR sr = swmm_model.try_restore_state_snapshot(arglist.checkpoint_id,
                                                            arglist.sim_start_time);
        if (sr == SR::Absent) {
          swmm_model.replay_exchange_history(
              arglist.sim_start_time, arglist.checkpoint_id,
              swmm_model.classify_missing_snapshot(arglist.checkpoint_id));
        }
        else if (sr == SR::FailedWriteReplay) {
          // Opt-in (swmm_snapshot_failed_replay=1): a checkpoint whose snapshot
          // write failed is replayed instead of stopping.
          swmm_model.replay_exchange_history(
              arglist.sim_start_time, arglist.checkpoint_id, "write-failed");
        }
        else if (sr != SR::Restored) {
          // Abort, not exit(): this block runs under a rank-0 guard and a
          // rank-0-only exit would hang every other rank at the next collective.
          std::cerr << ERROR "Coupled resume aborted: the SWMM state snapshot for "
                       "checkpoint " << arglist.checkpoint_id
                    << " could not be used and the exchange replay is not a safe "
                       "substitute. See the preceding message." << std::endl;
          MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
        }
      }
      else {
        // The one disposal site for the earlier run's snapshot artifacts: a
        // clean start consults no snapshot, so none of them is evidence it
        // needs (on the abort path above a marker is the operator's evidence
        // and is kept). A non-empty return names an earlier-run snapshot that
        // could not be disposed of, which a later resume of this run could load,
        // so the run stops here, before its first write. MPI_Abort: rank-0 block.
        if (!swmm_model.sweep_snapshot_markers().empty())
          MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
        swmm_model.open_exchange_log_truncate();
      }
    }

    // Volume-exact node update: the pipes hold water before the first step, so the
    // attribution capture's first interval starts from the engine's state, clean or resumed.
    if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && arglist.swmm_node_volume_exact == 1)
      swmm_model.seed_conduit_attribution();

    // Either resume route leaves rank 0's global_new_depth[] at the node depths for t_k --
    // replay_exchange_history() by stepping SWMM through 0..t_k, try_restore_state_snapshot() by
    // exporting them from the restored state -- but the per-rank new_depth[] that
    // compute_swmm_triton_exchange() reads
    // is still the zero-fill from init_swmm(). Without this distribution the first post-resume
    // exchange evaluates every manhole at new_depth = 0, which forces the Case 1 (surface-to-sewer
    // weir) branch even when the sewer is surcharged, inverting the exchange for one step and
    // writing a permanent perturbation into h/MH. Mirrors the global_to_local + MPI_Scatterv that
    // the coupled block in compute_new_state() runs after every swmm_step(); collective, so every
    // rank must enter it. Skipped on a clean start (new_depth = 0 is correct before SWMM steps).
    if (arglist.checkpoint_id > 0 && swmm_model.global_num_of_swmm_links > 0) {
      if (rank == 0)
        swmm_model.global_to_local(swmm_model.global_new_depth, swmm_model.aux_global_new_depth,
                                   swmm_model.node_to_rank_dict);
      MPI_Scatterv(swmm_model.aux_global_new_depth, swmm_model.counts, swmm_model.displs,
                   MPI_DATA_TYPE, swmm_model.new_depth.data(), swmm_model.num_of_swmm_links,
                   MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }
#endif

    create_host_aux_vectors();

    create_host_vectors();
    create_device_vectors();

#ifdef TRITON_SWMM
    // DEM-derived rims (cfg swmm_node_rim_from_dem=1): each coupled node's rim becomes
    // its DEM cell's elevation minus its invert, so the exchange law's "node full"
    // test compares the node head with the surface level TRITON itself models. Here
    // because host_vec[DEM] holds this rank's DEM from create_host_vectors on, and
    // max_depth reaches the device in the block below. A cell at or below the invert,
    // or with no DEM value, is a datum, placement or coverage error, so it stops the
    // run naming the node. Every rank reaches the collectives; a rank with no
    // coupled node contributes zeros.
    //
    // Per-node exemption (cfg swmm_dem_rim_exempt_nodes, a path read like
    // swmm_coupling_nodes): a listed coupled node is skipped by the loop below and keeps
    // SWMM's own full depth, the highest connected crown, as its rim. It is not refused
    // for a cell at or below its invert, since its cell never gives it a rim. Every rank
    // reads the same file and decides the same refusals, so every rank exits together.
    // With the key absent, or a file that lists no name, rim_exempt stays empty and the
    // loop below is the loop of every earlier build.
    std::set<std::string> rim_exempt;  // SWMM-case-folded names
    if (!arglist.swmm_dem_rim_exempt_nodes.empty()) {
      std::vector<std::string> ex_names;
      std::vector<int> ex_lines;
      std::ifstream ex_file(arglist.swmm_dem_rim_exempt_nodes.c_str());
      if (!ex_file.is_open()) {
        std::cerr << ERROR "Cannot read the DEM-rim exemption list " << arglist.swmm_dem_rim_exempt_nodes
                  << " (swmm_dem_rim_exempt_nodes)." << std::endl;
        exit(EXIT_FAILURE);
      }
      SWMM_triton::read_coupling_list(ex_file, ex_names, ex_lines);
      const std::pair<int, int> ex_rep = SWMM_triton::find_repeated_name(ex_names);
      if (ex_rep.first >= 0) {
        std::cerr << ERROR "DEM-rim exemption node " << ex_names[ex_rep.second] << " on line "
                  << ex_lines[ex_rep.second] << " of " << arglist.swmm_dem_rim_exempt_nodes
                  << " repeats " << ex_names[ex_rep.first] << " on line " << ex_lines[ex_rep.first]
                  << " (SWMM compares node names case-insensitively)." << std::endl;
        exit(EXIT_FAILURE);
      }
      if (!ex_names.empty() && (arglist.inp_filename.empty() || !arglist.swmm_node_rim_from_dem)) {
        std::cerr << ERROR "swmm_dem_rim_exempt_nodes lists " << ex_names.size()
                  << " node(s) but swmm_node_rim_from_dem is off: the exemption has an effect only"
                  << " under the DEM-rim route, so the key is refused rather than left inert." << std::endl;
        exit(EXIT_FAILURE);
      }
      std::set<std::string> coupled_names;
      for (std::size_t g = 0; g < swmm_model.global_nodeID.size(); ++g)
        coupled_names.insert(SWMM_triton::swmm_upper(swmm_model.global_nodeID[g]));
      for (std::size_t e = 0; e < ex_names.size(); ++e) {
        if (coupled_names.find(SWMM_triton::swmm_upper(ex_names[e])) == coupled_names.end()) {
          std::cerr << ERROR "DEM-rim exemption node " << ex_names[e] << " on line " << ex_lines[e]
                    << " of " << arglist.swmm_dem_rim_exempt_nodes
                    << " is no coupling node (swmm_dem_rim_exempt_nodes)." << std::endl;
          exit(EXIT_FAILURE);
        }
        rim_exempt.insert(SWMM_triton::swmm_upper(ex_names[e]));
      }
    }
    if (!arglist.inp_filename.empty() && arglist.swmm_node_rim_from_dem) {
      const T nodata = sub_dem.get_no_data_value();
      int bad = 0;
      double largest_diff = 0.0;
      for (int k = 0; k < swmm_model.num_of_swmm_links; k++) {
        if (!rim_exempt.empty() && rim_exempt.count(SWMM_triton::swmm_upper(swmm_model.nodeID[k])) > 0) {
          char exempt_line[512];
          std::snprintf(exempt_line, sizeof(exempt_line),
                        "SWMM coupled node %s: DEM rim exempt, keeps SWMM full depth %.17g",
                        swmm_model.nodeID[k].c_str(), static_cast<double>(swmm_model.max_depth[k]));
          std::cerr << IN << exempt_line << std::endl;
          continue;
        }
        const double z_cell = host_vec[DEM][swmm_model.swmm_pos_arr[k]];
        const double invert = swmm_model.node_invert[k];
        if (!std::isfinite(z_cell) || z_cell == static_cast<double>(nodata) || z_cell <= invert) {
          std::cerr << ERROR "Coupled node " << swmm_model.nodeID[k] << ": its DEM cell cannot give a rim"
                    << " (invert " << invert << ", cell elevation " << z_cell
                    << (std::isfinite(z_cell) && z_cell != static_cast<double>(nodata) ? ", at or below the invert)" : ", no DEM value)")
                    << std::endl;
          bad = 1;
          continue;
        }
        const double dem_rim = z_cell - invert;
        largest_diff = std::max(largest_diff, std::fabs(dem_rim - static_cast<double>(swmm_model.max_depth[k])));
        char rim_line[512];
        std::snprintf(rim_line, sizeof(rim_line), "SWMM coupled node %s: DEM rim %.17g (cell elevation %.17g)",
                      swmm_model.nodeID[k].c_str(), dem_rim, z_cell);
        std::cerr << IN << rim_line << std::endl;
        swmm_model.max_depth[k] = static_cast<T>(dem_rim);
      }
      int any_bad = 0;
      double global_largest = 0.0;
      MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, ENSIFY_COMM_WORLD);
      MPI_Allreduce(&largest_diff, &global_largest, 1, MPI_DOUBLE, MPI_MAX, ENSIFY_COMM_WORLD);
      if (any_bad) exit(EXIT_FAILURE);
      if (rank == 0) {
        char summary[256];
        std::snprintf(summary, sizeof(summary),
                      "SWMM coupled-node rims set from the DEM: %d nodes, largest |DEM rim - SWMM rim| = %.17g",
                      swmm_model.global_num_of_swmm_links - static_cast<int>(rim_exempt.size()), global_largest);
        std::cerr << IN << summary << std::endl;
      }
    }

    // Driven-stage open-water outfalls (cfg swmm_driven_outfalls): the owners' DEM elevations,
    // the small device arrays of the backflow kernel, and the held backflow rate of a
    // resume. Entered by every rank, only when the key listed a node.
    if (swmm_model.driven_active()) driven_outfall_init();

    // Add SWMM data to host vectors after SWMM initialization
    if (swmm_model.num_of_swmm_links > 0) {
      host_vec.push_back(swmm_model.loss.data());
      host_vec.push_back(swmm_model.diameter.data());
      host_vec.push_back(swmm_model.max_depth.data());
      host_vec.push_back(swmm_model.new_depth.data());
      host_vec.push_back(swmm_model.exchange_q.data());
      if (swmm_model.coupled_exchange_end_of_step != 0) {
        host_vec.push_back(swmm_model.coupling_a.data());    // SWMM_COUPLING_A
        host_vec.push_back(swmm_model.coupling_s.data());    // SWMM_COUPLING_S
        host_vec.push_back(swmm_model.coupling_p.data());    // SWMM_COUPLING_P
      }

      host_vec_int.push_back(swmm_model.swmm_pos_arr.data());
      host_vec_int.push_back(swmm_model.swmm_cell_start.data());   // SWMMCELLSTART
      host_vec_int.push_back(swmm_model.swmm_cell_nodes.data());   // SWMMCELLNODES

      // Allocate device memory for SWMM data
      int nbytes_swmm = (sizeof(T) * swmm_model.num_of_swmm_links);
      int nbytes_swmm_int = (sizeof(int) * swmm_model.num_of_swmm_links);

      T *device_loss, *device_diameter, *device_max_depth, *device_new_depth, *device_exchange_q;
      int *device_swmm_pos;

      gpuMalloc((void**)&device_loss, nbytes_swmm);
      gpuMalloc((void**)&device_diameter, nbytes_swmm);
      gpuMalloc((void**)&device_max_depth, nbytes_swmm);
      gpuMalloc((void**)&device_new_depth, nbytes_swmm);
      gpuMalloc((void**)&device_exchange_q, nbytes_swmm);
      gpuMalloc((void**)&device_swmm_pos, nbytes_swmm_int);
      // The per-cell index (cells + 1 offsets, one node index per node).
      int nbytes_cell_start = (sizeof(int) * (swmm_model.num_of_swmm_cells + 1));
      int *device_cell_start, *device_cell_nodes;
      gpuMalloc((void**)&device_cell_start, nbytes_cell_start);
      gpuMalloc((void**)&device_cell_nodes, nbytes_swmm_int);

      device_vec.push_back(device_loss);
      device_vec.push_back(device_diameter);
      device_vec.push_back(device_max_depth);
      device_vec.push_back(device_new_depth);
      device_vec.push_back(device_exchange_q);
      device_vec_int.push_back(device_swmm_pos);
      device_vec_int.push_back(device_cell_start);
      device_vec_int.push_back(device_cell_nodes);

      // Initialize SWMM device data
      gpuMemcpyAsync(device_vec[SWMM_LOSS], host_vec[SWMM_LOSS], nbytes_swmm, gpuMemcpyHostToDevice, streams);
      gpuMemcpyAsync(device_vec[SWMM_DIAMETER], host_vec[SWMM_DIAMETER], nbytes_swmm, gpuMemcpyHostToDevice, streams);
      gpuMemcpyAsync(device_vec[SWMM_MAXD], host_vec[SWMM_MAXD], nbytes_swmm, gpuMemcpyHostToDevice, streams);
      gpuMemcpyAsync(device_vec[SWMM_NEWD], host_vec[SWMM_NEWD], nbytes_swmm, gpuMemcpyHostToDevice, streams);
      gpuMemcpyAsync(device_vec[SWMM_Q], host_vec[SWMM_Q], nbytes_swmm, gpuMemcpyHostToDevice, streams);
      if (swmm_model.coupled_exchange_end_of_step != 0) {
        T *device_coupling_a, *device_coupling_s, *device_coupling_p;
        gpuMalloc((void**)&device_coupling_a, nbytes_swmm);
        gpuMalloc((void**)&device_coupling_s, nbytes_swmm);
        gpuMalloc((void**)&device_coupling_p, nbytes_swmm);
        device_vec.push_back(device_coupling_a);
        device_vec.push_back(device_coupling_s);
        device_vec.push_back(device_coupling_p);
        gpuMemcpyAsync(device_vec[SWMM_COUPLING_A], host_vec[SWMM_COUPLING_A], nbytes_swmm, gpuMemcpyHostToDevice, streams);
        gpuMemcpyAsync(device_vec[SWMM_COUPLING_S], host_vec[SWMM_COUPLING_S], nbytes_swmm, gpuMemcpyHostToDevice, streams);
        gpuMemcpyAsync(device_vec[SWMM_COUPLING_P], host_vec[SWMM_COUPLING_P], nbytes_swmm, gpuMemcpyHostToDevice, streams);
      }
      gpuMemcpyAsync(device_vec_int[SWMMP], host_vec_int[SWMMP], nbytes_swmm_int, gpuMemcpyHostToDevice, streams);
      gpuMemcpyAsync(device_vec_int[SWMMCELLSTART], host_vec_int[SWMMCELLSTART], nbytes_cell_start, gpuMemcpyHostToDevice, streams);
      gpuMemcpyAsync(device_vec_int[SWMMCELLNODES], host_vec_int[SWMMCELLNODES], nbytes_swmm_int, gpuMemcpyHostToDevice, streams);

      if (swmm_model.exchange_hold_active) {
        gpuMalloc((void**)&cap_dev_hold_, nbytes_swmm);
        gpuMalloc((void**)&cap_dev_new_depth_, nbytes_swmm);
        gpuMalloc((void**)&cap_dev_scale_, nbytes_swmm);
      }
    }
#endif
  }
  
  
  template<typename T>
  void triton<T>::read_configuration(std::string cfg_dir, int checkpoint_id)
  {
    if (rank == 0){
      std::cerr << IN "Reading configuration file" << std::endl;
    }

		std::string cfg_path = project_dir + "/" + arglist.input_folder + "/" + CFG_DIR + "/" + DEFAULT_CFG;
    
    if(!(cfg_dir.empty()) && !(StringUtils::is_numeric(cfg_dir)))
    {
      cfg_path = cfg_dir;
    }

    if (checkpoint_id > 0)
    {
			cfg_path = project_dir + "/" + arglist.output_folder + "/" + CFG_DIR + "/config_" + to_string(checkpoint_id) + ".cfg";
    }

    cfg_content = ConfigUtils::file_content_to_string(cfg_path);
    arglist = ConfigUtils::get_args<T>(cfg_content);

    if (rank == 0){
      std::cerr << OK "Configuration file read" << std::endl;
      if (arglist.num_sources == 0)
      {
        std::cerr << DASH "No sources defined" << std::endl;
      }else{
        std::cerr << DASH << arglist.num_sources << " sources defined" << std::endl;
      }

      if (arglist.num_runoffs == 0)
      {
        std::cerr << DASH "No runoff defined" << std::endl;
      }else{
        std::cerr << DASH << arglist.num_runoffs << " runoffs defined" << std::endl;
      }

      if (arglist.num_extbc == 0)
      {
        std::cerr << DASH "No external boundary conditions defined" << std::endl;
      }else{
        std::cerr << DASH << arglist.num_extbc << " external boundary conditions defined" << std::endl;
      }

      if (arglist.time_series_flag == 0)
      {
        std::cerr << DASH "No observation points defined" << std::endl;
      }else{
        std::cerr << DASH << arglist.observation_x_loc.size() << " observation points defined" << std::endl;
      }
    }
  }
  
  
  template<typename T>
  void triton<T>::read_inflows()
  {
    if(arglist.num_sources > 0)
    {   
      if (rank == 0){
        std::cerr << IN "Reading and processing source hydrographs" << std::endl;
      }
      hyg = Hydrograph::hydrograph<T>(arglist.hydrograph_filename);
      hyg.convert_time_hr_to_secs();
      if (rank == 0){
        std::cerr << OK "Sources set" << std::endl;
      }
    }
    
    if (arglist.num_runoffs > 0)
    {
      if (rank == 0){
        std::cerr << IN "Reading and processing runoff rates" << std::endl;
      }
      roff = Hydrograph::hydrograph<T>(arglist.runoff_filename);
      roff.convert_time_hr_to_secs();
      roff.convert_rate_hr_to_secs();
      roff.convert_rate_mm_to_m();
      if (rank == 0){
        std::cerr << OK "Runoff rates set" << std::endl;
      }
    }
  }
  
  
  template<typename T>
  void triton<T>::read_header_dem_files()
  {
    if(strcmp(arglist.input_option.c_str(), "SEQ")==0){

      if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
      {
        dem.load_header_from_dem_file_ascii(arglist.dem_filename);
      }
      else
      {
        dem.load_header_from_dem_file_binary(arglist.dem_filename);
      }
    }else{
      //same subroutine to read the header, but from the header file instead of the full dem file
      //the header will be read from ASCII always, regardless of the input_format
      dem.load_header_from_dem_file_ascii(arglist.header_filename);
    }
    
    org_rows = dem.get_nrows();
    org_cols = dem.get_ncols();
    cell_size = dem.get_cell_size();
  }

  template<typename T>
  void triton<T>::read_matrix_files_sequential()
  {

    if (rank == 0)
    {
      if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
      {
        dem.load_from_ascii_file(org_rows, org_cols, arglist.dem_filename, DEM_HEADER_SIZE);
      }
      else
      {
        dem.load_from_binary_file(org_rows, org_cols, arglist.dem_filename, DEM_HEADER_SIZE);
      }
      dem.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
      dem.set_nrows(dem.get_num_rows());
      dem.set_ncols(dem.get_num_cols());
      
      if(!arglist.open_boundaries){
        dem.set_infinite_walls();
      }else{
        dem.copy_value_into_ghost_cells();
      }

      if(!arglist.n_infile.empty())
      {
        if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
        {
          nin.load_from_ascii_file(org_rows, org_cols, arglist.n_infile);
        }
        else
        {
          nin.load_from_binary_file(org_rows, org_cols, arglist.n_infile);
        }
      }
      else
      {
        nin.resize(org_rows, org_cols);
        nin.zero_fill();
        nin += arglist.const_mann;
      }
      nin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
      nin.copy_value_into_ghost_cells();
      nin.square();
      
      if (arglist.h_infile.size() > 0)
      {
        if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
        {
          hin.load_from_ascii_file(org_rows, org_cols, arglist.h_infile);
        }
        else
        {
          hin.load_from_binary_file(org_rows, org_cols, arglist.h_infile);
        }
        hin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        
        if(arglist.open_boundaries){        
          hin.copy_value_into_ghost_cells();
        }
      }
      if (arglist.qx_infile.size() > 0)
      {
        if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
        {
          uin.load_from_ascii_file(org_rows, org_cols, arglist.qx_infile);
        }
        else
        {
          uin.load_from_binary_file(org_rows, org_cols, arglist.qx_infile);
        }
        uin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        
        if(arglist.open_boundaries){        
          uin.copy_value_into_ghost_cells();
        }

      }
      if (arglist.qy_infile.size() > 0)
      {
        if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
        {
          vin.load_from_ascii_file(org_rows, org_cols, arglist.qy_infile);
        }
        else
        {
          vin.load_from_binary_file(org_rows, org_cols, arglist.qy_infile);
        }
        vin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        
        if(arglist.open_boundaries){        
          vin.copy_value_into_ghost_cells();
        }

      }

      if (arglist.runoff_map.size() > 0)
      {
        if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
        {
          rin.load_from_ascii_file(org_rows, org_cols, arglist.runoff_map);
        }
        else
        {
          rin.load_from_binary_file(org_rows, org_cols, arglist.runoff_map);
        }
        rin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0);
      }
      
      if (arglist.checkpoint_id > 0 && strcmp(arglist.output_option.c_str(), "SEQ") == 0)
      {
        if (rank == 0){
          std::cerr << IN "Reading checkpoint files" << std::endl;
        }
        string temp_num(to_string(arglist.checkpoint_id));
        if (arglist.checkpoint_id < 10)
        {
          temp_num = "0" + temp_num;
        }

				string filedirH(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/H_" + temp_num + "_00.out");
        hot_hin.load_from_binary_file(org_rows, org_cols, filedirH);
        hot_hin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        if(arglist.open_boundaries){        
          hot_hin.copy_value_into_ghost_cells();
        }

				string filedirQX(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/QX_" + temp_num + "_00.out");
        hot_qxin.load_from_binary_file(org_rows, org_cols, filedirQX);
        hot_qxin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        if(arglist.open_boundaries){        
          hot_qxin.copy_value_into_ghost_cells();
        }


				string filedirQY(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/QY_" + temp_num + "_00.out");
        hot_qyin.load_from_binary_file(org_rows, org_cols, filedirQY);
        hot_qyin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        
        if(arglist.open_boundaries){        
          hot_qyin.copy_value_into_ghost_cells();
        }

        
        if (arglist.max_value_print_option.size() > 0)  
        {
					string filedirMaxH(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/MH_" + temp_num + "_00.out");
          hot_max_value_h.load_from_binary_file(org_rows, org_cols, filedirMaxH);
          hot_max_value_h.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
          if(arglist.open_boundaries){        
            hot_max_value_h.copy_value_into_ghost_cells();
          }

        }
        
        if (rank == 0){
          std::cerr << OK "Checkpoint files read" << std::endl;
        }

      }
    }
  }


  template<typename T>
  void triton<T>::read_matrix_files_parallel()
  {

    int lrows = pd.part_dims[rank].first - 2 * GHOST_CELL_PADDING;
    int lcols = pd.part_dims[rank].second - 2 * GHOST_CELL_PADDING;

    //regular decomposition, just from dem, mann and rmap. In the usual case they match lrows and lcols. They will only differ for dynamic domain decomposition
    int lrows1 = pd_aux.part_dims[rank].first - 2 * GHOST_CELL_PADDING;
    int lcols1 = pd_aux.part_dims[rank].second - 2 * GHOST_CELL_PADDING;
    
    string temp_rank(to_string(rank));
    if (rank < 10)
    {
      temp_rank = "0" + temp_rank;
    }

    string filedir_dem(arglist.dem_filename + "_" + temp_rank + ".dem");
    if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
    {
      sub_dem.load_from_ascii_file(lrows1, lcols1, filedir_dem, 0); //0 is because there is no header_dem_size in parallel reading. The header is in a separate file    
    }
    else
    {
      sub_dem.load_from_binary_file(lrows1, lcols1, filedir_dem); //the binary reading always have two values at the beginnig with the number of rows and columns.
    }

    sub_dem.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
    
    if (arglist.checkpoint_id > 0 && size > 1 && strcmp(arglist.domain_decomposition.c_str(), TYPE_DYNAMIC)==0){
      //we need to call out.init to have all the information in the struct out that is used afterwards. we need (lrows1,lcols1) plus the ghost cells as arguments 
      //since the subroutine workis with the full subdomain (including ghost cells)
			T xll = sub_dem.get_xll_corner();
			T yll = sub_dem.get_yll_corner();
			T cellsize = sub_dem.get_cell_size();
			
			out.init(lrows1+2 * GHOST_CELL_PADDING, lcols1+2 * GHOST_CELL_PADDING, xll, yll, cellsize, rank, size, project_dir, arglist.output_folder, arglist.outfile_pattern, arglist.time_series_flag, cfg_content, arglist.output_option);
      if (rank == 0)
      {
        MPI_Gatherv(sub_dem.get_address_at(0, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      else
      {
        MPI_Gatherv(sub_dem.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      //now in out.total_data_arr we have the full dem that we have to partition according to the last state in the dynamic decomposition
      sub_dem.resize(1,1);
      sub_dem = MpiUtils::scatter_exchange(out.total_data_arr, pd, rank);
    }
    
    rows = sub_dem.get_num_rows();
    cols = sub_dem.get_num_cols();
    
    sub_dem.set_nrows(sub_dem.get_num_rows());
    sub_dem.set_ncols(sub_dem.get_num_cols());
    sub_dem.set_cell_size(dem.get_cell_size());
    sub_dem.set_xll_corner(dem.get_xll_corner());
    sub_dem.set_yll_corner(dem.get_yll_corner());
    sub_dem.set_no_data_value(dem.get_no_data_value());

    if(!arglist.open_boundaries){
      sub_dem.set_infinite_walls();
    }else{
      sub_dem.copy_value_into_ghost_cells();
    }

    MpiUtils::exchange(sub_dem.begin(), rows, cols, rank, size, USE_MATRIX);
    MPI_Barrier(ENSIFY_COMM_WORLD);

    if(!arglist.n_infile.empty())
    {
      string filedir_nin(arglist.n_infile + "_" + temp_rank + ".mann");
      
      if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
      {
        sub_nin.load_from_ascii_file(lrows1, lcols1, filedir_nin);
      }
      else
      {
        sub_nin.load_from_binary_file(lrows1, lcols1, filedir_nin);
      }
    }
    else
    {
      //if there is no manning file we still have to build the sub_nin matrices with lrows1,lcols1 . We can just do it with lrows,lcols and do nothing for the dynamic decomposition 
      sub_nin.resize(lrows, lcols);
      sub_nin.zero_fill();
      sub_nin += arglist.const_mann;
    }
    sub_nin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);

    if (arglist.checkpoint_id > 0 && size > 1 && strcmp(arglist.domain_decomposition.c_str(), TYPE_DYNAMIC)==0 && !arglist.n_infile.empty()){
      //note that we do this just in the case of the user provided with a mann file. If it is a constant number we don't have to do it since we assigned correctly the size using lrows,lcols
      if (rank == 0)
      {
        MPI_Gatherv(sub_nin.get_address_at(0, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      else
      {
        MPI_Gatherv(sub_nin.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      //now in out.total_data_arr we have the full nin that we have to partition according to the last state in the dynamic decomposition
      sub_nin.resize(1,1);
      sub_nin = MpiUtils::scatter_exchange(out.total_data_arr, pd, rank);

    }

    sub_nin.copy_value_into_ghost_cells();
    sub_nin.square();

    MpiUtils::exchange(sub_nin.begin(), rows, cols, rank, size, USE_MATRIX);
    MPI_Barrier(ENSIFY_COMM_WORLD);


    if (arglist.h_infile.size() > 0)
    {
      string filedir_hin(arglist.h_infile + "_" + temp_rank + ".out");

      if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
      {
        sub_hin.load_from_ascii_file(lrows, lcols, filedir_hin);
      }
      else
      {
        sub_hin.load_from_binary_file(lrows, lcols, filedir_hin);
      }

      sub_hin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
      
      if(arglist.open_boundaries){        
        sub_hin.copy_value_into_ghost_cells();
      }
      
      MpiUtils::exchange(sub_hin.begin(), rows, cols, rank, size, USE_MATRIX);
      MPI_Barrier(ENSIFY_COMM_WORLD);
    
    }

    if (arglist.qx_infile.size() > 0)
    {
      string filedir_qxin(arglist.qx_infile + "_" + temp_rank + ".out");

      if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
      {
        sub_qxin.load_from_ascii_file(lrows, lcols, filedir_qxin);
      }
      else
      {
        sub_qxin.load_from_binary_file(lrows, lcols, filedir_qxin);
      }
      sub_qxin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
      
      if(arglist.open_boundaries){        
        sub_qxin.copy_value_into_ghost_cells();
      }
      MpiUtils::exchange(sub_qxin.begin(), rows, cols, rank, size, USE_MATRIX);
      MPI_Barrier(ENSIFY_COMM_WORLD);


    }

    if (arglist.qy_infile.size() > 0)
    {
      string filedir_qyin(arglist.qy_infile + "_" + temp_rank + ".out");

      if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
      {
        sub_qyin.load_from_ascii_file(lrows, lcols, filedir_qyin);
      }
      else
      {
        sub_qyin.load_from_binary_file(lrows, lcols, filedir_qyin);
      }
      sub_qyin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
      
      if(arglist.open_boundaries){        
        sub_qyin.copy_value_into_ghost_cells();
      }
      MpiUtils::exchange(sub_qyin.begin(), rows, cols, rank, size, USE_MATRIX);
      MPI_Barrier(ENSIFY_COMM_WORLD);

    }

    if (arglist.runoff_map.size() > 0)
    {
      string filedir_rmap(arglist.runoff_map + "_" + temp_rank + ".rmap");

      if (strcmp(arglist.input_format.c_str(), "ASC") == 0)
      {
        sub_rin.load_from_ascii_file(lrows1, lcols1, filedir_rmap);
      }
      else
      {
        sub_rin.load_from_binary_file(lrows1, lcols1, filedir_rmap);
      }
      sub_rin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0);

      if (arglist.checkpoint_id > 0 && size > 1 && strcmp(arglist.domain_decomposition.c_str(), TYPE_DYNAMIC)==0){
        
        if (rank == 0)
        {
          MPI_Gatherv(sub_rin.get_address_at(0, 0), out.cur_proc_data_size, MPI_INTEGER, out.total_data_arr_int, out.recvcounts, out.displs, MPI_INTEGER, 0, ENSIFY_COMM_WORLD);
        }
        else
        {
          MPI_Gatherv(sub_rin.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_INTEGER, out.total_data_arr_int, out.recvcounts, out.displs, MPI_INTEGER, 0, ENSIFY_COMM_WORLD);
        }
        sub_rin.resize(1,1);
        sub_rin = MpiUtils::scatter_exchange_int(out.total_data_arr_int, pd, rank);

      }

      sub_rin.copy_value_into_ghost_cells();

	//not neccesary to exchange. Otherwise a new function should be done because MpiUtils::exchange works with real numbers
      //MpiUtils::exchange(sub_rin.begin(), rows, cols, rank, size, USE_MATRIX);
      //MPI_Barrier(ENSIFY_COMM_WORLD);
    }

    if (arglist.checkpoint_id > 0)
    {
      if (rank == 0){
        std::cerr << IN "Reading checkpoint files" << std::endl;
      }
      string temp_num(to_string(arglist.checkpoint_id));
      if (arglist.checkpoint_id < 10)
      {
        temp_num = "0" + temp_num;
      }

			string filedirH(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/H_" + temp_num + "_" + temp_rank + ".out");
      sub_hot_hin.load_from_binary_file(lrows, lcols, filedirH);
      sub_hot_hin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
      if(arglist.open_boundaries){        
        sub_hot_hin.copy_value_into_ghost_cells();
      }

			string filedirQX(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/QX_" + temp_num + "_" + temp_rank + ".out");
      sub_hot_qxin.load_from_binary_file(lrows, lcols, filedirQX);
      sub_hot_qxin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
      if(arglist.open_boundaries){        
        sub_hot_qxin.copy_value_into_ghost_cells();
      }


			string filedirQY(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/QY_" + temp_num + "_" + temp_rank + ".out");
      sub_hot_qyin.load_from_binary_file(lrows, lcols, filedirQY);
      sub_hot_qyin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
      
      if(arglist.open_boundaries){        
        sub_hot_qyin.copy_value_into_ghost_cells();
      }

      MpiUtils::exchange(sub_hot_hin.begin(), rows, cols, rank, size, USE_MATRIX);
      MPI_Barrier(ENSIFY_COMM_WORLD);
      MpiUtils::exchange(sub_hot_qxin.begin(), rows, cols, rank, size, USE_MATRIX);
      MPI_Barrier(ENSIFY_COMM_WORLD);
      MpiUtils::exchange(sub_hot_qyin.begin(), rows, cols, rank, size, USE_MATRIX);
      MPI_Barrier(ENSIFY_COMM_WORLD);

      
      if (arglist.max_value_print_option.size() > 0)  
      {
				string filedirMaxH(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/MH_" + temp_num + "_" + temp_rank + ".out");
        sub_max_value_h.load_from_binary_file(lrows, lcols, filedirMaxH);
        sub_max_value_h.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        if(arglist.open_boundaries){        
          sub_max_value_h.copy_value_into_ghost_cells();
        }

      }
      
      if (rank == 0){
        std::cerr << OK "Checkpoint files read" << std::endl;
      }

    }

    //overwrite hin, qxin, qyin 
    if (arglist.checkpoint_id > 0)
    {
      sub_hin = sub_hot_hin;
      sub_qxin = sub_hot_qxin;
      sub_qyin = sub_hot_qyin;
      
      if (arglist.max_value_print_option.size() <= 0) 
      {
        sub_max_value_h = sub_hin;
      }
    }
    else
    {
      Matrix::matrix<T> values(rows, cols);
      values.zero_fill();

      if (arglist.h_infile.size() <= 0)
      {
        sub_hin = values;
      }
      if (arglist.qx_infile.size() <= 0)
      {
        sub_qxin = values;
      }
      if (arglist.qy_infile.size() <= 0)
      {
        sub_qyin = values;
      }
      
      sub_max_value_h = sub_hin;
    }

		//modify ghost values that contains any sort of external boundary condition
		if (num_of_extbc > 0 && num_extbc_cells > 0){
			for(int i=0;i<num_extbc_cells;i++){
				int ii = host_relative_bc_index[i];
				int ix = (ii / cols);	//row id
				int iy = (ii % cols);	//col id
				bool
				is_top = (ix == 1),
				is_btm = (ix == rows - 2),
				is_lt = (iy == 1),
				is_rt = (iy == cols - 2);

				if(is_lt){ //west
					sub_dem.set_value(ii-1, sub_dem.get_value(ii));
					sub_hin.set_value(ii-1, sub_hin.get_value(ii));
					sub_qxin.set_value(ii-1, sub_qxin.get_value(ii));
					sub_qyin.set_value(ii-1, sub_qyin.get_value(ii));
				}
				if(is_rt){ //east
					sub_dem.set_value(ii+1, sub_dem.get_value(ii));
					sub_hin.set_value(ii+1, sub_hin.get_value(ii));
					sub_qxin.set_value(ii+1, sub_qxin.get_value(ii));
					sub_qyin.set_value(ii+1, sub_qyin.get_value(ii));
				}
				if (rank == 0 && is_top){ //north
					sub_dem.set_value(ii-cols, sub_dem.get_value(ii));
					sub_hin.set_value(ii-cols, sub_hin.get_value(ii));
					sub_qxin.set_value(ii-cols, sub_qxin.get_value(ii));
					sub_qyin.set_value(ii-cols, sub_qyin.get_value(ii));
				}
				if (rank == size - 1 && is_btm) //south
				{
					sub_dem.set_value(ii+cols, sub_dem.get_value(ii));
					sub_hin.set_value(ii+cols, sub_hin.get_value(ii));
					sub_qxin.set_value(ii+cols, sub_qxin.get_value(ii));
					sub_qyin.set_value(ii+cols, sub_qyin.get_value(ii));
				}
			
			}	
		}



    if (rank == 0){
      std::cerr << OK "Data read in parallel" << std::endl;
    }


  }



  
  
  template<typename T>
  void triton<T>::process_source_locations()
  {
    num_of_src = 0;
    std::vector<int> src_rows, src_cols;
    Constants::sources_list_t source_cells;
    std::vector<int> relative_src_index;
    
    if(arglist.num_sources > 0)
    {
      std::vector<T> src_x = arglist.src_x_loc;
      std::vector<T> src_y = arglist.src_y_loc;

      int num_sources = arglist.num_sources;
      src_rows.assign(num_sources, 0);
      src_cols.assign(num_sources, 0);

      for (int i = 0; i < num_sources; ++i)
      {
        src_cols[i] = calc_src_col(src_x[i], dem.get_xll_corner(), dem.get_cell_size());
        src_rows[i] = calc_src_row(src_y[i], dem.get_yll_corner(), dem.get_cell_size(), org_rows);
        
        if(src_cols[i] >= org_cols || src_rows[i] >= org_rows || src_cols[i]<0 || src_rows[i]<0){
          std::cerr << ERROR "Source " << i+1  << " is out of bounds" << std::endl;
          exit(EXIT_FAILURE);
        }
      }

      for (int i = 0; i < arglist.num_sources; ++i)
      {
        int srank = 0;
        int prev_rows_sum = 0;

        if(size > 1){
          int source_row = src_rows[i];
          int rows_sum = pd.part_dims[0].first - 2 * GHOST_CELL_PADDING;
          
          if(source_row >= rows_sum){
            for(int j=1; j<size; j++){
              prev_rows_sum = rows_sum;
              rows_sum += pd.part_dims[j].first - 2 * GHOST_CELL_PADDING;
              if(source_row < rows_sum){
                srank = j;
                break;
              }
            }
          }
        }
        src_rows[i] = src_rows[i] - prev_rows_sum + GHOST_CELL_PADDING;
        src_cols[i] = src_cols[i] + GHOST_CELL_PADDING;
        
        if (rank == srank)
        {
          relative_src_index.push_back(i);
          
          std::pair<int, int> scell(src_rows[i], src_cols[i]);
          source_cells.push_back(scell);

          num_of_src++;
        }
      }
    }
    
    host_src_pos_arr_size = num_of_src;
    if (host_src_pos_arr_size == 0)
    {
      host_src_pos_arr_size = 1;
    }
    host_src_pos_arr = new int[host_src_pos_arr_size];
    for (int i = 0; i < host_src_pos_arr_size; i++)
    {
      host_src_pos_arr[i] = 0;
    }

    for (int i = 0; i<num_of_src; i++)
    {
      std::pair<int, int> pair = source_cells[i];
      host_src_pos_arr[i] = pair.first*(org_cols+2*GHOST_CELL_PADDING) + pair.second;
    }

    host_hyg_time_arr_size = 1;
    if(num_of_src > 0)
    {
      host_hyg_time_arr_size = hyg.get_num_inflow_rows();
    }
    
    host_hyg_time_arr = new T[host_hyg_time_arr_size];
    
    host_hyg_val_arr_size = host_hyg_time_arr_size*host_src_pos_arr_size;
    host_hyg_val_arr = new T[host_hyg_val_arr_size];
    if(num_of_src > 0)
    {
      for (int i = 0; i < host_hyg_time_arr_size; i++)
      {
        host_hyg_time_arr[i] = hyg.get_time_at(i);
        
        for (int j = 0; j < num_of_src; j++)
        {
          int src_number = relative_src_index[j] + 1;
          host_hyg_val_arr[i*num_of_src + j] = hyg.get_flow_at(i, src_number);
        }
      }
    }
    else
    {
      host_hyg_time_arr[0] = 0.0;
      host_hyg_val_arr[0] = 0.0;
    }
  }
  
  
  template<typename T>
  void triton<T>::process_observation_cells()
  {

    num_of_obs_points = 0;

    if (arglist.time_series_flag)
    {
      std::vector<T> observation_x = arglist.observation_x_loc;
      std::vector<T> observation_y = arglist.observation_y_loc;

      int num_observation_loc_global = observation_x.size();
      std::vector<int> observation_rows, observation_cols;

      observation_rows.assign(num_observation_loc_global, 0);
      observation_cols.assign(num_observation_loc_global, 0);

      for (int i = 0; i < num_observation_loc_global; ++i)
      {
        observation_cols[i] = calc_src_col(observation_x[i], dem.get_xll_corner(), dem.get_cell_size());
        observation_rows[i] = calc_src_row(observation_y[i], dem.get_yll_corner(), dem.get_cell_size(), org_rows);
        
        if(observation_cols[i] >= org_cols || observation_rows[i] >= org_rows || observation_cols[i]<0 || observation_rows[i]<0){
          std::cerr << ERROR "Observation " << i+1  << " is out of bounds" << std::endl;
        }
        std::pair<int, int> scell(observation_rows[i]+ GHOST_CELL_PADDING, observation_cols[i]+ GHOST_CELL_PADDING);
        observation_cells_global.push_back(scell);

      }


      for (int i = 0; i < num_observation_loc_global; ++i)
      {
        int srank = 0;
        int prev_rows_sum = 0;

        if(size > 1){
          int observation_row = observation_rows[i];
          int rows_sum = pd.part_dims[0].first - 2 * GHOST_CELL_PADDING;
          
          if(observation_row >= rows_sum){
            for(int j=1; j<size; j++){
              prev_rows_sum = rows_sum;
              rows_sum += pd.part_dims[j].first - 2 * GHOST_CELL_PADDING;
              if(observation_row < rows_sum){
                srank = j;
                break;
              }
            }
          }
        }
        observation_rows[i] = observation_rows[i] - prev_rows_sum + GHOST_CELL_PADDING;
        observation_cols[i] = observation_cols[i] + GHOST_CELL_PADDING;
        
        if (rank == srank)
        {
          relative_obs_index.push_back(i);
          std::pair<int, int> scell(observation_rows[i], observation_cols[i]);
          observation_cells.push_back(scell);
          num_of_obs_points++;
        }
      }
			host_obs_cells_size = num_of_obs_points;
			//copy to host_relative_obs_index
			host_relative_obs_index = new int[num_of_obs_points];
			for (int i = 0; i < num_of_obs_points; i++) {
   	 			host_relative_obs_index[i] = observation_cells[i].first * (org_cols + 2 * GHOST_CELL_PADDING) + observation_cells[i].second;
			}

		}else{
			//just for the prupose of allocating the memory
			host_obs_cells_size = 1;
			host_relative_obs_index = new int[1];
			host_relative_obs_index[0] = 0; //the only observation cell is the first one
    }

  }
  
  
  template<typename T>
  void triton<T>::process_boundary_condition()
  {
    int num_extbc = 1;
    if(arglist.num_extbc > 0) num_extbc = arglist.num_extbc;
    ExtBC::extBC<T> extbc[num_extbc];
    vector<int> *relative_bc_index = new vector<int> [size];
    
    if (arglist.num_extbc > 0)
    {
      for(int i=0; i<arglist.num_extbc; i++){
        extbc[i] = ExtBC::extBC<T>(arglist.extbc_fname[i], arglist.extbc_bctype[i]);
        if(arglist.extbc_bctype[i]==1){
          extbc[i].convert_to_secs();
        }
      }
      
      for(int i=0; i<arglist.num_extbc; i++){
        extbc[i].extreme_cols.assign(2, 0); //there are two points per extbc
        extbc[i].extreme_rows.assign(2, 0); //there are two points per extbc
        
        T extreme_x1 = arglist.extbc_x1_loc[i];
        T extreme_y1 = arglist.extbc_y1_loc[i];
        T extreme_x2 = arglist.extbc_x2_loc[i];
        T extreme_y2 = arglist.extbc_y2_loc[i];

        extbc[i].extreme_cols[0] = calc_src_col(extreme_x1, dem.get_xll_corner(), dem.get_cell_size());
        extbc[i].extreme_rows[0] = calc_src_row(extreme_y1, dem.get_yll_corner(), dem.get_cell_size(), org_rows);
        extbc[i].extreme_cols[1] = calc_src_col(extreme_x2, dem.get_xll_corner(), dem.get_cell_size());
        extbc[i].extreme_rows[1] = calc_src_row(extreme_y2, dem.get_yll_corner(), dem.get_cell_size(), org_rows); 

        extbc[i].ncells=extbc[i].check_extreme_extbc(extbc[i].extreme_cols,extbc[i].extreme_rows,org_cols,org_rows);
        extbc[i].ncells_local=0;
      }
      
      for(int i=0; i<arglist.num_extbc; i++){
        extbc[i].create_involved_cells(extbc[i].extreme_cols,extbc[i].extreme_rows,org_cols,org_rows,arglist.extbc_bctype[i]);
        if(strcmp(arglist.input_option.c_str(), "SEQ")==0){
          if(rank==0){
		dem.copy_value_into_ghost_cells_location(extbc[i].i_rows,extbc[i].i_cols,extbc[i].ncells, extbc[i].location);
          }
        }else{
          //in parallel input mode, we cannot copy the elevation into ghost cells because the sub_dem files haven't been loaded yet. It's done after while reading in parallel        
        }
      }
      
      for(int i=0; i<arglist.num_extbc; i++){
        for(int j=0; j<extbc[i].ncells; j++){
          int srank = 0;
          int prev_rows_sum = 0;
          int cell_row = extbc[i].i_rows[j];
          if(size > 1){
            int rows_sum = pd.part_dims[0].first - 2 * GHOST_CELL_PADDING;
            if(cell_row >= rows_sum){
              for(int k=1; k<size; k++){
                prev_rows_sum = rows_sum;
                rows_sum += pd.part_dims[k].first - 2 * GHOST_CELL_PADDING;
                if(cell_row < rows_sum){
                  srank = k;
                  break;
                }
              }
            }
          }
          cell_row = cell_row - prev_rows_sum + GHOST_CELL_PADDING;
          int new_index = cell_row * (org_cols+2*GHOST_CELL_PADDING) + extbc[i].i_cols[j]+GHOST_CELL_PADDING;
          relative_bc_index[srank].push_back(new_index);
          if (rank == srank){
            extbc[i].ncells_local++;
          }

        }
      }
    }
    
    num_of_extbc = arglist.num_extbc;
    num_extbc_cells = relative_bc_index[rank].size();
    
    host_bc_cells_size = 0;
    if (num_of_extbc > 0)
    {
      for(int i=0; i<num_of_extbc; i++){
        host_bc_cells_size += extbc[i].ncells_local;
      }
    }else{
      host_bc_cells_size = 1;
    }

    host_relative_bc_index = new int[max(host_bc_cells_size,1)];
    host_bc_type = new int[max(host_bc_cells_size,1)];
    host_bc_start_index = new int[max(host_bc_cells_size,1)];
    host_bc_nrows_vars = new int[max(host_bc_cells_size,1)];

    if (num_of_extbc > 0)
    {
      int moving_index = 0;
      int start_index = 0;
      for(int i=0; i<num_of_extbc; i++){
        int extbc_num_rows=extbc[i].get_num_rows();
        for(int j=0; j<extbc[i].ncells_local; j++){
          host_relative_bc_index[moving_index+j] = relative_bc_index[rank][moving_index+j];
          host_bc_type[moving_index+j] = arglist.extbc_bctype[i];
          host_bc_start_index[moving_index+j] = start_index;
          host_bc_nrows_vars[moving_index+j] = extbc_num_rows;
        }
        start_index +=extbc_num_rows;
        moving_index += extbc[i].ncells_local;
      }
    }
    
    host_bc_vars_arr_size = 0;
    if (num_of_extbc > 0)
    {
      for(int i=0; i<num_of_extbc; i++){
        host_bc_vars_arr_size += extbc[i].get_num_rows();
      }
    }else{
      host_bc_vars_arr_size = 1;
    }


    host_extbc_var1_arr = new T[host_bc_vars_arr_size];
    host_extbc_var2_arr = new T[host_bc_vars_arr_size];

    if (num_of_extbc > 0)
    {
      int moving_index2 = 0;
      for(int i=0; i<num_of_extbc; i++){
        int extbc_num_rows=extbc[i].get_num_rows();
        for (int j = 0; j < extbc_num_rows; j++)
        {
          host_extbc_var1_arr[moving_index2+j] = extbc[i].get_var1_at(j);
          host_extbc_var2_arr[moving_index2+j] = extbc[i].get_var2_at(j);
        }
        moving_index2 += extbc_num_rows;
      }

    }else{
      host_extbc_var1_arr[0]=0.0;
      host_extbc_var2_arr[0]=0.0;
    }
    
    delete[] relative_bc_index;
  }


  template<typename T>
  void triton<T>::partition_matrix_files()
  {

    //Note that the first partitioning at the beginning of the simulation is homogeneous (static) 
    if(size > 1 && rank == 0){
      std::cerr << IN "Creating partition data" << std::endl;
    }

    if(size > 1)
    {
      sub_dem = MpiUtils::scatter_exchange(dem.get_data(), pd, rank);
      sub_nin = MpiUtils::scatter_exchange(nin.get_data(), pd, rank);
    }
    else
    {
      sub_dem = dem;
      sub_nin = nin;
    }
    
    rows = sub_dem.get_num_rows();
    cols = sub_dem.get_num_cols();
    
    sub_dem.set_nrows(sub_dem.get_num_rows());
    sub_dem.set_ncols(sub_dem.get_num_cols());
    sub_dem.set_cell_size(dem.get_cell_size());
    sub_dem.set_xll_corner(dem.get_xll_corner());
    sub_dem.set_yll_corner(dem.get_yll_corner());
    sub_dem.set_no_data_value(dem.get_no_data_value());
    
    if(arglist.runoff_map.size() > 0)
    {
      if(size > 1)
      {
        sub_rin = MpiUtils::scatter_exchange_int(rin.get_data(), pd, rank);
      }
      else
      {
        sub_rin = rin;
      }
    }
    
    if(arglist.h_infile.size() > 0)
    {
      if(size > 1)
      {
        sub_hin = MpiUtils::scatter_exchange(hin.get_data(), pd, rank);
      }
      else
      {
        sub_hin = hin;
      }
    }
    
    if(arglist.qx_infile.size() > 0)
    {
      if(size > 1)
      {
        sub_qxin = MpiUtils::scatter_exchange(uin.get_data(), pd, rank);
      }
      else
      {
        sub_qxin = uin;
      }
    }
    
    if(arglist.qy_infile.size() > 0)
    {
      if(size > 1)
      {
        sub_qyin = MpiUtils::scatter_exchange(vin.get_data(), pd, rank);
      }
      else
      {
        sub_qyin = vin;
      }
    }
  
    if (arglist.checkpoint_id > 0)
    {
      if(strcmp(arglist.output_option.c_str(), "SEQ") == 0)
      {
        if(size > 1)
        {
          sub_hot_hin = MpiUtils::scatter_exchange(hot_hin.get_data(), pd, rank);
          sub_hot_qxin = MpiUtils::scatter_exchange(hot_qxin.get_data(), pd, rank);
          sub_hot_qyin = MpiUtils::scatter_exchange(hot_qyin.get_data(), pd, rank);
          
          if (arglist.max_value_print_option.size() > 0)  
          {
            sub_max_value_h = MpiUtils::scatter_exchange(hot_max_value_h.get_data(), pd, rank);
          }
        }
        else
        {
          sub_hot_hin = hot_hin;
          sub_hot_qxin = hot_qxin;
          sub_hot_qyin = hot_qyin;
          
          if (arglist.max_value_print_option.size() > 0)  
          {
            sub_max_value_h = hot_max_value_h;
          }
        }
      }
      else
      {
        string temp_num(to_string(arglist.checkpoint_id));
        if (arglist.checkpoint_id < 10)
        {
          temp_num = "0" + temp_num;
        }
        
        string temp_rank(to_string(rank));
        if (rank < 10)
        {
          temp_rank = "0" + temp_rank;
        }

        int host_dem_original_row = rows - 2 * GHOST_CELL_PADDING;
        int host_dem_original_col = cols - 2 * GHOST_CELL_PADDING;

				string filedirH(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/H_" + temp_num + "_" + temp_rank + ".out");
        sub_hot_hin.load_from_binary_file(host_dem_original_row, host_dem_original_col, filedirH);
        sub_hot_hin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        if(arglist.open_boundaries){        
          sub_hot_hin.copy_value_into_ghost_cells();
        }
				string filedirU(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/QX_" + temp_num + "_" + temp_rank + ".out");
        sub_hot_qxin.load_from_binary_file(host_dem_original_row, host_dem_original_col, filedirU);
        sub_hot_qxin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        if(arglist.open_boundaries){        
          sub_hot_qxin.copy_value_into_ghost_cells();
        }
				string filedirV(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/QY_" + temp_num + "_" + temp_rank + ".out");
        sub_hot_qyin.load_from_binary_file(host_dem_original_row, host_dem_original_col, filedirV);
        sub_hot_qyin.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
        if(arglist.open_boundaries){        
          sub_hot_qyin.copy_value_into_ghost_cells();
        }
        MpiUtils::exchange(sub_hot_hin.begin(), rows, cols, rank, size, USE_MATRIX);
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MpiUtils::exchange(sub_hot_qxin.begin(), rows, cols, rank, size, USE_MATRIX);
        MPI_Barrier(ENSIFY_COMM_WORLD);
        MpiUtils::exchange(sub_hot_qyin.begin(), rows, cols, rank, size, USE_MATRIX);
        MPI_Barrier(ENSIFY_COMM_WORLD);
        
        if (arglist.max_value_print_option.size() > 0)  
        {
					string filedirMaxH(project_dir + "/" + arglist.output_folder + "/" + BIN_DIR + "/MH_" + temp_num + "_" + temp_rank + ".out");
          sub_max_value_h.load_from_binary_file(host_dem_original_row, host_dem_original_col, filedirMaxH);
          sub_max_value_h.add_ghost_cells(GHOST_CELL_PADDING, GHOST_CELL_PADDING, 0.0);
          if(arglist.open_boundaries){        
            sub_max_value_h.copy_value_into_ghost_cells();
          }
        }
      }
    }

    //overwrite hin, qxin, qyin 
    if (arglist.checkpoint_id > 0)
    {
      sub_hin = sub_hot_hin;
      sub_qxin = sub_hot_qxin;
      sub_qyin = sub_hot_qyin;
      
      if (arglist.max_value_print_option.size() <= 0) 
      {
        sub_max_value_h = sub_hin;
      }
    }
    else
    {
      Matrix::matrix<T> values(rows, cols);
      values.zero_fill();

      if (arglist.h_infile.size() <= 0)
      {
        sub_hin = values;
      }
      if (arglist.qx_infile.size() <= 0)
      {
        sub_qxin = values;
      }
      if (arglist.qy_infile.size() <= 0)
      {
        sub_qyin = values;
      }
      
      sub_max_value_h = sub_hin;
    }

		//modify ghost values that contains any sort of external boundary condition
		if (num_of_extbc > 0 && num_extbc_cells > 0){
			for(int i=0;i<num_extbc_cells;i++){
				int ii = host_relative_bc_index[i];
				int ix = (ii / cols);	//row id
				int iy = (ii % cols);	//col id
				bool
				is_top = (ix == 1),
				is_btm = (ix == rows - 2),
				is_lt = (iy == 1),
				is_rt = (iy == cols - 2);

				if(is_lt){ //west
					sub_dem.set_value(ii-1, sub_dem.get_value(ii));
					sub_hin.set_value(ii-1, sub_hin.get_value(ii));
					sub_qxin.set_value(ii-1, sub_qxin.get_value(ii));
					sub_qyin.set_value(ii-1, sub_qyin.get_value(ii));
				}
				if(is_rt){ //east
					sub_dem.set_value(ii+1, sub_dem.get_value(ii));
					sub_hin.set_value(ii+1, sub_hin.get_value(ii));
					sub_qxin.set_value(ii+1, sub_qxin.get_value(ii));
					sub_qyin.set_value(ii+1, sub_qyin.get_value(ii));
				}
				if (rank == 0 && is_top){ //north
					sub_dem.set_value(ii-cols, sub_dem.get_value(ii));
					sub_hin.set_value(ii-cols, sub_hin.get_value(ii));
					sub_qxin.set_value(ii-cols, sub_qxin.get_value(ii));
					sub_qyin.set_value(ii-cols, sub_qyin.get_value(ii));
				}
				if (rank == size - 1 && is_btm) //south
				{
					sub_dem.set_value(ii+cols, sub_dem.get_value(ii));
					sub_hin.set_value(ii+cols, sub_hin.get_value(ii));
					sub_qxin.set_value(ii+cols, sub_qxin.get_value(ii));
					sub_qyin.set_value(ii+cols, sub_qyin.get_value(ii));
				}
			
			}	
		}

    if(size > 1 && rank == 0){
      std::cerr << OK "Data has been partitioned: " << arglist.domain_decomposition << " domain decomposition" <<std::endl;
    }

  }


  template<typename T>
  void triton<T>::process_runoff()
  {
    if (arglist.num_runoffs > 0)
    {
      index_row_runoff = 0;
      for (int j = 0; j < roff.get_num_inflow_rows() - 1; j++)
      {
        if (simtime > roff.get_time_at(j) && simtime <= roff.get_time_at(j + 1))
        {
          index_row_runoff = j;
        }
      }
    }

    int num_runoffs_temp = arglist.num_runoffs;
    if (num_runoffs_temp == 0)
    {
      num_runoffs_temp = 1;
    }
    
    int runoff_row_size_temp = 1;
    if (arglist.num_runoffs > 0)
    {
      runoff_row_size_temp = roff.get_num_inflow_rows();
    }
    host_runoff_id_arr = new int[rows * cols];
    host_runoff_intensity_arr_size = num_runoffs_temp * runoff_row_size_temp;
    host_runoff_intensity_arr = new T[host_runoff_intensity_arr_size];

    for (int j = 0; j < rows * cols; j++)
    {
      if (arglist.num_runoffs > 0)
      {
        host_runoff_id_arr[j] = sub_rin.get_value(j);
      }
      else
      {
        host_runoff_id_arr[j] = -1;
      }
    }

    for (int j = 0; j < num_runoffs_temp * runoff_row_size_temp; j++)
    {
      host_runoff_intensity_arr[j] = 0.0;
    }
    
    
    if (arglist.num_runoffs > 0)
    {
      for (int j = 0; j < arglist.num_runoffs; j++)
      {
        for (int k = 0; k < roff.get_num_inflow_rows(); k++)
        {
          host_runoff_intensity_arr[j*roff.get_num_inflow_rows() + k] = roff.get_flow_at(k, j + 1);
        }
      }
    }         

  }


  template<typename T>
  void triton<T>::create_host_aux_vectors()
  {
    host_halo_arr_size = 12 * cols*GHOST_CELL_PADDING;
    host_halo_arr = new T[host_halo_arr_size];
    for (int i = 0; i < host_halo_arr_size; i++)
    {
      host_halo_arr[i] = 0.0;
    }

    host_sqrth_arr = new T[rows * cols];
    for (int j = 0; j < rows * cols; j++)
    {
      host_sqrth_arr[j] = 0.0;
    }
    
    host_reduce_dt_arr_sz = rows * cols;
    
    host_dt_values_arr = new T[host_reduce_dt_arr_sz];
    for (int i = 0; i < host_reduce_dt_arr_sz; i++)
    {
      host_dt_values_arr[i] = 0.0;
    }
    
    
    host_rhsh0 = new T[rows*cols];
    host_rhsh1 = new T[rows*cols];
    host_rhsqx0 = new T[rows*cols];
    host_rhsqx1 = new T[rows*cols];
    host_rhsqy0 = new T[rows*cols];
    host_rhsqy1 = new T[rows*cols];

    for (int i = 0; i < rows*cols; i++)
    {
      host_rhsh0[i] = 0.0;
      host_rhsh1[i] = 0.0;
      host_rhsqx0[i] = 0.0;
      host_rhsqx1[i] = 0.0;
      host_rhsqy0[i] = 0.0;
      host_rhsqy1[i] = 0.0;
    }
	//in case there are not observation points, it should be at least 1 to allocate the memory
	host_obs_h = new T[max(num_of_obs_points,1)];
	host_obs_qx = new T[max(num_of_obs_points,1)];
	host_obs_qy = new T[max(num_of_obs_points,1)];
  }


  template<typename T>
  void triton<T>::create_host_vectors()
  {
    host_vec = std::vector<T*>();
    host_vec_int = std::vector<int*>();

    host_vec.push_back(sub_hin.get_data());
    host_vec.push_back(sub_qxin.get_data());
    host_vec.push_back(sub_qyin.get_data());
    host_vec.push_back(sub_nin.get_data());
    host_vec.push_back(sub_dem.get_data());
    host_vec.push_back(sub_max_value_h.get_data());

    host_vec.push_back(host_rhsh0);
    host_vec.push_back(host_rhsh1);
    host_vec.push_back(host_rhsqx0);
    host_vec.push_back(host_rhsqx1);
    host_vec.push_back(host_rhsqy0);
    host_vec.push_back(host_rhsqy1);

    host_vec.push_back(host_sqrth_arr);
    host_vec.push_back(host_halo_arr);
    host_vec.push_back(host_dt_values_arr);
    host_vec.push_back(host_hyg_time_arr);
    host_vec.push_back(host_hyg_val_arr);
    host_vec.push_back(host_runoff_intensity_arr);
    host_vec.push_back(host_extbc_var1_arr);
    host_vec.push_back(host_extbc_var2_arr);
    host_vec.push_back(host_obs_h);
    host_vec.push_back(host_obs_qx);
    host_vec.push_back(host_obs_qy);


    host_vec_int.push_back(host_src_pos_arr);
    host_vec_int.push_back(host_runoff_id_arr);
    host_vec_int.push_back(host_relative_bc_index);
    host_vec_int.push_back(host_bc_type);
    host_vec_int.push_back(host_bc_start_index);
    host_vec_int.push_back(host_bc_nrows_vars);
    host_vec_int.push_back(host_relative_obs_index);
  }


  template<typename T>
  void triton<T>::create_device_vectors()
  {
    nbytes = (sizeof(T) * rows * cols);
    nbytes_halo = (sizeof(T) * host_halo_arr_size);
    nbytes_obs = (sizeof(T) * num_of_obs_points);



    gpuStreamCreate(&streams);

    device_vec = std::vector<T*>();
    device_vec_int = std::vector<int*>();

    int nbytes_dt = (sizeof(T) * host_reduce_dt_arr_sz);
    int nbytes_hyg_time = (sizeof(T) * host_hyg_time_arr_size);
    int nbytes_hyg_val = (sizeof(T) * host_hyg_time_arr_size * host_src_pos_arr_size);
    int nbytes_runoff_intensity = (sizeof(T) * host_runoff_intensity_arr_size);
    int nbytes_src_pos = (sizeof(int) * host_src_pos_arr_size);
    int nbytes_runoff_id = (sizeof(int) * rows * cols);
    int nbytes_bc_cell_size = (sizeof(int) * max(host_bc_cells_size,1));
    int nbytes_bc_vars = (sizeof(T) * host_bc_vars_arr_size);
    int nbytes_obs_cell_size = (sizeof(int) * max(host_obs_cells_size,1));


    T *device_h, *device_qx, *device_qy,
    *device_n, *device_dem, *device_sqrth_arr, *device_halo_arr, *device_dt_values_arr,
    *device_rhsh0, *device_rhsh1, *device_rhsqx0, *device_rhsqx1, *device_rhsqy0, *device_rhsqy1,
    *device_hyg_time_arr, *device_hyg_val_arr,
    *device_runoff_intensity_arr,
    *device_bc_var1_arr, *device_bc_var2_arr, *device_max_value_h, *device_obs_h, *device_obs_qx, *device_obs_qy;

    int *device_src_pos_arr, *device_runoff_id_arr, *device_relative_bc_index, *device_bc_type,
    *device_bc_start_index, *device_bc_nrows_vars, *device_relative_obs_index; 
    
    gpuMalloc((void**)&device_h, nbytes);
    gpuMalloc((void**)&device_qx, nbytes);
    gpuMalloc((void**)&device_qy, nbytes);
    gpuMalloc((void**)&device_n, nbytes);
    gpuMalloc((void**)&device_dem, nbytes);
    gpuMalloc((void**)&device_max_value_h, nbytes);

    gpuMalloc((void**)&device_rhsh0, nbytes);
    gpuMalloc((void**)&device_rhsh1, nbytes);
    gpuMalloc((void**)&device_rhsqx0, nbytes);
    gpuMalloc((void**)&device_rhsqx1, nbytes);
    gpuMalloc((void**)&device_rhsqy0, nbytes);
    gpuMalloc((void**)&device_rhsqy1, nbytes);

    gpuMalloc((void**)&device_sqrth_arr, nbytes);
    gpuMalloc((void**)&device_halo_arr, nbytes_halo);
    gpuMalloc((void**)&device_dt_values_arr, nbytes_dt);
    gpuMalloc((void**)&device_hyg_time_arr, nbytes_hyg_time);
    gpuMalloc((void**)&device_hyg_val_arr, nbytes_hyg_val);
    gpuMalloc((void**)&device_runoff_intensity_arr, nbytes_runoff_intensity);
    gpuMalloc((void**)&device_bc_var1_arr, nbytes_bc_vars);
    gpuMalloc((void**)&device_bc_var2_arr, nbytes_bc_vars);
    gpuMalloc((void**)&device_obs_h, nbytes_obs);
    gpuMalloc((void**)&device_obs_qx, nbytes_obs);
    gpuMalloc((void**)&device_obs_qy, nbytes_obs);


    gpuMalloc((void**)&device_src_pos_arr, nbytes_src_pos);
    gpuMalloc((void**)&device_runoff_id_arr, nbytes_runoff_id);
    gpuMalloc((void**)&device_relative_bc_index, nbytes_bc_cell_size);
    gpuMalloc((void**)&device_bc_type, nbytes_bc_cell_size);
    gpuMalloc((void**)&device_bc_start_index, nbytes_bc_cell_size);
    gpuMalloc((void**)&device_bc_nrows_vars, nbytes_bc_cell_size);
    gpuMalloc((void**)&device_relative_obs_index, nbytes_obs_cell_size);

    device_vec.push_back(device_h);
    device_vec.push_back(device_qx);
    device_vec.push_back(device_qy);
    device_vec.push_back(device_n);
    device_vec.push_back(device_dem);
    device_vec.push_back(device_max_value_h);

    device_vec.push_back(device_rhsh0);
    device_vec.push_back(device_rhsh1);
    device_vec.push_back(device_rhsqx0);
    device_vec.push_back(device_rhsqx1);
    device_vec.push_back(device_rhsqy0);
    device_vec.push_back(device_rhsqy1);

    device_vec.push_back(device_sqrth_arr);
    device_vec.push_back(device_halo_arr);
    device_vec.push_back(device_dt_values_arr);
    device_vec.push_back(device_hyg_time_arr);
    device_vec.push_back(device_hyg_val_arr);
    device_vec.push_back(device_runoff_intensity_arr);
    device_vec.push_back(device_bc_var1_arr);
    device_vec.push_back(device_bc_var2_arr);
    device_vec.push_back(device_obs_h);
    device_vec.push_back(device_obs_qx);
    device_vec.push_back(device_obs_qy);

    device_vec_int.push_back(device_src_pos_arr);
    device_vec_int.push_back(device_runoff_id_arr);
    device_vec_int.push_back(device_relative_bc_index);
    device_vec_int.push_back(device_bc_type);
    device_vec_int.push_back(device_bc_start_index);
    device_vec_int.push_back(device_bc_nrows_vars);
    device_vec_int.push_back(device_relative_obs_index);


    gpuMemcpyAsync(device_vec[H], host_vec[H], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[QX], host_vec[QX], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[QY], host_vec[QY], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[NMAN], host_vec[NMAN], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[DEM], host_vec[DEM], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[MAXH], host_vec[MAXH], nbytes, gpuMemcpyHostToDevice, streams);

    gpuMemcpyAsync(device_vec[RHSH0], host_vec[RHSH0], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[RHSH1], host_vec[RHSH1], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[RHSQX0], host_vec[RHSQX0], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[RHSQX1], host_vec[RHSQX1], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[RHSQY0], host_vec[RHSQY0], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[RHSQY1], host_vec[RHSQY1], nbytes, gpuMemcpyHostToDevice, streams);

    gpuMemcpyAsync(device_vec[SQRTH], host_vec[SQRTH], nbytes, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[HALO], host_vec[HALO], nbytes_halo, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[DT], host_vec[DT], nbytes_dt, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[HYGT], host_vec[HYGT], nbytes_hyg_time, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[HYGV], host_vec[HYGV], nbytes_hyg_val, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[RUNIN], host_vec[RUNIN], nbytes_runoff_intensity, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[EXTBCV1], host_vec[EXTBCV1], nbytes_bc_vars, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[EXTBCV2], host_vec[EXTBCV2], nbytes_bc_vars, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[OBSH], host_vec[OBSH], nbytes_obs, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[OBSQX], host_vec[OBSQX], nbytes_obs, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec[OBSQY], host_vec[OBSQY], nbytes_obs, gpuMemcpyHostToDevice, streams);


    gpuMemcpyAsync(device_vec_int[SRCP], host_vec_int[SRCP], nbytes_src_pos, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec_int[RUNID], host_vec_int[RUNID], nbytes_runoff_id, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec_int[BCRELATIVEINDEX], host_vec_int[BCRELATIVEINDEX], nbytes_bc_cell_size, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec_int[BCTYPE], host_vec_int[BCTYPE], nbytes_bc_cell_size, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec_int[BCINDEXSTART], host_vec_int[BCINDEXSTART], nbytes_bc_cell_size, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec_int[BCNROWSVARS], host_vec_int[BCNROWSVARS], nbytes_bc_cell_size, gpuMemcpyHostToDevice, streams);
    gpuMemcpyAsync(device_vec_int[OBSRELATIVEINDEX], host_vec_int[OBSRELATIVEINDEX], nbytes_obs_cell_size, gpuMemcpyHostToDevice, streams);
    gpuStreamSynchronize(streams);
  }


  template<typename T>
  int triton<T>::calc_src_col(T src_x, T xllc, T cell_size_)
  {
    return ceil(((src_x - xllc) / cell_size_)+1e-16) - 1;
  }


  template<typename T>
  int triton<T>::calc_src_row(T src_y, T yllc, T cell_size_, int nrows)
  {
    return ceil((nrows - ((src_y - yllc) / cell_size_))+1e-16) - 1;
  }


  template<class T>
  triton<T>::~triton()
  {   
    //dont delete matrix object
    delete[] host_vec[OBSQY];
    delete[] host_vec[OBSQX];
    delete[] host_vec[OBSH];
    delete[] host_vec[EXTBCV2];
    delete[] host_vec[EXTBCV1];
    delete[] host_vec[RUNIN];
    delete[] host_vec[HYGV];
    delete[] host_vec[HYGT];
    delete[] host_vec[DT];
    delete[] host_vec[HALO];
    delete[] host_vec[SQRTH];
    delete[] host_vec[RHSQY1];
    delete[] host_vec[RHSQY0];
    delete[] host_vec[RHSQX1];
    delete[] host_vec[RHSQX0];
    delete[] host_vec[RHSH1];
    delete[] host_vec[RHSH0];

    delete[] host_vec_int[OBSRELATIVEINDEX];
    delete[] host_vec_int[BCNROWSVARS];
    delete[] host_vec_int[BCINDEXSTART];
    delete[] host_vec_int[BCTYPE];
    delete[] host_vec_int[BCRELATIVEINDEX];
    delete[] host_vec_int[RUNID];
    delete[] host_vec_int[SRCP];

    while (!device_vec.empty())
    {
      gpuFree(device_vec.back());
      device_vec.pop_back();
    }

    while (!device_vec_int.empty())
    {
      gpuFree(device_vec_int.back());
      device_vec_int.pop_back();
    }

#ifdef TRITON_SWMM
    // The driven outfalls' backflow arrays (allocated only on a rank that owns one).
    if (driven_dev_pos_ != nullptr) { gpuFree(driven_dev_pos_); driven_dev_pos_ = nullptr; }
    if (driven_dev_q_ != nullptr) { gpuFree(driven_dev_q_); driven_dev_q_ = nullptr; }
    if (driven_dev_applied_ != nullptr) { gpuFree(driven_dev_applied_); driven_dev_applied_ = nullptr; }
    if (cap_dev_hold_ != nullptr) { gpuFree(cap_dev_hold_); cap_dev_hold_ = nullptr; }
    if (cap_dev_new_depth_ != nullptr) { gpuFree(cap_dev_new_depth_); cap_dev_new_depth_ = nullptr; }
    if (cap_dev_scale_ != nullptr) { gpuFree(cap_dev_scale_); cap_dev_scale_ = nullptr; }
#endif
  }


  template<typename T>
  void triton<T>::simulate()
  {
    
    if(rank==0){
      std::cerr << OK "Simulation starts" << std::endl;
    }

    st.start(SIMULATION_TIME);
    
	 compute_init_dt();

    MPI_Barrier(ENSIFY_COMM_WORLD);


    T xll = dem.get_xll_corner();
    T yll = dem.get_yll_corner();
    T cellsize = dem.get_cell_size();

    out.init(rows, cols, xll, yll, cellsize, rank, size, project_dir, arglist.output_folder, arglist.outfile_pattern, arglist.time_series_flag, cfg_content, arglist.output_option);

    if (arglist.time_series_flag)
    {
	out.init_time_series(num_of_obs_points, arglist.observation_x_loc.size(), relative_obs_index, observation_cells, observation_cells_global, arglist.print_option, arglist.checkpoint_id);
	//first data written at the beginning of the simulation
	get_observation_data_to_host();
	out.write_observation_data(host_obs_h, host_obs_qx, host_obs_qy, simtime, arglist.print_option);
    }

    // Hotstart resume: copy_value_into_ghost_cells() rebuilt the ring from the restored interior,
    // but the ring the uninterrupted run carries at this point is the pre-wet_dry snapshot written
    // by the boundary kernels (the interior is modified again by wet_dry afterwards, so the ring
    // holds momentum that no longer exists in the checkpoint). Overwrite the reconstructed ring
    // with the persisted one and push h/qx/qy back to the device before the first flux evaluation.
    if (arglist.checkpoint_id > 0)
    {
      out.read_output_ghost_ring(sub_hin, sub_qxin, sub_qyin, arglist.checkpoint_id);

      if (rank == 0)
      {
        std::cerr << IN "Ghost ring restored from checkpoint " << arglist.checkpoint_id << std::endl;
      }

      gpuMemcpyAsync(device_vec[H],  host_vec[H],  nbytes, gpuMemcpyHostToDevice, streams);
      gpuMemcpyAsync(device_vec[QX], host_vec[QX], nbytes, gpuMemcpyHostToDevice, streams);
      gpuMemcpyAsync(device_vec[QY], host_vec[QY], nbytes, gpuMemcpyHostToDevice, streams);
      gpuStreamSynchronize(streams);
    }


    global_dt = arglist.time_step;
    average_dt = 0.0;
    local_dt = arglist.time_step;
    int it_count = arglist.it_count;
    int it_count_average = 0;
    int print_id = arglist.checkpoint_id;
    T last_print_obs_time = simtime; //in case there is no hotstart, simtime is zero
    
    //this is to allow simtime different from zero without checkpointing
    if(print_id==0 && simtime>0.0){
      print_id=simtime/arglist.print_interval;
    }

    // Surface captures (T2, T5, T6): switches, files and the stored-volume seed S(t_start).
    // The files open here, in every build configuration, because the SWMM resume hook
    // only runs inside TRITON_SWMM on a coupled model. The seed sits after the hotstart
    // restoration above, so at a resume it reads the restored depth, and before the step
    // loop; the held S is what the first print instant differences against. DIAG_TIME
    // under SIMULATION_TIME only, which is the parent it sits under. Skipped with every
    // capture off, so such a run reports DIAG exactly 0. TRITON_DIAG_TEST_NO_SEED
    // (TEST-ONLY, undefined by default) omits the seed read, leaving held S at zero.
    diag_surface.place(rank, size, (double)cell_size);
    diag_surface.enable_dt_limiter(arglist.diag_dt_limiter != 0);
#ifdef TRITON_SWMM
    // The balance carries the two driven-outfall columns only when swmm_driven_outfalls
    // listed a node (a key naming an empty list file lists none, and the balance then
    // keeps today's header and rows).
    diag_surface.enable_domain_balance(arglist.diag_domain_balance != 0, swmm_model.driven_active());
#else
    diag_surface.enable_domain_balance(arglist.diag_domain_balance != 0);
#endif
    diag_surface.enable_wet_cells(arglist.diag_wet_cells != 0);
    if (diag_surface.any())
    {
      st.start(DIAG_TIME);
      diag_surface.init_files(project_dir + "/" + arglist.output_folder + "/", arglist.checkpoint_id, (double)arglist.sim_start_time);
#ifndef TRITON_DIAG_TEST_NO_SEED
      diag_surface.seed_storage(rows, cols, device_vec[H]);
#endif
      st.stop(DIAG_TIME);
    }

    while (simtime < arglist.sim_duration)
    {
      it_count++;
      it_count_average++;

      if (!arglist.time_increment_fixed)
      {
        compute_local_dt();
        compute_global_dt(print_id);
        // T6 record write (rank 0): the step's limiting cell, stamped with the step's end
        // time, after global_dt is final and before the print block. Nothing is written
        // under a fixed time increment.
        if (diag_surface.dt_limiter)
        {
          st.start(DIAG_TIME);
          diag_surface.write_t6_record((double)(simtime + global_dt), (double)global_dt, (double)init_dt);
          st.stop(DIAG_TIME);
        }
      }
#ifdef TRITON_SWMM
      swmm_print_id = print_id;
#endif
      compute_new_state();

      simtime += global_dt;
      average_dt+=global_dt;
	
	if(it_count%arglist.it_print == 0){
		if(rank==0){
			std::cerr << INFO " Time: " << simtime << "\tdt: " << average_dt/it_count_average << "\tit: " << it_count << std::endl;
			it_count_average=0;
			average_dt=0.0;
		}
	}


	if (arglist.time_series_flag && simtime - last_print_obs_time >= arglist.print_observation) {  
    	// variable to print observation data files  
    	last_print_obs_time += arglist.print_observation;
		//transfer only the observation data points to the host
		st.start(COMPUTE_TIME);
		get_observation_data_to_host();
		st.stop(COMPUTE_TIME);

		st.start(IO_TIME);
		out.write_observation_data(host_obs_h, host_obs_qx, host_obs_qy, simtime, arglist.print_option);
		//out.write_observation_data(host_vec[OBSH], host_vec[OBSQX], host_vec[OBSQY], simtime, arglist.print_option);
		st.stop(IO_TIME);
	}  

      if (simtime >= arglist.print_interval * (print_id + 1))
      {
        print_id++;

        st.start(COMPUTE_TIME);
        gpuMemcpyAsync(host_vec[H], device_vec[H], nbytes, gpuMemcpyDeviceToHost, streams);
        gpuMemcpyAsync(host_vec[QX], device_vec[QX], nbytes, gpuMemcpyDeviceToHost, streams);
        gpuMemcpyAsync(host_vec[QY], device_vec[QY], nbytes, gpuMemcpyDeviceToHost, streams);
        if (arglist.max_value_print_option.size() > 0)
        {
          gpuMemcpyAsync(host_vec[MAXH], device_vec[MAXH], nbytes, gpuMemcpyDeviceToHost, streams);
        }
        gpuStreamSynchronize(streams);
        st.stop(COMPUTE_TIME);

#ifdef TRITON_SWMM
        // T1b interval record (rank 0): this print interval's per-node path-3 sums,
        // written before the capture flush below, which precedes the checkpoint cfg,
        // so a checkpoint's cfg exists only once its interval record is on disk. The
        // stamp is the interval's end, the simtime the cfg carries as t_k. The bracket
        // opens only when T1b is on, so a captures-off run reports DIAG exactly 0.
        if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.node_path3_enabled()) {
          st.start(DIAG_TIME);
          swmm_model.write_node_path3_interval(simtime);
          st.stop(DIAG_TIME);
        }
        // Per-node volume record (rank 0): this print interval's node volume sums, written
        // beside the T1b record and ahead of the same capture flush. The bracket opens only
        // when the file is declared, so a captures-off run reports DIAG exactly 0.
        if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.node_volume_enabled()) {
          st.start(DIAG_TIME);
          swmm_model.write_node_volume_interval(simtime);
          st.stop(DIAG_TIME);
        }
        // Per-conduit attribution record (rank 0), beside the node volume record under the same bracket rule.
        if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.conduit_attribution_enabled()) {
          st.start(DIAG_TIME);
          swmm_model.write_conduit_attribution_interval(simtime);
          st.stop(DIAG_TIME);
        }
        if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.conduit_momentum_enabled()) {
          st.start(DIAG_TIME);
          swmm_model.write_conduit_momentum_interval(simtime);
          st.stop(DIAG_TIME);
        }
#endif

        // Print-instant row of the surface captures: the interval's reductions and
        // writes, the last capture write of this print instant (the capture flush
        // below follows it and precedes the checkpoint cfg). TRITON_DIAG_TEST_LATE_INTERVAL
        // (TEST-ONLY, undefined by default) moves it after the cfg and the snapshot.
#ifndef TRITON_DIAG_TEST_LATE_INTERVAL
        diag_print_row(print_id, simtime);
#endif

        st.start(IO_TIME);
#ifdef TRITON_SWMM
        // Tie exchange-replay side-file durability to each checkpoint write so a future
        // resume from this checkpoint always has a complete 0..t_k series on disk.
        // FIRST in the block, before out.write_output writes config_{print_id}.cfg:
        // flush_exchange_log aborts on a failed flush, and running it first means
        // that abort leaves config_{print_id-1}.cfg as the latest complete cfg,
        // whose series is covered, instead of a cfg written over a dead series.
        // Inside the IO_TIME bracket, where a file flush belongs.
        if (rank == 0 && swmm_model.global_num_of_swmm_links > 0) swmm_model.flush_exchange_log();
#endif
        // Diagnostics-capture files are flushed here, outside #ifdef TRITON_SWMM and
        // outside the coupling-count guard, because a capture file exists in every
        // build configuration and an uncoupled build still writes a checkpoint cfg
        // next. It sits after every capture write of this print instant and before the
        // cfg, because the cfg is what makes this checkpoint resumable: flushing after
        // it would leave a resumable checkpoint whose capture files, if the process were
        // killed in between, end before t_k, and the resumed run would append after a
        // gap. diag_log::flush_all aborts on a failed flush for the reason
        // flush_exchange_log does. DIAG_TIME replaces IO_TIME for its duration (the
        // categories are independent accumulators), and the bracket is skipped when
        // no capture file is open so a captures-off run reports DIAG exactly 0.
        if (diag_log::any_open())
        {
          st.stop(IO_TIME);
          st.start(DIAG_TIME);
          diag_log::flush_all();
          st.stop(DIAG_TIME);
          st.start(IO_TIME);
        }
#ifdef TRITON_DIAG_TEST_PAUSE_AFTER_FLUSH
        // TEST-ONLY (undefined by default): pause between the capture flush and the
        // checkpoint cfg at print id diag_test_pause_id, so a suite can kill the run in
        // that state (shape row T-P, position flush_to_cfg).
        if (print_id == arglist.diag_test_pause_id && arglist.diag_test_pause_at == "flush_to_cfg")
          std::this_thread::sleep_for(std::chrono::duration<double>(arglist.diag_test_pause_s));
#endif
	out.write_output(sub_hin, sub_qxin, sub_qyin, arglist.output_format, arglist.projection, arglist.print_option, print_id, it_count, simtime, average_dt, sub_max_value_h, arglist.max_value_print_option);
#ifdef TRITON_SWMM
        // Full-precision SWMM state snapshot for THIS checkpoint, so a resume from
        // it restores in constant time instead of replaying 0..t_k. Charged to
        // IO_TIME with the other checkpoint writes. Global count: SWMM is opened
        // on rank 0 whenever the model has any node, whether or not rank 0's own
        // strip holds a manhole.
        if (rank == 0 && swmm_model.global_num_of_swmm_links > 0)
          swmm_model.write_state_snapshot(print_id);
#endif
        st.stop(IO_TIME);
#ifdef TRITON_DIAG_TEST_PAUSE_AFTER_FLUSH
        // TEST-ONLY: the pause after the cfg and the SWMM snapshot (shape row T-P, position
        // after_cfg), ahead of the late interval row when both switches are defined.
        if (print_id == arglist.diag_test_pause_id && arglist.diag_test_pause_at == "after_cfg")
          std::this_thread::sleep_for(std::chrono::duration<double>(arglist.diag_test_pause_s));
#endif
#ifdef TRITON_DIAG_TEST_LATE_INTERVAL
        diag_print_row(print_id, simtime);
#endif

        #if WRITE_PERFORMANCE
          // Synchronize before stopping timers to ensure all async operations complete
          gpuStreamSynchronize(streams);
          if (size > 1) {
            MPI_Barrier(ENSIFY_COMM_WORLD);
          }
          st.stop(SIMULATION_TIME);
          st.stop(TOTAL_TIME);
          out.write_times(st, print_id);
          st.start(SIMULATION_TIME);
          st.start(TOTAL_TIME);
        #endif
        
        //mandatory in case of hotstart
        if(strcmp(arglist.domain_decomposition.c_str(), TYPE_DYNAMIC)==0 && size > 1){
          out.write_domain_decomposition(pd,print_id);
        }

        //we want to avoid repartitioning in the last iteration when simtime=arglist.sim_duration
        if(strcmp(arglist.domain_decomposition.c_str(), TYPE_DYNAMIC)==0 && print_id%arglist.factor_interval_domain_decomposition==0 && size > 1 && simtime < arglist.sim_duration)
        {
          st.start(RESIZE_TIME);
          new_domain_decomposition();
          st.stop(RESIZE_TIME);
        }

      }

    }
    //write the last state in the observation data files
    if (arglist.time_series_flag) {  
	//transfer only the observation data points to the host
	st.start(COMPUTE_TIME);
	get_observation_data_to_host();
	st.stop(COMPUTE_TIME);

	st.start(IO_TIME);
	out.write_observation_data(host_obs_h, host_obs_qx, host_obs_qy, simtime, arglist.print_option);
	st.stop(IO_TIME);
    }

    // End-of-run close row of the capture files: writes the surface captures' pending rows
    // of a partial final interval (a run whose duration is not a whole number of print
    // intervals), then flushes and closes every open capture file. After the step loop and
    // before the timers stop, outside #ifdef TRITON_SWMM; entered by every rank because
    // pending() reads rank-identical state. The interval id is the one the unfinished
    // interval would have carried. TRITON_DIAG_TEST_NO_TAIL (TEST-ONLY, undefined by
    // default) skips the pending rows and keeps the flush and close.
    if (diag_surface.any() || diag_log::any_open())
    {
      st.start(DIAG_TIME);
#ifndef TRITON_DIAG_TEST_NO_TAIL
      if (diag_surface.any() && diag_surface.pending())
        diag_surface.print_instant(rows, cols, device_vec[H], arglist.hextra, print_id + 1, (double)simtime);
#ifdef TRITON_SWMM
      // T1b tail (rank 0): the final partial interval's per-node path-3 sums; the true skips
      // an interval with no SWMM step, so a whole-interval run writes nothing extra. Same
      // switch as the surface rows: the T-C build drops it too.
      if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.node_path3_enabled())
        swmm_model.write_node_path3_interval((double)simtime, true);
      // Per-node volume tail (rank 0): the final partial interval, under the same true that
      // skips an interval holding no SWMM step.
      if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.node_volume_enabled())
        swmm_model.write_node_volume_interval((double)simtime, true);
      // Per-conduit attribution tail (rank 0), under the same rule as the node volume tail.
      if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.conduit_attribution_enabled())
        swmm_model.write_conduit_attribution_interval((double)simtime, true);
      if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.conduit_momentum_enabled())
        swmm_model.write_conduit_momentum_interval((double)simtime, true);
#endif
#endif
      diag_log::close_all();
      st.stop(DIAG_TIME);
    }
    diag_surface.release();

    // Synchronize before stopping timers to ensure all async operations complete
    gpuStreamSynchronize(streams);
    if (size > 1) {
      MPI_Barrier(ENSIFY_COMM_WORLD);
    }
    st.stop(SIMULATION_TIME);
    st.stop(TOTAL_TIME);

    out.write_times(st, -1);

    if(rank==0){
      std::cerr << INFO " Time: " << simtime << "\tdt: " << average_dt/it_count_average << "\tit: " << it_count << std::endl;
      std::cerr << OK "Simulation ends" << std::endl;
    }

#ifdef TRITON_SWMM
    // Finalize SWMM coupling. Global count, and it must land with the
    // collective-site repair in compute_new_state(): init_swmm opens SWMM on
    // rank 0 whenever the model has any node, so under the old local-count
    // guard a rank 0 owning no manhole left an opened engine never closed and
    // never reported (no hydraulics.rpt) -- a failure the deadlock used to hide.
    if (swmm_model.global_num_of_swmm_links > 0) {
      std::string output_dir_swmm = project_dir + "/" + swmm_model.get_output_folder() + "/swmm/";
      swmm_model.end_swmm(output_dir_swmm);
    }
#endif


  }


  template<typename T>
  void triton<T>::compute_init_dt()
  {
    T global_init_dt;

  	 if(arglist.time_series_flag){
    	init_dt=FMIN(arglist.print_observation,arglist.print_interval);
    }else{
		init_dt=arglist.print_interval;
	 }
	 if (arglist.num_runoffs > 0){
      init_dt=fmin(init_dt,roff.get_time_at(1)-roff.get_time_at(0));
    }
    if(num_of_src>0){
      init_dt=fmin(init_dt,hyg.get_time_at(1)-hyg.get_time_at(0));
    }
    init_dt*=0.01;

    if(size > 1){
      st.start(MPI_TIME);
      MPI_Allreduce(&init_dt, &global_init_dt, 1, MPI_DATA_TYPE, MPI_MIN, MPI_COMM_WORLD);
      st.stop(MPI_TIME);
      init_dt=global_init_dt;
    }

  }


  template<typename T>
  void triton<T>::compute_local_dt()
  {
    st.start(COMPUTE_TIME);
    Kernels::compute_dt_and_sqrt(rows*cols, cell_size, device_vec[QX], device_vec[QY], device_vec[H], device_vec[SQRTH], device_vec[DT], arglist.courant, arglist.hextra);
    local_dt = Kernels::find_min_dt(rows*cols, device_vec[DT]);
    gpuStreamSynchronize(streams);
    st.stop(COMPUTE_TIME);

    // T6 local MinLoc reduction and T5 wet-cell count: read-only reductions beside the
    // unchanged find_min_dt, taken once COMPUTE_TIME is closed. TRITON_DIAG_TEST_EARLY_MINLOC
    // (TEST-ONLY, undefined by default) also issues the T6 collective here, before the
    // step's MPI_MIN allreduce.
    // One DIAG bracket for both rows: each bracket costs two timer-call pairs whose
    // lookups fall between the category clocks and surface in Other, so two adjacent
    // reads at one position share one bracket.
    if (diag_surface.dt_limiter || diag_surface.wet_cells)
    {
      st.start(DIAG_TIME);
      if (diag_surface.dt_limiter)
      {
        diag_surface.local_row(rows, cols, device_vec[DT], device_vec[H], device_vec[QX], device_vec[QY], diag_row_offset());
#ifdef TRITON_DIAG_TEST_EARLY_MINLOC
        diag_surface.minloc_collective();
#endif
      }
      if (diag_surface.wet_cells)
      {
        diag_surface.sample_wet(rows, cols, device_vec[H], (double)arglist.hextra);
      }
      st.stop(DIAG_TIME);
    }
  }


  template<typename T>
  void triton<T>::compute_global_dt(int print_id)
  {
    if (size > 1)
    {
      st.start(BALANCING_MPI_TIME);
      st.start(MPI_TIME);
      MPI_Allreduce(&local_dt, &global_dt, 1, MPI_DATA_TYPE, MPI_MIN, ENSIFY_COMM_WORLD);
      st.stop(MPI_TIME);
      st.stop(BALANCING_MPI_TIME);

      // T6 collective: MPI_Allreduce with MPI_MINLOC on (dt, rank) and the gather of the
      // limiting cell's details, issued after the MPI_MIN allreduce above has synchronised
      // the ranks. One call on every rank under the cfg key, which is identical on all
      // ranks. Not issued here when TRITON_DIAG_TEST_EARLY_MINLOC moves it to compute_local_dt.
#ifndef TRITON_DIAG_TEST_EARLY_MINLOC
      if (diag_surface.dt_limiter)
      {
        st.start(DIAG_TIME);
        diag_surface.minloc_collective();
        st.stop(DIAG_TIME);
      }
#endif
    }
    else
    {
      global_dt = local_dt;
    }

    if (global_dt >= MAX_VALUE - 1.0)
    {
      global_dt = init_dt;
    }

    // Shared short steps: when the time left to the next print instant lies between one
    // and two steps, take half of it, so the step that reaches the instant is not a sliver.
    // Every term is equal on all ranks here.
    if (arglist.test_print_step_shared)
    {
      const T remaining = arglist.print_interval * (print_id + 1) - simtime;
      if (global_dt < remaining && remaining < 2 * global_dt)
        global_dt = remaining / 2;
    }

    if (simtime + global_dt > arglist.print_interval * (print_id + 1))
    {
      global_dt = arglist.print_interval * (print_id + 1) - simtime;
    }
  }


  template<typename T>
  void triton<T>::compute_new_state()
  {
    st.start(COMPUTE_TIME);

    // T2 rows below swap COMPUTE_TIME for DIAG_TIME around one read-only reduction each,
    // so DIAG never overlaps another category. The fence that drains the preceding kernels
    // runs inside the DIAG bracket, after COMPUTE_TIME is stopped: a fence inside the open
    // Compute bracket would charge the capture's forced synchronisation to Compute.
    auto diag_open = [&]() { st.stop(COMPUTE_TIME); st.start(DIAG_TIME); gpuStreamSynchronize(streams); };
    auto diag_close = [&]() { st.stop(DIAG_TIME); st.start(COMPUTE_TIME); };

    Kernels::flux_x(rows*cols, rows, cols, cell_size, global_dt,
    device_vec[H], device_vec[QX], device_vec[QY], device_vec[DEM], device_vec[SQRTH],
    device_vec[RHSH0], device_vec[RHSH1], device_vec[RHSQX0], device_vec[RHSQX1], device_vec[RHSQY0], device_vec[RHSQY1], arglist.hextra);

    // T2 west/east edge read, between the flux_x and flux_y launches: flux_y accumulates
    // into the same rhsh arrays, so this is the only point holding the x contribution.
    // TRITON_DIAG_TIMER_MUTANT (TEST-ONLY, undefined by default) drops the COMPUTE_TIME
    // swap, so DIAG runs while COMPUTE is open; TRITON_DIAG_TEST_BUSYWAIT adds a spin
    // of diag_test_busywait_us inside the DIAG bracket.
    if (diag_surface.domain_balance)
    {
#ifndef TRITON_DIAG_TIMER_MUTANT
      st.stop(COMPUTE_TIME);
#endif
      st.start(DIAG_TIME);
      gpuStreamSynchronize(streams);
      diag_surface.read_west_east(rows, cols, (double)global_dt, device_vec[QX], device_vec[RHSH0], device_vec[RHSH1]);
#ifdef TRITON_DIAG_TEST_BUSYWAIT
      diagnostics::spin_us(arglist.diag_test_busywait_us);
#endif
      st.stop(DIAG_TIME);
#ifndef TRITON_DIAG_TIMER_MUTANT
      st.start(COMPUTE_TIME);
#endif
    }

    Kernels::flux_y(rows*cols, rows, cols, cell_size, global_dt,
    device_vec[H], device_vec[QX], device_vec[QY], device_vec[DEM], device_vec[SQRTH],
    device_vec[RHSH0], device_vec[RHSH1], device_vec[RHSQX0], device_vec[RHSQX1], device_vec[RHSQY0], device_vec[RHSQY1], arglist.hextra);

    // T2 south/north edge read and the negative-depth clamp reduction, between the flux_y
    // and update_cells launches (the clamp must see h, rhsh0 and rhsh1 as update_cells does).
    if (diag_surface.domain_balance)
    {
      diag_open();
      diag_surface.read_north_south_and_clamp(rows, cols, (double)global_dt, (double)(simtime + global_dt),
                                              device_vec[H], device_vec[QY], device_vec[RHSH0], device_vec[RHSH1]);
      diag_close();
    }

    Kernels::update_cells(rows*cols, rows, cols, global_dt,
    device_vec[H], device_vec[QX], device_vec[QY], device_vec[DEM], device_vec[NMAN],
    device_vec[RHSH0], device_vec[RHSH1], device_vec[RHSQX0], device_vec[RHSQX1], device_vec[RHSQY0], device_vec[RHSQY1], arglist.hextra);
#ifdef TRITON_DIAG_TEST_SKEW
    // TEST-ONLY (undefined by default): rank 0 alone spins after the update_cells launch,
    // inside COMPUTE_TIME, so the other ranks wait for it at the next collective (shape row T-S).
    if (rank == 0) diagnostics::spin_us(arglist.diag_test_skew_us);
#endif

    if (arglist.num_runoffs > 0)
    {
      if(simtime > roff.get_time_at(roff.get_num_inflow_rows()-1))
      { 
        index_row_runoff=roff.get_num_inflow_rows()-1;
      }
      else
      {
        if (simtime > roff.get_time_at(index_row_runoff + 1))
        {
          index_row_runoff++;
        }
      }

      Kernels::update_runoff(rows*cols, rows, cols, global_dt,
      device_vec_int[RUNID], index_row_runoff, roff.get_num_inflow_rows(), device_vec[RUNIN], device_vec[H], device_vec[QX], device_vec[QY], arglist.hextra);

      // T2 runoff volume, directly after the update_runoff launch.
      if (diag_surface.domain_balance)
      {
        diag_open();
        diag_surface.runoff_m3 += diagnostics::runoff_volume(rows, cols, (double)cell_size, (double)global_dt,
                                                             device_vec_int[RUNID], index_row_runoff,
                                                             roff.get_num_inflow_rows(), device_vec[RUNIN]);
        diag_close();
      }
    }

    if (num_of_src > 0)
    {
      bool check_flag = false;
      int idx_high = hyg.get_num_inflow_rows() - 1;
      for (int i = idx_low; i < idx_high; i++)
      {
        if (hyg.get_time_at(i + 1) > simtime)
        {
          idx_low = i;
          idx_high = i + 1;
          check_flag = true;
          break;
        }
      }
      if (!check_flag)
      {
        idx_low = idx_high;
      }

      Kernels::compute_flow(num_of_src, device_vec[HYGT], device_vec[HYGV],
      cell_size, global_dt, simtime, idx_low, idx_high, device_vec[H], device_vec_int[SRCP]);

      // T2 inflow-hydrograph volume, directly after the compute_flow launch.
      if (diag_surface.domain_balance)
      {
        diag_open();
        diag_surface.inflow_m3 += diagnostics::inflow_volume(num_of_src, device_vec[HYGT], device_vec[HYGV],
                                                             (double)global_dt, (double)simtime, idx_low, idx_high);
        diag_close();
      }
    }


    if(arglist.open_boundaries){

        Kernels::copy_info_to_exterior_boundaries_west_east(2*rows*GHOST_CELL_PADDING, rows, cols, device_vec[H], device_vec[QX], device_vec[QY]);
        Kernels::copy_info_to_exterior_boundaries_north_south(cols*GHOST_CELL_PADDING, rows, cols, device_vec[H], device_vec[QX], device_vec[QY],rank, size);

    }

    if (num_of_extbc > 0 && num_extbc_cells > 0)
    {
      // T2 external-boundary volume: the depth sum over the boundary list's distinct
      // cells directly before and directly after the kernel, which writes real cells.
      if (diag_surface.domain_balance)
      {
        diag_open();
        diag_surface.ensure_extbc_mask(host_vec_int[BCRELATIVEINDEX], num_extbc_cells);
        diag_surface.extbc_before_read(num_extbc_cells, device_vec_int[BCRELATIVEINDEX], device_vec[H]);
        diag_close();
      }
      Kernels::compute_extbc_values(num_extbc_cells, rows, cols, global_dt, device_vec[H], device_vec[QX], device_vec[QY], device_vec[DEM], device_vec[NMAN], device_vec_int[BCRELATIVEINDEX], device_vec_int[BCTYPE], device_vec_int[BCINDEXSTART], device_vec_int[BCNROWSVARS], device_vec[EXTBCV1], device_vec[EXTBCV2], simtime, rank, size);

      if (diag_surface.domain_balance)
      {
        diag_open();
        diag_surface.extbc_after_read(num_extbc_cells, device_vec_int[BCRELATIVEINDEX], device_vec[H]);
        diag_close();
      }
    }

    // SWMM exchange must run BEFORE wet_dry. The exchange kernel rewrites manhole depths, and the
    // wet/dry enforcement (wet_dry below + wet_dry_qy_halo after the halo) must act on the final,
    // post-exchange state -- as it does in standalone TRITON, where wet/dry is the last step of the
    // hydro update. Reversing the order leaves the exchange-written depth un-enforced for one step;
    // and for a manhole lying on an MPI partition seam it splits the seam check across the exchange
    // (wet_dry sees pre-exchange depth, wet_dry_qy_halo sees post-exchange depth), which breaks
    // serial/parallel byte-for-byte reproducibility.
#ifdef TRITON_SWMM
    // SWMM coupling interval / lag branch (cfg swmm_coupling_interval, swmm_coupling_lag).
    // A separate block, entered only when a key departs from its default; at the
    // defaults the block after it runs exactly as it always has. Every TRITON step
    // still computes and applies its own exchange to the surface. What differs is
    // the SWMM side: each node's exchange volume is summed, SWMM is stepped once
    // per N steps (and at every print instant and the last step, so a checkpoint
    // never falls inside an interval) with the summed dt and the mean exchange_q,
    // and the depths it returns are held, or applied one TRITON step later under
    // lag 1. The block sits inside the same SWMM_TIME bracket as the default one.
    // Every rank counts the steps from the same global dt sequence, so every rank
    // agrees on which steps run the Gatherv/Scatterv pair.
    if (swmm_model.global_num_of_swmm_links > 0 && swmm_model.coupling_interval.active()) {
      gpuStreamSynchronize(streams);
      st.stop(COMPUTE_TIME);
      st.start(SWMM_TIME);
      int nbytes_swmm = (sizeof(T) * swmm_model.num_of_swmm_links);
      const int n_local = swmm_model.num_of_swmm_links;

      // Driven outfalls (cfg swmm_driven_outfalls), entered only when the key lists a node:
      // the owning rank reads the water level of each outfall's cell, before any exchange
      // kernel of this step (a driven outfall's cell holds no coupling node, so the exchange
      // kernels never write it). Rank-local, no collective.
      if (swmm_model.driven_active()) driven_outfall_read_stage();

      // Device work guarded on the LOCAL count, spelled as the default block spells it:
      // a rank that owns no coupled manhole has no SWMM_* device vectors to index.
      if (swmm_model.num_of_swmm_links > 0) {
        st.start(SWMM_XFER);

        gpuMemcpyAsync(device_vec[SWMM_NEWD], host_vec[SWMM_NEWD], nbytes_swmm, gpuMemcpyHostToDevice, streams);
        gpuStreamSynchronize(streams);

        SWMM_triton::compute_swmm_triton_exchange(swmm_model.num_of_swmm_cells,
                                                    device_vec_int[SWMMCELLSTART], device_vec_int[SWMMCELLNODES],
                                                    cell_size, global_dt,
                                                    device_vec[H], device_vec[QX], device_vec[QY], arglist.hextra,
                                                    device_vec_int[SWMMP], device_vec[SWMM_LOSS],
                                                    device_vec[SWMM_DIAMETER], device_vec[SWMM_MAXD],
                                                    device_vec[SWMM_NEWD], device_vec[SWMM_Q]);

        gpuMemcpyAsync(host_vec[SWMM_Q], device_vec[SWMM_Q], nbytes_swmm, gpuMemcpyDeviceToHost, streams);
        gpuStreamSynchronize(streams);

        st.stop(SWMM_XFER);
      }

      // Runs on every rank, including one with no local coupled node (n_local == 0),
      // because the step counter and dt sum decide the collectives below.
      swmm_model.coupling_interval.accumulate(swmm_model.exchange_q.data(), n_local, global_dt);

      // Does this TRITON step end a print interval or the run? Same tests as the
      // print block and the loop condition of the step loop, on the same values,
      // taken before simtime advances.
      const bool ends_print_interval = (simtime + global_dt >= arglist.print_interval * (swmm_print_id + 1));
      const bool ends_run = (TRITON_T3_END_DRAIN && simtime + global_dt >= arglist.sim_duration);
#ifdef TRITON_DIAG_TEST_NO_DRAIN
      // TEST-ONLY (undefined by default): no print-instant drain, so SWMM steps only
      // every N TRITON steps and a checkpoint can fall inside an interval with a
      // nonzero accumulator. The shape's test T-D: a resume must differ from the
      // clean run under this switch.
      (void)ends_print_interval;
      const bool drain = ends_run;
#else
      const bool drain = ends_print_interval || ends_run;
#endif
      const bool step_swmm = swmm_model.coupling_interval.step_due(drain);
      swmm_model.stepped_this_step = step_swmm;
      value_t t1_swmm_dt = global_dt;   // the dt the T1 row records: SWMM's own step, not the TRITON step

      if (step_swmm) {
        const value_t dt_swmm = swmm_model.coupling_interval.interval_dt();
        t1_swmm_dt = dt_swmm;
        value_t* q_mean = swmm_model.coupling_interval.interval_mean(n_local);

        st.start(SWMM_MPI);
        MPI_Gatherv(q_mean, n_local, MPI_DATA_TYPE,
                    swmm_model.aux_global_exchange_q, swmm_model.counts, swmm_model.displs,
                    MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
        st.stop(SWMM_MPI);

        // Driven outfalls: the stages go to rank 0 in one collective, entered by every rank
        // under the one global condition "the key lists a node", after the step's coupling
        // gather; rank 0 sets them through the engine's setter before swmm_step.
        if (swmm_model.driven_active()) driven_outfall_set_stage();

        if (rank == 0) {
          st.start(SWMM_STEP);
          swmm_model.local_to_global(swmm_model.aux_global_exchange_q, swmm_model.global_exchange_q,
                                      swmm_model.node_to_rank_dict);
          // One side-file record per SWMM step: (sum of dt, interval-mean exchange_q),
          // the exact inputs of the swmm_step below, so a replay reproduces it.
          // SWMM_LOG and SWMM_SOLVE are children of SWMM_STEP and are never open at the
          // same time, exactly as in the default block below.
          st.start(SWMM_LOG);
          swmm_model.log_exchange_step(dt_swmm, swmm_model.global_exchange_q);
          st.stop(SWMM_LOG);
          st.start(SWMM_SOLVE);
          const int swmm_step_rc =
              swmm_step(&swmm_local_elapsedTime, swmm_model.global_exchange_q, swmm_model.global_new_depth, dt_swmm);
          st.stop(SWMM_SOLVE);
          swmm_model.stop_on_swmm_error(swmm_step_rc, "swmm_step", "during a coupled timestep");
          // Driven outfalls (rank 0): each outfall's flow and its outfall_stage.bin record,
          // one per SWMM step beside this step's side-file record.
          if (swmm_model.driven_active())
            swmm_model.log_driven_flows((double)(simtime + global_dt), (double)dt_swmm, (double)global_dt,
                                        (double)cell_size, (double)arglist.hextra);
          swmm_model.global_to_local(swmm_model.global_new_depth, swmm_model.aux_global_new_depth,
                                      swmm_model.node_to_rank_dict);
          st.stop(SWMM_STEP);
        }

        st.start(SWMM_MPI);
        MPI_Scatterv(swmm_model.aux_global_new_depth, swmm_model.counts, swmm_model.displs,
                     MPI_DATA_TYPE, swmm_model.coupling_interval.staged_depths(n_local), n_local,
                     MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
        st.stop(SWMM_MPI);

        // Driven outfalls: the requested backflow rates reach every rank (the owners keep
        // theirs) after the step's depth scatter; held until the next SWMM step.
        if (swmm_model.driven_active()) driven_outfall_scatter_backflow();

        swmm_model.coupling_interval.clear_interval();
      }

      // Hold, apply or delay the depths the next TRITON step's exchange reads.
      swmm_model.coupling_interval.settle(swmm_model.new_depth.data(), n_local, step_swmm, drain);

      // Driven outfalls: the backflow kernel, every TRITON step, on the rate the last SWMM
      // step asked for, before wet_dry (the exchange-before-wet_dry rule above).
      if (swmm_model.driven_active()) driven_outfall_apply_backflow();

      st.stop(SWMM_TIME);
      // T1 per-step records (rank 0): written only on a step in which SWMM stepped.
      // Between the SWMM_TIME and COMPUTE_TIME brackets, so DIAG_TIME is opened while
      // no other category is, and after the step's last collective. The record's
      // stamp is the END time of this TRITON step because simtime advances later.
      if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.step_diag_due()) {
        st.start(DIAG_TIME);
        swmm_model.capture_step_diag(simtime + global_dt, t1_swmm_dt);
        st.stop(DIAG_TIME);
      }
      // T2 net exchange with SWMM, read at the position after the coupling block closes
      // SWMM_TIME, where every rank holds this step's local exchange_q.
      if (diag_surface.domain_balance)
      {
        st.start(DIAG_TIME);
        diag_surface.add_exchange(swmm_model.exchange_q.data(), swmm_model.num_of_swmm_links, (double)global_dt);
        st.stop(DIAG_TIME);
      }
      // T2 driven-outfall backflow terms, at the same position (only with outfalls listed).
      if (diag_surface.domain_balance && swmm_model.driven_active()) diag_driven_outfall_ledger();
      st.start(COMPUTE_TIME);
    }
    else
    // SWMM-TRITON coupling. Guard on the GLOBAL count: this block encloses an
    // MPI_Gatherv and an MPI_Scatterv over ENSIFY_COMM_WORLD, so it is a
    // collective region every rank enters or none may. num_of_swmm_links is
    // this rank's LOCAL count, and under the row-striped decomposition a rank
    // whose strip holds no manhole (the minimum-population strip is rank 0's)
    // has a local count of zero -- the old guard made such a rank skip the
    // collectives every other rank entered, deadlocking the first coupled
    // timestep. The collectives take swmm_model.exchange_q.data()/.new_depth.data()
    // rather than host_vec[SWMM_*]: those entries are appended only when the
    // local count is positive (host_vec[SWMM_Q] is an out-of-range operator[] on
    // a zero-local-link rank) and they go stale under domain_decomposition=dynamic,
    // where create_host_vectors() rebuilds host_vec without re-appending them.
    if (swmm_model.global_num_of_swmm_links > 0) {
      // The hydro kernels above are asynchronous on a device backend; without this fence the
      // first synchronous operation inside SWMM_TIME drains them and charges TRITON's GPU
      // work to the SWMM column. A no-op on host backends, where parallel_for is synchronous.
      gpuStreamSynchronize(streams);
      st.stop(COMPUTE_TIME);
      st.start(SWMM_TIME);
      int nbytes_swmm = (sizeof(T) * swmm_model.num_of_swmm_links);
      int nbytes_swmm_int = (sizeof(int) * swmm_model.num_of_swmm_links);

      // Driven outfalls (cfg swmm_driven_outfalls), entered only when the key lists a node:
      // the owning rank reads the water level of each outfall's cell, before any exchange
      // kernel of this step. Rank-local, no collective.
      if (swmm_model.driven_active()) driven_outfall_read_stage();

      // SWMM_TIME split: three measured children inside the untouched parent
      // bracket (SWMM_OTHER is the residual, derived in output.h), so the
      // columns close exactly: XFER + MPI + STEP + OTHER == SWMM per rank.
      //
      // Per-rank device work, guarded on the LOCAL count: the buffers indexed
      // here come from the conditionally-appended SWMM_* range of host_vec/
      // device_vec, which a zero-local-link rank does not have, and the kernel's
      // trip count is the local count.
      if (swmm_model.num_of_swmm_links > 0) {
        st.start(SWMM_XFER);

        if (swmm_model.coupled_exchange_end_of_step != 0) {
          // End-of-step exchange key (DR-5): the cell solves for its depth at the
          // end of the step. P is worked out on the host from the kept last level,
          // last exchange and last step length; A and S are SWMM's from its last
          // step (or MinSurfArea and 0 before the first step).
          swmm_model.prepare_exchange_end_of_step_p();
          gpuMemcpyAsync(device_vec[SWMM_NEWD], host_vec[SWMM_NEWD], nbytes_swmm, gpuMemcpyHostToDevice, streams);
          gpuMemcpyAsync(device_vec[SWMM_COUPLING_A], host_vec[SWMM_COUPLING_A], nbytes_swmm, gpuMemcpyHostToDevice, streams);
          gpuMemcpyAsync(device_vec[SWMM_COUPLING_S], host_vec[SWMM_COUPLING_S], nbytes_swmm, gpuMemcpyHostToDevice, streams);
          gpuMemcpyAsync(device_vec[SWMM_COUPLING_P], host_vec[SWMM_COUPLING_P], nbytes_swmm, gpuMemcpyHostToDevice, streams);
          gpuStreamSynchronize(streams);

          SWMM_triton::compute_swmm_triton_exchange_end_of_step(swmm_model.num_of_swmm_cells,
                                                                device_vec_int[SWMMCELLSTART], device_vec_int[SWMMCELLNODES],
                                                                cell_size, global_dt,
                                                                device_vec[H], device_vec[QX], device_vec[QY], arglist.hextra,
                                                                device_vec_int[SWMMP], device_vec[SWMM_LOSS],
                                                                device_vec[SWMM_DIAMETER], device_vec[SWMM_MAXD],
                                                                device_vec[SWMM_NEWD], device_vec[SWMM_COUPLING_A],
                                                                device_vec[SWMM_COUPLING_S], device_vec[SWMM_COUPLING_P],
                                                                device_vec[SWMM_Q]);

          // Copy exchange_q from device to host, then keep it as the last exchange
          gpuMemcpyAsync(host_vec[SWMM_Q], device_vec[SWMM_Q], nbytes_swmm, gpuMemcpyDeviceToHost, streams);
          gpuStreamSynchronize(streams);
          swmm_model.commit_exchange_end_of_step(global_dt);
        } else {
          // Copy new_depth from host to device (updated from previous SWMM step)
          gpuMemcpyAsync(device_vec[SWMM_NEWD], host_vec[SWMM_NEWD], nbytes_swmm, gpuMemcpyHostToDevice, streams);
          gpuStreamSynchronize(streams);

          // Compute SWMM-TRITON exchange on device
          SWMM_triton::compute_swmm_triton_exchange(swmm_model.num_of_swmm_cells,
                                                      device_vec_int[SWMMCELLSTART], device_vec_int[SWMMCELLNODES],
                                                      cell_size, global_dt,
                                                      device_vec[H], device_vec[QX], device_vec[QY], arglist.hextra,
                                                      device_vec_int[SWMMP], device_vec[SWMM_LOSS],
                                                      device_vec[SWMM_DIAMETER], device_vec[SWMM_MAXD],
                                                      device_vec[SWMM_NEWD], device_vec[SWMM_Q],
                                                      cap_dev_hold_, cap_dev_new_depth_, cap_dev_scale_);

          // Copy exchange_q from device to host
          gpuMemcpyAsync(host_vec[SWMM_Q], device_vec[SWMM_Q], nbytes_swmm, gpuMemcpyDeviceToHost, streams);
          if (swmm_model.exchange_hold_active) {
            gpuMemcpyAsync(swmm_model.hold_cap.data(), cap_dev_hold_, nbytes_swmm, gpuMemcpyDeviceToHost, streams);
            gpuMemcpyAsync(swmm_model.new_depth_cap.data(), cap_dev_new_depth_, nbytes_swmm, gpuMemcpyDeviceToHost, streams);
            gpuMemcpyAsync(swmm_model.scale_cap.data(), cap_dev_scale_, nbytes_swmm, gpuMemcpyDeviceToHost, streams);
          }
          gpuStreamSynchronize(streams);
        }

        st.stop(SWMM_XFER);
      }
      // SWMM_MPI takes two bracket pairs: the rank-0 solve sits between the
      // gather and the scatter, and super_timer accumulates per category, so
      // two pairs sum without swallowing SWMM_STEP.
      st.start(SWMM_MPI);

      // Gather exchange_q from all ranks to rank 0
      MPI_Gatherv(swmm_model.exchange_q.data(), swmm_model.num_of_swmm_links, MPI_DATA_TYPE,
                  swmm_model.aux_global_exchange_q, swmm_model.counts, swmm_model.displs,
                  MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);

      // The capture's three arrays reach rank 0 the way exchange_q does: every rank enters, under the
      // same global condition, with the same counts and displacements.
      if (swmm_model.exchange_hold_active) {
        MPI_Gatherv(swmm_model.hold_cap.data(), swmm_model.num_of_swmm_links, MPI_DATA_TYPE,
                    swmm_model.aux_global_hold_cap.data(), swmm_model.counts, swmm_model.displs,
                    MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
        MPI_Gatherv(swmm_model.new_depth_cap.data(), swmm_model.num_of_swmm_links, MPI_DATA_TYPE,
                    swmm_model.aux_global_new_depth_cap.data(), swmm_model.counts, swmm_model.displs,
                    MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
        MPI_Gatherv(swmm_model.scale_cap.data(), swmm_model.num_of_swmm_links, MPI_DATA_TYPE,
                    swmm_model.aux_global_scale_cap.data(), swmm_model.counts, swmm_model.displs,
                    MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      st.stop(SWMM_MPI);

      // Driven outfalls: the stages go to rank 0 in one collective, entered by every rank
      // under the one global condition "the key lists a node", after the step's coupling
      // gather; rank 0 sets them through the engine's setter before swmm_step.
      if (swmm_model.driven_active()) driven_outfall_set_stage();

      // Step SWMM forward on rank 0. SWMM_STEP sits inside the guard so a
      // non-zero rank reports exactly 0.0 for a solve it never performs.
      if (rank == 0) {
        st.start(SWMM_STEP);
        swmm_model.local_to_global(swmm_model.aux_global_exchange_q, swmm_model.global_exchange_q,
                                    swmm_model.node_to_rank_dict);
        // Durably log this step's (dt, exchange_q) so a future resume can replay 0..t_k.
        // SWMM_LOG and SWMM_SOLVE are children of SWMM_STEP and are never open at
        // the same time, so SWMM_SOLVE + SWMM_LOG <= SWMM_STEP holds per rank.
        st.start(SWMM_LOG);
        swmm_model.log_exchange_step(global_dt, swmm_model.global_exchange_q);
        if (swmm_model.exchange_hold_active)
          swmm_model.log_exchange_hold((double)(simtime + global_dt), (double)global_dt);
        st.stop(SWMM_LOG);
        // The return code is captured inside the SWMM_SOLVE bracket and checked after
        // it, so the bracket holds the swmm_step() call alone; the check still runs
        // before anything reads global_new_depth.
        st.start(SWMM_SOLVE);
        const int swmm_step_rc =
            swmm_step(&swmm_local_elapsedTime, swmm_model.global_exchange_q, swmm_model.global_new_depth, global_dt);
        st.stop(SWMM_SOLVE);
        swmm_model.stop_on_swmm_error(swmm_step_rc, "swmm_step", "during a coupled timestep");
        // Driven outfalls (rank 0): each outfall's flow and its outfall_stage.bin record,
        // one per SWMM step beside this step's side-file record.
        if (swmm_model.driven_active())
          swmm_model.log_driven_flows((double)(simtime + global_dt), (double)global_dt, (double)global_dt,
                                      (double)cell_size, (double)arglist.hextra);
        if (swmm_model.coupled_exchange_end_of_step != 0) {
          // DR-7: SWMM hands out A and S of each coupling junction after its step.
          const int coeff_rc = swmm_getNodeCouplingCoeffs(swmm_model.global_coupling_a,
                                                          swmm_model.global_coupling_s,
                                                          swmm_model.global_num_of_swmm_links);
          if (coeff_rc != swmm_model.global_num_of_swmm_links) {
            std::cerr << ERROR "SWMM returned " << coeff_rc << " of "
                      << swmm_model.global_num_of_swmm_links
                      << " coupling nodes' A and S after a coupled timestep." << std::endl;
            MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
          }
        }
        swmm_model.global_to_local(swmm_model.global_new_depth, swmm_model.aux_global_new_depth,
                                    swmm_model.node_to_rank_dict);
        if (swmm_model.coupled_exchange_end_of_step != 0) {
          swmm_model.global_to_local(swmm_model.global_coupling_a, swmm_model.aux_global_coupling_a,
                                      swmm_model.node_to_rank_dict);
          swmm_model.global_to_local(swmm_model.global_coupling_s, swmm_model.aux_global_coupling_s,
                                      swmm_model.node_to_rank_dict);
        }
        st.stop(SWMM_STEP);
      }

      st.start(SWMM_MPI);

      // Scatter new_depth from rank 0 to all ranks
      MPI_Scatterv(swmm_model.aux_global_new_depth, swmm_model.counts, swmm_model.displs,
                   MPI_DATA_TYPE, swmm_model.new_depth.data(), swmm_model.num_of_swmm_links,
                   MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      if (swmm_model.coupled_exchange_end_of_step != 0) {
        MPI_Scatterv(swmm_model.aux_global_coupling_a, swmm_model.counts, swmm_model.displs,
                     MPI_DATA_TYPE, swmm_model.coupling_a.data(), swmm_model.num_of_swmm_links,
                     MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
        MPI_Scatterv(swmm_model.aux_global_coupling_s, swmm_model.counts, swmm_model.displs,
                     MPI_DATA_TYPE, swmm_model.coupling_s.data(), swmm_model.num_of_swmm_links,
                     MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      st.stop(SWMM_MPI);

      // Driven outfalls: the requested backflow rates reach every rank after the step's depth
      // scatter, and the backflow kernel takes them from the owning cells, before wet_dry
      // (the exchange-before-wet_dry rule above).
      if (swmm_model.driven_active()) {
        driven_outfall_scatter_backflow();
        driven_outfall_apply_backflow();
      }
      st.stop(SWMM_TIME);
      // T1 per-step records (rank 0): written only on a step in which SWMM stepped.
      // Between the SWMM_TIME and COMPUTE_TIME brackets, so DIAG_TIME is opened while
      // no other category is, and after the step's last collective. The record's
      // stamp is the END time of this TRITON step because simtime advances later.
      if (rank == 0 && swmm_model.global_num_of_swmm_links > 0 && swmm_model.step_diag_due()) {
        st.start(DIAG_TIME);
        swmm_model.capture_step_diag(simtime + global_dt, global_dt);
        st.stop(DIAG_TIME);
      }
      // T2 net exchange with SWMM (see the same read after the interval/lag block).
      if (diag_surface.domain_balance)
      {
        st.start(DIAG_TIME);
        diag_surface.add_exchange(swmm_model.exchange_q.data(), swmm_model.num_of_swmm_links, (double)global_dt);
        st.stop(DIAG_TIME);
      }
      // T2 driven-outfall backflow terms, at the same position (only with outfalls listed).
      if (diag_surface.domain_balance && swmm_model.driven_active()) diag_driven_outfall_ledger();
      st.start(COMPUTE_TIME);
    }
#endif

    Kernels::wet_dry(rows*cols, rows, cols, global_dt, device_vec[H], device_vec[QX], device_vec[QY], device_vec[DEM], device_vec[MAXH], arglist.hextra,size);


    if (size > 1)
    {
      Kernels::halo_copy_from_gpu(2 * cols*GHOST_CELL_PADDING, rows, cols, device_vec[H], device_vec[QX], device_vec[QY], device_vec[HALO]);

      if (arglist.gpu_direct_flag)
      {
        gpuStreamSynchronize(streams);
        st.stop(COMPUTE_TIME);

        st.start(BALANCING_MPI_TIME);
        st.start(MPI_TIME);
        MpiUtils::exchange(device_vec[HALO], 12*GHOST_CELL_PADDING, cols, rank, size, USE_HALO);
        st.stop(MPI_TIME);
        st.stop(BALANCING_MPI_TIME);

        st.start(COMPUTE_TIME);
      }
      else
      {
        gpuMemcpyAsync(host_vec[HALO], device_vec[HALO], nbytes_halo, gpuMemcpyDeviceToHost, streams);
        gpuStreamSynchronize(streams);
        st.stop(COMPUTE_TIME);

        st.start(BALANCING_MPI_TIME);
        st.start(MPI_TIME);
        MpiUtils::exchange(host_vec[HALO], 12*GHOST_CELL_PADDING, cols, rank, size, USE_HALO);
        st.stop(MPI_TIME);
        st.stop(BALANCING_MPI_TIME);

        st.start(COMPUTE_TIME);
        gpuMemcpyAsync(device_vec[HALO], host_vec[HALO], nbytes_halo, gpuMemcpyHostToDevice, streams);
      }

      Kernels::halo_copy_to_gpu(2 * cols*GHOST_CELL_PADDING, rows, cols, device_vec[H], device_vec[QX], device_vec[QY], device_vec[HALO]);

      Kernels::wet_dry_qy_halo(2 * cols*GHOST_CELL_PADDING, rows, cols, device_vec[H], device_vec[QY], device_vec[DEM], arglist.hextra);

    }


    st.stop(COMPUTE_TIME);
  }

  template<typename T>
  int triton<T>::diag_row_offset() const
  {
    int offset = 0;
    for (int k = 0; k < rank && k < (int)pd.part_dims.size(); k++)
    {
      offset += pd.part_dims[k].first - 2 * GHOST_CELL_PADDING;
    }
    return offset;
  }


  template<typename T>
  void triton<T>::diag_print_row(int print_id, T t_end)
  {
    if (!diag_surface.any()) return;
    st.start(DIAG_TIME);
    diag_surface.print_instant(rows, cols, device_vec[H], (double)arglist.hextra, print_id, (double)t_end);
    st.stop(DIAG_TIME);
  }


#ifdef TRITON_SWMM
  // ---------------------------------------------------------------------------------------
  // Driven-stage open-water outfalls (cfg swmm_driven_outfalls, chunk 1j.1). Everything below
  // runs only when the key listed at least one outfall; the call sites in compute_new_state
  // are guarded by swmm_model.driven_active(), which is the same on every rank. The list, its
  // cells and the engine side are swmm_triton's (swmm_triton.h); this is the device and MPI
  // half. Coupling work, so every bracket here is the SWMM_TIME one the call sites sit in.
  // ---------------------------------------------------------------------------------------

  template<typename T>
  void triton<T>::driven_outfall_init()
  {
    SWMM_triton::driven_outfalls_t& d = swmm_model.driven;
    const int n = d.n();

    // The coupled nodes' device arrays and positions go stale under a dynamic repartition
    // (create_device_vectors rebuilds device_vec and nothing re-adds them), and a driven
    // outfall's flat cell index would too. Refused rather than left to corrupt a run.
    if (strcmp(arglist.domain_decomposition.c_str(), TYPE_DYNAMIC) == 0 && size > 1)
    {
      if (rank == 0)
        std::cerr << ERROR "swmm_driven_outfalls is not supported with domain_decomposition=dynamic: "
                     "an outfall's cell index would go stale at the first repartition." << std::endl;
      MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE);
    }

    // Each owner reads the DEM elevation of its outfalls' cells. A cell with no DEM value
    // gives the stage rule no level, so it stops the run naming the node, on every rank.
    const T nodata = sub_dem.get_no_data_value();
    int bad = 0;
    driven_owned_i_.clear();
    for (int i = 0; i < n; i++)
    {
      if (d.pos[i] < 0) continue;
      const double z_cell = host_vec[DEM][d.pos[i]];
      if (!std::isfinite(z_cell) || z_cell == static_cast<double>(nodata))
      {
        std::cerr << ERROR "Driven outfall " << d.names[i] << ": its DEM cell has no elevation" << std::endl;
        bad = 1;
        continue;
      }
      d.z_cell[i] = z_cell;
      driven_owned_i_.push_back(i);
      char line[512];
      std::snprintf(line, sizeof(line), "SWMM driven outfall %s: cell elevation %.17g, invert %.17g",
                    d.names[i].c_str(), z_cell, d.invert_m[i]);
      std::cerr << IN << line << std::endl;
    }
    int any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, ENSIFY_COMM_WORLD);
    if (any_bad) exit(EXIT_FAILURE);

    // The backflow kernel's arrays: one slot per outfall this rank owns.
    const int m = static_cast<int>(driven_owned_i_.size());
    if (m > 0)
    {
      driven_h_host_.assign(m, (T)0.0);
      driven_q_host_.assign(m, (T)0.0);
      driven_applied_host_.assign(m, (T)0.0);
      std::vector<int> pos_host(m, 0);
      for (int k = 0; k < m; k++) pos_host[k] = d.pos[driven_owned_i_[k]];
      gpuMalloc((void**)&driven_dev_pos_, sizeof(int) * m);
      gpuMalloc((void**)&driven_dev_q_, sizeof(T) * m);
      gpuMalloc((void**)&driven_dev_applied_, sizeof(T) * m);
      gpuMemcpyAsync(driven_dev_pos_, pos_host.data(), sizeof(int) * m, gpuMemcpyHostToDevice, streams);
      gpuStreamSynchronize(streams);
    }

    // A resume: the rate the last SWMM step before the checkpoint asked for, read from the
    // stage file by rank 0 when it positioned it, is held by every rank until the first
    // SWMM step of the resumed segment (only a coupling interval above 1 reaches it). A
    // clean start holds zero.
    if (arglist.checkpoint_id > 0)
    {
      MPI_Bcast(d.resume_q_back.data(), n, MPI_DOUBLE, 0, ENSIFY_COMM_WORLD);
      d.held_q_back = d.resume_q_back;
    }
  }


  template<typename T>
  void triton<T>::driven_outfall_read_stage()
  {
    SWMM_triton::driven_outfalls_t& d = swmm_model.driven;
    const int m = static_cast<int>(driven_owned_i_.size());
    std::fill(d.stage_local.begin(), d.stage_local.end(), 0.0);
    std::fill(d.hold_local.begin(), d.hold_local.end(), 0.0);
    if (m == 0) return;
    // One device-to-host copy per outfall: the depth of its cell.
    for (int k = 0; k < m; k++)
      gpuMemcpyAsync(&driven_h_host_[k], device_vec[H] + d.pos[driven_owned_i_[k]], sizeof(T), gpuMemcpyDeviceToHost, streams);
    gpuStreamSynchronize(streams);
    for (int k = 0; k < m; k++)
    {
      const int i = driven_owned_i_[k];
      const double h = static_cast<double>(driven_h_host_[k]);
      d.hold_local[i] = h;
      d.stage_local[i] = SWMM_triton::driven_outfall_stage(h, static_cast<double>(arglist.hextra), d.z_cell[i], d.invert_m[i]);
    }
  }


  template<typename T>
  void triton<T>::driven_outfall_set_stage()
  {
    SWMM_triton::driven_outfalls_t& d = swmm_model.driven;
    const int n = d.n();
    // One reduction carries every outfall's stage and the depth it was read from: the owner
    // contributes its values and every other rank zeros, so the sum is exact.
    for (int i = 0; i < n; i++)
    {
      d.work_send[i] = d.stage_local[i];
      d.work_send[n + i] = d.hold_local[i];
    }
    st.start(SWMM_MPI);
    MPI_Reduce(d.work_send.data(), d.work_recv.data(), 2 * n, MPI_DOUBLE, MPI_SUM, 0, ENSIFY_COMM_WORLD);
    st.stop(SWMM_MPI);
    if (rank == 0) swmm_model.set_driven_stages(d.work_recv.data(), d.work_recv.data() + n);
  }


  template<typename T>
  void triton<T>::driven_outfall_scatter_backflow()
  {
    SWMM_triton::driven_outfalls_t& d = swmm_model.driven;
    // Rank 0 has just read each outfall's flow (log_driven_flows); every rank learns the
    // requested backflow rates, and each owner keeps its own until the next SWMM step.
    st.start(SWMM_MPI);
    MPI_Bcast(d.q_back_req.data(), d.n(), MPI_DOUBLE, 0, ENSIFY_COMM_WORLD);
    st.stop(SWMM_MPI);
    d.held_q_back = d.q_back_req;
  }


  template<typename T>
  void triton<T>::driven_outfall_apply_backflow()
  {
    SWMM_triton::driven_outfalls_t& d = swmm_model.driven;
    d.step_applied_m3 = 0.0;
    d.step_deficit_m3 = 0.0;
    const int m = static_cast<int>(driven_owned_i_.size());
    if (m == 0) return;
    for (int k = 0; k < m; k++) driven_q_host_[k] = static_cast<T>(d.held_q_back[driven_owned_i_[k]]);
    gpuMemcpyAsync(driven_dev_q_, driven_q_host_.data(), sizeof(T) * m, gpuMemcpyHostToDevice, streams);
    gpuStreamSynchronize(streams);

    SWMM_triton::compute_driven_outfall_backflow(m, driven_dev_pos_, cell_size, global_dt,
                                                 device_vec[H], device_vec[QX], device_vec[QY], arglist.hextra,
                                                 driven_dev_q_, driven_dev_applied_);

    gpuMemcpyAsync(driven_applied_host_.data(), driven_dev_applied_, sizeof(T) * m, gpuMemcpyDeviceToHost, streams);
    gpuStreamSynchronize(streams);
    // The volumes of this step: what each cell gave up, and what the limiter refused of what
    // was asked (the difference is SWMM-side volume the surface did not supply, never created).
    for (int k = 0; k < m; k++)
    {
      const double applied = static_cast<double>(driven_applied_host_[k]);
      const double requested = static_cast<double>(driven_q_host_[k]);
      d.step_applied_m3 += applied * static_cast<double>(global_dt);
      if (requested > applied) d.step_deficit_m3 += (requested - applied) * static_cast<double>(global_dt);
    }
  }


  template<typename T>
  void triton<T>::diag_driven_outfall_ledger()
  {
    st.start(DIAG_TIME);
    diag_surface.add_outfall_backflow(swmm_model.driven.step_applied_m3, swmm_model.driven.step_deficit_m3);
    st.stop(DIAG_TIME);
  }
#endif


	template<typename T>
	void triton<T>::get_observation_data_to_host()
	{
		if (arglist.print_option.find("h") != std::string::npos)
		{
			Kernels::copy_observation_points (num_of_obs_points, device_vec[H], device_vec[OBSH], device_vec_int[OBSRELATIVEINDEX]);
			gpuMemcpyAsync(host_vec[OBSH], device_vec[OBSH], nbytes_obs, gpuMemcpyDeviceToHost, streams);
			gpuStreamSynchronize(streams);
		}
		if (arglist.print_option.find("u") != std::string::npos)
		{
			Kernels::copy_observation_points (num_of_obs_points, device_vec[QX], device_vec[OBSQX], device_vec_int[OBSRELATIVEINDEX]);
			gpuMemcpyAsync(host_vec[OBSQX], device_vec[OBSQX], nbytes_obs, gpuMemcpyDeviceToHost, streams);
			gpuStreamSynchronize(streams);
		}
		if (arglist.print_option.find("v") != std::string::npos)
		{
			Kernels::copy_observation_points(num_of_obs_points, device_vec[QY], device_vec[OBSQY], device_vec_int[OBSRELATIVEINDEX]);
			gpuMemcpyAsync(host_vec[OBSQY], device_vec[OBSQY], nbytes_obs, gpuMemcpyDeviceToHost, streams);
			gpuStreamSynchronize(streams);
		}
	}


  template<typename T>
  void triton<T>::new_domain_decomposition()
  {
      
    if(MPI_time_based_domain_decomposition()){;

      reset_arrays();

      process_source_locations();

      process_observation_cells();
      
      process_boundary_condition();

      partition_matrix_files_dynamic();
      
      process_runoff();
      create_host_aux_vectors();
      
      create_host_vectors();
      create_device_vectors();

      //a call to out.init is again neccessary to set the output configuration
	T xll = dem.get_xll_corner();
	T yll = dem.get_yll_corner();
	T cellsize = dem.get_cell_size();
	out.init(rows, cols, xll, yll, cellsize, rank, size, project_dir, arglist.output_folder, arglist.outfile_pattern, arglist.time_series_flag, cfg_content, arglist.output_option);

      if (arglist.time_series_flag)
      {
	out.init_time_series(num_of_obs_points, arglist.observation_x_loc.size(), relative_obs_index, observation_cells, observation_cells_global, arglist.print_option, arglist.checkpoint_id);

      }
      

    }


  }
  
  template<typename T>
  int triton<T>::MPI_time_based_domain_decomposition()
  {
    int *dyn_rows = new int[size];
    T *mpi_time_all = new T[size];
    T sumMPI;
    T mpi_time = st.get_custom_time(BALANCING_MPI_TIME);
    int sum_rows;
    int flag=0;


    MPI_Gather(&mpi_time, 1, MPI_DATA_TYPE, &mpi_time_all[rank], 1, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);

    if(rank==0){
      sumMPI=0.0;
      for(int j=0;j<size;j++){
        sumMPI+=mpi_time_all[j];
      }
      
      sum_rows=0;
      for(int j=0;j<size;j++){
	T factor = mpi_time_all[j]*size/sumMPI - 1.0;
        if(fabs(factor)>0.05){ //greater than 5%
          flag=1;
        }
        //0.1 is a weight factor to enforce gradual changes in domain size from one step to another
        dyn_rows[j]=pd.part_dims[j].first + (int) floor((factor)*pd.rows/size*0.1);
        //at least 2 real rows per subdomain 
        dyn_rows[j]=max(dyn_rows[j],2+2*GHOST_CELL_PADDING);
        sum_rows+=dyn_rows[j]-2*GHOST_CELL_PADDING;
      }
      
      if(sum_rows<=pd.rows){
        int rem = pd.rows - sum_rows;
        if(rem>0){
          for(int j=0;j<rem;j++){
            dyn_rows[j]++;
          }
        }
      }else{
        std::cerr << ERROR "Re-partitioning algorithm is wrong" << std::endl;
        exit(EXIT_FAILURE); 
      }
    }
    MPI_Barrier(ENSIFY_COMM_WORLD);
    
    MPI_Bcast(&flag, 1, MPI_INT, 0, ENSIFY_COMM_WORLD); 
    
    if(flag==0){
      st.restart(BALANCING_MPI_TIME);
      return 0; 
    }

    MPI_Bcast(dyn_rows, size, MPI_INT, 0, ENSIFY_COMM_WORLD); 


    for(int i=0;i<pd.size;i++){
      pd.part_dims[i].first=dyn_rows[i];
    }

    st.restart(BALANCING_MPI_TIME);
    
    delete[] dyn_rows;
    delete[] mpi_time_all;
    

    return 1;

  }


  template<typename T>
  void triton<T>::reset_arrays()
  {

    delete[] host_vec[EXTBCV2];
    delete[] host_vec[EXTBCV1];
    delete[] host_vec[RUNIN];
    delete[] host_vec[HYGV];
    delete[] host_vec[HYGT];
    delete[] host_vec[DT];
    delete[] host_vec[HALO];
    delete[] host_vec[SQRTH];
    delete[] host_vec[RHSQY1];
    delete[] host_vec[RHSQY0];
    delete[] host_vec[RHSQX1];
    delete[] host_vec[RHSQX0];
    delete[] host_vec[RHSH1];
    delete[] host_vec[RHSH0];

    delete[] host_vec_int[BCNROWSVARS];
    delete[] host_vec_int[BCINDEXSTART];
    delete[] host_vec_int[BCTYPE];
    delete[] host_vec_int[BCRELATIVEINDEX];
    delete[] host_vec_int[RUNID];
    delete[] host_vec_int[SRCP];
    
    //not neccessary since we are inside output so we already copied this data to the CPU
    /*gpuMemcpyAsync(host_vec[H], device_vec[H], nbytes, gpuMemcpyDeviceToHost, streams);
    gpuMemcpyAsync(host_vec[QX], device_vec[QX], nbytes, gpuMemcpyDeviceToHost, streams);
    gpuMemcpyAsync(host_vec[QY], device_vec[QY], nbytes, gpuMemcpyDeviceToHost, streams);
    if (arglist.max_value_print_option.size() > 0)
    {
      gpuMemcpyAsync(host_vec[MAXH], device_vec[MAXH], nbytes, gpuMemcpyDeviceToHost, streams);
    }
    gpuStreamSynchronize(streams);*/

    gpuStreamDestroy(streams);
    while (!device_vec.empty())
    {
      gpuFree(device_vec.back());
      device_vec.pop_back();
    }
    while (!device_vec_int.empty())
    {
      gpuFree(device_vec_int.back());
      device_vec_int.pop_back();
    }

  }


  template<typename T>
  void triton<T>::partition_matrix_files_dynamic()
  {   
    if(strcmp(arglist.input_option.c_str(), "SEQ")==0){ //sequential
      sub_dem.resize(1,1);
      sub_nin.resize(1,1);

      sub_dem = MpiUtils::scatter_exchange(dem.get_data(), pd, rank);
      sub_nin = MpiUtils::scatter_exchange(nin.get_data(), pd, rank);
      
      if(arglist.runoff_map.size() > 0)
      {
        sub_rin = MpiUtils::scatter_exchange_int(rin.get_data(), pd, rank);
      }

    }else{
      //gather dem
      if (rank == 0)
      {
        MPI_Gatherv(sub_dem.get_address_at(0, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      else
      {
        MPI_Gatherv(sub_dem.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      sub_dem.resize(1,1);
      sub_dem = MpiUtils::scatter_exchange(out.total_data_arr, pd, rank);
      
      //gather nin
      if (rank == 0)
      {
        MPI_Gatherv(sub_nin.get_address_at(0, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      else
      {
        MPI_Gatherv(sub_nin.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
      }
      sub_nin.resize(1,1);
      sub_nin = MpiUtils::scatter_exchange(out.total_data_arr, pd, rank);

      if(arglist.runoff_map.size() > 0)
      { 
        //gather rmap
        if (rank == 0)
        {
          MPI_Gatherv(sub_rin.get_address_at(0, 0), out.cur_proc_data_size, MPI_INTEGER, out.total_data_arr_int, out.recvcounts, out.displs, MPI_INTEGER, 0, ENSIFY_COMM_WORLD);
        }
        else
        {
          MPI_Gatherv(sub_rin.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_INTEGER, out.total_data_arr_int, out.recvcounts, out.displs, MPI_INTEGER, 0, ENSIFY_COMM_WORLD);
        }
        sub_rin.resize(1,1);
        sub_rin = MpiUtils::scatter_exchange_int(out.total_data_arr_int, pd, rank);
      }


    }
    
    rows = sub_dem.get_num_rows();
    cols = sub_dem.get_num_cols();
      
    sub_dem.set_nrows(sub_dem.get_num_rows());
    sub_dem.set_ncols(sub_dem.get_num_cols());
    sub_dem.set_cell_size(dem.get_cell_size());
    sub_dem.set_xll_corner(dem.get_xll_corner());
    sub_dem.set_yll_corner(dem.get_yll_corner());
    sub_dem.set_no_data_value(dem.get_no_data_value());


    //gather H
    if (rank == 0)
    {
      MPI_Gatherv(sub_hin.get_address_at(0, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }
    else
    {
      MPI_Gatherv(sub_hin.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }

    sub_hin.resize(1,1);
    sub_hin = MpiUtils::scatter_exchange(out.total_data_arr, pd, rank);


    //gather QX
    if (rank == 0)
    {
      MPI_Gatherv(sub_qxin.get_address_at(0, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }
    else
    {
      MPI_Gatherv(sub_qxin.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }
    sub_qxin.resize(1,1);
    sub_qxin = MpiUtils::scatter_exchange(out.total_data_arr, pd, rank);
    
    //gather QY
    if (rank == 0)
    {
      MPI_Gatherv(sub_qyin.get_address_at(0, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }
    else
    {
      MPI_Gatherv(sub_qyin.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }
    sub_qyin.resize(1,1);
    sub_qyin = MpiUtils::scatter_exchange(out.total_data_arr, pd, rank);


    //gather MAXH
    if (rank == 0)
    {
      MPI_Gatherv(sub_max_value_h.get_address_at(0, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }
    else
    {
      MPI_Gatherv(sub_max_value_h.get_address_at(GHOST_CELL_PADDING, 0), out.cur_proc_data_size, MPI_DATA_TYPE, out.total_data_arr, out.recvcounts, out.displs, MPI_DATA_TYPE, 0, ENSIFY_COMM_WORLD);
    }
    sub_max_value_h.resize(1,1);
    sub_max_value_h = MpiUtils::scatter_exchange(out.total_data_arr, pd, rank);

    if(rank == 0){
      std::cerr << OK "Data has been re-partitioned" << std::endl;
    }

  }


}

#endif
