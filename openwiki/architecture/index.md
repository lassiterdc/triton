# Files

- [MPI decomposition and device execution](parallel-execution.md) - How TRITON distributes raster rows, stages device state, exchanges halos, and rebuilds partitions, including coupled-run collective constraints.
- [Simulation ownership and lifecycle](simulation-lifecycle.md) - End-to-end control flow from MPI and Kokkos startup through model initialization, timestep execution, checkpoint publication, and SWMM shutdown.
- [SWMM snapshots and output continuity](swmm-state-snapshots.md) - How the coupled adapter restores engine state, positions binary output and separate journals, and decides whether a checkpoint can resume.
