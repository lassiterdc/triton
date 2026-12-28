---
type: build-guide
title: Build configuration, backends, and deployment
description: How CMake selects machine environments, compilers, Kokkos backends, optional integrations, and generated launch helpers; includes container and documentation boundaries.
tags: [build, cmake, kokkos, deployment]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-28T15:45:35.607Z
sources:
  - id: openwiki-source-ed77bc20b48d193bace3dde6
    resource: repo://.gitmodules
  - id: openwiki-source-a79e6b9a2f1425d8d8ab6675
    resource: repo://cmake/machine.cmake
  - id: openwiki-source-5fa12adbff020a936d595f6a
    resource: repo://cmake/machines/frontier/cray_HIP.sh
  - id: openwiki-source-336d381ba9686c37b12da0fb
    resource: repo://cmake/machines/Linux/default_CUDA.sh
  - id: openwiki-source-3c65b3aef9a0f2e2814d30bb
    resource: repo://cmake/machines/Linux/default_SERIAL.sh
  - id: openwiki-source-8a69e9dd86720528c61788e4
    resource: repo://cmake/util.cmake
  - id: openwiki-source-d44494ef3e497fea81240ef8
    resource: repo://CMakeLists.txt
  - id: openwiki-source-bb1ebe868e35e9e500714501
    resource: repo://Dockerfile
  - id: openwiki-source-af7fe2cb8aeceee6c5cdf227
    resource: repo://external/CMakeLists.txt
  - id: openwiki-source-012f2c78e3b1446dfc35803f
    resource: repo://Makefile
  - id: openwiki-source-6cc0aa4b43097c9204bc0e4d
    resource: repo://test/build_venue.py
  - id: openwiki-source-4b8e7dce368774e92d99ea30
    resource: repo://test/CMakeLists.txt
  - id: openwiki-source-058de92abed64f71f18b7b08
    resource: repo://test/exchange_hold_capture_suite.sh
  - id: openwiki-source-8abeb234843fc26ccaf10aa6
    resource: repo://test/openloop/build_openloop.sh
  - id: openwiki-source-1adc494107ee6d8144c823dd
    resource: repo://test/openloop/CMakeLists.txt
  - id: openwiki-source-2cf77ecd8fadace96db3f743
    resource: repo://test/stock_capture/CMakeLists.txt
generated: { by: "omp", at: "2026-12-28T15:45:35.607Z" }
---

# Build configuration, backends, and deployment

## Build ownership and dependencies

The repository-root CMake project enables C and C++, builds `triton.exe` from `src/main.cpp`, requires Python's interpreter during configuration, and requires C++17 without compiler extensions. It runs `set_environment()` **before** `project(triton C CXX)` so machine settings participate in compiler discovery. Kokkos is always added and linked. `.gitmodules` declares Kokkos and yaml-cpp; initialize those submodules before configuring configurations that need them. yaml-cpp is added and linked only for `ENSEMBLE_BUILD`.

CMake, not the repository-root Makefile, builds the executable. Use an out-of-source build directory, configure it against the source root, then invoke `cmake --build` or the generated build helper. The root Makefile owns documentation and Docker convenience targets.

Evidence: [root build](../../CMakeLists.txt), [external dependencies](../../external/CMakeLists.txt), [submodules](../../.gitmodules), [Makefile](../../Makefile).

## Machine selection and precedence

Without `TRITON_IGNORE_MACHINE_FILES`, selection follows this sequence:

1. `MACHINE` comes from the CMake variable, otherwise `TRITON_MACHINE` in the environment, otherwise the host operating-system name.
2. An existing path supplied as `MACHINE` is used directly as a custom machine file.
3. When `MACHINE` equals the host OS name, Python obtains the FQDN. Each machine directory's `__machine__.cmake` may supply `FQDN_REGEX` and optional comma-separated `ENV_VALUES` constraints. One match selects that directory; multiple matches are fatal and require explicit `MACHINE`. No match leaves the OS directory selected.
4. The selected directory is searched for the filename stem `{compiler nickname}_{backend}`. Both selectors default to `default`. A missing file is fatal; there is no automatic search through alternative compiler/backend combinations.

The selected script is copied into the build directory as `triton_env` plus its original extension. Configuration sources the original script and parses its resulting environment. For imported `TRITON_*` settings, an already-defined CMake variable wins, then the calling process's corresponding environment variable, then the sourced script's value. `BACKEND=default` is explicitly eligible for replacement. `COMPILER` is special: its initial CMake value is saved as the profile nickname and removed from the cache, so `-DCOMPILER=gnu` selects a profile rather than directly naming a compiler executable. The actual compiler comes from the imported settings.

Machine scripts are executable configuration, not inert data: they can load modules and change paths. Non-`TRITON_` environment values from the sourced script are propagated into CMake's process environment. Required imported settings are `COMPILER`, `BACKEND`, and `RUN_COMMAND`.

Evidence: [machine selection and import](../../cmake/machine.cmake#L4-L314), [documented profile contract](../../doc/machine_file.rst).

## Compiler, flags, and backend

Machine processing resolves `CMAKE_CXX_COMPILER` with `find_program(COMPILER)`. It assigns `CMAKE_CXX_FLAGS` from `COMPILER_FLAGS` plus `COMPILER_FLAGS_APPEND`, and executable linker flags from the corresponding linker settings. Consequently, direct `CMAKE_CXX_FLAGS` input is not the authoritative flag channel through this macro. `DEBUG` adds `TRITON_DEBUG`.

Normal profile processing accepts CUDA, HIP, SYCL, OPENMP, OPENMPTARGET, THREADS, SERIAL, or `default`, then enables `Kokkos_ENABLE_{BACKEND}`. CUDA also enables `Kokkos_ENABLE_CUDA_CONSTEXPR`; `ARCH` enables `Kokkos_ARCH_{ARCH}`. Available profile files, rather than the accepted-name list alone, determine which combinations can be selected on a machine.

The generic Linux SERIAL profile chooses `mpic++`, `NATIVE`, and `mpirun -n 8`. The generic CUDA profile chooses `mpic++` and one MPI rank. Frontier's Cray HIP profile loads site modules, selects `CC`, `AMD_GFX90A`, `TRITON_HIP_LAUNCHER`, and an eight-rank `srun` launcher, with site-specific GDAL/PROJ/TIFF paths. These are profile defaults, not portable deployment guarantees.

Evidence: [compiler and backend application](../../cmake/machine.cmake#L283-L314), [Linux SERIAL](../../cmake/machines/Linux/default_SERIAL.sh), [Linux CUDA](../../cmake/machines/Linux/default_CUDA.sh), [Frontier HIP](../../cmake/machines/frontier/cray_HIP.sh).

### Manual configuration branch

`TRITON_IGNORE_MACHINE_FILES=ON` skips profile discovery, sourcing, and environment import. It supplies SERIAL when the backend is undefined or `default`, `mpic++` when the compiler is undefined, `mpirun -n 4` when the launcher is undefined, and empty architecture/flag defaults. It then applies the same compiler/flag assignments and Kokkos backend/architecture switches. Do not assume the profile-mode environment precedence operates in this branch.

There is a wrapper limitation: this branch does not materialize `ENVFILE`, while generated build/run/test scripts still emit a `source ./${ENVFILE}` line. For a manual build, invoke the executable and build tool directly in the environment you provisioned rather than assuming a generated environment script exists. No manual configuration or wrapper execution was tested for this page.

Evidence: [manual branch](../../cmake/machine.cmake#L25-L87), [wrapper generation](../../cmake/util.cmake#L23-L78).

## Optional integrations

| Switch or discovery | Build consequence |
|---|---|
| `TRITON_ENABLE_SWMM=ON` | Defines `TRITON_SWMM`, adds the bundled SWMM subdirectory if its CMake entry exists, adds solver include directories, and links `swmm5`; absence of that entry is fatal. |
| `TRITON_SWMM_FLOODING_DEBUG=ON` with SWMM enabled | Adds `SWMM_FLOODING_DEBUG` to `swmm5`. |
| `ENSEMBLE_BUILD=ON` | Adds yaml-cpp, defines `ENSEMBLE_BUILD`, and generates the ensemble launcher instead of the ordinary launcher. |
| GDAL found by `find_package(GDAL)` | Sets `ENABLE_GDAL`, adds include/library settings, and defines `TRITON_GDAL`. Missing GDAL produces a warning and disables this integration. |
| `BUILD_TESTS=ON` | Enables testing, adds the test subtree, and generates `triton_ctest.sh`. |

See [SWMM coupling](../integrations/swmm-coupling.md), [ensemble runs](../workflows/ensemble-runs.md), and [regression and resume tests](../testing/regression-and-resume.md) for runtime behavior and test selection.

Evidence: [optional target wiring](../../CMakeLists.txt#L61-L107), [external selection and GDAL](../../external/CMakeLists.txt).

### Fork-linked replay and stock calibration builds

With both `BUILD_TESTS=ON` and `TRITON_ENABLE_SWMM=ON`, the root build exposes `openloop_driver`. Build just that target with `cmake --build <build-dir> --target openloop_driver`. This C executable links the bundled fork's `swmm5` and `m`, not the TRITON host, MPI, or Kokkos targets. It feeds recorded exchange and driven-outfall stages directly to the library.

For a receipt-bearing build, run `HHEMT_COMPILE_VENUE=toolchain bash test/openloop/build_openloop.sh <out-dir>` on an authorized build machine with the bundled SWMM sources present. The script removes any old receipt before checking the opt-in and exits 2 without compiling if it is absent or different. The script builds SWMM directly with CMake, then compiles the driver with `${CC:-cc}` and OpenMP, without configuring the TRITON host. Use an output directory outside the checkout or ignored by Git. The script refuses a tree with tracked changes or untracked files and checks that HEAD is unchanged and the tree still clean after the build. Only then does it write `openloop_build_receipt.json` beside the driver, recording the commit and SHA-256 hashes of the driver and `libswmm5`. The root CMake target does not produce this receipt.

Python test helpers that initiate builds also require `HHEMT_COMPILE_VENUE=toolchain`: the shared guard skips under pytest or exits 2 when run as a plain script. This is a guard in the test build entrypoints, not a root CMake option.

The same two root build switches register `EXCHANGE-HOLD-CAPTURE` with CTest. Unlike the open-loop driver, that suite runs the coupled `triton.exe` with one and two MPI ranks.

Stock calibration is a separate CMake project, not another root build option. Configure with `cmake -S test/stock_capture -B <stock-build-dir>`, then build that directory. It builds unpatched and capture-patched EPA SWMM 5.2.4 from the same pinned commit with matching compiler and flags; `SWMM524_GIT_URL` can point at a local clone. See [SWMM open-loop replay and calibration](../testing/swmm-open-loop-and-calibration.md) for when to use each engine and the [stock build README](../../test/stock_capture/README.md#build) for artifact locations.

Evidence: [root test gate](../../CMakeLists.txt#L102-L107), [coupled test registration](../../test/CMakeLists.txt#L93-L110), [driver target and link libraries](../../test/openloop/CMakeLists.txt#L1-L11), [standalone build and receipt](../../test/openloop/build_openloop.sh#L14-L77), [Python compile venue guard](../../test/build_venue.py#L11-L21), [separate stock build](../../test/stock_capture/CMakeLists.txt#L12-L58).

## Generated helpers and working directory

Run helpers from the build directory: their environment source, executable, input defaults, and test commands are relative to the current directory. `triton_build.sh` sources the environment and runs `cmake --build .` with the detected physical-core count. `triton_run.sh` accepts a cfg path as argument one and an MPI launcher string as argument two; defaults are the paraboloid cfg and configured `RUN_COMMAND`. The ensemble equivalent accepts a YAML manifest and copies the example manifest and member cfgs into the build tree. CMake also creates an `input` symlink to the source samples.

`triton_ctest.sh` forwards arguments to CTest. `triton_clean.sh` is broader than a compiler clean: its generated removal list includes CMake state, executable, helpers, external build products, sample output directories, ensemble logs, and the build-tree input link. Preserve wanted results before using it.

Evidence: [helper generation](../../cmake/util.cmake#L23-L121).

## Container and documentation deployment

`make docker_build` builds `triton:v1`; `make docker_run` mounts the host's `output` directory at `/app/triton/build/output` and launches the paraboloid sample. The Dockerfile uses separate builder and runner stages based on `mfisherman/mpich:4.2.3`, copies the source into `/app/triton`, installs CMake and GDAL packages, configures with `MACHINE=Linux`, and runs the generated build helper. `/project` wrappers change to the build directory before forwarding arguments; that directory is added to `PATH`. It does not initialize submodules itself, so the copied context must contain required dependencies. The recipe creates a ctest forwarding wrapper without explicitly enabling `BUILD_TESTS`; its existence alone does not establish that tests were configured.

`make doc` drives Doxygen XML followed by Sphinx HTML. It prefers `.venv_triton/bin/python` when present. These targets are separate from the solver compilation path.

This page records source inspection only; no compiler, accelerator, MPI launch, Docker build, or test run was performed.

## Related pages

- [Quickstart](../quickstart.md)
- [Parallel execution](../architecture/parallel-execution.md)
- [SWMM coupling](../integrations/swmm-coupling.md)
- [Ensemble runs](../workflows/ensemble-runs.md)
- [Regression and resume testing](../testing/regression-and-resume.md)
