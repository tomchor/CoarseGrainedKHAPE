# KHAPE — Kelvin-Helmholtz Available Potential Energy

Computes Available Potential Energy (APE) from three-dimensional Kelvin-Helmholtz instability simulations using the Winters et al. (1995) sorting method.

## Pipeline overview

1. **Julia simulation** (`simulation.pbs`) — runs the KH instability on a GPU, writes NetCDF output, and then runs every paper figure script, `postprocessing/plot*.py`, as `plots.pbs` does (`plot5`, which needs the sweep, is only drawn properly by `plots.pbs`). Above `NZ=512` it runs on several GPUs, and the same job merges their files before it draws those figures (see [Multi-GPU runs](#multi-gpu-runs))
2. **Post-processing** — `postprocessing/budgeting.pbs` assembles the SFS KE and APE budgets from the terms the simulation computed online and plots them (the offline computation of those terms lives in `postprocessing/offline/` and runs only as a CI cross-check)
3. **Sweep** — parameter sweep over filter scales, split into two jobs:
   - `postprocessing/sweep_filter.pbs` — filters fields at all scales (shared; runs once regardless of `FIXED_REF`)
   - `postprocessing/sweep_transfer.pbs` — computes and plots energy transfer spectra (per `FIXED_REF` variant); above `NZ=512` the records are split across `SWEEP_PARTS` such jobs, and a last, small one joins their files and plots (see [Run sweep only](#run-sweep-only))
4. **Optional jobs**: the online-vs-offline validation (`postprocessing/validation/validation.pbs`, see [Run the online-vs-offline validation](#run-the-online-vs-offline-validation)), the final figures once the sweep is done (`postprocessing/plots.pbs`), and the 3D isosurface figures, animations and thumbnails (`postprocessing/04_render3d.pbs`, see [Render 3D isosurfaces](#render-3d-isosurfaces))

## Post-processing scripts (`postprocessing/`)

Scripts in `postprocessing/` follow a naming convention by purpose:

| Prefix | Purpose |
|--------|---------|
| `01_online_budgets.py`, `02_plot_budgets.py` | **Budget pipeline.** Every term of the SFS KE and APE budgets is computed by the simulation itself; `01` writes the integrated budgets from those online terms (at the simulation's own filter scales, ℓ = 1 and 7 by default) and `02` plots them. |
| `03_subset_3d.py`, `04_render3d.pbs` | **3D rendering.** `03` cuts a run down to a laptop-sized file for tuning `plot7_3d_volume.jl` locally; `04` is the batch job, submitted by `submit_render3d.sh`, that renders it at chosen times on the HPC (see [Render 3D isosurfaces](#render-3d-isosurfaces)). Both read the simulation output directly, so they need no budgeting run. |
| `offline/01_…` – `offline/05_…` | **Offline budget pipeline, kept as a test.** The independent Python implementation of every term (scipy filtering on a z-padded domain, a numpy density sort, an FFT-filtered reference profile). It is no longer a product: `offline/run_offline_budgets.sh` runs it into `output/offline/` and `pytest --offline-check` compares each term against the assembled online budgets (see [Tests](#tests)). |
| `validation/inv01_…` – `validation/inv10_…` | **Online-vs-offline validation.** The `inv0*` scripts each recompute one quantity of the simulation's online output offline and compare the two in one figure, in `figures/validation/` (`inv04` animates the comparison into `animations/` instead); `inv10` checks that the online budgets close from their volume integrals alone. `validation.pbs` runs them all (see [Run the online-vs-offline validation](#run-the-online-vs-offline-validation)). |
| `sweep1_…` – `sweep3_…` | **Parameter sweep pipeline** over filter scales: filter fields, compute cross-scale transfer at every scale, and plot transfer spectra. |
| `compare_extension.py` | **Wall-extension test.** Compares the sweep with b oddly reflected past the walls against the production (edge) sweep (see [Wall-extension test](#wall-extension-test)). |
| `plot4_…` – `plot7_…` | **Paper figure scripts.** Produce the figures used in the manuscript (ω and b_r snapshots, Hovmöllers of the sweep transfers, SFS KE/APE budget time series, 3D isosurfaces). `plots.pbs` runs every `plot*.py`; `plot7_3d_volume.jl` is Julia and runs in `04_render3d.pbs`. Output goes to `figures/`. |
| `anim1_…`, `X1_…` – `X14_…` | **Extra material.** Animations (`anim*`, requires `ffmpeg`) and the extra figures outside the manuscript set (`X*`, X for extra: Π hovmöllers, snapshot panels, a thumbnail, sweep-spectrum diagnostics, the mixing efficiency). The `X*` scripts write to `postprocessing/extra_figures/`, not `figures/`. |
| `aux*` (under `src/`) | Shared utilities reused across the pipeline (data loading, Gaussian filtering, spatial derivatives, PE/KE budget terms, plotting helpers). |
| `00_get_budgets.sh`, `inv00_get_sweep.sh` | Local helpers that run the budget pipeline or sweep pipeline end-to-end without PBS (see [Running locally](#running-locally-without-pbs)). |
| `*.pbs`, `submit_*.sh` | PBS job scripts and their wrappers (see [Submitting jobs](#submitting-jobs)). |

Every Python script takes `--filename`, the path of the simulation's 3D output file. The other arguments vary by script (`--filter-scales` or `--filter-scale`, `--n-workers` for the scripts that sort, `--fixed-reference` and `--extension` for the sweep and the figures drawn from it), so run any script with `--help` for its full argument list.

### Where the budgets come from

The SFS KE budget (Kˢ, ∂ₜKˢ, Π_K, ε_Kˢ, τ(w,b_r)) and the SFS APE budget (S̃, ∂ₜS̃, Π_A, ε_Aˢ, Rˢ, and the same τ) are computed online by `kelvin_helmholtz_instability.jl` at each of its `--filter_ls` scales, as 3D fields and as volume integrals, and written unconditionally. The resolved APE reservoir is measured against the vertically filtered reference profile ⟨b✶⟩ (Wenegrat, Chor & Barkan, Eq. 2.3): the pipeline filters in x, y **and** z, and against the unfiltered b✶ the resolved reservoir would not vanish for a fluid at rest and the sub-filter remainder would go negative over much of the domain. `01_online_budgets.py` writes the volume integrals into the two integrated budget files (`<stem>_sfs_{ke,ape}_budget_integrated.nc`) that `02_plot_budgets.py` and the tests consume, one record per output time. The 3D fields are not copied anywhere: the assembly itself is `online_budgets` in `src/aux04_online_budgets.py`, which the tests, `plot6_budgets.py`, `X6_panels.py`, `X2_panels.py` and `X4_thumbnail.py` call on the simulation file directly (so `plot6` and `X6` need no post-processing), and which `anim1_panels.py` calls on the x–z slices of the `_2d.nc` file for its panels and its time series. See CLAUDE.md for the full account.

The offline pipeline that used to compute these terms (`postprocessing/offline/`) recomputes every one of them independently and runs only as the CI cross-check. There is no fixed-in-time reference variant of the budgets; the sweep keeps its own (`sweep2 --fixed-reference`).

## Setup

Create the conda environment for Python post-processing:

```bash
conda env create -f environment.yml   # creates env "py313"
conda activate py313
```

The Julia code uses the project's `Project.toml` and `Manifest.toml`, and the Manifest is resolved with Julia 1.13. Instantiate it with `julia --project -e 'using Pkg; Pkg.instantiate()'` on first use. The PBS jobs instantiate it themselves before they run, and find Julia 1.13 through `$JULIA`, juliaup or `$WORK/julia-1.13` (see [Environment](#environment)).

Before submitting any job, set the project to charge, `KHAPE_ACCOUNT` (see [Environment](#environment)).

## Submitting jobs

### File naming convention

| Extension | Role |
|-----------|------|
| `*.pbs`   | PBS job script — passed directly to `qsub`; do not run with `bash` |
| `submit_*.sh` | Wrapper script — constructs job names/log paths and calls `qsub`; this is what you invoke |

Always use the `submit_*.sh` wrappers rather than submitting `*.pbs` files directly — the wrappers ensure job names and log files reflect the run parameters.

Arguments are passed as `KEY=VALUE` pairs in any order and fall back to their defaults when omitted; only `submit_render3d.sh` requires one, for a figure (`TIMES`, or `FROM`/`TO`/`EVERY`). Every wrapper refuses an argument it does not know, so a misspelled key cannot silently fall back to its default; for `submit_sweep.sh`, that would rerun the default sweep over the production files.

### Environment

The submit wrappers take the project to charge and the Python to run from two variables, and two more move the output off the repository, for example to scratch. Every wrapper sources `khape_defaults.sh`, which reads each of them from the environment, then from `khape_local.sh` beside it, and otherwise uses the default in the table below. `KHAPE_ACCOUNT` has no default, and every wrapper stops at submission while it is unset. `khape_local.sh` is ignored by git, so it holds one machine's or one user's settings without any of them entering the repository:

```bash
# khape_local.sh, in the repository's top directory
KHAPE_ACCOUNT=${KHAPE_ACCOUNT:-ABCD0001}                       # the project to charge
KHAPE_PYTHON=${KHAPE_PYTHON:-/path/to/envs/py313/bin/python}   # only where the default below does not fit
```

The file is sourced, so with its lines written as `${VAR:-value}` a value exported in the shell you submit from still wins over it. Only the wrappers and `setup_mpi_env.sh` read it; the tests and the scripts you run by hand read the environment alone. Every wrapper hands the account (`qsub -A`), the Python and, when they are set, the two output directories (`qsub -v`) to its jobs, which PBS would not otherwise pass on. Give absolute paths. No `.pbs` file names an account, a mail address or a Python environment, since the wrapper hands them over at submission, and no tracked file names an account; PBS mails its reports to whoever submitted the job.

| Variable | Default | Read by |
|----------|---------|---------|
| `KHAPE_ACCOUNT` | none | every submit wrapper, which charges each job to it with `qsub -A` and stops at submission while it is unset |
| `KHAPE_PYTHON` | `$HOME/miniconda3/envs/py313/bin/python` | the wrappers, which check that it exists at submission and pass it to every Python job and to the simulation job, for the figures it draws after the run (the path to your `py313` environment's `python`) |
| `KHAPE_OUTPUT_DIR` | `output/` | the simulation (where it writes), every post-processing PBS job (where they read the run), and the tests |
| `KHAPE_PP_OUTPUT` | `postprocessing/output/` | every post-processing script (through `src/aux00_utils.PP_OUTPUT`) and the tests |
| `KHAPE_MPI_DEPOT` | `$WORK/.julia-mpi` | `setup_mpi_env.sh` and multi-GPU simulation jobs: the Julia depot for the packages built against the system MPI |
| `KHAPE_MPI_ENV` | `$KHAPE_MPI_DEPOT/environments/khape-mpi` | the same: the Julia environment that sends MPI.jl to Casper's CUDA-aware OpenMPI (through MPItrampoline) |
| `JULIA` | juliaup's 1.13, else `$WORK/julia-1.13/bin/julia` | `simulation.pbs`, `04_render3d.pbs` and `setup_mpi_env.sh`: the Julia 1.13 to run. No wrapper hands it on, so a job sees it only from the login environment (e.g. `~/.bashrc`; the jobs run in a login shell) |

### Run everything (simulation + post-processing + sweep, with optional validation and plots)

```bash
# Default resolution (Nz=512, the largest 3D run one A100 holds), time-varying reference profile
bash submit_all_pbs.sh

# Custom resolution
bash submit_all_pbs.sh NZ=256

# Above Nz=512: on four GPUs by default (see Multi-GPU runs)
bash submit_all_pbs.sh NZ=1024

# Fixed-in-time reference profile for the sweep transfer (the budgets have no such variant)
bash submit_all_pbs.sh NZ=256 FIXED_REF=1

# Add the online-vs-offline validation and/or the final plots (independently toggleable)
bash submit_all_pbs.sh VALIDATE=1            # + validation (figures + animations); runs the sim with --save_tensors and --save_sorted
bash submit_all_pbs.sh PLOTS=1               # + every plot*.py after sweep_transfer
bash submit_all_pbs.sh VALIDATE=1 PLOTS=1    # the whole pipeline

# The same chain from budgeting on, on the run already in $KHAPE_OUTPUT_DIR (no simulation job)
bash submit_all_pbs.sh SIMULATION=0 PLOTS=1
```

Jobs are chained: `budgeting` starts after the simulation, `sweep_filter` after `budgeting`, and `sweep_transfer` after `sweep_filter` (above `NZ=512`, `SWEEP_PARTS` transfer jobs at once and a small one that joins their files; see Run sweep only). With `SIMULATION=0` there is no simulation job and `budgeting` starts at once, on the run already in `$KHAPE_OUTPUT_DIR` (the wrapper stops if that run does not exist). `budgeting` assembles and plots the integrated budgets from the simulation's online terms (about a minute); when `FIXED_REF=1`, the sweep transfer job builds its own frozen column (see Run sweep only).

`SAVE_SORTED` defaults to `1` on one GPU (on several it is `0`, and `1` is refused; see [Multi-GPU runs](#multi-gpu-runs)), so the simulation also writes the validation-only view of the sorted reference state (the two model-grid z✶ methods, the sorted column, ∫E_b) that `inv06` and `inv07` compare against the offline sort. Every budget term is written regardless, so `SAVE_SORTED=0` gives smaller output and changes no budget number; `VALIDATE=1` turns it back on.

Two optional stages are gated by flags (both default `0`, so the base behavior is simulation + post-processing + sweep):
- `VALIDATE=1` runs the simulation with `--save_tensors` (and with `--save_sorted`, even if `SAVE_SORTED=0`) and submits a parallel **validation** job (`postprocessing/validation/validation.pbs`) after the simulation, writing online-vs-offline comparison figures (`figures/validation/`) and animations (`animations/`).
- `PLOTS=1` submits a **plots** job (`postprocessing/plots.pbs`) after `sweep_transfer` (after the join, when it is split) that runs every `postprocessing/plot*.py`, in name order: `plot4_omega_br_snapshots.py` (spanwise vorticity and b_r snapshots, from the `_2d.nc` file), `plot5_sweep_spectrum_hovmoller.py` (Hovmöllers of the transfers, from the sweep output) and `plot6_budgets.py` (the integrated SFS budgets, assembled from the simulation output itself, so it needs no post-processing). `plot4` and `plot6` are also drawn by the simulation job itself as soon as the run ends (see *Run simulation only*), so the plots job redraws them after the sweep. The 3D figure, `plot7_3d_volume.jl`, has its own job (see [Render 3D isosurfaces](#render-3d-isosurfaces)).

### Run simulation only

```bash
# Default (Nz=512)
bash submit_simulation.sh

# Custom resolution
bash submit_simulation.sh NZ=256

# Also write the per-scale strain/stress tensor components (for online-vs-offline validation)
bash submit_simulation.sh NZ=256 SAVE_TENSORS=1

# Also write the validation-only sorted reference state (for inv06/inv07)
bash submit_simulation.sh NZ=256 SAVE_SORTED=1

# Also write each 3D output as a consecutive-iteration pair (for pytest --offline-check; doubles the 3D output)
bash submit_simulation.sh NZ=256 OFFLINE_CHECK=1

# Several GPUs (four by default above NZ=512; see Multi-GPU runs)
bash submit_simulation.sh NZ=1024
bash submit_simulation.sh NZ=1024 NGPUS=8
```

The grid is isotropic (Δx = Δy = Δz) on a domain of one KH wavelength λ in x, λ/3 in y and 25h in z, so `NZ` sets the whole grid: 288 × 96 × 512 cells at `NZ=512`. The Reynolds number scales as Re = Re₀ Nz^(4/3) (Kolmogorov resolution at fixed domain height), with Re₀ = 0.1 by default, i.e. Re = 410 at Nz=512 and Re = 1032 at Nz=1024 (576 × 192 × 1024 cells), the production run. The progress lines of the simulation log print the resolution as `1.2L_K/Δx`, with L_K the Kolmogorov scale of the largest horizontally averaged dissipation rate (after Kaminski & Smyth 2019), which is at or above 1 while the run is resolved. In the production run its minimum was 1.07, at t ≈ 119.5, so Δx ≤ 1.12 L_K throughout (the smallest L_K was 0.0219h).

When the run ends, the simulation draws its animations from the `_2d.nc` file into `animations/`: `khi_Nz<NZ>_Ri0.10_2d.mp4`, and a panels animation of the SFS budget terms for each filter scale (`khi_Nz<NZ>_Ri0.10_panels_l<ℓ>.mp4`). The same job then runs every paper figure script, `postprocessing/plot*.py`, in name order, into `figures/`; the `X*` extra figures are not drawn. `plot4_omega_br_snapshots.py` reads the `_2d.nc` file and `plot6_budgets.py` assembles the SFS budgets from the 3D file itself. `plot5_sweep_spectrum_hovmoller.py` reads the sweep output, which does not exist yet at that point, so it fails there, or draws an earlier sweep of the same run name if one is on disk; `plots.pbs` draws it after the sweep. A figure that fails is logged as a warning rather than failing the job, so jobs chained on the simulation with `afterok` still start. The wrapper checks `KHAPE_PYTHON` at submission and passes it to the job for this.

`SAVE_TENSORS=1` passes `--save_tensors` to the Julia simulation, which additionally outputs the
resolved strain-rate (S̄ⁱʲ) and sub-filter stress (τⁱʲ) tensor components at each filter scale. These
are full 3D fields (off by default to keep production output lean) and are consumed only by the
validation scripts in `postprocessing/validation/`.

`SAVE_SORTED` (default 1 on one GPU) passes `--save_sorted`, which additionally outputs the adiabatically sorted reference
state in the forms only the validation reads: the reference height `z✶_3dsort` (`ThreeDimensionalSort`) and
`z✶_heaviside` (`HeavisideIntegral`) as 3D fields on the model grid, the sorted column `z✶_1dsort` / `b✶_1dsort`
(what `VerticalSort` builds; see CLAUDE.md, Online sorted reference state) on its own N = Nx·Ny·Nz vertical axis, and ∫E_b. The column itself is built and used by every
budget term whether or not it is written; the flag decides only whether the two extra model-grid sorts run and
whether the column goes to the file. All of these go into the main output file, since one `NetCDFWriter` holds
both grids; the resulting per-grid dimension suffixing is undone at load time by the post-processing loader.
`inv06_compare_sorted_profiles.py` and `inv07_compare_local_ape.py` compare them against the offline sort.

`OFFLINE_CHECK=1` passes `--offline_check`, which makes the 3D writer also write the record one time step after each output (`ConsecutiveIterations`). Only the offline pipeline reads those pairs, to form its own tendencies for `pytest --offline-check`; the online tendencies come from `TimeDerivative` and need no pair, so the default (`0`) writes one record per output time and halves the 3D output. CI's offline-check run passes the flag. The three flags are written to both output files as 0/1 global attributes (`save_tensors`, `save_sorted`, `offline_check`), which is how the post-processing tells what a run contains.

### Multi-GPU runs

An Nz=512 run peaks at 43 GiB on one A100-80GB (measured with `--save_sorted`), and Nz=1024 has 8× the cells, so
above `NZ=512` the simulation runs on several GPUs: `NGPUS` (default 1 up to `NZ=512`, 4 up to `NZ=1024`, required
beyond) on whole Casper A100-80GB nodes (so a multiple of 4), one MPI rank per GPU, the domain split into x-slabs
(`--ranks`). Once per machine, first:

```bash
bash setup_mpi_env.sh   # sends MPI.jl to Casper's CUDA-aware OpenMPI, from a Julia environment and depot of its own
```

Oceananigans' distributed model needs an MPI that takes GPU arrays, which the one MPI.jl bundles is not; Casper's
OpenMPI (`intel/2025.2.1 openmpi/5.0.8`, built with CUDA and UCX) is. MPI.jl reaches it through MPItrampoline: pointed
at the system library directly, it would have HDF5_jll (under NCDatasets) load a second OpenMPI of its own, which
cannot share a process with Casper's. The script builds MPIwrapper against Casper's OpenMPI, writes MPIPreferences'
choice of MPItrampoline into `$KHAPE_MPI_ENV`, and checks from the project that MPI.jl reaches Open MPI and that the
NetCDF stack loads beside it. Only multi-GPU jobs load any of it, so one-GPU runs and CI are untouched.

What changes when `NGPUS > 1`:
- `simulation.pbs` asks for `NGPUS/4` nodes, loads OpenMPI (and takes the CUDA toolkit it brings back off
  `LD_LIBRARY_PATH`, where it would shadow CUDA.jl's own libraries), precompiles once and launches the ranks with
  `mpiexec`; `logs/kelvin_helmholtz_<NZ>_gpu_memory.csv` records every GPU's memory every 10 s.
- Every rank writes its own slab, `khi_Nz<NZ>_Ri0.10_rank<r>.nc` and `_2d_rank<r>.nc`. Once the ranks have finished,
  the same job, back in the one-GPU environment (no MPI), stitches them into the two files a one-GPU run writes
  (`merge_rank_output.jl`, ~3 min at Nz=1024) and draws the figures and the animation the one-GPU job draws. A failed
  merge fails the job. Budgeting, validation and the sweep wait on the simulation job, as on one GPU, and read the
  merged files as always.
- The 3D file is merged **virtually**, in seconds: its fields are HDF5 virtual datasets that read each rank's slab
  from the rank file it is in, so the merged file takes almost no space and **the rank files must stay beside it**
  (the directory can move as a whole). A missing rank file would read as fill values, so the Python loader refuses a
  merged file whose rank files are not all there, or were rewritten since by a later run at the same resolution in the
  same directory (every file of a run carries the same `run_id`). The 2D file (9 GB at Nz=1024) is copied, so Julia reads it as any
  file; Julia readers of the virtual 3D file need `allow_virtual_storage!()` from `merge_rank_output.jl` first.
- For a standalone 3D file, which no longer needs the rank files, copy the virtual one with netCDF's own
  `nccopy -k nc4 khi_Nz<NZ>_Ri0.10.nc <copy>.nc` (hours at Nz=1024, and better on a login node than in a job,
  whose memory limit counts the page cache of all that I/O), then delete from the copy the attribute that lists the
  rank files, `ncatted -h -a virtual_rank_files,global,d,, <copy>.nc`. nccopy carries it over, and the Python loader
  refuses a file that lists rank files it cannot find.
- `SAVE_SORTED` and `VALIDATE` are refused: the two model-grid sorts of the validation-only view would each sort one
  rank's slab.

Every budget term is computed as on one GPU: the filter's x-pass and the sorted reference column, the two parts that
need the whole domain, gather it across ranks (`distributed_diagnostics.jl`), and give the one-GPU numbers bit for
bit (`tests/test_distributed_diagnostics.jl`). Every rank keeps its own copy of the sorted column, which grows 8×
per doubling of Nz, so this tops out near Nz=1024. Four A100-80GB hold an Nz=1024 run: 67 GiB per GPU at the peak, of
80, measured over the first outputs, where a time step takes 125 ms and an output ~67 s, after about an hour of setup
and compilation, so a run to t=200 takes ~4–4.5 h. `NGPUS=8` (two nodes) is the fallback should a run need more.

### Run the online-vs-offline validation

```bash
bash submit_all_pbs.sh VALIDATE=1                # default Nz=512: the simulation, then validation beside budgeting
bash submit_all_pbs.sh NZ=256 VALIDATE=1
bash submit_all_pbs.sh SIMULATION=0 VALIDATE=1   # on the run already in $KHAPE_OUTPUT_DIR, with budgeting and the sweep
```

The validation job has no wrapper of its own: `VALIDATE=1` runs the simulation with `--save_tensors` and `--save_sorted` and adds `postprocessing/validation/validation.pbs` to the chain, after the simulation and in parallel with budgeting. It needs a one-GPU run (`NGPUS=1`). With `SIMULATION=0`, the existing run must have been written with `SAVE_TENSORS=1` and `SAVE_SORTED=1`, since `inv03` reads the tensors and `inv06`/`inv07` the sorted state. The job recomputes offline the filtered fields, the cross-scale KE transfer Π_K, the strain/stress tensors, the SFS KE dissipation ε_Kˢ, the sorted reference state, the local APE, the sub-filter APE dissipation ε_Aˢ and the cross-scale APE flux Π_A, and compares each against the simulation's online output, one figure per script in `figures/validation/` (`inv01`–`inv09`). `inv04` instead animates the online, offline and difference fields of Π_K, ε_Kˢ and w into `animations/`, and `inv10` checks that the online budgets close from their volume integrals alone.

### Run post-processing only

```bash
cd postprocessing
bash submit_budgeting.sh                          # default Nz=512
bash submit_budgeting.sh NZ=256
```

One small job, about a minute: `01_online_budgets.py` writes the two integrated budget files from the simulation's online terms
and `02_plot_budgets.py` plots them.

### Run sweep only

The sweep is split into two PBS jobs to avoid race conditions when running both `FIXED_REF` variants simultaneously: the field-filtering step (`sweep1`) runs once and is shared, while the energy transfer and plotting steps (`sweep2`+`sweep3`) run separately per variant.

```bash
cd postprocessing
bash submit_sweep.sh                          # default Nz=512, FIXED_REF=0
bash submit_sweep.sh NZ=256
bash submit_sweep.sh NZ=512 FIXED_REF=1      # fixed-in-time reference profile
bash submit_sweep.sh NZ=512 FIXED_REF=both   # submit both variants; filter runs only once
bash submit_sweep.sh NZ=512 EXTENSION=odd    # the whole sweep with b oddly reflected past the walls
bash submit_sweep.sh NZ=1024                  # the transfer in six jobs over shares of the records, then their join
bash submit_sweep.sh NZ=1024 FILTER=0 PLOTS=1 # the transfer alone, on the filtered file already written, then the plots
```

`N_TIME_SKIP=n` (default 2) has the filter keep every n-th output time, and the transfer works on those.

**Splitting the transfer.** The transfer's memory grows with the records it holds times the cells: the 3D Nz=512 run took 689 GiB of a 730 GiB node in one job, and the Nz=1024 one ran out of it, the sorted column of the padded domain alone being 421 M slots per record there. `SWEEP_PARTS` (default 1 up to `NZ=512`, 6 up to `NZ=1024`, required beyond; also taken by `submit_all_pbs.sh`) splits the records into that many contiguous shares, one job each, all running at once after the filter (`sweep2 --part K/N`, which writes a `_part<K>of<N>` file), and a small job after all of them joins the files into the usual one, checking that they hold every record once and in order, and runs `sweep3` (`sweep2 --merge-parts N`). Every quantity is computed record by record, so the split changes no number. Within a job, each scale's integrals are computed before the next scale is built, so nothing accumulates across the 30 scales, and the sort and the reference-height lookup fill their outputs record by record instead of holding every record twice. `FILTER=0` skips `sweep1` and starts the transfer at once on the filtered file already in place; `PLOTS=1` adds the plots job after the transfer.

Under the default edge extension the sweep does not build its z padding. Its fields keep one padded cell past each wall, which is what the centred gradients at the wall cells read; the filter's `nearest` mode repeats the wall value from there on, as the padding did; and only the sorted reference column still holds the padded fluid. The filtered fields come out bit for bit as on the padded grid and the integrals agree with the padded computation to roundoff, while `sweep1`'s file and the arrays `sweep2` holds are Nz + 2 levels tall instead of 3.7 Nz. `EXTENSION=odd` is a different extension of b, so it keeps the whole padding in the arrays.

#### Wall-extension test

The manuscript leaves the extension of b and b✶ past the walls free (§2) and uses the wall values (§4). `EXTENSION=odd` reflects b oddly about the wall value instead; every other field keeps the wall value, so the comparison changes the buoyancy rule alone. Its files carry an `_odd` tag. `submit_extension_test.sh` (which submits `extension_test.pbs`) runs the odd rule at one scale, snapped to the nearest of the production sweep's 30, and `compare_extension.py` sets it against the production (edge) sweep:

```bash
cd postprocessing
bash submit_extension_test.sh NZ=512 SCALE=20                            # odd rule at l=20 only
python compare_extension.py --filename output/khi_Nz512_Ri0.10.nc --filter-scale 20
python compare_extension.py --filename output/khi_Nz512_Ri0.10.nc --all   # every scale, after EXTENSION=odd
```

A run over a subset of scales (`sweep1 --filter-scales`, as `extension_test.pbs` does) tags its files with the scales, e.g. `_sweep_l20_odd.nc`, so it never replaces a full sweep; `sweep2` takes the same `--filter-scales` to find it, and `compare_extension.py` prefers it for a single-scale comparison.

`FIXED_REF=both` submits the filter job once and two transfer jobs (one for each variant) that both depend on the single filter job. The transfer step writes only the volume integrals (`∫Π_K dV`, `∫Π_A dV`, ...), which is all the sweep plots read; `sweep2_energy_transfer.py --keep-fields` also writes the 4D fields, which are enormous at production resolution.

When `FIXED_REF=1`, the transfer job builds its own frozen reference column: it sorts t=0 of the padded domain (the padded fluid is part of the column even where the arrays leave it out) and broadcasts that row over the time axis, at the cost of one sort. The sweep reads nothing from the budget pipeline.

### Render 3D isosurfaces

`submit_render3d.sh` (which submits `04_render3d.pbs`) runs `plot7_3d_volume.jl` at one or more output times, one figure per time, into `figures/`. `TIMES`, or `FROM`/`TO`/`EVERY`, is required; everything else has a default, and the wrapper lists every argument at its top. The default panels are the Q criterion and the five budget terms `wb_rs`, `Π_K`, `Π_A`, `ε_Ks` and `ε_As` at ℓ = 1, in three rows of two (`COLS`), with 800 ray-march steps per isosurface ray (`SAMPLES`) and a shell half-width of 0.02 of each panel's range (`ISORANGE`; `auto` for Makie's own, ~0.034 at six levels).

```bash
cd postprocessing
bash submit_render3d.sh TIMES=100,120,140                      # default Nz=1024, Q and five budget terms at l=1
bash submit_render3d.sh FROM=60 TO=160 EVERY=10                # a strided range instead of a list: 11 figures
bash submit_render3d.sh TIMES=120 LEVELS=2                     # one time, fewer isosurfaces: much faster
bash submit_render3d.sh TIMES=120 SAMPLES=200 ISORANGE=auto     # Makie's own rays and shells
bash submit_render3d.sh TIMES=100,140 FIELDS=Q,enstrophy       # other panels; bare names pick up _l<SCALE>
bash submit_render3d.sh TIMES=120 FILE=/glade/derecho/scratch/someone/khi_Nz1024_Ri0.10.nc
# one row per budget: tendency / conversion / flux / dissipation
bash submit_render3d.sh TIMES=90 COLS=4 FIELDS="dKs_dt,wb_rs,Π_K,ε_Ks,dEas_dt,-wb_rs,Π_A,ε_As"
```

`plot7_3d_volume.jl` also runs on its own (it needs an OpenGL context, which an X session provides); `--help` lists its options. With none it draws the job's default figure at t = 100 from `$KHAPE_OUTPUT_DIR/khi_Nz1024_Ri0.10.nc`:

```bash
julia +1.13 --project postprocessing/plot7_3d_volume.jl                                       # figures/khi_Nz1024_Ri0.10_3dvol_6panel_l1_t100.0.png
julia +1.13 --project postprocessing/plot7_3d_volume.jl <file> --times 100,120 --levels 2      # another run, two times
```

A `-` prefix on a field negates it, for a term that enters two budgets with opposite sign, and a lone `.` leaves a cell empty so a short row keeps its alignment. `TIMES` and `FIELDS` are comma-separated here and travel to the job colon-separated, because `qsub -v` splits its own variable list on commas — which is also why a range is `FROM`/`TO`/`EVERY` rather than a `100:10:200` literal. `EVERY` has no default: the wrapper does not open the run to find its output interval.

**The job asks for no GPU.** GLMakie needs an OpenGL context, not a GPU, and a Casper compute node has neither a display nor the NVIDIA driver exposed to one. `/usr/bin/Xvfb` plus Mesa's software rasteriser (`LIBGL_ALWAYS_SOFTWARE=1`) gives a context on a plain CPU node, so this is an ordinary batch job needing no modules, no VirtualGL and no FastX session; the job starts its own Xvfb on a free display and kills it on exit. Note `xvfb-run` is *not* installed, only the `Xvfb` binary it wraps. `vglrun` is installed and would render in hardware, but it needs an X server bound to a GPU, which is separate setup.

Software rendering costs about **2 minutes per six-panel figure** at Nz=1024 and the default `SAMPLES=800` (90 s at 200), measured on a Casper CPU node, so the job renders its times one after another, in one Julia process, and its 6 h walltime covers about 150 of them. `ISORANGE` is not a smoothing knob: the visible surface sits at level ± `ISORANGE`, so a wider shell draws each surface further out and weak features near a level appear or vanish with it. Neither setting is in the figure name, so a render at another value replaces the last one at that time. A handful finishes in minutes; PBS charges what is used, not what is asked, though a shorter request does schedule sooner. `LEVELS=2` and a smaller `ZLIM` are faster still. `NCPUS` (default 4) sets the job's cores: Mesa's llvmpipe rasteriser renders with all of them (`LP_NUM_THREADS`), its softpipe fallback with one. The log names the renderer that ran (`OpenGL renderer: ...`) and the time of every frame, split into preparing the fields and rendering them (the first includes Julia's compilation), so a preview at `NCPUS=16` against one at 4 shows directly whether more cores pay. For tuning camera angle, levels and colours a local loop is quicker than any `qsub` round trip, which is what `03_subset_3d.py` (below) is for.

### 3D thumbnail

`THUMBNAIL=1` draws a journal thumbnail (JFM asks for one) at each of `TIMES`: a single field, `Π_A` unless `FIELDS` names another, with no text at all (no title, colourbar, axis labels or ticks), at exactly 1.2:1, 1200 × 1000 figure units, which is 2400 × 2000 px at the default `PX_PER_UNIT=2`. Everything else is the figure's: the same isosurface levels (`LEVELS`/`FRACTIONS`), samples, crop, camera and buoyancy contours on the walls. It is saved as `figures/<run>_3dvol_<field>_l<SCALE>_thumbnail_t<time>.png`, so it never replaces the six-panel figure, and logs to `logs/render3d_Nz<NZ>_Ri0.10_thumbnail.{log,out}`. plot7 checks the saved image's pixels are 6:5 and fails otherwise. Locally, `--thumbnail 1200` (any multiple of 6) with one `--field`.

```bash
bash submit_render3d.sh THUMBNAIL=1 TIMES=100,120,140          # Π_A at three times, to choose from
bash submit_render3d.sh THUMBNAIL=1 TIMES=90 ZLIM=3 FRAME=0     # tighter crop, no box: the data and the wall contours only
bash submit_render3d.sh THUMBNAIL=1 TIMES=120 FIELDS=Q          # another field
```

`FRAME` (1 draws the box edges, 0 leaves only the data) and `BACKGROUND` (any Makie colour, default white) are the thumbnail's own; `AZIMUTH` and `ELEVATION` move the camera (units of π, defaults 1.30 and 0.12) for figures too. Two things to know when tuning the crop. Each panel's range is the 99th percentile of |field| within the crop, so `ZLIM` moves the levels' physical values with it and can bring weak outer surfaces in or out; and a crop that cuts through the outer buoyancy contours leaves short vertical stubs where they leave the walls (|z| < 2.5 does on the Nz=128 run, 3 and 4 do not). Neither `ZLIM` nor `FRAME` is in the file name, so a render with other values replaces the last one at that time.

### Animate the 3D fields

`ANIMATE=1` makes the job render a window of records as an animation instead of figures. A standalone figure scales each panel by its own 99th percentile at that time, which in a movie would hide growth and decay; an animation fixes each panel's scale over the whole window instead, so a surface means the same value in every frame, and structure appears as the billow grows and fades as it decays.

```bash
bash submit_render3d.sh ANIMATE=1                              # every record from t = 10 to the end, at 10 fps
bash submit_render3d.sh ANIMATE=1 FROM=20 TO=150 EVERY=4       # a window, one frame every 4 time units
bash submit_render3d.sh PREVIEW=1                              # a quick test: every 20 time units, half resolution
bash submit_render3d.sh ANIMATE=1 RANGE_WINDOW=90:             # the whole run, scaled by its 3D stage
bash submit_render3d.sh ANIMATE=1 RANGE_STAT=p90 FPS=15 \
    RANGES=../animations/khi_Nz1024_Ri0.10_3dvol_6panel_l1_ranges.toml   # reuse the measured scales
```

The job runs two passes of `plot7_3d_volume.jl`. The first (`--measure`) draws nothing: it writes every panel's 99th percentile of |field|, and its minimum and maximum, at each record to `animations/<name>_ranges.toml`. The second (`--ranges`) renders the frames against those scales into `animations/frames/<name>/` and joins them into `animations/<name>.mp4` with Makie's own ffmpeg, so no module is needed; `<name>` is the figure's name without the time, e.g. `khi_Nz1024_Ri0.10_3dvol_6panel_l1`. Each panel's fixed scale is `RANGE_STAT` of its series (`max` by default, so nothing saturates; `pNN` for a percentile over time), and a panel that changes sign at any record keeps its symmetric pair of surfaces in every frame. `FROM` defaults to 10, past the small-amplitude phase that a fixed scale would render as empty frames; `TO` to the last record; `EVERY` to every record. `RANGES` reuses an earlier job's measured scales, skipping the first pass. `PREVIEW=1` is a quick test of the whole job: an animation with one frame every 20 time units (`EVERY=20`) at half the resolution (`PX_PER_UNIT=1`, a quarter of the pixels), under names of its own (`<name>_preview.mp4`, its own ranges file and frames), so it never replaces the full animation; levels and samples stay as they are, and an `EVERY` or `PX_PER_UNIT` given explicitly overrides it. Its logs are `logs/render3d_Nz<NZ>_Ri0.10_preview.{log,out}`, as a full animation's are `..._anim.{log,out}` (figures keep `render3d_Nz<NZ>_Ri0.10`), so a preview and a full animation can run at the same time. Its scales come from those frames' records only, so they can sit a little below the full run's peak. Every other option (`FIELDS`, `LEVELS`, `SAMPLES`, ...) applies as it does to a figure, and the ranges file refuses a render whose crop, percentile, filter scale or velocity differs from the one it was measured with.

Fixed by the peak, the dissipation panels empty out late in the run: on the Nz=128 test run every budget term peaks during breaking (t ≈ 48–64), and by t = 100 ε_Kˢ and ε_Aˢ are 7–14× below their peaks. The 1024 preview shows the same for τ(w,b_r), Π_A and ε_Aˢ, whose peaks come from the primary 2D billow (t ≈ 40–60), so the fine structure of the 3D stage falls below their weakest surface. `RANGE_WINDOW=FROM:TO` (either end optional, e.g. `90:`) takes each panel's scale from those times only while still animating the whole window: the 3D stage then fills its surfaces, and the earlier frames saturate, every surface up to the innermost reached wherever a term exceeds its scale, which the titles' "(fixed)" range states. Animating only the later phase (`FROM=80`) is the alternative that saturates nothing.

Locally the same two passes are:

```bash
julia +1.13 --project postprocessing/plot7_3d_volume.jl <file> --field Q,wb_rs,Π_K,Π_A,ε_Ks,ε_As --scale 1 --mode isosurface --overlay b --from 10 --measure ranges.toml
julia +1.13 --project postprocessing/plot7_3d_volume.jl <file> --field Q,wb_rs,Π_K,Π_A,ε_Ks,ε_As --scale 1 --mode isosurface --overlay b --from 10 \
    --ranges ranges.toml --frame-dir frames --movie anim.mp4
```

### Subset a run for local plotting

`03_subset_3d.py` writes a small NetCDF of selected fields, times and a z crop, in float32, that `plot7_3d_volume.jl` reads unchanged. It copies the grid reconstruction groups (rewriting the z extent to the crop) and drops `virtual_rank_files`, both of which a plain `to_netcdf` of a sliced dataset would get wrong. Of a `--save_sorted` run (every one-GPU run by default), whose sorted column has a grid of its own, it keeps the model grid alone, under the plain dimension names. Each of `u`, `v` and `w` it keeps brings its filtered counterpart at `--scale` along, which is what `plot7_3d_volume.jl` derives Q, enstrophy and speed from by default, so a figure drawn from the subset matches the one the batch job draws from the run.

```bash
cd postprocessing
$KHAPE_PYTHON 03_subset_3d.py --filename $KHAPE_OUTPUT_DIR/khi_Nz1024_Ri0.10.nc --times 100 120 140
```

`--zlim` defaults to 5, wider than the plotting scripts' own 4, because they derive Q by centred differences: cropping to exactly what gets plotted leaves them one-sided on the boundary.

## Running locally (without PBS)

For development on a workstation (no PBS scheduler), run the simulation and post-processing pipeline directly.

```bash
# Julia simulation (CPU, small grid; CI's run)
julia --project -t 8 kelvin_helmholtz_instability.jl --Nz 128 --Ri 0.1 --stop_time 70 --Re0 0.4 --output_interval 4

# The same split across 2 MPI ranks (CPU, the MPI MPI.jl bundles), then the rank files stitched together
julia --project -e 'using MPI; run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project kelvin_helmholtz_instability.jl --Nz 32 --ranks 2`)'
julia --project merge_rank_output.jl output/khi_Nz32_Ri0.10

# Budgets (assembled from the online terms) and their plots, for an existing NetCDF file
cd postprocessing
bash 00_get_budgets.sh output/khi_Nz128_Ri0.10.nc --filter-scales 1 7

# The offline pipeline, as the cross-check runs it (writes to postprocessing/output/offline/)
N_WORKERS=4 bash offline/run_offline_budgets.sh output/khi_Nz128_Ri0.10.nc --filter-scales 1 7

# Sweep pipeline (sweep1–sweep3)
bash inv00_get_sweep.sh output/khi_Nz128_Ri0.10.nc
```

Set `N_WORKERS` to control the offline pipeline's parallelism (default 1).

## Tests

The test suite checks SFS KE and APE budget closure (rms residual / mean rms of terms < 6%) on the integrated budget files `01_online_budgets.py` writes, and the sign of the energies that have one on the 3D fields, which it reads from the simulation output itself. It expects the CI run, `khi_Nz128_Ri0.10`, in `output/` with its integrated budget files in `postprocessing/output/`. That name is set once, as `STEM` in `tests/conftest.py` (`$KHAPE_TEST_STEM` overrides it).

```bash
pytest tests/ -v -s                                  # closure, positivity, the synthetic filter and Jensen tests (minutes)
pytest tests/ -v -s --offline-check                  # + the offline pipeline as a cross-check (minutes at CI's Nz=128)
julia --project tests/test_distributed_diagnostics.jl   # the multi-GPU pieces against one process, on 2 and 4 CPU ranks
```

`tests/test_distributed_diagnostics.jl` needs no simulation output and no GPU: it runs itself under `mpiexec` and
checks that the distributed Gaussian filter and the sorted column (`distributed_diagnostics.jl`) give the
one-process results bit for bit.

`--offline-check` runs `postprocessing/offline/run_offline_budgets.sh` (unless its output already exists) and `tests/test_offline_check.py` compares every field and every integral of the offline budgets against the online ones, term by term, with tolerances set from measurement; it also runs the `inv0*` validation scripts (`tests/test_online_vs_offline.py`). Without the flag those tests are skipped. It needs a simulation run with `--offline_check` (`OFFLINE_CHECK=1`), whose consecutive-iteration output pairs the offline pipeline differences for its tendencies; the pipeline refuses a run without them.

CI (`.github/workflows/test.yml`) runs on push to `main` and on PR comments starting with `test` (`test_trigger.yml`), from someone with write access and on a PR whose branch is in this repository. It runs the Julia simulation on the CPU (Nz=128, `--Re0 0.4` for Re = 258, outputs every 4 time units) twice in parallel, once as production writes it and once with `--save_sorted --offline_check`, beside the Gaussian filter unit tests (`test-gaussian-filter`), then two jobs in parallel: `test-online` (the production run: assemble → pytest → animation, minutes) and `test-offline-check` (the paired run: the offline pipeline → `pytest --offline-check`). Each test job posts its own commit status, and `report` the combined one. The figures, the integrated budgets and the animations are uploaded as artifacts whether or not the tests pass.

## Logs

Each job writes its logs to the `logs/` directory beside its PBS script: `logs/` for the simulation, `postprocessing/logs/` for the post-processing jobs and `postprocessing/validation/logs/` for the validation.
- `<job_name>.log`: PBS stdout/stderr (written by PBS after the job ends)
- `<job_name>.out`: the job's own output (written live via `tee`)
- for a multi-GPU run, also `logs/kelvin_helmholtz_<NZ>_gpu_memory.csv` (every GPU's memory every 10 s); the merge writes to the simulation's own `.out`

The simulation job is named `kelvin_helmholtz_<NZ>`. The others follow the pattern `<stage>_Nz<NZ>_Ri0.10`, e.g. `budgeting_Nz512_Ri0.10`, `sweep_filter_Nz512_Ri0.10`, `validation_Nz512_Ri0.10`, `plots_Nz512_Ri0.10` and `render3d_Nz512_Ri0.10`. The 3D render adds `_anim`, `_preview` or `_thumbnail` for an animation, a preview or a thumbnail, the sweep transfer adds `_fixed_ref` for `FIXED_REF=1`, both sweep jobs add `_odd` for `EXTENSION=odd`, and a split transfer's jobs add `_part<K>of<N>`, the one that joins them `_merge`. The wall-extension test is `extension_test_Nz<NZ>_l<SCALE>_<EXTENSION>`.

## License

The code is released under the MIT License; see [LICENSE](LICENSE).
