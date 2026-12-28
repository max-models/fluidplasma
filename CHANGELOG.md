# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- CI: a pull request into `devel` runs the tests not marked `slow` on Python 3.13, and only the notebooks and examples it
  changes. All of them run every night on `devel` and on pull requests into `main`. A failure of the nightly run opens an issue.
- The figures of the examples and tutorials stack their panels in one column, so they read on a
  phone.
- Renamed from carafe to fluidplasma (`import fluidplasma`; environment variables `FLUIDPLASMA_*`).
- Split into three packages: the global models (`GlobalModel`, `Magnetron`, `IonizationRegion`,
  `RFDriver`, `Neutralizer`, reactions, species, the OpenCR sets) moved to globalplasma, the
  neutral gas solver (`GasDynamics`, the limiters, the `gas_sweep` kernels) to gasdynamics; both
  are dependencies, and the names are no longer importable from fluidplasma.
- The sputter wind functions moved from `magnetron` to `fluidplasma.sputter_wind`.
- The `datasets` helpers (`variable`, `stack`) moved to `plasmacoll.datasets`.
- The units helpers now come from the plasma-params package (`plasma_params.units`).
- The cut cells build their grids with `mpiarray.grid.Grid`, which moved there from simgeometry;
  mpiarray joins the `spatial` extra.
- The operators on patches ask patchwork for its symmetric coarse-fine faces, no longer its default.
- `MHD2D.set_state` and `MHD3D.set_state` refuse a potential that is not periodic along a periodic
  axis (a jump above 1e-10 of its range) or not finite, and leave the state as it was. A smaller jump
  is removed, so that no run loses mass and energy through the periodic faces.

### Fixed

- `MHD3D` refuses a periodic axis of one base cell: the halo is two cells wide and was half empty,
  so runs with refined patches lost mass and energy.
- `harris_sheets` returns a periodic potential. The tails of wide sheets and of their seed differed
  between the two sides of the box, so runs lost mass and energy (1e-6 of it in 40 steps for a
  sheet of 0.08 in a box of 2). The nodes on both sides of the box now agree to the last bit in any box.

### Added

- `harris_sheets_3d` and `sheet_diagnostics_3d` (`fluidplasma.mhd3d`): two Harris sheets with
  oblique modes for `MHD3D`, whose mean field is the guide field, and the energy of each mode in
  B_y; `MHD3D.leaf_values`; `examples/plasmoid_reconnection.py --three-d` compares an oblique mode
  on patches with the uniform mesh.
- `examples/plasmoid_reconnection.py --plasmoids`: several islands at S = 2e4 on regridded patches
  against the uniform mesh; the example also prints the drift of the energy, div B and the time
  per cell.
- A Profiling section in the docs, with `MHD2D` on three levels and a regrid from 1 to 64 ranks
  (`benchmarks/mhd_amr.py`, `profiling/mhd_amr.toml`), and an `mpi` extra (mpi4py).
- `HallThruster1D(source=...)`: a prescribed pair source (`PrescribedSource`, `CosineSource`)
  in place of the neutrals and the electron-impact chemistry, ions born at rest and electrons at
  a given temperature, with `collisions=False` for collisionless electrons and `wall_loss=None`.
  `HallThruster1D.charoy()` is the 1D counterpart of the Charoy et al. (2019) benchmark
  (`CharoyField`, 400 A/m^2 on 0.25-1 cm, 200 V to the emission plane at 2.4 cm). With Bohm's
  1/16 it reaches a steady state with a hump in front of the anode, ions leaving at about
  18 km/s and T_e peaking near 60 eV; with the thruster's two-zone 1/160 the region between the
  anode and the source starves and half of the voltage falls across the first cell.
- `Fluid1D(cross_field=CrossFieldTransport(...))`: magnetized electrons with the cross-field
  mobility ``mu_perp = (e / m nu) / (1 + (omega_ce / nu)^2)``, ``nu = nu_m(T_e) + nu_ano``, on the
  faces, ``D_perp = mu_perp T_e``, and an anomalous closure (`HallParameter`, ``nu = omega_ce /
  beta(x)``, or any callable of a `TransportContext`). With a species with momentum the
  finite-difference Jacobian now takes 5 colours (its reach is two cells), which Boeuf's case
  needs to converge; momentum models take about 5/3 more residuals per Jacobian.
- `Magnetron1D`: Boeuf's 1D DC magnetron (argon, 0.6 Pa, 260 V over 2 cm, ``B = 120 mT exp(-x /
  0.3 d)``, a net emission of 0.03 A/m^2) on `Fluid1D` with momentum ions and the cross-field
  electrons; `steady_state` returns a dataset and takes a warm start. With classical transport
  and the PLACEHOLDER argon rates of globalplasma: 4.1 A/m^2 at the anode (Boeuf's PIC 5.1), a
  peak density of 1.5e15 m^-3 at 10.4 mm (2.45e15 at 10-11 mm), E and T_e at 1.8 cm within 15 %.
- `fluidplasma.quasilinear`: the anomalous electron collision frequency of the ECDI/MTSI
  spectrum. `QuasilinearTransport` solves `CyclotronDispersion` on a ``(k_z, k_y)`` grid,
  saturates each unstable mode by `IonTrapping`, `MixingLength` or `FixedLevel` (one free
  constant each, capped at ``e |delta phi| = T_e``) and turns the quasilinear
  electron-wave friction ``<delta n delta E_y> = -(eps_0 k^2 k_y / 2e) |delta phi|^2 Im
  chi_e`` (`mode_force`, ``chi_e`` at the complex ``omega``) into
  ``nu_ano = e <delta n delta E_y> / (m_e n V_d)`` and the flux
  ``Gamma_x = <delta n delta E_y> / B``, from the fastest mode or a growth-weighted average.
  `anomalous_profile` evaluates it along 1D profiles and `QuasilinearClosure` is a
  `HallThruster1D` closure given the electric field profile. For the Hall-thruster ECDI
  (xenon, 20 mT, 2e4 V/m, 1e17 m^-3, 10 eV) Lafleur's ion trapping with ``C = 1`` gives
  ``nu_ano / omega_ce = 0.33`` (fastest mode) or 0.10 (growth-weighted).
- `fluidplasma.dispersion.CyclotronDispersion` on a `DriftPlasma`: the kinetic
  electrostatic relation of the electron-cyclotron drift (ECDI) and modified two-stream
  (MTSI) instabilities, with magnetised drifting Maxwellian electrons (the Bernstein sum
  over ``Gamma_n(b) Z(zeta_n)``, cut where ``Gamma_n`` falls below 1e-14, and its exact
  ``k_z = 0`` form) and unmagnetised warm or cold ions with a flow. `solve` (Newton from
  a guess), `roots` (grid search of a box), `scan` (a branch over ``k_y`` and ``k_z``),
  `spectrum` and `fastest_mode` (the fastest growth over a ``(k_z, k_y)`` grid). The
  tests check the Bernstein waves (to ``n omega_ce`` and ``omega_UH`` as ``k rho_e -> 0``),
  the ``k_z -> 0`` limit, the cold-fluid MTSI quartic, the drift-driven ion-acoustic
  limit at large ``k_z`` and the ECDI bands of a Hall thruster. `plasma_dispersion_function`
  now uses four terms of its asymptotic series beyond ``|zeta| = 30``.
- `benchmarks/gpu_step.py` and the `Running on the GPU` tutorial: end-to-end host and
  device step times for the 2D and 3D Orszag–Tang vortex and the gas window (with and
  without diffusion), with the final states compared, and a guide to what runs on the
  device and what stays on the host.
- `MHD3D(..., backend="cupy")`: the per-patch work buffers, the `mhd_sweep` and
  `ct_contact` kernels and the stable-step reduction on the GPU, through cunumpy's
  dispatch. The fields stay NumPy because patchwork exchanges their halos, refluxes and
  restricts them on the host, so each patch is copied in and its fluxes and edge fields
  out per stage. The 3D Orszag–Tang vortex agrees with the host and with `MHD2D` to
  1e-11, and with `div B` at round-off, also on refined patches, regrids, resistive and
  gravitational runs; by default the backend is the active cunumpy one.
- `MHD2D(..., backend="cupy")`: the per-patch work buffers, the seven kernels and the
  stable-step reduction on the GPU, through cunumpy's dispatch. The fields stay NumPy
  because patchwork exchanges their halos, refluxes and restricts them on the host, so each
  patch is copied in and its fluxes out per stage. Orszag–Tang agrees with the host to
  1e-14 after several steps; on the P16 it is 2.8 times faster per step on a 512x512 patch
  (150 against 53 ms) and no faster on 128x128, where the kernels are a tenth of the step
  and patchwork's flux register and halo exchange dominate. By default the backend is the
  active cunumpy one, so existing runs are unchanged.
- CUDA versions of carafe's seven kernels: `ct_contact`, `gas_sweep`, `mhd_conductive`,
  `mhd_primitive`, `mhd_rate`, `mhd_resistive` and `mhd_sweep`, one thread per cell, face
  or node and the same arithmetic as the Pyccel ones (the kernel tests compare them to
  1e-12). Two signatures make room for them: `mhd_primitive` writes the number of bad
  cells to a one-element array instead of returning it (a kernel cannot return a value)
  and `mhd_rate` accumulates into `out` with atomics, so its caller sets `out` to
  `[0, inf]`. The models still build NumPy arrays, so the device path is reached only by
  passing CuPy arrays to the kernels; the `xp` port of `mhd.py`, `mhd3d.py` and
  `gasdynamics.py` is the next step.
- `carafe.spoke_sputtering`: what a rotating spoke does to the sputtering of the target, from a
  `DriftFluid2D(metal=...)` run. `TargetRecorder` (a `run` callback) records the cathode budget
  per ion species along `y`, the electron density at a probe row and the ionization per unit
  area; `spoke_phase` gives the dominant mode, its phase velocity and the spoke phase of every
  point; `modulation_depth`, `excess_share`, `window_share` and `phase_average` read the flux,
  energy and sputtered flux against it; `jensen_ratio` is `<Y(E) Gamma> / (Y(<E>) <Gamma>)`,
  the bias of a mean-value (0D, IRM) model, split into the correlation of yield and flux and
  the concavity of the yield; `sputtering_report` collects them over a window.
- `GasWindow`: the gas side of a coupling on windows. It advances `GasDynamics` over a
  window with a plasma model's window averages (the ionization sink, the atoms that leave
  the target: returned ions and sputtered metal, the ion friction) given as plain arrays,
  and hands back the densities and the temperature. picnic's `GasWindowCoupling` uses it;
  `GasCoupledDriftFluid` now does too.

### Changed

- The sputter and secondary electron yields come from `plasmacoll.surfaces`:
  `carafe.sputtering` is gone (`BohdanskyYield`, `PowerLawYield`, `ConstantYield`,
  `potential_emission_yield`, `bohdansky_threshold`, `reduced_energy` and
  `krc_nuclear_stopping` are plasmacoll's; `SputterYield` is `plasmacoll.surfaces.SurfaceYield`
  and `as_yield` is `plasmacoll.surfaces.surface_yield`). The masses, surface binding
  energies, work functions and Bohdansky yields of Al, Cr, Cu and Ti in `MATERIALS` are those
  of `plasmacoll.surfaces.SPUTTER_TARGETS` (`sputter_yield(..., law="bohdansky",
  angular=False)`); Au, Mo and Nb keep their own. The yields, the `Magnetron` states and the
  `IonizationRegion` pulses are unchanged to the last digit. A yield returns an array for a
  scalar energy.
- `GasDynamics` is as fast as the former array code on uniform grids, or faster:
  a compiled MUSCL–HLLC sweep (`gas_sweep`, Pyccel with a NumPy version; the
  transverse axes merged into one call), the implicit diffusion and conduction on
  operators kept from step to step (`patchwork.CellOperator.set_diffusion` and its
  reused factorization, solved to 1e-10) with the conserved update from the operator's
  face fluxes, so the totals stay exact whatever the solve's residual, and on a one-patch
  grid the periodic halos filled in place. Per step, against the former code: 1D 200
  cells 0.68 ms (0.74), with diffusion 2.3 ms (2.6); 2D 64 x 32 2.2 ms (3.5), 128 x 64
  6.1 ms (17.0); 2D 64 x 32 with diffusion 8.3 ms (5.3: the unsplit implicit solve
  against the former direction-split tridiagonal one). `benchmarks/gas_dynamics_step.py`
  records them.
- `GasDynamics` lives on a patchwork hierarchy: 1D, 2D or 3D, refined or not
  (`GasDynamics(hierarchy, ...)`; `GasDynamics.uniform(length, cells, cells_y=, cells_z=,
  periodic=)` builds the uniform grid). Three momentum components in any dimension, HLLC
  along each axis, SSP-RK3 with refluxing at coarse–fine faces (the stages recorded with
  `dt/6, dt/6, 2 dt/3`), and the diffusion and conduction implicit on the leaf cells with
  `patchwork.CellOperator`, unsplit instead of axis by axis. The boundaries are keyed by the
  faces of the domain (`"x_lower"`, `"x_upper"`, `"y_lower"`, ...; the periodic axes are
  the hierarchy's, `Boundary.periodic` is gone); volume inputs are numbers, functions of
  the cell centres or arrays of the base level, wall fluxes numbers, functions of the face
  centres or arrays of the base level's faces. `state(level)` and `dataset(level)` give a
  level (`GasState` has `coordinates`, `w` and the level's shape: `(nx,)` in 1D),
  `regrid` refines, and the budget closes to round-off with refined patches. On uniform 1D
  grids the results are the former ones to round-off; in 2D they differ by the former
  splitting error of the diffusion (first order in the step). `GasCoupledDriftFluid`,
  `sputter_wind_gas` and the examples follow.
- `Fluid2D` and `Fluid2DState` are now `Fluid` and `FluidState`, and run on 1D, 2D and 3D
  patchwork hierarchies, refined or not (a `PatchGrid`, or the hierarchy itself), besides
  the tensor `CellGrid` (r–z stays 2D). In ``d`` dimensions an ion with inertia has ``d``
  velocity components and `electron_force` ``d`` components. On a face between levels in
  3D the coarse value is the coarse cell's plus the quadratic corrections along both
  directions of the face. Verified in 3D: a state uniform along a periodic z is the 2D one
  to round-off, a slab uniform in y and z (and a 1D hierarchy) is `Fluid1D` to 1e-10,
  particles and energy over a step on three levels to round-off, ambipolar diffusion in a
  box against its fundamental mode at first order (2.2 % on 8³ cells, 1.2 % on 16³), and a
  blob on 8³ cells with one level of patches has the peak of 16³ to 2e-5.
- `PatchGrid` takes hierarchies of one to three dimensions: `refined` and `from_edges` take
  one interval or array of edges per axis, `refine(*centres, level)`, `locate(*point)`,
  `centres` and `ndim`; its boundaries default to the hierarchy's periodic axes and
  `"dirichlet"`. The curl-curl operator (2D) is assembled when first used.
  `TransportFaces.coarse_neighbours` and `coarse_offset` have one column per direction of
  the face, `(m, k, 2)` and `(m, k)`.
- `MHD2D` fills the fine halos of the vector potential by quadratic interpolation from the
  level below (`exchange_halos(..., interpolation="quadratic")`, patchwork): the resistive
  decay across a coarse–fine edge converges at second order (mean error of B_y 3.5e-3 and
  8.7e-4 on 16 and 32 cells, against 4.3e-3 and 1.3e-3 with bilinear halos).
- Sputter yields depend on the ion energy: `TargetMaterial.argon_yield` and `self_yield`
  are yield models (`carafe.sputtering`, Bohdansky's formula with the Kr–C stopping and
  the empirical threshold; numbers still give a constant yield), evaluated at the ion's
  energy by `DriftFluid2D` (`ion_energy`), `Magnetron` (`ion_energy`, 400 eV) and the IRM,
  which now takes its yields and second ionization energy from the material
  (`IRMTarget(argon_yield=None, ...)`; `carafe.irm.SputterYield` is
  `carafe.sputtering.PowerLawYield`). The `MATERIALS` carry second ionization energies,
  surface binding energies and work functions, and their secondary electron yields come
  from Baragiola's potential emission (`potential_emission_yield`: Ar+ about 0.1, M+ none,
  M2+ 0.06–0.2). The factors of the yields remain placeholders.
- `DriftFluid2D.cathode_budget` returns a dataset per ion species (fluxes, energies, yields,
  ion and secondary electron currents) with the discharge current density at the cathode,
  `sum (Z + gamma) e Gamma`.
- `MHD2D` computes the primitive variables and their positivity check, the stable step, and
  the resistive and Braginskii-conductive face terms in compiled kernels too
  (`mhd_primitive`, `mhd_rate`, `mhd_resistive`, `mhd_conductive`), writes the fluxes into
  work arrays kept per patch instead of new arrays and dicts of slices, and keeps the start
  values of the Heun step in place: a step of the Orszag–Tang vortex on 256 x 256 cells from
  65 ms to 54 ms, on 128 x 128 from 16.5 ms to 13.5 ms, and of resistive Harris sheets with
  conduction on 256 x 256 from 82 ms to 63 ms, with bit-for-bit the same results. New
  profiling regions `carafe.mhd_stable_step`, `carafe.mhd_halos` and `carafe.mhd_fluxes`,
  and the tutorial "MHD performance" (the step-time breakdown with scope-profiler).
- `MHD2D`'s MUSCL reconstruction, HLLD fluxes and CT-contact electric field run as compiled
  kernels (`carafe.kernels`: Pyccel through cunumpy, NumPy where Pyccel is missing; the
  extra `plasma-carafe[pyccel]`): a step of the Orszag–Tang vortex on 256 x 256 cells from
  0.32 s to 0.09 s, the same results to round-off. cunumpy is a new dependency.
- Renamed from wellbalanced to carafe: the import is `carafe`, the PyPI package
  `plasma-carafe`, the repository max-models/carafe and the scope-profiler tag `carafe`.
- `LocalDispersion` solves the electrons' 2 x 2 momentum balance in closed form and evaluates
  the residual on whole arrays of frequencies: the root search is about 100 times faster
  (a 30-wavenumber scan from 18 s to 0.15 s), with the same roots.
- The live demo compares three local relations of the gradient-drift mode: Boeuf's cold-ion
  relation and the local theory with kinetic ions in the 2D model field and in a curl-free (3D)
  field, on a logarithmic wavenumber axis.

- The neutralizer docs say which kind of neutralizer a channel is: without cusps the gas
  neutralizer of ITER's injectors, with cusps the beam-driven plasma neutralizer studied for
  DEMO (`illustrative_deuterium_neutralizer` has cusps).

### Added

- `IonizationFront1D(rigid_hump=, hump_width=, hump_edge=, hump_tracking=)`: a prescribed
  hump (a plateau with tanh edges) instead of Poisson, moved by the ionization: relaxed on
  `tau_x` to the centroid of the electron-impact production under it (`"production"`), or
  kept where the ions under it are centred (`"ions"`, a root at every step).
  `set_state(hump_position=)` places it; the datasets record `hump_position`. On Boeuf's
  case the first rule runs at -1.8 km/s (about `0.18 w / tau_x`), the second at the
  roll-off speed `sqrt(2 e dphi / M)`, -17 km/s; the tutorial "Spoke front" has both.
- `IonizationFront1D(anode_exchange=, hump_height=)`: the current bridge of a spoke, hot
  electrons exchanged for bulk ones at the rate `nu_a` (their energy relaxes to `W_b`
  along the stream, in the exact Newton Jacobian), and a target height of the hump that
  adjusts `nu_a` from step to step. Pinned at 60 V the hump has the contrast of Boeuf's
  spoke (2.8). A test checks the closure's ion sound speed, `sqrt(e V_L / M)`; the
  tutorial "Spoke front" has the pinned run.
- `IonizationFront1D` (`carafe.front1d`): a spoke front along the azimuth of a magnetron,
  periodic, in the lab frame. Kinetic ions on a velocity grid (one-step MUSCL, Strang
  split, births at the gas temperature and the axial loss integrated exactly), quasi-static
  electrons drifting in E x B and slowed by the potential (the layer voltage `V_L`), with
  the energy loan of the hump and the argon ionization along their stream, and Poisson
  solved by Newton on the exact Jacobian (factorized once and kept from step to step).
  `run` records a dataset; `front_position` follows the maximum of the potential or the
  crest of its fundamental. The tutorial "Spoke front" runs Boeuf's 8 cm box: a seeded
  hump becomes a retrograde wave that fills the period, its speed set by the closures and
  the period.
- The rest of mhd-sandbox: the angular momentum the rotor hands to the gas, and two
  `MHD2D` fluids sharing one hierarchy (each with its own `prefix`, advanced with the
  smaller stable step), as tests and in the tutorial "MHD test problems". Its first-order
  Rusanov solver, Fourier div B projection and grid are superseded by `MHD2D`.
- `DriftFluid3D` (`carafe.driftfluid3d`): the drift fluid of `DriftFluid2D` in a 3D box,
  `x` axial, `y` azimuthal and periodic, `z` radial (closed walls or periodic), in a field
  of any direction `B(x, z)` (`arch_field`, the vacuum arch of a magnetron; `radial_field`,
  the 2D model's `B_z(x)`). The electrons have the full mobility tensor of a tilted field
  (`mobility_tensor`: parallel, Pedersen and Hall parts) in the fluxes and in the implicit
  permittivity of the Poisson solve, whose transverse face gradients are the averaged
  central differences of the 2D Hall terms; uniform cells and scipy.sparse operators built
  per axis. With the field along a uniform periodic or closed `z` it reproduces
  `DriftFluid2D` step by step to round-off (3e-15 in a spoke-like case with the energy
  equation), and with the axes turned about `x` as well; a blob drifts at `E x B / B^2` in a
  field tilted by 30 degrees, one Euler stage satisfies the discrete Poisson equation, and
  the closed walls conserve the particles. The sputtered metal and the linear modes of the
  2D model are not in it yet, and the explicit electron pressure term limits the step by
  the parallel diffusion where the field crosses the cells. `DriftFluid2D` shares its
  collision frequency, energy loss, linear solve and Euler stage with it
  (`_DriftFluidCore`).
- `MHD3D`: ideal and resistive MHD on 3D patchwork hierarchies (`carafe.mhd3d`), with a
  uniform gravity, periodic or outflow faces and refined patches. The vector potential
  lives on the cell edges (patchwork's edge-centered patch fields), so div B is zero per
  cell and on the composite mesh to round-off, across regrids too; the fluxes are those of
  `MHD2D` (MUSCL, HLLD through the `mhd_sweep` kernel along each axis, the CT-contact edge
  field through `ct_contact` plane by plane, Heun, refluxing). Checked on an oblique
  Alfvén wave (second order), the z-uniform Orszag–Tang vortex (equal to `MHD2D`), the
  resistive decay of a force-free field, a 3D blast wave and on 2–3 ranks. Tutorial
  "MHD in 3D".

- `IonizationRegion` (`carafe.irm`): the outputs of the IRM papers, the current at the
  target by carrier (`target_current`), the ion fluxes to the target and the bulk, the
  ionization probability `alpha`, `beta_t` over the time, the power balance of the thermal
  electrons (`electron_power`: ohmic heating, collisions, escape, stored) and the power the
  hot electrons lose; `pulse_end`, after which no ion is attracted back (`beta_t = 0` in
  the afterglow); `pulse_averages` (`<alpha_t>`, `<beta_t>`, `<alpha>`, the ionized flux
  fraction, the deepest rarefaction; also `IRMFit.averages`); and `load_case`/`IRMCase`, a
  measured pulse, the device and the published results in one CSV file.
  `examples/data/irm_copper_case1.csv` is case I of Gudmundsson et al. (2022) with the
  geometry of their Table 4 and the results of their Table 5, and PLACEHOLDER waveforms
  until the digitized ones of their Fig. 2 replace them; the full example "Ionization region
  model" fits it. The tutorial "Ionization region model" explains the model and the fit.
- `DriftFluid2D` with a metal: doubly charged metal ions (`double_ionization`, a third ion
  fluid of charge 2, the efficient secondary emitters), electron excitation and elastic
  collisions on the metal atoms (`metal_collisions`, `lumped_excitation_rate`,
  `metal_momentum_rate`), the closure of the atoms as a beam or diffusing
  (`metal_transport`, `metal_diffusion`), the choice of the Ar+ secondary yield
  (`argon_emission`) and the metal ions' own friction (`metal_ion_friction_rate`); the
  tutorial "Metal and self-sputtering".
- `carafe.sputtering`: `BohdanskyYield`, `PowerLawYield`, `ConstantYield` and
  `potential_emission_yield`.
- `HallThruster1D` (`carafe.hall`): a 1D axial model of a Hall thruster. Neutrals at a
  fixed speed, singly charged ions with momentum (MUSCL and the Rusanov flux), quasineutral
  electrons with the cross-field mobility of classical and anomalous collisions (a closure:
  `TwoZoneBohm` or any callable of an `ElectronContext`), the discharge current from the
  voltage by current continuity, and an implicit electron energy equation with ohmic
  heating, ionization and excitation losses and wall losses. Inputs: voltage, mass flow,
  channel length and area, cathode line, a field profile (`GaussianField`); outputs the
  profiles, the current trace, thrust, I_sp and anode efficiency as an xarray dataset. The
  xenon rates (Goebel and Katz's fits) and the wall loss (the LANDMARK exponential form) are
  PLACEHOLDERS. The tutorial "Hall thruster 1D" runs an SPT-100-like case.
- `MHD2D.rotor` and `MHD2D.blast_wave`, and the tutorial "MHD test problems" (the rotor, the
  blast wave, the energy budget of the Orszag–Tang vortex): the benchmarks of mhd-sandbox,
  whose solver `MHD2D` replaces.
- `MHD2D`: Braginskii heat conduction (`conduction=(kappa_par, kappa_perp)`, along and
  across the field, with the Sharma–Hammett limited transverse gradient), uniform gravity
  (`gravity=`), perfectly conducting walls (`boundaries={"y": "wall"}`) and the
  Rayleigh–Taylor case `MHD2D.rayleigh_taylor`; the tutorial "MHD on patches" shows them.
- `carafe.limiters`: the slope limiters shared by `GasDynamics` and `MHD2D`.
- `MHD2D` (`carafe.mhd`): resistivity (`resistivity=`: `eta J` in the electric field, the
  diffusion of `B_z`, `eta J x B` in the energy flux, the explicit diffusion limit in
  `stable_step`), regridding on the current density (`current_tags`, `regrid`: the
  integrals kept, `A_z` interpolated so div B stays zero on the composite mesh) and
  `leaf_values` (the primitive variables and `J_z` on the leaf cells). Tests on refined and
  regridded patches, resistive decay, and under mpirun the results of one rank.
- `harris_sheets` and `sheet_diagnostics` (`carafe.mhd`): two Harris sheets in a periodic
  box (a seed mode and optional noise), the reconnected flux and the O- and X-points of a
  sheet. `examples/plasmoid_reconnection.py` runs them on regridded patches and on the
  uniform mesh of the finest level and compares the flux, the cells and the cost per step
  (`--production`: S = 4e4 and three levels, for plasmoid chains).

- `GasCoupledDriftFluid` (`carafe.gas_coupling`): `DriftFluid2D` with its neutral gas from
  `GasDynamics` instead of the fixed `refill_rate`, split on windows: the plasma's window-averaged
  ionization is the gas model's argon sink, the ions reaching the target return as argon from the
  target wall, the ion friction on the gas is optional, and the gas sets the plasma's `N`.
  `examples/spoke_gas_coupled.py` compares it with the relaxation closure on Boeuf's 1D state.
- `DriftFluid2D(metal=...)`: the sputtered metal in the 2D drift fluid, opt-in (a
  `TargetMaterial` of `carafe.magnetron`). The ions that hit the cathode sputter
  `argon_yield` atoms per `Ar+` and `self_yield` per `M+` (self-sputtering); the atoms leave as a
  beam along `x` at `metal_speed`, are ionized by electron impact (the Lotz rate by default, its
  energy an electron energy loss) and by charge exchange with `Ar+`, and their singly charged
  ions are a second ion fluid with its own mass, in Poisson's equation and the current. The
  cathode emits `argon_secondary` electrons per `Ar+` and `self_secondary` per `M+`, so the
  secondary emission depends on the ion species. `DriftFluid2D.cathode_budget` gives the ion
  fluxes into the cathode, the emitted electrons, the sputtered flux and the self-sputtering
  share. Without a metal the results are unchanged bit for bit. The yields, `metal_speed` and the
  metal ion friction are placeholders.
- A live demo in the docs (Getting started, "Live demo"): Boeuf's gradient-drift dispersion
  relation (`boeuf_dispersion_roots`) solved in the browser with Pyodide, growth rate and phase
  speed against `k_y` with sliders for `B`, `E_0`, `T_e`, `n_0`, `L_n`, `L_B`, `nu` and the grad-B
  drift (`docs/src/components/carafe_demo.py`). The docs build the wheels it installs, and a
  Pyodide workflow imports every module in Pyodide and runs the demo.
- A wind efficiency that depends on the sputtered flux: `Magnetron(wind_efficiency=...)` takes
  a function `eta(Gamma)` of the sputtered flux at the target as well as a number, and
  `carafe.magnetron.wind_efficiency_from_gas_dynamics` derives one (`WindEfficiency`,
  interpolated in log-log) from steady states of the compressible gas in front of the target
  (`sputter_wind_gas`), so that the global model's argon deficit is the gas's mean deficit.
  For the placeholder titanium magnetron at 1 Pa, `eta` falls from 0.96 at 1 A to 0.085 at 100
  A, and the global model's rarefaction follows the gas dynamics to 0.006 from 1 to 100 A
  (with the constant 0.3: 0.018 against 0.53 at 100 A). The gas dynamics is the continuum
  limit at Knudsen numbers near 1: a DSMC check is still due. `examples/sputter_wind_efficiency.py`
  shows it. A `VolumeSource` with `of_densities=True` has a rate `rate(T_e, T_g, n)` of the
  densities (global model only), and `Magnetron.diagnostics` reports the `wind_efficiency`.
- Tests of the magnetron global model in its limits: without sputtering any wind does nothing
  and the argon is at its filling density, the dc particle budgets close (ionization against
  the ion losses, per ion and in total, and the argon budget gives the rarefaction in closed
  form), and the discharge current is the ion current to the target with its secondaries.
- `carafe.dispersion.eigenmodes`: the nonlocal linear eigenproblem of the gradient-drift
  instability across a 1D profile (`NonlocalDispersion` on an `Equilibrium`): drift-fluid or
  inertial electrons with collisions, the Padé gyro-averaged electron response, cold ions with
  flow, charge exchange and the ionization coupling, Poisson or quasineutral, the curl-free
  field's compressibility; `Eigenmodes.drift` picks the drift branch and `scan` follows it over
  `k_y`. `Equilibrium.boeuf` is Boeuf's DC magnetron state (`BOEUF_FIGURE_2`, his figure 2
  digitized), `Equilibrium.model_state` a model state at other densities.
  `examples/nonlocal_eigenmodes.py` shows it on Boeuf's state. `carafe.dispersion` is now a
  package; its imports are unchanged.
- `carafe.irm`: the ionization region model (IRM) of a HiPIMS pulse (Raadu et al. 2011,
  Huo et al. 2017, Gudmundsson et al. 2022 for copper) as `IonizationRegion`, an own module on
  the `Reaction` framework and the magnetron's rate fits: thermal electrons with an energy
  equation and hot secondary electrons at a fixed temperature, cold, warm and hot argon,
  metastables, `Ar+`, `Ar2+`, the metal with `M+` and `M2+`; ohmic heating by `V_IR = f V_D`,
  back-attraction `beta_t` of the ions, sputter yields `a E^b` and secondary electron yields
  per ion (`IRMTarget`), rate coefficients from functions (`IRMRates`). Driven by `I_D(t)` and
  `V_D(t)` (`evolve`, or by the voltage alone); returns `alpha_t`, the ionized flux fraction,
  the self-sputtering share and the rarefaction. `IonizationRegion.fit` fits `(beta_t, f)` to a
  measured discharge current. The rate coefficients, yields and geometry are placeholders
  (the argon set of Huo et al. / Rudolph et al. and Freund et al.'s copper ionization are the
  intended data). `examples/irm_copper_pulse.py` fits a synthetic copper pulse.
- `DriftFluid2D.linear_modes(frozen=("ionization_frequency",))`: the ionization frequency held
  at its base value while the source follows `n_e`, the consistent form of the nonlocal solvers.
  `examples/spoke_linear_settled.py` relaxes the 1D state with a chosen anode closure and Bohm
  coefficient for a long time, saves it and reports the Jacobian spectrum with the responses frozen.
- `Feed3D`: coils of real wire in the 3D field. The coil current flows along grid edges
  across a gap between the terminals of an `ImpedanceConductor3D` (a delta-gap source) and
  returns on its surface, so the impedance includes the coil's own loss and proximity
  effect; terminals not joined through one piece of metal are refused. Tested on a coaxial
  line against its closed form (reactance to 0.13 %, resistance to 4 % at a / h = 4) and on
  a ring of wire.
- The slotted-cylinder test of step R4 as unit tests (`test_cutcell.py`): the z-invariant
  slotted tube against NGSolve to 0.1 % with cut cells (staircase 20 % off), the finite tube
  with closed and through slits to 6 %.
- `benchmarks/rnet_driver.py`: R_net of the BUG driver (helical coil, Faraday shield with
  24 slits, optional EMS with supports) on reduced grids, with the cut cells cached.
- `InductiveField3D(cut_cell_samples=...)`: the sampling of the cut cells' crossings.

- Units in the setup: every physical setting of the models (species, reactions, the global
  model, the magnetron, `Fluid1D`, `Fluid2D`, the RF driver and the inductive fields, the
  neutralizer, the gas dynamics, the neutral gas, the dispersion relations and the drift fluid)
  takes an astropy Quantity, a string such as `"1e14 cm^-3"` or a number in its documented
  unit, converted once with `plasma_params.units`; the stored units are unchanged. Adds
  `astropy` to the test extra.
- Method cards (methodcard) on the equations of the models: the reactions, the global model
  (cusps, wall areas, gas temperature, the steady state), the OpenCR rates, the neutralizer
  (beam, Knudsen profile, pumping, fractions, sources, fixed point), the 0D RF driver
  (conductivity, Nagaoka, transformer and solenoid impedances, edge-to-centre ratios), the
  magnetron (argon fits, Lotz), `Fluid1D` (Scharfetter-Gummel, boundaries, Newton),
  `Fluid2D`, the cell grid's curl-curl, the 2D and 3D inductive fields (time stepper, edge
  grid, cut cells, COCG and its preconditioner), the field-plasma coupling, the neutral gas,
  the drift fluid (SSP-RK3, linear modes, dispersion relations), the local dispersion
  relation, the gas dynamics and the transport budget, with their assumptions and references.
  `test_method_cards.py` checks them: SymPy rules for 26 closed forms, the observed order of
  seven discretisations, and the cards of the docs against those of the code. Adds the
  `methodcard` dependency.
- A Numerics section in the docs (header and sidebar): an overview of the models' equations
  (`docs/src/content/docs/numerics/index.mdx`, with the main cards) and one page per module
  in the order of the models (starlight-theme's `methodcard: { pages: true }`), and a
  Numerics section on each method's API page.

- `carafe.dispersion`: `LocalRoots.drift` keeps the roots of the drift ordering
  (`|Re omega| < 0.3 k_y v_E`, `|Im omega| < 0.02 omega_ce`), which separates the gradient-drift
  and lower-hybrid branches from the electron-scale roots (`Re omega ~ 0.3 omega_ce`,
  `gamma ~ 1e7-1e8` /s) the relation also has at weak `B`; `scan` and `scan_profile` follow
  that branch by default (`branch="drift"`, or `"fastest"`) and return every root found as
  `omega_re`, `omega_im` on a `root` dimension, so the branches can be sorted afterwards.
- `carafe.transport`: the cross-field electron transport of a 2D `(x, y)` run from
  the moments its PIC deposits (picnic's `MomentRecorder`): `momentum_budget` evaluates every
  term of the `y`-averaged momentum identity as a flux across `B` (the fluctuation-driven
  `E x B` flux `<n E_y> / B`, split into a spoke band and the rest, the collisional, inertial
  and stress terms) and its residual, with the effective Hall parameter; `loop_identity`
  checks `<n E_y> = <phi d_y n>`, the identity behind the spoke-front picture; `mode_fluxes`
  resolves the `E x B` flux by azimuthal mode with the phase between potential and density.
  Example `examples/transport_budget.py`.

- `carafe.dispersion`: the local gradient-drift (Simon–Hoh) dispersion relation with
  the electron momentum balance solved exactly (inertia, collisions, flow shear), the
  compressibility of every drift in the model field `B(x) z` by differentiation in `B` and
  `E_0` (and the curl-free, 3D-arch factor 2 as an option), cold or kinetic (plasma dispersion
  function, flow, Landau damping) unmagnetised ions, Poisson or quasineutral closure, an
  ionization source; `LocalDispersion.roots` finds every root in a box of the complex plane,
  `scan` follows a branch over `k_y`, `scan_profile` runs along a 1D equilibrium. In the
  strongly driven limit the growth rate is `k sqrt(e E L_eff / m_i)` with
  `1 / L_eff = 1 / L_n - 1 / L_B` (`- 2 / L_B` curl-free), the Rayleigh–Taylor rate with the
  field on the free ions as gravity; the fast mode sits in the cold-ion limit. Agrees with
  `boeuf_dispersion_roots` without a `B` gradient and not with one (his factor 2 on the grad-B
  terms), which the 2D PIC with a varied `L_B` has to decide. Example
  `examples/magnetron_dispersion.py`.

- `carafe.cr` (the `cr` extra): hydrogen and deuterium reaction sets from OpenCR's
  collisional-radiative models (effective ionization, recombination, dissociation and radiative
  energy loss at a given electron density, the H₂⁺/H₃⁺ chemistry), `hydrogen_driver` and
  `deuterium_neutralizer` with them in place of the placeholder rates.
- `DriftFluid2D(bohm_below=B_c)`: the anomalous frequency `bohm omega_ce / 16` only where the
  field is weak, times `1 / (1 + (B / B_c)^4)`. In Boeuf's case (absorbing anode and cathode,
  `B_c` 10 mT) `bohm` 0.2 to 0.5 gives his anode region at 1.8 cm (L_n -1.6 to -1.8 mm against
  -2.2, E -0.5 to -2.4 kV/m against -2.2, T_e 11-12 eV; the density 3.4-3.8e14 against 8e14),
  and the leading linear mode becomes a +E x B wave (2-2.7 cm, +9 to +13 km/s, 1.8e6 /s at
  `bohm` 0.2) instead of the ionization mode; the discharge still drifts on the gas time
  (refill 2e4 /s), so it is not yet a steady state.
- `DriftFluid2D(anode_sheath=True)`: the anode takes the thermal flux of a full Maxwellian,
  `n v_bar / 4`, behind the Boltzmann factor of the potential drop over the half cell next to
  it (the saturation flux where the anode sits above the plasma, as in a magnetron), and
  `cathode_absorbs=True`: the cathode also takes the electrons the field drives back into it.
  In Boeuf's case the absorbing anode gives his anode-side gradient (L_n -1.6 mm) but drains
  the anode region, and the discharge then runs away at the cathode (a potential well below
  the cathode's potential holding magnetised electrons), absorbing cathode or not.
- `boeuf_dispersion_roots` (`carafe.driftfluid2d`): Boeuf's local gradient-drift
  relation, Eq. (1) of arXiv:2211.17051 (finite Larmor radius, grad-B drift, Poisson),
  checked against his linear phase (1e7 /s at 1.6 cm, +17 km/s). The linear stability of the
  drift fluid's 1D Boeuf state (gallery study 07) does not reproduce that phase: its leading
  mode is ionization-driven and hardly propagates, because the 1D density falls towards
  the anode over L_n of about -5 mm instead of his -2.2 mm (module docstring).
- `Boundary.outflow(speed)` of `Fluid1D`: the flux out of an end is the speed times the
  density next to it, the fluid side of a two-way fluid-PIC coupling (the PIC's flux over
  its density at the end of the overlap region).
- `Boundary.outflow(speed, energy_factor)`: each electron takes `energy_factor T_e`
  through the outflow (the PIC's energy flux over its particle flux and temperature),
  instead of `2 T_e`.
- `ImpedanceConductor3D`: good conductors of the 3D field (`InductiveField3D`) as
  surface-impedance (Leontovich) boundaries on cut cells, step R4 of the RF-driver plan.
  Dey and Mittra's conformal faces with `E_t = Z_s H x n` on the surface's part of their
  contour, the geometry from simgeometry's `yee_fractions` (`carafe.spatial.cutcell`;
  `cut_cells=False` staircases it for comparison). Exact for a plane wall, second order for
  the tube (its loss to 1e-5 at 48 cells across 60 mm); the staircase's surface is too long
  and its loss 22–29 % high on every grid. The slotted cylinder redone with it against
  NGSolve with the same surface impedance (`benchmarks/field3d_r4_cutcell.py`,
  `benchmarks/slotted_cylinder_ngsolve_sibc.py`): see the development page "3D field
  discretisation".
- `InductiveField3D.solve(solver="iterative")`: COCG with Hiptmair and Xu's auxiliary-space
  preconditioner and a geometric multigrid on the grid's nodes
  (`carafe.spatial.iterative`), about 40 iterations from 60 000 to 220 000 unknowns
  (26 s instead of 320 s for the direct solve at 62 000).

- `NeutralFluid2D` (`carafe.spatial.neutrals`, step R3.5 of the RF-driver plan):
  the driver's gas as H and H2 Navier–Stokes fluids, each with its density, velocity and
  temperature, the model of Zielke et al. (PSST 31, 035019, 2022, section 2.3): friction
  and energy exchange with the other species (charge exchange with the drifting ions),
  local viscosity and heat conduction from the same collisions, the plasma's reactions
  (dissociation, ionization, Franck–Condon heating, the electrons' elastic heating; rates
  from plasmacoll) with products born at their parents' velocity and temperature, and
  the paper's kinetic walls (drifting half-Maxwellian fluxes, reflection, recombination
  of atoms with a probability, ions coming back as gas, accommodation, a gas inlet and a
  grid of some transparency). Finite volumes on `Fluid2D`'s cells with a Rhie–Chow face
  flux, implicit, Newton with a batched finite-difference Jacobian. `couple_neutrals`
  iterates it with `Fluid2D` to a common steady state (the gas as the plasma's fixed
  species, its mean temperature as the plasma's, the ion mean free paths scaled with the
  gas density); `Fluid2D.set_gas`. Checked: the wall fluxes against a quadrature, a
  shear wave's decay at the viscosity of the collisions (1e-8), a trace gas diffusing at
  the rate its friction gives (1e-3), the nuclei conserved to round-off with reflecting
  walls (and changing by the ionized ones), the 0D limit against scipy's ODE solution
  (first order in the step, Richardson within 1e-3), and the BUG driver at 25 kW (gas
  balances to round-off, depleted and heated; the coupled nuclei budget within the
  passes' tolerance). Example `rf_driver_neutrals.py`. Placeholder collision rates,
  wall probabilities and transparencies (Zielke's thesis not yet read).

- The neutralizer's gas along the channel (step 3 of the neutralizer plan): `GasProfile`, a
  free-molecular density profile for a feed (it scales with the inflow and `1 / v_mean`),
  from any arrays (e.g. picnic's `NeutralParticleTransport` with diffuse walls) or
  `GasProfile.knudsen` (Knudsen diffusion from the feed to both ends, Marshak's
  `Gamma = n v_mean / 2` at the exits). `Neutralizer(gas_profile=...)` keeps its shape and
  balances its mean: pumping speed from the profile, the beam across its line density, the
  sources on the gas with the fractions weighted with it. In the illustrative channel the
  profile holds 3.5 times the gas of the end conductances for the same feed;
  `NeutralParticleTransport` in 3D has the same peak as the Knudsen model and an 8% lower mean.
  The neutral fraction depends on the line density alone (the same to 1e-3 for a flat and a
  peaked profile of equal line density).
- `Neutralizer.local_plasma`: the plasma of every axial slice in its own gas and beam (the
  limit of no axial transport), with densities, `T_e` and plasma potential along the channel;
  `NeutralizerResult.gas_profile`, `.line_density` and `.plasma_potential`;
  `GlobalModel.plasma_potential` (presheath plus sheath, lowered by net negative sources).
- Example `neutralizer_gas_profile.py`: the neutral fraction, ionization degree and plasma
  potential against the gas flow for the uniform gas, the Knudsen profile and the profile of
  `NeutralParticleTransport` (`examples/data/neutralizer_gas_npt.csv`); against the beam
  current; and along the channel.
- `Fluid2D` on refined patches (`PatchGrid` with several levels): all levels take one
  implicit step on the leaf cells, and between levels each face is as long as the finer
  cell's side, so every face carries one flux and particles and energy are conserved to
  round-off across levels (the state patchwork's `FluxRegister` restores after an explicit
  step; a test applies Fluid2D's fluxes in patchwork's refluxed update and gets the same
  cells). The coarse value of such a face is interpolated along it to the line of the finer
  centre (`TransportFaces.coarse_side`, `coarse_neighbours`, `coarse_offset`). Checked: a
  step on three levels conserves particles and energy, the faces between levels cancel to
  1e-14; a smooth blob with one level of patches matches the uniform grid as fine as the
  patches (peak to 1e-4, density about the blob to 3e-4 of the peak, with 2/3 of the
  cells; the uniform grids converge at about second order); a narrow blob (3 mm on 12.5 mm
  base cells, 45 % of its peak there) with two levels matches the 32 x 32 grid to 5e-4 at
  the peak and 3e-3 on the finest patch, with a fifth of its cells.
- The 0D/1D consistency test of the neutralizer plasma: across the channel, with the gas
  uniform and the beam filling the channel, a `Fluid1D` (momentum ions, electron energy,
  resolved sheaths, the beam's `volume_sources`) averaged over the width against a
  `GlobalModel` of the same slab with the same reactions and beam sources, its `h` taken
  from the 1D wall flux (0.61): the electron temperature within 0.1% (test: 1%), the
  densities within 3% (test: 5%), the remainder the presheath drop (about 0.7 T_e where the
  global model counts T_e / 2).
- `Fluid2D` (`carafe.spatial.fluid`, step R3.3 of the RF-driver plan): the driver
  plasma as a multi-species fluid on the cells of the field's grid, in r–z or in a cut.
  Ion continuity and momentum (inertia, born at rest, drag on the gas from the mobility
  or from a constant mean free path), drift-diffusion electrons with their energy (rates
  from plasmacoll, `nu` from the momentum-transfer reactions), a quasi-neutral potential
  with sheath walls (Bohm ions, Boltzmann-reflected electrons) or Fluid1D's Poisson
  closure; heated by the field's `1/2 Re(J E*)` and pushed by its RF Lorentz force. Finite
  volumes on the faces, implicit, Newton with a coloured finite-difference Jacobian; on a
  `CellGrid` or a single-level `PatchGrid` (refined patches wait for patchwork's
  refluxing). Checked: particles and energy over a step to round-off, a slab against
  Fluid1D to 1e-10, ambipolar diffusion in a slab and a cylinder against their closed
  forms (first order), the collisionless slab with uniform ionization (`n_s = n_0 / 2`),
  patches against the tensor grid, a driver's steady state, and the coupled column
  against the global model (with the fluid's edge-to-mean ratio: `n_e` within 6 %, the
  coil current within 3 %). Placeholder rates and ion mobilities.
- `fluid_plasma` and `FluidPlasma`: the field–fluid fixed point at a given absorbed power,
  the plasma model of `DriverCoupling` (with relaxation and a ramp of the force).
- `InductiveSolution.lorentz_force` (the RF-averaged `-(e/2) Re(u x B*)` per electron) and
  `.electron_velocity_amplitude`; `CellGrid.transport_faces` and
  `PatchGrid.transport_faces` (`TransportFaces`), the faces for finite-volume transport;
  `scharfetter_gummel` shared by Fluid1D and Fluid2D.
- Example `rf_driver_fluid2d.py`: the BUG driver in r–z as a fluid in its field at 25 kW
  (106 A, eta 88 %), against the global model in the same field (124 A, 84 %) and with the
  fluid's edge ratio (`n_e` within 4 %), and the size of the RF Lorentz force (about 17
  kV/m against an ambipolar 0.7 kV/m); with the full force the fixed point does not
  converge yet.
- `InductiveField3D` (step R4 of the RF-driver plan): the time-harmonic
  magnetoquasistatic field in 3D, `curl (nu curl A) + i omega sigma A = J_coil`, with `A`
  on the edges of a uniform Cartesian grid (`EdgeGrid`, finite integration: the curl and
  gradient as incidence matrices, `C G = 0` exactly). Coils as `J = curl T`
  (`Coil3D`, divergence-free on the grid by construction: solenoids, rectangular loops);
  conductors staircased from simgeometry shapes and Booleans (`Conductor3D`, an edge
  conducts if its midpoint is inside, or a sub-cell series/parallel average with
  `samples`), and a background conductivity (a cold plasma's); Dirichlet (`A x n = 0`),
  natural (`H x n = 0`, symmetry planes) and periodic boundaries; the gauge a small real
  regularisation (`O(eps)` in the curl, no loss); one SuperLU per frequency in a geometric
  nested-dissection order. The loss per conductor, the coil's impedance and `B`. Checked
  against a long solenoid in a box (exact for the staircased cross-section), the
  z-invariant `InductiveField2D` (to `1e-7`), symmetry planes, the gauge's `eps` and the
  Bessel solution of a tube in a solenoid (first-order convergence of the staircase).
- `benchmarks/`: the R4 evidence (`field3d_r4.py`), a finite solenoid against Nagaoka, a
  long loop against the z-invariant field and a slotted cylinder against NGSolve
  (`slotted_cylinder_ngsolve.py`, run in a separate environment; NGSolve is a benchmark,
  not a dependency); the docs page "3D field discretisation" with the recommendation.

- The ion momentum equation in `Fluid1D` (`FluidSpecies(..., momentum=True)`): the velocity
  on the faces between cells as an unknown, the electric and pressure force as the
  Scharfetter-Gummel flux times the friction `e / (M mu)` (so without inertia it is the
  drift-diffusion scheme), upwind `Gamma^2 / n`, losses taking their momentum, and a wall
  that takes the outflow of the momentum balance over its half cell. Checked: drift-diffusion
  recovered with strong friction (2e-4 in the bulk), and a collisionless presheath against
  its closed form, the ions reaching the Bohm speed at the sheath edge with half the central
  density and `T_e ln 2` below it: the density profile within 4% at a Debye length of
  7e-3 of the size and 1.3% at 2e-3, the potential drop within 3% and 2%.
  `FluidState.velocity` gives the mean velocity on the faces.
- `Boundary.wall(thermal_share=...)`: the share of `v_th n` a wall takes, 1/2 (Hagelaar et
  al. 2000, the default) or 1/4 (a full Maxwellian, as kinetic sheath theory and the global
  model assume for the Boltzmann electrons of a resolved sheath). The floating sheath of the
  presheath test is `T_e ln(s v_e / c_s)` within 5% for both: 4.8 T_e with 1/4 against 4.67
  from kinetic theory for Ar+, and `T_e ln 2` more with 1/2.
- Neutralizer beam sources as functions of the local beam: `Neutralizer.beam_sources(flux,
  fractions, energy)` gives the stripping, capture and gas-ionization sources where the beam
  has that particle flux, those charge-state fractions and that energy (numbers, or arrays
  across the channel). `BeamCrossSections` holds the cross sections as functions of the beam
  energy (e.g. plasmacoll `CrossSection`s), with the gas ionization optionally a
  `SecondaryElectrons` such as `plasmacoll.RuddIonization`, whose mean secondary energy then
  feeds the electrons (`BeamData.secondary_energy`, per beam state).
- `Fluid1D(volume_sources=...)`: the global model's `VolumeSource`s in 1D, with rates per
  unit density of fluid or fixed species, numbers or arrays on the cells; their electron
  energy appears as `sources` in `energy_balance`.
- `PatchGrid`: the leaf cells of a patchwork hierarchy as the grid of `carafe.spatial`,
  with `CellGrid`'s interface (fields over the leaf cells, shape `(n,)`): `refined` (boxes or
  a function per level), `from_edges` (about as fine as a tensor grid, for comparisons),
  `refined_where` (one level finer where a field is large, e.g. the skin layer).
  `InductiveField2D(grid=...)`, the cold and viscous solvers, grounded and floating conductors,
  the curl, `DriverCoupling` and `PlasmaRegion` run on it; every closed-form check of the
  field models runs on both grids. The r–z BUG example on patches: a third of the cells, the
  same coil currents and efficiencies, four times faster. patchwork comes with the `spatial`
  extra, as `patchwork-amr` (its name on PyPI); the patch-grid tests skip without it.
- `CellGrid.dims`, `.locate` and `.wall_cells`; `PlasmaRegion.wall_faces` goes through the
  grid (periodic seams are no walls now).

- `carafe.spatial`: the spatially resolved models in one subpackage, on one cell
  grid (`CellGrid`: edges, centres, cell volumes and face areas, the x–y or r–z metric,
  shape masks and the curl-curl operator; the only place the geometry enters).
- `InductiveField2D(geometry="cylindrical")`: the axisymmetric `A_phi(r, z)`, coil loops,
  grounded conductors, total powers without a depth; checked against the field of a current
  loop (complete elliptic integrals), a long solenoid and a plasma column in it (the
  Bessel solution of `solenoid_impedance`, to 2e-4).
- Viscous electrons (`electron_temperature=`, or `electron_viscosity=`): the electron
  momentum balance with the local collisional viscosity `(2/3) n_e e T_e / nu` of Zielke et
  al. (PSST 31, 035019, 2022), solved with the field as one sparse system, no slip at the
  edge of the plasma; the absorbed power splits into friction and viscous parts. Checked
  against the closed-form skin layer of a slab (a quartic dispersion relation) and, without
  viscosity, against the cold plasma to round-off. The RF Lorentz force waits for `Fluid2D`.
- `PlasmaRegion`: the plasma as a union of shapes on the grid (the driver and expansion T).
- `DriverCoupling` and `global_model_plasma`: the field with a power-dependent plasma, at a
  set absorbed power or at a set generator power (a fixed point, as the integral controller
  of Zielke et al.); the `RFDriver`'s global model on a fixed spatial shape, which in an
  infinite solenoid reproduces `RFDriver(coupling="solenoid")` to 0.2 %.
- Example `rf_driver_rz.py`: the BUG driver in r–z with cold and viscous electrons and the
  global model's plasma at 60 kW from the generator.

### Fixed

- The Joule heating of `DriftFluid2D` and `DriftFluid3D` takes the E x B drift off the face
  fluxes before it averages them onto the cells. The E x B drift does no work, but its face
  fluxes times the cell field did not cancel. With a Hall parameter in the hundreds, this gave
  a spurious heating or cooling several times the real one (-4 to +6 times it on a smooth field
  with `h` = 176). At 2e18 m^-3 it cooled single cells to the `T_e` floor within 200 ns and
  broke the run: potentials of kV, `T_e` at its ceiling.
- `Plasma.electron_flow`: the equilibrium Pedersen velocity had the wrong sign; it is
  `+(nu / omega_ce) v_0y`, toward the anode along the force `-e E_0` (a correction of a few
  percent of `v_0y` in the Pedersen convection of the local relation).
- The auxiliary-space preconditioner's coarsest multigrid level could be exactly singular
  (two coarse nodes reaching one fine node through a gap in a conductor); a relative
  diagonal shift of 1e-10 keeps it regular.
- The docstrings' `:func:`, `:class:` and `:meth:` roles are code spans, which the API pages
  render.

### Changed

- `GlobalModel`'s floating walls when the sources add net negative charge (a beam's
  stripped electrons): the sheath drop falls by `T_e ln(Gamma_e / Gamma_+)` and the extra
  electrons cross the presheath and sheath too, so the electrons lose
  `Gamma_e (5/2 T_e + V)` at the walls (they lost only `2 T_e` each beyond the ions'). Found
  by the 0D/1D test; the illustrative neutralizer's electron density falls by 3%, its
  neutral fraction moves by 1e-4.
- `Fluid1D`'s Newton solver: a central-difference Jacobian, the equations' scales held fixed
  during each solve (so a cell's residual depends on its neighbours only and the Jacobian by
  colours is exact), and the Bernoulli function's series to `x^4` near 0 (`1 - x/2` erred
  by `x^2/12`, noise in the residual of a fine mesh). Newton converges quadratically again
  with an energy equation and ion momentum; the `Fluid1D` tests run in a fifth of the time.
- `InductiveField2D`, `InductiveSolution`, `Winding`, `Conductor` moved from
  `carafe.inductive` to `carafe.spatial` (still exported by `carafe`);
  powers are per volume element (`cell_volumes`), `depth` is optional (an r–z solution has
  none).
- simgeometry is an optional dependency (`plasma-carafe[spatial]`, and the test and docs
  extras): the spatial models take any shape with `contains_points` and do not import it.

- `RFDriver` (`carafe.driver`): a 0D RF driver, the `GlobalModel` of its plasma
  coupled to a transformer model of the coil (Piejak, Godyak and Alexandrovich 1992;
  Lieberman and Lichtenberg sec. 12.2) with the cold collisional plasma's complex skin
  depth, so the collisional and the electron-inertia limits are one expression; Nagaoka's
  coefficient for the short coil; the exact uniform column in a long solenoid
  (`solenoid_impedance`) as an alternative coupling. The coil current, coil voltage, RF
  power and RF power transfer efficiency for an absorbed power, and scans over the power,
  frequency or geometry in seconds. `illustrative_hydrogen_driver` (BUG geometry, H2 at
  0.3 Pa) runs on placeholder rates and warns. Example `rf_driver_0d.py`.
- `InductiveField2D` (`carafe.inductive`): the magnetoquasistatic `A_z` of coil
  windings, grounded or floating perfect conductors and a prescribed cold plasma
  (`sigma = n_e e^2 / (m_e (nu + i omega))`) in a 2D Cartesian cut, on stretched
  tensor-product grids; time-harmonic (`solve`, one sparse LU per frequency) and
  time-dependent (`time_stepper`, trapezoidal, its steady state the harmonic solution at
  the modified frequency); fields, absorbed and delivered power (equal to round-off), the
  coil current for a power, the plasma resistance and the RF power transfer efficiency.
  Example `rf_driver_inductive_field_2d.py` on the geometry of Zielke et al. (NIBS'22).
  simgeometry is now a dependency (the shapes of windings and conductors).
- `GlobalModel`: volume-averaged balances of every species, the electron energy and
  optionally the gas temperature; Bohm wall losses with an edge-to-centre ratio and
  magnetic cusps, neutral wall reactions, feed, pumping and volume sources; steady states
  by pseudo-time integration and a root finder; continuation scans.
- `Fluid1D`: drift-diffusion of every species (Scharfetter-Gummel), electron energy and
  Poisson's equation, fully implicit; walls, prescribed densities or fluxes, changeable
  between steps.
- `Species` and `Reaction`, with rates from plasmacoll cross sections, rate tables,
  constants or functions.
- `carafe.neutralizer`: a beam-driven plasma neutralizer; the beam's charge
  states from plasmacoll on gas and plasma targets, its sources (stripped electrons,
  captures, gas ionization) for a global model of the channel, gas flow at the gas
  temperature, a fixed point; illustrative deuterium placeholders that warn.
- `DriftFluid2D` (`carafe.driftfluid2d`): a 2D axial-azimuthal drift-fluid model of a
  magnetron (magnetised electrons with the Hall tensor, inertial ions, neutral depletion
  and refill, the electron energy with elastic, ionization and excitation losses
  (implicit), full Poisson with an implicit permittivity, SSP-RK3) for the gradient-drift
  instability and spokes. Well-balanced `external_sources`, a prescribed cathode
  current (`cathode_current_density`, Boeuf's condition: a fixed `gamma` avalanches when
  `gamma M >= 1`), energy-dependent argon rates bounded to 0.5-100 eV (placeholders),
  `periodic_x`/`field_bc` for uniform-plasma tests against `uniform_plasma_roots` (the
  full-Poisson local dispersion relation) and `gradient_drift_roots`, and spoke
  diagnostics (`spoke_report`, `fit_mode`), and `linear_modes`: the x-resolved Jacobian of the
  discretised operator about a y-uniform state, per azimuthal mode, with switches that freeze the
  T_e, ionization or gas response (checked against the dispersion relation and a time-domain run).
  Diagnostic switches: `diamagnetic`, `heating_scale`, `anode_thermal_flux` (off: it does not
  settle), and `floor_added`, the density the floors create.
- `GasDynamics` (`carafe.gasdynamics`): a two-species (argon and sputtered metal)
  compressible neutral gas in 1D or 2D (axial and periodic azimuthal): MUSCL and HLLC with
  SSP-RK3, the diffusion of the metal through the argon and optional heat conduction
  applied implicitly, boundaries (walls, a fill-gas reservoir, outflow, periodic) that emit
  sputtered atoms with a given energy, return neutralized ions, take up sticking metal and
  exchange heat with the wall, volume sources, loss frequencies (ionization), exchange with
  the plasma ions and cooling by unresolved walls, all plain inputs a plasma model can
  update between steps. A budget of what boundaries and sources bring in closes the
  conservation to rounding. The continuum limit: at 1 Pa the Knudsen number is of order 1.
- `to_dataset()` on every result and `stack` for scans: labelled xarray datasets.
- Examples (an argon global model, a 1D argon discharge, a neutralizer scan), plotted with
  plasma-plots, and a tutorial.
- Opt-in scope-profiler regions (`carafe.<Class>.<method>`) on the solves, time
  steps and runs of every model, tagged `carafe`: off unless an application enables
  the tag (`setup(enable_tags=["carafe"])`, `SCOPE_PROFILER_ENABLE_TAGS` or
  `scope-profiler run --enable-tag`). scope-profiler is a new dependency.

### Removed

- The template's console entry point, example and tutorial.

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
