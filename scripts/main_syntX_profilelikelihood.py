"""
Profile Likelihood Frequentist Inference Pipeline
===================================================
Converted from: main_syntX.py  (Bayesian / MultiNest / UltraNest)
Target:         Frequentist inference of neutron star radius via profile likelihood

Model:   PSR J0740  ST-U  (two single-temperature circular hot regions)
X-PSI version targeted: 0.7.x  (same as original)

Parameter vector  -- 13 FREE parameters in likelihood.names order
----------------------------------------------------------------------
idx  name                   description
  0  mass                   gravitational mass [solar masses]
  1  radius                 coordinate equatorial radius [km]
  2  distance               distance [kpc]
  3  cos_inclination        cos(inclination of Earth to rot. axis)
  4  p__phase_shift         primary cap phase shift [cycles]
  5  p__super_colatitude    primary centre colatitude [rad]
  6  p__super_radius        primary angular radius [rad]
  7  p__super_temperature   primary log10(T_eff [K])
  8  s__phase_shift         secondary cap phase shift [cycles]
  9  s__super_colatitude    secondary centre colatitude [rad]
 10  s__super_radius        secondary angular radius [rad]
 11  s__super_temperature   secondary log10(T_eff [K])
 12  column_density         hydrogen column density [10^20 cm^-2]

NOTE: All instrument alpha parameters (NICER, PN, MOS1, MOS2) are FIXED
      at 1.0 via values=dict(alpha=1.0), bounds={} and are therefore NOT
      part of the free parameter vector.  The prior docstring lists a
      15-parameter model where alphas are free; that is a DIFFERENT model
      variant.  In this script they remain fixed, giving 13 free parameters
      matching the 13 columns in syndat_overview.txt.

Changes from the Bayesian pipeline
------------------------------------
ADDED  (everything below the "### LIKELIHOOD ###" block):
  1.  safe_loglike()          -- wraps likelihood() with nan/-inf guard
  2.  compute_global_mle()    -- scipy.optimize.minimize for global MLE
  3.  profile_likelihood_scan() -- 1-D scan over radius, optimising over
                                   all other 12 params at each fixed radius
  4.  compute_confidence_intervals() -- Δχ² thresholds → 68 % / 95 % CIs
  5.  save_results()          -- saves profile to .npz + human-readable .txt
  6.  plot_profile()          -- optional Δχ² vs radius plot
  7.  main()                  -- orchestrates the above

UNCHANGED:
  - All import statements
  - All instrument / data / signal / spacetime / hotspot / photosphere /
    star / prior / likelihood construction
  - The likelihood.check() call (kept as a sanity test before optimisation)
  - All argparse arguments (new --profile_likelihood argument added)
"""

from __future__ import print_function, division

import argparse
import os
import sys
import numpy as np
import math
import time

import xpsi
from xpsi.Parameter import Derive
from xpsi.global_imports import gravradius

from CustomInstrument_py3 import CustomInstrument
from CustomSignal import CustomSignal
from CustomInterstellar import CustomInterstellar
from CustomPhotosphere import CustomPhotosphere
from CustomPrior_GLS_compressed_scaling_syntX import CustomPrior

from scipy.optimize import minimize, differential_evolution

# fixing numpy seed
np.random.seed(xpsi._rank + 10)

# --------------------------------------------------------------------------- #
#  Paths
# --------------------------------------------------------------------------- #
NICER_rsp_path    = "../../J0740/J0740_products/W23/GAMMA_PSRJ0740+6620_RSPMatrix_Under100_Jun082022_Final_Ascii_v1.txt"
NICER_channels_path = "../../J0740/J0740_products/W23/GAMMA_PSRJ0740+6620_RSPEBOUNDS_Under100_Jun082022_Final_Ascii_v1.txt"
PN_arf_path       = "../../J0740/J0740_products/XMM/PN/j0740_pn_arf.txt"
PN_rmf_path       = "../../J0740/J0740_products/XMM/PN/pn_rmf_full.txt"
PN_channels_path  = "../../J0740/J0740_products/XMM/PN/pn_energy_bounds.txt"
PN_background_path= "../../J0740/J0740_products/XMM/PN/pntffg_blanksky_spec.txt"
MOS1_arf_path     = "../../J0740/J0740_products/XMM/MOS1/j0740_mos1_arf.txt"
MOS1_rmf_path     = "../../J0740/J0740_products/XMM/MOS1/mos1_rmf_full.txt"
MOS1_channels_path= "../../J0740/J0740_products/XMM/MOS1/mos1_energy_bounds.txt"
MOS1_background_path="../../J0740/J0740_products/XMM/MOS1/m1tffg_blanksky_spec.txt"
MOS2_arf_path     = "../../J0740/J0740_products/XMM/MOS2/j0740_mos2_arf.txt"
MOS2_rmf_path     = "../../J0740/J0740_products/XMM/MOS2/mos2_rmf_full.txt"
MOS2_channels_path= "../../J0740/J0740_products/XMM/MOS2/mos2_energy_bounds.txt"
MOS2_background_path="../../J0740/J0740_products/XMM/MOS2/m2tffg_blanksky_spec.txt"
attenuation_path  = "../../J0740/J0740_products/interstellar_phot_frac.txt"
atmosphere_path   = "../../J0740/J0740_products/nsx_H_v200804.out"

expo_gamma  = 2733812.0
expo_PN     = 6.80873046875e3
expo_MOS1   = 1.795957421875e4
expo_MOS2   = 1.8680734375e4

alpha_values = dict(alpha=1.0)

# --------------------------------------------------------------------------- #
#  Argument parser  (original args + new --profile_likelihood flag)
# --------------------------------------------------------------------------- #
parser = argparse.ArgumentParser()

# original arguments --------------------------------------------------------
parser.add_argument('--multinest', action='store_true',
                    help='Launch MultiNest sampler. Takes precedence.')
parser.add_argument('--ultranest', action='store_true',
                    help='Launch UltraNest sampler.')
parser.add_argument('--resume', action='store_true',
                    help='Resume sampling?')
parser.add_argument('--LP', action="store", required=False,
                    dest="live_points", type=int)
parser.add_argument('--SE', action="store", required=False,
                    dest="sampling_efficiency", type=float)
parser.add_argument('--min_lp', action="store", required=False,
                    dest="min_lp", type=int)
parser.add_argument('--use_stepsampler',
                    action=argparse.BooleanOptionalAction,
                    required=False, dest="use_stepsampler", type=bool)
parser.add_argument('--nsteps', action="store", required=False,
                    dest="nsteps", type=int)
parser.add_argument('--frac_remain', action="store", required=False,
                    dest="frac_remain", type=float)
parser.add_argument('--log_dir', action="store", required=False,
                    dest="log_dir", type=str)
parser.add_argument('--samp_num', action="store", required=False,
                    dest="samp_num", type=int)

# NEW arguments for profile likelihood --------------------------------------
parser.add_argument('--profile_likelihood', action='store_true',
                    help='Run frequentist profile likelihood scan over radius.')
parser.add_argument('--pl_n_radii', action="store", required=False,
                    dest="pl_n_radii", type=int, default=60,
                    help='Number of radius grid points for PL scan (default: 60).')
parser.add_argument('--pl_r_min', action="store", required=False,
                    dest="pl_r_min", type=float, default=None,
                    help='Minimum radius for PL scan [km]. Default: spacetime lower bound.')
parser.add_argument('--pl_r_max', action="store", required=False,
                    dest="pl_r_max", type=float, default=None,
                    help='Maximum radius for PL scan [km]. Default: 16.0 km.')
parser.add_argument('--pl_output_dir', action="store", required=False,
                    dest="pl_output_dir", type=str, default=None,
                    help='Output directory for profile likelihood results.')
parser.add_argument('--pl_plot', action='store_true',
                    help='Generate Δχ² vs radius plot after scan.')

args = parser.parse_args()

# --------------------------------------------------------------------------- #
#  Load synthetic data  (unchanged from original)
# --------------------------------------------------------------------------- #
filepath = "../Data_syntX/syndat_overview.txt"
data = np.loadtxt(filepath)
p = list(data[args.samp_num - 1, :-1])
noise_seed = int(data[args.samp_num - 1, -1])

print(f"True parameter vector for {args.samp_num}:", p)

NICER_matrix_path = f"../Data_syntX/synt{args.samp_num}/synthetic{args.samp_num}_NICER_seed{noise_seed}_realisation.dat"
PN_spectrum_path  = f"../Data_syntX/synt{args.samp_num}/synthetic{args.samp_num}_PN_seed{noise_seed}_realisation.dat"
MOS1_spectrum_path= f"../Data_syntX/synt{args.samp_num}/synthetic{args.samp_num}_MOS1_seed{noise_seed}_realisation.dat"
MOS2_spectrum_path= f"../Data_syntX/synt{args.samp_num}/synthetic{args.samp_num}_MOS2_seed{noise_seed}_realisation.dat"

# --------------------------------------------------------------------------- #
#  INTERSTELLAR  (unchanged)
# --------------------------------------------------------------------------- #
interstellar = CustomInterstellar.from_SWG(
    attenuation_path,
    bounds=dict(column_density=(0.0, 10.0)))

# --------------------------------------------------------------------------- #
#  INSTRUMENT  (unchanged)
# --------------------------------------------------------------------------- #
class namespace():
    pass

NICER = namespace()
NICER.instrument = CustomInstrument.NICER_XTI(
    bounds={}, values=alpha_values,
    RSP=NICER_rsp_path,
    max_input=1250, max_channel=150,
    min_input=4,    min_channel=30,
    channel_edges=NICER_channels_path,
    prefix='XTI')

PN = namespace()
PN.instrument = CustomInstrument.XMM_PN(
    bounds={}, values=alpha_values,
    ARF=PN_arf_path, RMF=PN_rmf_path,
    max_input=1194, max_channel=299,
    min_input=0,    min_channel=57,
    channel_edges=PN_channels_path,
    prefix='PN')

MOS1 = namespace()
MOS1.instrument = CustomInstrument.XMM_MOS1(
    bounds={}, values=alpha_values,
    ARF=MOS1_arf_path, RMF=MOS1_rmf_path,
    max_input=594, max_channel=100,
    min_input=2,   min_channel=20,
    channel_edges=MOS1_channels_path,
    prefix='MOS1')

MOS2 = namespace()
MOS2.instrument = CustomInstrument.XMM_MOS2(
    bounds={}, values=alpha_values,
    ARF=MOS2_arf_path, RMF=MOS2_rmf_path,
    max_input=594, max_channel=100,
    min_input=2,   min_channel=20,
    channel_edges=MOS2_channels_path,
    prefix='MOS2')

# --------------------------------------------------------------------------- #
#  DATA  (unchanged)
# --------------------------------------------------------------------------- #
counts_NICER = np.loadtxt(NICER_matrix_path, dtype=np.double)
NICER.data = xpsi.Data(counts_NICER,
                       channels=np.arange(30, 150),
                       phases=np.linspace(0.0, 1.0, 33),
                       first=0, last=119,
                       exposure_time=expo_gamma)

def get_counts_XMM(event_list_path):
    events = np.loadtxt(event_list_path, dtype=np.double)
    counts = np.zeros((len(events), 1))
    counts[:, 0] = events
    return counts

PN.data = xpsi.Data(get_counts_XMM(PN_spectrum_path),
                    channels=PN.instrument.channels,
                    phases=np.array([0.0, 1.0]),
                    first=0, last=len(PN.instrument.channels) - 1,
                    exposure_time=expo_PN)

MOS1.data = xpsi.Data(get_counts_XMM(MOS1_spectrum_path),
                      channels=MOS1.instrument.channels,
                      phases=np.array([0.0, 1.0]),
                      first=0, last=len(MOS1.instrument.channels) - 1,
                      exposure_time=expo_MOS1)

MOS2.data = xpsi.Data(get_counts_XMM(MOS2_spectrum_path),
                      channels=MOS2.instrument.channels,
                      phases=np.array([0.0, 1.0]),
                      first=0, last=len(MOS2.instrument.channels) - 1,
                      exposure_time=expo_MOS2)

# --------------------------------------------------------------------------- #
#  BACKGROUND  (unchanged)
# --------------------------------------------------------------------------- #
def determine_support(spectrum):
    support = np.zeros((len(spectrum), 2), dtype=np.double)
    support[:, 0] = spectrum - 4.0 * np.sqrt(spectrum)
    support[support[:, 0] < 0.0, 0] = 0.0
    support[:, 1] = spectrum + 4.0 * np.sqrt(spectrum)
    for i in range(support.shape[0]):
        if support[i, 1] == 0.0:
            for j in range(1, support.shape[0]):
                if i + j < support.shape[0] and support[i + j, 1] > 0.0:
                    support[i, 1] = support[i + j, 1]; break
                elif i - j >= 0 and support[i - j, 1] > 0.0:
                    support[i, 1] = support[i - j, 1]; break
    return support

bkg_spectrum_PN   = np.loadtxt(PN_background_path,   skiprows=3, usecols=1, dtype=np.double)[57:299]
bkg_spectrum_MOS1 = np.loadtxt(MOS1_background_path, skiprows=3, usecols=1, dtype=np.double)[20:100]
bkg_spectrum_MOS2 = np.loadtxt(MOS2_background_path, skiprows=3, usecols=1, dtype=np.double)[20:100]

support_PN = determine_support(bkg_spectrum_PN)
support_PN *= (PN.data.exposure_time / 4.51098e5) / 0.9212
support_PN /= PN.data.exposure_time

support_MOS1 = determine_support(bkg_spectrum_MOS1)
support_MOS1 *= (MOS1.data.exposure_time / 1.57623e6) / 1.074
support_MOS1 /= MOS1.data.exposure_time

support_MOS2 = determine_support(bkg_spectrum_MOS2)
support_MOS2 *= (MOS2.data.exposure_time / 1.51256e6) / 1.260
support_MOS2 /= MOS2.data.exposure_time

# --------------------------------------------------------------------------- #
#  SIGNAL  (unchanged)
# --------------------------------------------------------------------------- #
NICER.signal = CustomSignal(
    data=NICER.data, instrument=NICER.instrument,
    interstellar=interstellar, support=None,
    cache=False, workspace_intervals=1000,
    epsrel=1.0e-8, epsilon=1.0e-3, sigmas=10.0)

PN.signal = CustomSignal(
    data=PN.data, instrument=PN.instrument,
    interstellar=interstellar, support=support_PN,
    cache=False, workspace_intervals=1000,
    epsrel=1.0e-8, epsilon=1.0e-3, sigmas=10.0)

MOS1.signal = CustomSignal(
    data=MOS1.data, instrument=MOS1.instrument,
    interstellar=interstellar, support=support_MOS1,
    cache=False, workspace_intervals=1000,
    epsrel=1.0e-8, epsilon=1.0e-3, sigmas=10.0)

MOS2.signal = CustomSignal(
    data=MOS2.data, instrument=MOS2.instrument,
    interstellar=interstellar, support=support_MOS2,
    cache=False, workspace_intervals=1000,
    epsrel=1.0e-8, epsilon=1.0e-3, sigmas=10.0)

signals = [[]]
signals[0].append(NICER.signal)
signals[0].append(PN.signal)
signals[0].append(MOS1.signal)
signals[0].append(MOS2.signal)

# --------------------------------------------------------------------------- #
#  SPACETIME  (unchanged)
# --------------------------------------------------------------------------- #
bounds_spacetime = dict(mass=(None, None),
                        radius=(3.0 * gravradius(1.0), 16.0),
                        distance=(None, None),
                        cos_inclination=(None, None))

spacetime = xpsi.Spacetime(bounds_spacetime, dict(frequency=346.53637))

# --------------------------------------------------------------------------- #
#  HOTSPOTS  (unchanged)
# --------------------------------------------------------------------------- #
bounds_primary = dict(super_colatitude=(0.001, math.pi - 0.001),
                      super_radius=(0.001, math.pi / 2.0 - 0.001),
                      phase_shift=(-0.5, 0.5),
                      super_temperature=(5.1, 6.8))

primary = xpsi.HotRegion(bounds=bounds_primary, values={},
                         symmetry=True, omit=False, cede=False,
                         concentric=False,
                         sqrt_num_cells=18, min_sqrt_num_cells=10,
                         max_sqrt_num_cells=32, num_leaves=32,
                         num_rays=512, is_secondary=False,
                         image_order_limit=3, atm_ext='Num4D',
                         prefix='p')

bounds_secondary = dict(super_colatitude=(0.001, math.pi - 0.001),
                        super_radius=(0.001, math.pi / 2.0 - 0.001),
                        phase_shift=(-0.5, 0.5),
                        super_temperature=(5.1, 6.8))

secondary = xpsi.HotRegion(bounds=bounds_secondary, values={},
                            symmetry=True, omit=False, cede=False,
                            concentric=False,
                            sqrt_num_cells=18, min_sqrt_num_cells=10,
                            max_sqrt_num_cells=32, num_leaves=32,
                            num_rays=512, is_antiphased=True,
                            image_order_limit=3, atm_ext='Num4D',
                            prefix='s')

hot = xpsi.HotRegions((primary, secondary))

# --------------------------------------------------------------------------- #
#  PHOTOSPHERE  (unchanged)
# --------------------------------------------------------------------------- #
photosphere = CustomPhotosphere(
    hot=hot, elsewhere=None,
    values=dict(mode_frequency=spacetime['frequency']))

photosphere.hot_atmosphere = atmosphere_path

# --------------------------------------------------------------------------- #
#  STAR  (unchanged)
# --------------------------------------------------------------------------- #
star = xpsi.Star(spacetime=spacetime, photospheres=photosphere)

# --------------------------------------------------------------------------- #
#  PRIOR  (unchanged)
# --------------------------------------------------------------------------- #
prior = CustomPrior()

# --------------------------------------------------------------------------- #
#  LIKELIHOOD  (unchanged)
# --------------------------------------------------------------------------- #
likelihood = xpsi.Likelihood(
    star=star, signals=signals,
    num_energies=32, threads=1,
    externally_updated=True,
    prior=prior)

# Sanity check -- unchanged from original
start = time.time()
likelihood.check(None, [-2.8124288108e+04], 1.0e-6, physical_points=[p])
print("Likelihood check took:", time.time() - start)

if args.profile_likelihood:
    likelihood.externally_updated = False

# =========================================================================== #
#                                                                               #
#   FREQUENTIST PROFILE LIKELIHOOD  --  everything below is NEW                #
#                                                                               #
# =========================================================================== #

# --------------------------------------------------------------------------- #
#  Parameter bookkeeping
# --------------------------------------------------------------------------- #
# Authoritative source: likelihood.names  (the ordered list of FREE parameter
# names built by X-PSI from the ParameterSubspace hierarchy).
# We derive the radius index at runtime so the code is robust to any future
# reordering by X-PSI itself.

def get_param_info():
    """
    Return:
        names       : list of str  -- likelihood.names
        radius_idx  : int          -- index of 'radius' in that list
        bounds      : list of (lo, hi) tuples for each free parameter
                      None means the parameter is unbounded on one or both
                      sides -- we use the strict_bounds from the Parameter
                      object in that case for the optimizer box constraint.
    """
    names = likelihood.names  # documented property of ParameterSubspace

    if 'radius' not in names:
        raise RuntimeError(
            "'radius' not found in likelihood.names: %s" % names)

    radius_idx = likelihood.index('radius')  # documented method

    # Build bounds list using Parameter objects accessed via likelihood
    bounds_list = []
    for name in names:
        param = likelihood.get_param(name)   # documented method
        lo, hi = param.bounds                # (lo, hi) or (None, None)
        if lo is None:
            lo = param.strict_bounds[0]      # fall back to strict_bounds
        if hi is None:
            hi = param.strict_bounds[1]
        bounds_list.append((lo, hi))

    return names, radius_idx, bounds_list


# --------------------------------------------------------------------------- #
#  Core likelihood wrapper
# --------------------------------------------------------------------------- #

# Large finite penalty used instead of -inf in the optimizer so that gradient
# information is not lost at the boundary.
_PENALTY = 1.0e6


def safe_loglike(theta):
    """
    Call likelihood(theta, force=True) and return a finite log-likelihood.

    Rationale for force=True
    ------------------------
    X-PSI caches signal computations and only recomputes when it detects a
    parameter change.  During numerical optimisation the same theta can be
    revisited, or internal float comparisons can fail to detect a change.
    force=True guarantees a clean evaluation on every call.

    Rationale for nan / -inf guard
    --------------------------------
    likelihood() can return nan (C extension error) or -inf (prior boundary).
    scipy.optimize.minimize cannot handle either: nan propagates silently and
    -inf causes line-search failures.  We map both to -_PENALTY so the
    optimizer sees a smooth finite landscape and is pushed away from bad
    regions.

    Parameters
    ----------
    theta : array-like of length len(likelihood.names)
        Full parameter vector in likelihood.names order.

    Returns
    -------
    float : log-likelihood, guaranteed finite.
    """
    theta = list(theta)  # X-PSI expects a Python list or array
    try:
        val = likelihood(theta, force=True)
    except Exception:
        return -_PENALTY

    if val is None or not np.isfinite(val):
        return -_PENALTY

    return float(val)


# --------------------------------------------------------------------------- #
#  Global MLE
# --------------------------------------------------------------------------- #

def compute_global_mle(p_start, bounds_list, n_restarts=3):
    """
    Find the global maximum likelihood estimate by minimising -logL.

    Strategy
    --------
    We use Nelder-Mead as the primary method because:
      * The likelihood involves expensive numerical integrals (NSX atmosphere,
        ray tracing) -- gradient evaluation (finite differences) would be
        prohibitively costly.
      * Nelder-Mead is gradient-free and handles irregular landscapes.
      * L-BFGS-B requires many likelihood evaluations per step for its
        internal finite-difference gradient -- not cost-effective here.

    We run n_restarts Nelder-Mead calls starting from slightly perturbed
    versions of p_start and keep the best result.

    Parameters
    ----------
    p_start     : array-like  -- initial point (true param vector from syndat)
    bounds_list : list of (lo, hi) -- per-parameter bounds
    n_restarts  : int -- number of Nelder-Mead restarts

    Returns
    -------
    mle_theta   : np.ndarray  -- MLE parameter vector
    mle_loglike : float       -- log-likelihood at MLE
    """
    names = likelihood.names
    n_params = len(names)
    p0 = np.array(p_start, dtype=float)

    # Nelder-Mead does not accept bounds natively; we use a penalty approach
    # inside safe_loglike (prior already enforces bounds through X-PSI).
    # We clip the starting point to be strictly inside the box.
    for i, (lo, hi) in enumerate(bounds_list):
        if lo is not None and p0[i] <= lo:
            p0[i] = lo + 1e-6 * (hi - lo)
        if hi is not None and p0[i] >= hi:
            p0[i] = hi - 1e-6 * (hi - lo)

    best_loglike = -np.inf
    best_theta   = p0.copy()

    # Nelder-Mead options: generous tolerances since we just need the MLE
    # neighbourhood; the profile scan itself will refine things per slice.
    nm_options = dict(maxiter=10000, maxfev=50000, xatol=1e-5, fatol=1e-5,
                      adaptive=True)

    for restart in range(n_restarts):
        if restart == 0:
            p_init = p0.copy()
        else:
            # Perturb: add small random noise scaled to ~1 % of the range
            rng = np.random.default_rng(seed=restart)
            scales = np.array([(hi - lo) if (lo is not None and hi is not None)
                               else 1.0 for lo, hi in bounds_list])
            p_init = p0 + rng.uniform(-0.01, 0.01, size=n_params) * scales
            # Clip again
            for i, (lo, hi) in enumerate(bounds_list):
                if lo is not None:
                    p_init[i] = max(p_init[i], lo + 1e-9)
                if hi is not None:
                    p_init[i] = min(p_init[i], hi - 1e-9)

        print(f"\n[MLE] Restart {restart + 1}/{n_restarts} starting from "
              f"logL = {safe_loglike(p_init):.4f}")

        result = minimize(
            fun=lambda theta: -safe_loglike(theta),
            x0=p_init,
            method='Nelder-Mead',
            options=nm_options)

        found_loglike = safe_loglike(result.x)
        print(f"[MLE] Restart {restart + 1}: converged={result.success}, "
              f"logL = {found_loglike:.4f}")

        if found_loglike > best_loglike:
            best_loglike = found_loglike
            best_theta   = result.x.copy()

    print(f"\n[MLE] Best global log-likelihood: {best_loglike:.6f}")
    print("[MLE] Best parameter vector:")
    for name, val in zip(names, best_theta):
        print(f"      {name:30s} = {val:.8f}")

    return best_theta, best_loglike


# --------------------------------------------------------------------------- #
#  Profile likelihood scan
# --------------------------------------------------------------------------- #

def profile_likelihood_scan(mle_theta, mle_loglike, bounds_list,
                             r_grid, radius_idx):
    """
    For each radius value in r_grid, fix radius and maximise logL over all
    other parameters.

    Parameter vector reconstruction
    --------------------------------
    The optimizer works with a (n_params - 1)-element sub-vector of all
    parameters EXCEPT radius.  Before each likelihood evaluation we
    reconstruct the full n_params vector by inserting the fixed radius at
    radius_idx.  This is the ONLY safe way to handle a fixed parameter --
    we never pass an incomplete vector to likelihood().

    Parameters
    ----------
    mle_theta   : np.ndarray  -- global MLE (used as starting point)
    mle_loglike : float       -- global maximum log-likelihood
    bounds_list : list of (lo, hi)
    r_grid      : np.ndarray  -- radius values to scan [km]
    radius_idx  : int         -- index of 'radius' in full theta vector

    Returns
    -------
    profile_loglike : np.ndarray  -- max logL at each radius grid point
    """
    n_params = len(likelihood.names)
    n_radii  = len(r_grid)
    profile_loglike = np.full(n_radii, -np.inf)

    # Build the sub-vector index mask (all indices except radius_idx)
    free_idx = [i for i in range(n_params) if i != radius_idx]

    # Sub-vector bounds (for Nelder-Mead penalty reference only;
    # X-PSI prior handles actual enforcement)
    sub_bounds = [bounds_list[i] for i in free_idx]

    # Starting sub-vector from global MLE
    mle_sub = mle_theta[free_idx]

    nm_options = dict(maxiter=5000, maxfev=20000, xatol=1e-5, fatol=1e-5,
                      adaptive=True)

    for j, r_val in enumerate(r_grid):
        print(f"\n[PL] Scanning radius {j + 1}/{n_radii}: R = {r_val:.4f} km")

        # ------------------------------------------------------------------
        # Objective: minimise -logL with radius fixed at r_val.
        # We reconstruct the FULL theta at every evaluation.
        # ------------------------------------------------------------------
        def neg_loglike_fixed_r(sub_theta):
            # Build full theta from sub-vector + fixed radius
            full_theta = np.empty(n_params)
            full_theta[free_idx]  = sub_theta
            full_theta[radius_idx] = r_val
            return -safe_loglike(full_theta)

        # Warm-start: use MLE sub-vector; if radius is far from MLE radius,
        # the prior may kick in hard -- the optimizer will move away naturally.
        p_sub_init = mle_sub.copy()

        result = minimize(
            fun=neg_loglike_fixed_r,
            x0=p_sub_init,
            method='Nelder-Mead',
            options=nm_options)

        # Evaluate at the minimiser to get the profile log-likelihood
        found_loglike = safe_loglike(
            np.insert(result.x, radius_idx, r_val))

        profile_loglike[j] = found_loglike
        print(f"[PL]   converged={result.success}, "
              f"profile logL = {found_loglike:.4f}, "
              f"Δlogχ² = {-2.0 * (found_loglike - mle_loglike):.4f}")

        # Update warm-start for next radius: use the current minimiser
        # (neighbouring radii often have similar optima)
        mle_sub = result.x.copy()

    return profile_loglike


# --------------------------------------------------------------------------- #
#  Confidence intervals
# --------------------------------------------------------------------------- #

def compute_confidence_intervals(r_grid, profile_loglike, mle_loglike):
    """
    Compute 68 % and 95 % confidence intervals from Δχ² thresholds.

    Δχ²(R) = -2 * (logL_profile(R) - logL_max)

    For a single parameter of interest (radius), the asymptotic thresholds
    from the chi-squared distribution with 1 degree of freedom are:
        68 %  CI: Δχ² < 1.00
        95 %  CI: Δχ² < 3.84

    We find CIs by linear interpolation between grid points.

    Parameters
    ----------
    r_grid          : np.ndarray
    profile_loglike : np.ndarray
    mle_loglike     : float

    Returns
    -------
    dict with keys:
        delta_chi2       : np.ndarray
        ci_68_lo, ci_68_hi
        ci_95_lo, ci_95_hi
        r_pl_max         : radius at the profile maximum (should ≈ global MLE)
    """
    delta_chi2 = -2.0 * (profile_loglike - mle_loglike)

    # Radius at profile maximum
    idx_max = np.argmin(delta_chi2)
    r_pl_max = r_grid[idx_max]

    def find_crossing(threshold, side):
        """
        Find where delta_chi2 crosses `threshold` on a given side of r_pl_max.
        `side` is 'left' (indices < idx_max) or 'right' (indices > idx_max).
        Returns interpolated radius or None if not found.
        """
        if side == 'left':
            idxs = np.arange(0, idx_max)[::-1]  # scan outward from centre
        else:
            idxs = np.arange(idx_max + 1, len(r_grid))

        for k in idxs:
            k_inner = k + 1 if side == 'left' else k - 1
            if (delta_chi2[k] >= threshold and
                    delta_chi2[k_inner] < threshold):
                # linear interpolation
                r0, r1 = r_grid[k_inner], r_grid[k]
                d0, d1 = delta_chi2[k_inner], delta_chi2[k]
                r_cross = r0 + (threshold - d0) * (r1 - r0) / (d1 - d0)
                return r_cross
        return None  # crossing not found in grid range

    ci_68_lo = find_crossing(1.00, 'left')
    ci_68_hi = find_crossing(1.00, 'right')
    ci_95_lo = find_crossing(3.84, 'left')
    ci_95_hi = find_crossing(3.84, 'right')

    return dict(delta_chi2=delta_chi2,
                r_pl_max=r_pl_max,
                ci_68_lo=ci_68_lo, ci_68_hi=ci_68_hi,
                ci_95_lo=ci_95_lo, ci_95_hi=ci_95_hi)


# --------------------------------------------------------------------------- #
#  Output: save results
# --------------------------------------------------------------------------- #

def save_results(output_dir, samp_num, r_grid, profile_loglike,
                 mle_theta, mle_loglike, ci_dict):
    """
    Save profile likelihood results to:
        profile_likelihood_syntX<N>.npz   -- numpy archive
        profile_likelihood_syntX<N>.txt   -- human-readable summary
    """
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.join(output_dir, f"profile_likelihood_syntX{samp_num}")

    delta_chi2 = ci_dict['delta_chi2']

    # -- numpy archive -------------------------------------------------------
    np.savez(base + ".npz",
             r_grid=r_grid,
             profile_loglike=profile_loglike,
             delta_chi2=delta_chi2,
             mle_theta=mle_theta,
             mle_loglike=np.array([mle_loglike]),
             r_pl_max=np.array([ci_dict['r_pl_max']]),
             ci_68_lo=np.array([ci_dict['ci_68_lo'] or np.nan]),
             ci_68_hi=np.array([ci_dict['ci_68_hi'] or np.nan]),
             ci_95_lo=np.array([ci_dict['ci_95_lo'] or np.nan]),
             ci_95_hi=np.array([ci_dict['ci_95_hi'] or np.nan]),
             param_names=np.array(likelihood.names))

    # -- human-readable text -------------------------------------------------
    lines = []
    lines.append("=" * 65)
    lines.append(f"  Profile Likelihood Results  --  synthetic dataset {samp_num}")
    lines.append("=" * 65)
    lines.append(f"\nGlobal MLE log-likelihood : {mle_loglike:.6f}")
    lines.append(f"\nMLE parameter vector:")
    for name, val in zip(likelihood.names, mle_theta):
        lines.append(f"  {name:30s} = {val:.8f}")
    lines.append(f"\nProfile maximum radius    : {ci_dict['r_pl_max']:.4f} km")
    lines.append(f"\n68% CI  (Δχ² < 1.00):")
    lines.append(f"  lower : {ci_dict['ci_68_lo']:.4f} km" if ci_dict['ci_68_lo'] else "  lower : not found in grid")
    lines.append(f"  upper : {ci_dict['ci_68_hi']:.4f} km" if ci_dict['ci_68_hi'] else "  upper : not found in grid")
    lines.append(f"\n95% CI  (Δχ² < 3.84):")
    lines.append(f"  lower : {ci_dict['ci_95_lo']:.4f} km" if ci_dict['ci_95_lo'] else "  lower : not found in grid")
    lines.append(f"  upper : {ci_dict['ci_95_hi']:.4f} km" if ci_dict['ci_95_hi'] else "  upper : not found in grid")
    lines.append(f"\nRadius grid  [{r_grid[0]:.3f}, {r_grid[-1]:.3f}] km,"
                 f"  {len(r_grid)} points")
    lines.append("\n{:>10s}  {:>16s}  {:>14s}".format(
        "R [km]", "logL_profile", "Δχ²"))
    lines.append("-" * 44)
    for r, ll, dc in zip(r_grid, profile_loglike, delta_chi2):
        lines.append(f"{r:10.4f}  {ll:16.4f}  {dc:14.4f}")
    lines.append("=" * 65)

    with open(base + ".txt", 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"\n[OUTPUT] Saved:\n  {base}.npz\n  {base}.txt")


# --------------------------------------------------------------------------- #
#  Output: plot
# --------------------------------------------------------------------------- #

def plot_profile(output_dir, samp_num, r_grid, ci_dict, true_radius=None):
    """
    Generate and save a Δχ² vs radius plot.
    Requires matplotlib (optional dependency).
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # non-interactive backend for HPC
        import matplotlib.pyplot as plt
    except ImportError:
        print("[PLOT] matplotlib not available -- skipping plot.")
        return

    delta_chi2 = ci_dict['delta_chi2']

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(r_grid, delta_chi2, 'b-', lw=2, label=r'$\Delta\chi^2$')

    # Threshold lines
    ax.axhline(1.00, color='orange', ls='--', lw=1.5, label=r'68\% ($\Delta\chi^2=1$)')
    ax.axhline(3.84, color='red',    ls='--', lw=1.5, label=r'95\% ($\Delta\chi^2=3.84$)')

    # CI shading
    for label, lo, hi, color, alpha in [
            ('68% CI', ci_dict['ci_68_lo'], ci_dict['ci_68_hi'], 'orange', 0.15),
            ('95% CI', ci_dict['ci_95_lo'], ci_dict['ci_95_hi'], 'red',    0.10)]:
        if lo is not None and hi is not None:
            ax.axvspan(lo, hi, alpha=alpha, color=color, label=label)

    # Profile maximum
    ax.axvline(ci_dict['r_pl_max'], color='blue', ls=':', lw=1.5,
               label=f"PL max  R={ci_dict['r_pl_max']:.2f} km")

    # True value (from syndat)
    if true_radius is not None:
        ax.axvline(true_radius, color='green', ls='-', lw=2,
                   label=f"True  R={true_radius:.2f} km")

    ax.set_xlabel('Radius  [km]', fontsize=13)
    ax.set_ylabel(r'$\Delta\chi^2$', fontsize=13)
    ax.set_title(f'Profile Likelihood  --  synthetic dataset {samp_num}',
                 fontsize=13)
    ax.set_yscale('log')
    ax.set_ylim(bottom=1e-2, top=max(10.0, np.nanmax(delta_chi2[np.isfinite(delta_chi2)]) * 1.5))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    os.makedirs(output_dir, exist_ok=True)
    outpath = os.path.join(output_dir,
                           f"profile_likelihood_syntX{samp_num}.pdf")
    fig.savefig(outpath, bbox_inches='tight')
    plt.close(fig)
    print(f"[PLOT] Saved: {outpath}")


# =========================================================================== #
#  Main entry point
# =========================================================================== #

if __name__ == '__main__':

    # ----------------------------------------------------------------------- #
    #  Branch: profile likelihood
    # ----------------------------------------------------------------------- #
    if args.profile_likelihood:

        print("\n" + "=" * 65)
        print("  FREQUENTIST PROFILE LIKELIHOOD MODE")
        print("=" * 65)

        # ------------------------------------------------------------------- #
        #  1. Parameter bookkeeping
        # ------------------------------------------------------------------- #
        names, radius_idx, bounds_list = get_param_info()

        print(f"\nlikelihood.names ({len(names)} free params):")
        for i, (n, b) in enumerate(zip(names, bounds_list)):
            marker = " <-- PROFILE PARAM" if i == radius_idx else ""
            print(f"  [{i:2d}] {n:30s}  bounds={b}{marker}")

        # ------------------------------------------------------------------- #
        #  2. Radius scan grid
        # ------------------------------------------------------------------- #
        r_lo = args.pl_r_min if args.pl_r_min is not None else bounds_list[radius_idx][0]
        r_hi = args.pl_r_max if args.pl_r_max is not None else bounds_list[radius_idx][1]
        # Slightly inset from the hard bounds so the prior does not return -inf
        r_lo = max(r_lo, bounds_list[radius_idx][0] + 0.01)
        r_hi = min(r_hi, bounds_list[radius_idx][1] - 0.01)
        r_grid = np.linspace(r_lo, r_hi, args.pl_n_radii)

        print(f"\nRadius scan: {r_lo:.3f} -- {r_hi:.3f} km,  "
              f"{args.pl_n_radii} grid points")

        # ------------------------------------------------------------------- #
        #  3. Global MLE
        # ------------------------------------------------------------------- #
        print("\n--- Step 1: Global MLE ---")
        t0 = time.time()
        mle_theta, mle_loglike = compute_global_mle(
            p_start=np.array(p),          # true params from syndat as start
            bounds_list=bounds_list,
            n_restarts=3)
        print(f"Global MLE took {(time.time() - t0) / 60:.1f} min")

        # ------------------------------------------------------------------- #
        #  4. Profile likelihood scan
        # ------------------------------------------------------------------- #
        print("\n--- Step 2: Profile likelihood scan ---")
        t0 = time.time()
        profile_loglike = profile_likelihood_scan(
            mle_theta=mle_theta,
            mle_loglike=mle_loglike,
            bounds_list=bounds_list,
            r_grid=r_grid,
            radius_idx=radius_idx)
        print(f"Profile scan took {(time.time() - t0) / 60:.1f} min")

        # ------------------------------------------------------------------- #
        #  5. Confidence intervals
        # ------------------------------------------------------------------- #
        print("\n--- Step 3: Confidence intervals ---")
        ci_dict = compute_confidence_intervals(r_grid, profile_loglike,
                                               mle_loglike)

        print(f"\n  Profile maximum:  R = {ci_dict['r_pl_max']:.4f} km")
        print(f"  68% CI:  [{ci_dict['ci_68_lo']}, {ci_dict['ci_68_hi']}] km")
        print(f"  95% CI:  [{ci_dict['ci_95_lo']}, {ci_dict['ci_95_hi']}] km")

        # ------------------------------------------------------------------- #
        #  6. Save results
        # ------------------------------------------------------------------- #
        output_dir = args.pl_output_dir or \
            f"../Output_PL/syntX/syntX{args.samp_num}/"
        save_results(output_dir, args.samp_num, r_grid, profile_loglike,
                     mle_theta, mle_loglike, ci_dict)

        # ------------------------------------------------------------------- #
        #  7. Optional plot
        # ------------------------------------------------------------------- #
        if args.pl_plot:
            true_radius = p[radius_idx]  # true value from syndat
            plot_profile(output_dir, args.samp_num, r_grid, ci_dict,
                         true_radius=true_radius)

        print("\n[DONE] Profile likelihood analysis complete.")

    # ----------------------------------------------------------------------- #
    #  Branch: UltraNest (unchanged from original)
    # ----------------------------------------------------------------------- #
    elif args.ultranest:
        wrapped_params = [False] * len(likelihood)
        wrapped_params[likelihood.index('p__phase_shift')] = True
        wrapped_params[likelihood.index('s__phase_shift')] = True

        if not args.resume:
            args.resume = 'subfolder'

        sampler_params   = {'vectorized': False,
                            'wrapped_params': wrapped_params,
                            'log_dir': args.log_dir,
                            'resume': args.resume}
        runtime_params   = {'show_status': True,
                            'min_num_live_points': args.min_lp,
                            'frac_remain': args.frac_remain}
        stepsampler_params = {'nsteps': args.nsteps}

        start = time.time()
        sampler = xpsi.Sample.ultranested(likelihood, prior,
                                          sampler_params, runtime_params,
                                          args.use_stepsampler,
                                          stepsampler_params)
        print('Sampling took', (time.time() - start) / 60, 'minutes')

    # ----------------------------------------------------------------------- #
    #  Branch: MultiNest (unchanged from original)
    # ----------------------------------------------------------------------- #
    elif args.multinest:
        wrapped_params = [0] * len(likelihood)
        wrapped_params[likelihood.index('p__phase_shift')] = 1
        wrapped_params[likelihood.index('s__phase_shift')] = 1

        output_dir = (f"../Output_Multinest/syntX/"
                      f"stu_nlive{args.live_points}_eff{args.sampling_efficiency}"
                      f"_NSX_syntX{args.samp_num}/")
        os.makedirs(output_dir, exist_ok=True)

        runtime_params = {
            'resume': args.resume,
            'importance_nested_sampling': False,
            'multimodal': False,
            'n_clustering_params': None,
            'outputfiles_basename': (
                f"{output_dir}stu_nlive{args.live_points}"
                f"_eff{args.sampling_efficiency}_NSX_syntX{args.samp_num}"),
            'n_iter_before_update': 100,
            'n_live_points': args.live_points,
            'sampling_efficiency': args.sampling_efficiency,
            'const_efficiency_mode': False,
            'wrapped_params': wrapped_params,
            'evidence_tolerance': 0.1,
            'max_iter': -1,
            'verbose': True,
            'seed': 1}

        start = time.time()
        xpsi.Sample.nested(likelihood, prior, **runtime_params)
        print('Sampling took', (time.time() - start) / 60, 'minutes')
