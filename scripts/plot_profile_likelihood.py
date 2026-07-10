"""
plot_profile_likelihood.py
==========================
Standalone script to replot and reanalyse profile likelihood results
from the .npz file saved by main_syntX_profilelikelihood.py.

Does NOT require X-PSI, xpsi, or any instrument/data files.
Only needs: numpy, matplotlib, scipy (optional, for finer CI interpolation).

Usage
-----
python plot_profile_likelihood.py --npz ../Output_PL/syntX/syntX1/profile_likelihood_syntX1.npz

Optional flags:
  --output_dir   DIR     Where to save the new plot (default: same dir as .npz)
  --r_min        FLOAT   Zoom x-axis lower bound [km]
  --r_max        FLOAT   Zoom x-axis upper bound [km]
  --dc_max       FLOAT   Zoom y-axis upper bound for Δχ² (default: 10)
  --no_log               Use linear y-axis instead of log (default: log)
  --show                 Display plot interactively (requires a display)
  --true_radius  FLOAT   Overwrite the true radius drawn on the plot [km]
                         (by default read from the .npz if present, else omitted)

Contents of the .npz file (keys)
---------------------------------
  r_grid          : 1-D array of radius grid points [km]
  profile_loglike : 1-D array of profile log-likelihood at each radius
  delta_chi2      : 1-D array of Δχ² = -2*(logL_profile - logL_max)
  mle_theta       : 1-D array of MLE parameter vector
  mle_loglike     : scalar -- global maximum log-likelihood
  r_pl_max        : scalar -- radius at profile maximum
  ci_68_lo/hi     : scalar -- 68% CI bounds (nan if not found in grid)
  ci_95_lo/hi     : scalar -- 95% CI bounds (nan if not found in grid)
  param_names     : 1-D string array of parameter names in mle_theta order
"""

import argparse
import os
import sys
import numpy as np

# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
parser = argparse.ArgumentParser(
    description='Replot profile likelihood from .npz output file.')

parser.add_argument('--npz', required=True,
                    help='Path to the .npz file produced by the PL analysis.')
parser.add_argument('--output_dir', default=None,
                    help='Directory to save plot (default: same as .npz file).')
parser.add_argument('--r_min', type=float, default=None,
                    help='x-axis lower bound [km].')
parser.add_argument('--r_max', type=float, default=None,
                    help='x-axis upper bound [km].')
parser.add_argument('--dc_max', type=float, default=10.0,
                    help='y-axis upper bound for Δχ² (default: 10).')
parser.add_argument('--no_log', action='store_true',
                    help='Use linear y-axis instead of log scale.')
parser.add_argument('--show', action='store_true',
                    help='Display plot interactively.')
parser.add_argument('--true_radius', type=float, default=None,
                    help='True radius [km] to draw on the plot.')
parser.add_argument('--title', default=None,
                    help='Plot title (default: Delta chi2 Profile Likelihood: Neutron Star Radius).')

args = parser.parse_args()

# --------------------------------------------------------------------------- #
#  Load .npz
# --------------------------------------------------------------------------- #
if not os.path.isfile(args.npz):
    sys.exit(f"ERROR: file not found: {args.npz}")

data = np.load(args.npz, allow_pickle=True)

r_grid          = data['r_grid']
profile_loglike = data['profile_loglike']
delta_chi2      = data['delta_chi2']
mle_theta       = data['mle_theta']
mle_loglike     = float(data['mle_loglike'])
r_pl_max        = float(data['r_pl_max'])
ci_68_lo        = float(data['ci_68_lo'])
ci_68_hi        = float(data['ci_68_hi'])
ci_95_lo        = float(data['ci_95_lo'])
ci_95_hi        = float(data['ci_95_hi'])
param_names     = list(data['param_names'])

# --------------------------------------------------------------------------- #
#  True radius: CLI > npz > None
# --------------------------------------------------------------------------- #
true_radius = args.true_radius   # may be None

# --------------------------------------------------------------------------- #
#  Recompute CIs via linear interpolation (in case you want to re-derive them
#  cleanly from the stored arrays rather than trusting the saved scalars)
# --------------------------------------------------------------------------- #
def find_crossing(r, dc, threshold, side, peak_idx):
    """Linear interpolation to find where dc crosses threshold."""
    if side == 'left':
        idxs = range(peak_idx - 1, -1, -1)
        def inner(k): return k + 1
    else:
        idxs = range(peak_idx + 1, len(r))
        def inner(k): return k - 1

    for k in idxs:
        ki = inner(k)
        if dc[k] >= threshold and dc[ki] < threshold:
            r0, r1 = r[ki], r[k]
            d0, d1 = dc[ki], dc[k]
            if d1 == d0:
                continue
            return r0 + (threshold - d0) * (r1 - r0) / (d1 - d0)
    return None

peak_idx = int(np.argmin(delta_chi2))

ci68_lo = find_crossing(r_grid, delta_chi2, 1.00, 'left',  peak_idx)
ci68_hi = find_crossing(r_grid, delta_chi2, 1.00, 'right', peak_idx)
ci95_lo = find_crossing(r_grid, delta_chi2, 3.84, 'left',  peak_idx)
ci95_hi = find_crossing(r_grid, delta_chi2, 3.84, 'right', peak_idx)

# Fall back to stored values if interpolation fails
if ci68_lo is None and not np.isnan(ci_68_lo): ci68_lo = ci_68_lo
if ci68_hi is None and not np.isnan(ci_68_hi): ci68_hi = ci_68_hi
if ci95_lo is None and not np.isnan(ci_95_lo): ci95_lo = ci_95_lo
if ci95_hi is None and not np.isnan(ci_95_hi): ci95_hi = ci_95_hi

# --------------------------------------------------------------------------- #
#  Print summary to terminal
# --------------------------------------------------------------------------- #
print("=" * 60)
print(f"  Profile Likelihood Summary")
print("=" * 60)
print(f"  NPZ file       : {args.npz}")
print(f"  Global MLE logL: {mle_loglike:.6f}")
print(f"  Profile max R  : {r_pl_max:.4f} km")
print()
print(f"  68% CI  (Δχ² < 1.00):")
print(f"    lower : {ci68_lo:.4f} km" if ci68_lo else "    lower : not found in grid")
print(f"    upper : {ci68_hi:.4f} km" if ci68_hi else "    upper : not found in grid")
print(f"  95% CI  (Δχ² < 3.84):")
print(f"    lower : {ci95_lo:.4f} km" if ci95_lo else "    lower : not found in grid")
print(f"    upper : {ci95_hi:.4f} km" if ci95_hi else "    upper : not found in grid")
if ci68_lo and ci68_hi:
    print(f"\n  R = {r_pl_max:.3f} +{ci68_hi - r_pl_max:.3f} / -{r_pl_max - ci68_lo:.3f} km  (68%)")
if ci95_lo and ci95_hi:
    print(f"  R = {r_pl_max:.3f} +{ci95_hi - r_pl_max:.3f} / -{r_pl_max - ci95_lo:.3f} km  (95%)")
print()
print("  MLE parameter vector:")
for name, val in zip(param_names, mle_theta):
    print(f"    {name:30s} = {val:.8f}")
print("=" * 60)

# --------------------------------------------------------------------------- #
#  Plot
# --------------------------------------------------------------------------- #
try:
    import matplotlib
    if not args.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("ERROR: matplotlib is required for plotting.")

fig, ax = plt.subplots(figsize=(8, 5))

# -- main profile curve ------------------------------------------------------
# Replace any non-finite Δχ² with NaN so matplotlib gaps them cleanly
dc_plot = delta_chi2.copy().astype(float)
dc_plot[~np.isfinite(dc_plot)] = np.nan

# For log scale, values <= 0 must be masked
if not args.no_log:
    dc_plot[dc_plot <= 0] = np.nan

ax.plot(r_grid, dc_plot, color='steelblue', lw=2, label=r'$\Delta\chi^2(R)$', zorder=3)

# -- threshold lines ---------------------------------------------------------
ax.axhline(1.00, color='darkorange', ls='--', lw=1.5,
           label=r'68%  ($\Delta\chi^2 = 1$)', zorder=2)
ax.axhline(3.84, color='crimson', ls='--', lw=1.5,
           label=r'95%  ($\Delta\chi^2 = 3.84$)', zorder=2)

# -- vertical lines ----------------------------------------------------------
# CI boundary lines (no shading)
for val, color in [(ci68_lo, 'darkorange'), (ci68_hi, 'darkorange'),
                   (ci95_lo, 'crimson'),    (ci95_hi, 'crimson')]:
    if val is not None:
        continue
        # ax.axvline(val, color=color, ls=':', lw=1, alpha=0.8, zorder=2)

# PL maximum
ax.axvline(r_pl_max, color='steelblue', ls=':', lw=1,
           label=f'PL max  $R = {r_pl_max:.3f}$ km', zorder=4)

# True injected radius
if true_radius is not None:
    ax.axvline(true_radius, color='seagreen', ls='--', lw=1,
               label=f'True  $R = {true_radius:.3f}$ km', zorder=4)

# -- axes formatting ---------------------------------------------------------
ax.set_xlabel('Radius  [km]', fontsize=13)
ax.set_ylabel(r'$\Delta\chi^2$', fontsize=13)

# derive samp_num from filename for the output path
npz_basename = os.path.basename(args.npz)
ax.set_title(args.title or r'$\Delta\chi^2$ Profile Likelihood: Neutron Star Radius', fontsize=13)

if not args.no_log:
    ax.set_yscale('log')
    dc_finite = dc_plot[np.isfinite(dc_plot) & (dc_plot > 0)]
    ymin = max(dc_finite.min() * 0.5, 1e-3) if len(dc_finite) else 1e-3
    ymax = min(args.dc_max, dc_finite.max() * 1.5) if len(dc_finite) else args.dc_max
    ax.set_ylim(bottom=ymin, top=ymax)
    ax.grid(True, alpha=0.25, which='both')
else:
    ax.set_ylim(bottom=0.0, top=args.dc_max)
    ax.grid(True, alpha=0.25, which='major')

if args.r_min is not None or args.r_max is not None:
    r_lo = args.r_min if args.r_min is not None else r_grid[0]
    r_hi = args.r_max if args.r_max is not None else r_grid[-1]
    ax.set_xlim(r_lo, r_hi)

ax.legend(fontsize=9, loc='upper right')
fig.tight_layout()

# -- save --------------------------------------------------------------------
output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.npz))
os.makedirs(output_dir, exist_ok=True)
stem = os.path.splitext(npz_basename)[0]
outpath = os.path.join(output_dir, stem + '_plot.pdf')
fig.savefig(outpath, bbox_inches='tight')
print(f"\n[PLOT] Saved: {outpath}")

if args.show:
    plt.show()

plt.close(fig)
