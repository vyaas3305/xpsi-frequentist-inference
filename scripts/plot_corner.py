"""
plot_corner_pub.py
==================
Publication-quality corner plot from MultiNest post_equal_weights.dat output.

Requirements
------------
    pip install numpy matplotlib getdist

Usage
-----
    python plot_corner_pub.py \
        --samples stu_nlive4000_eff0.1_NSX_syntX1post_equal_weights.dat \
        --output_dir ../Plots/ \
        --true_params 2.1262 12.1757 1.4562 0.0429 0.4469 0.8622 0.6612 6.4349 -0.4778 1.5011 0.5164 6.1217 7.5889

Optional flags
--------------
    --samples        PATH   Path to post_equal_weights.dat
    --output_dir     DIR    Where to save the plot (default: same dir as samples)
    --true_params    FLOATS Space-separated true parameter values (from syndat row)
    --params         INTS   Space-separated column indices to include (default: all 13)
    --no_true               Don't plot true parameter lines even if --true_params given
    --title          STR    Plot title (default: None — no suptitle)
    --format         STR    Output format: pdf or png (default: pdf)

Post-equal-weights file format
-------------------------------
Each row is one posterior sample.
Columns 0..N-1 are the N free parameters in likelihood.names order:
    0  mass
    1  radius
    2  distance
    3  cos_inclination
    4  p__phase_shift
    5  p__super_colatitude
    6  p__super_radius
    7  p__super_temperature
    8  s__phase_shift
    9  s__super_colatitude
   10  s__super_radius
   11  s__super_temperature
   12  column_density
Last column is the log-likelihood value (ignored for corner plot).
"""

import argparse
import os
import sys
import numpy as np

# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
parser = argparse.ArgumentParser(
    description='Publication-quality corner plot from MultiNest post_equal_weights.dat')

parser.add_argument('--samples', required=True,
                    help='Path to post_equal_weights.dat')
parser.add_argument('--output_dir', default=None,
                    help='Output directory (default: same as samples file)')
parser.add_argument('--true_params', nargs='+', type=float, default=None,
                    help='True parameter values (space-separated, 13 values)')
parser.add_argument('--params', nargs='+', type=int, default=None,
                    help='Column indices to include (default: all 13 free params)')
parser.add_argument('--no_true', action='store_true',
                    help='Do not plot true parameter lines')
parser.add_argument('--title', default=None,
                    help='Plot title (default: no title)')
parser.add_argument('--format', default='pdf', choices=['pdf', 'png'],
                    help='Output file format (default: pdf)')

args = parser.parse_args()

# --------------------------------------------------------------------------- #
#  Publication-quality matplotlib rcParams  (LaTeX-rendered text)
# --------------------------------------------------------------------------- #
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

plt.rcParams.update({
    # --- MathText (no external LaTeX needed; handles $...$ math natively) ---
    'text.usetex':         False,
    'mathtext.fontset':    'cm',
    'mathtext.rm':         'serif',

    # --- Font family ---
    'font.family':         'serif',
    'font.serif':          ['DejaVu Serif', 'Times New Roman', 'Palatino'],

    # --- Base font sizes — large enough for Overleaf single-column ---
    'font.size':           20,
    'axes.labelsize':      24,
    'axes.titlesize':      20,
    'xtick.labelsize':     18,
    'ytick.labelsize':     18,
    'legend.fontsize':     20,

    # --- Tick style ---
    'xtick.direction':     'in',
    'ytick.direction':     'in',
    'xtick.top':           True,
    'ytick.right':         True,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.major.size':    5.0,
    'ytick.major.size':    5.0,
    'xtick.minor.size':    2.5,
    'ytick.minor.size':    2.5,
    'xtick.major.width':   1.2,
    'ytick.major.width':   1.2,

    # --- Axes ---
    'axes.linewidth':      1.2,
    'axes.labelpad':       6.0,

    # --- Lines ---
    'lines.linewidth':     1.5,

    # --- Figure — compact: fits a single Overleaf column (~3.5 in) ---
    'figure.dpi':          150,
    'savefig.dpi':         300,
    'savefig.bbox':        'tight',
    'savefig.pad_inches':  0.05,
})

# --------------------------------------------------------------------------- #
#  Parameter names and labels  (proper LaTeX)
# --------------------------------------------------------------------------- #
ALL_NAMES = [
    'mass',
    'radius',
    'distance',
    'cos_inclination',
    'p__phase_shift',
    'p__super_colatitude',
    'p__super_radius',
    'p__super_temperature',
    's__phase_shift',
    's__super_colatitude',
    's__super_radius',
    's__super_temperature',
    'column_density',
]

ALL_LABELS = [
    r'$M\;[M_{\odot}]$',
    r'$R\;\mathrm{[km]}$',
    r'$D\;\mathrm{[kpc]}$',
    r'$\cos i$',
    r'$\phi_{p}\;\mathrm{[cyc]}$',
    r'$\theta_{p}\;\mathrm{[rad]}$',
    r'$\psi_{p}\;\mathrm{[rad]}$',
    r'$\log T_{p}$',
    r'$\phi_{s}\;\mathrm{[cyc]}$',
    r'$\theta_{s}\;\mathrm{[rad]}$',
    r'$\psi_{s}\;\mathrm{[rad]}$',
    r'$\log T_{s}$',
    r'$N_{\mathrm{H}}\;[10^{20}\,\mathrm{cm}^{-2}]$',
]

# --------------------------------------------------------------------------- #
#  Load samples
# --------------------------------------------------------------------------- #
if not os.path.isfile(args.samples):
    sys.exit(f"ERROR: file not found: {args.samples}")

raw = np.loadtxt(args.samples)
print(f"Loaded {raw.shape[0]} posterior samples, {raw.shape[1]} columns.")

samples_full = raw[:, :-1]   # drop last column (log-likelihood)

n_params_in_file = samples_full.shape[1]
if n_params_in_file != len(ALL_NAMES):
    print(f"WARNING: expected {len(ALL_NAMES)} parameter columns, "
          f"found {n_params_in_file}. Truncating labels to match.")
    names  = ALL_NAMES[:n_params_in_file]
    labels = ALL_LABELS[:n_params_in_file]
else:
    names  = ALL_NAMES
    labels = ALL_LABELS

if args.params is not None:
    col_idx = args.params
    for c in col_idx:
        if c >= n_params_in_file:
            sys.exit(f"ERROR: column index {c} out of range "
                     f"(file has {n_params_in_file} param columns)")
    samples = samples_full[:, col_idx]
    names   = [names[c]  for c in col_idx]
    labels  = [labels[c] for c in col_idx]
    true_all = args.true_params
    truths   = [true_all[c] for c in col_idx] \
               if (true_all and not args.no_true) else None
else:
    samples = samples_full
    truths  = args.true_params \
              if (args.true_params and not args.no_true) else None

n_params = samples.shape[1]
print(f"Plotting {n_params} parameters: {names}")

# --------------------------------------------------------------------------- #
#  68% CI (16th / 50th / 84th percentiles) for every plotted parameter.
# --------------------------------------------------------------------------- #
ci68=[]
for k in range(n_params):
    med=np.median(samples[:,k]); lo68=np.percentile(samples[:,k],16.0); hi68=np.percentile(samples[:,k],84.0)
    ci68.append((med,lo68,hi68))
_ci_targets={'mass','radius'}
ci_target_idx={name:i for i,name in enumerate(names) if name in _ci_targets}
def _ci_title(label,med,lo68,hi68):
    return (f"{label}\n" f"${med:.3f}^{{+{hi68-med:.3f}}}_{{-{med-lo68:.3f}}}$")

# --------------------------------------------------------------------------- #
#  Output path
# --------------------------------------------------------------------------- #
output_dir = args.output_dir or \
             os.path.dirname(os.path.abspath(args.samples))
os.makedirs(output_dir, exist_ok=True)
stem    = os.path.splitext(os.path.basename(args.samples))[0]
outpath = os.path.join(output_dir, stem + '_corner_pub.' + args.format)

# --------------------------------------------------------------------------- #
#  Try GetDist first  (preferred)
# --------------------------------------------------------------------------- #
try:
    from getdist import MCSamples, plots as gdplots

    print("Using GetDist for publication-quality corner plot...")

    # GetDist renders labels through matplotlib MathText; keep the $...$ wrappers
    # but strip the outermost pair so GetDist can re-wrap them correctly.
    getdist_labels = []
    for l in labels:
        stripped = l.strip()
        if stripped.startswith('$') and stripped.endswith('$'):
            stripped = stripped[1:-1]
        getdist_labels.append(stripped)

    mc = MCSamples(
        samples=samples,
        names=names,
        labels=getdist_labels,
        label='Posterior',
        settings={
            'smooth_scale_1D': 0.4,
            'smooth_scale_2D': 0.4,
        }
    )

    subplot_size = max(2.5, 10.0 / n_params)  # slightly larger: ~5 in total for 2 params

    g = gdplots.get_subplot_plotter(subplot_size=subplot_size)

    # --- Typography ---
    g.settings.axes_fontsize      = 18
    g.settings.lab_fontsize       = 24
    g.settings.legend_fontsize    = 20
    g.settings.tight_layout       = False

    # --- Contour appearance ---
    g.settings.num_plot_contours  = 2
    g.settings.solid_contour_palefactor = 0.6
    g.settings.alpha_factor_contour_lines = 1.0

    # True-parameter markers
    markers = {}
    if truths is not None:
        for name, val in zip(names, truths):
            markers[name] = val

    # Deep navy / slate colour scheme, crimson truth markers
    CONTOUR_COLOR  = '#1f4e8c'
    MARKER_COLOR   = '#666666'

    g.triangle_plot(
        [mc],
        filled=True,
        contour_colors=[CONTOUR_COLOR],
        contour_lws=[1.5],
        markers=markers if markers else None,
        marker_color=MARKER_COLOR,
        marker_args={'lw': 1.8, 'ls': '--'},
    )

    # ---- 68% CI annotations on mass and radius diagonal panels -----------
    for pname, local_i in ci_target_idx.items():
        ax_diag = g.subplots[local_i][local_i]
        med, lo68, hi68 = ci68[local_i]
        ax_diag.set_title(_ci_title(labels[local_i], med, lo68, hi68),fontsize=16,pad=8,loc='center',fontfamily='serif')
        ax_diag.axvline(lo68,color='#2980b9',lw=1.2,ls=':',zorder=4)
        ax_diag.axvline(hi68,color='#2980b9',lw=1.2,ls=':',zorder=4)
        #ax_diag.axvline(med,color='#2980b9',lw=1.5,ls='-',zorder=4)

    # ---- Tick labels and axis label sizes on every sub-axis ----------------
    for ax in g.fig.axes:
        ax.tick_params(
            which='both', direction='in',
            top=True, right=True,
            labelsize=18, width=1.2,
        )
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
        ax.xaxis.label.set_fontsize(24)
        ax.yaxis.label.set_fontsize(24)

    # ---- Legend -----------------------
    legend_handles = []

    legend_handles.append(
        mlines.Line2D([], [], color='#2980b9', lw=1.2, ls=':', label=r'68% credible interval')
    )

    if truths is not None:
        legend_handles.append(
            mlines.Line2D([], [], color=MARKER_COLOR, lw=1.8,
                          ls='--', label=r'Injected values')
        )
    if legend_handles:
        g.fig.legend(
            handles=legend_handles,
            loc='upper right',
            bbox_to_anchor=(0.98, 0.98),
            frameon=True,
            framealpha=0.9,
            edgecolor='0.7',
            fontsize=20,
        )

    # ---- Optional suptitle -------------------------------------------------
    if args.title:
        g.fig.suptitle(args.title, fontsize=22, y=1.01,
                       fontfamily='serif', fontweight='bold')

    g.fig.savefig(outpath, bbox_inches='tight', dpi=300)
    plt.close('all')
    print(f"[PLOT] Saved (GetDist, publication quality): {outpath}")

# --------------------------------------------------------------------------- #
#  Fallback: pure matplotlib corner plot
# --------------------------------------------------------------------------- #
except ImportError:
    print("GetDist not found -- using publication-quality matplotlib fallback.")
    from matplotlib.ticker import MaxNLocator
    from scipy.ndimage import gaussian_filter

    PANEL   = 2.5    # slightly larger panels
    PAD     = 0.05
    fig, axes = plt.subplots(
        n_params, n_params,
        figsize=(PANEL * n_params, PANEL * n_params),
    )

    lo = np.percentile(samples, 0.5, axis=0)
    hi = np.percentile(samples, 99.5, axis=0)

    # Colour palette
    FILL_DARK   = '#2471a3'
    FILL_LIGHT  = '#aed6f1'
    CONTOUR_COL = '#1a5276'
    TRUTH_COL   = '#666666'

    for i in range(n_params):
        for j in range(n_params):
            ax = axes[i, j]

            if j > i:
                ax.set_visible(False)
                continue

            if i == j:
                # ---- 1-D marginal -------------------------------------------
                counts, bin_edges = np.histogram(
                    samples[:, i], bins=50,
                    range=(lo[i], hi[i]), density=True)
                bc = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                ax.fill_between(bc, counts, alpha=0.30, color=FILL_DARK)
                ax.plot(bc, counts, color=FILL_DARK, lw=1.0)
                if truths is not None:
                    ax.axvline(truths[i], color=TRUTH_COL,
                               lw=1.2, ls='--', zorder=3)
                if names[i] in _ci_targets:
                    _med,_lo68,_hi68=ci68[i]
                    ax.axvline(_lo68,color='#2980b9',lw=1.2,ls=':',zorder=4)
                    ax.axvline(_hi68,color='#2980b9',lw=1.2,ls=':',zorder=4)
                    #ax.axvline(_med,color='#2980b9',lw=1.5,ls='-',zorder=4)
                    ax.set_title(_ci_title(labels[i],_med,_lo68,_hi68),fontsize=14,pad=8,fontfamily='serif')
                ax.set_xlim(lo[i], hi[i])
                ax.set_ylim(0)
                ax.set_yticks([])

            else:
                # ---- 2-D joint ----------------------------------------------
                h, xe, ye = np.histogram2d(
                    samples[:, j], samples[:, i], bins=50,
                    range=[[lo[j], hi[j]], [lo[i], hi[i]]])
                h = gaussian_filter(h.T, sigma=1.2)
                xc = 0.5 * (xe[:-1] + xe[1:])
                yc = 0.5 * (ye[:-1] + ye[1:])

                h_flat = np.sort(h.ravel())[::-1]
                h_cum  = np.cumsum(h_flat) / h_flat.sum()
                lev95  = h_flat[np.searchsorted(h_cum, 0.95)]
                lev68  = h_flat[np.searchsorted(h_cum, 0.68)]

                ax.contourf(xc, yc, h,
                            levels=[lev95, lev68, h.max() * 1.01],
                            colors=[FILL_LIGHT, FILL_DARK], alpha=0.75)
                ax.contour(xc, yc, h,
                           levels=[lev95, lev68],
                           colors=[CONTOUR_COL], linewidths=0.9)
                if truths is not None:
                    ax.axvline(truths[j], color=TRUTH_COL,
                               lw=1.0, ls='--', zorder=5)
                    ax.axhline(truths[i], color=TRUTH_COL,
                               lw=1.0, ls='--', zorder=5)
                ax.set_xlim(lo[j], hi[j])
                ax.set_ylim(lo[i], hi[i])

            # ---- Tick / label formatting ------------------------------------
            ax.tick_params(
                which='both', direction='in',
                top=True, right=True, labelsize=18, width=1.2)
            for sp in ax.spines.values():
                sp.set_linewidth(1.2)

            if i == n_params - 1:
                ax.set_xlabel(labels[j], fontsize=24, labelpad=6)
                ax.xaxis.set_major_locator(MaxNLocator(3, prune='both'))
                plt.setp(ax.get_xticklabels(),
                         rotation=45, ha='right', fontsize=18)
            else:
                ax.set_xticklabels([])

            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=24, labelpad=6)
                ax.yaxis.set_major_locator(MaxNLocator(3, prune='both'))
                plt.setp(ax.get_yticklabels(), fontsize=18)
            else:
                ax.set_yticklabels([])

    # ---- Legend: injected values only (no CI entry) ------------------------
    legend_handles = []
    if truths is not None:
        legend_handles.append(
            mlines.Line2D([], [], color=TRUTH_COL, lw=1.8,
                          ls='--', label=r'Injected values')
        )
    if legend_handles:
        axes[0, n_params - 1].set_visible(True)
        axes[0, n_params - 1].axis('off')
        axes[0, n_params - 1].legend(
            handles=legend_handles,
            loc='center',
            frameon=True, framealpha=0.9, edgecolor='0.7',
            fontsize=20,
        )

    if args.title:
        fig.suptitle(args.title, fontsize=22, y=1.002, fontfamily='serif')

    fig.tight_layout(h_pad=PAD, w_pad=PAD)
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[PLOT] Saved (matplotlib fallback, publication quality): {outpath}")
