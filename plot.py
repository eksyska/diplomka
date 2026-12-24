import numpy as np
import matplotlib.pyplot as plt
from qm_statistics import *
from datetime import datetime
from scipy.stats import gaussian_kde
from scipy import ndimage
from matplotlib.widgets import Slider
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.transforms import Bbox



def plot_level_density (spacings, funcs=[], bins=50, range=(0,3)):
    """Plots level density (spacings histogram)

    Args:
        spacings (float array): spectrum spacings
        funcs (list, optional): reference functions to plot. Defaults to [].
        bins (int, optional): # of histogram bins. Defaults to 50.
        range (tuple, optional): histogram range. Defaults to (0,3).
    """

    plt.hist(spacings, bins=bins, density=True, range=range)

    if len(funcs) > 0:
        x = np.linspace(range[0], range[1], 100)
        for f in funcs:
            plt.plot(x, f(x))

    plt.show()


MYCOLORS = {"red": "#DD214A", "yellow": "#BEA200", "blue": "#1292AF", "purple": "#A712AF"} # as in thesis.tex
MYCMAP = LinearSegmentedColormap.from_list("mycolor", [MYCOLORS["blue"], "#f2f2f2", MYCOLORS["red"]]) # density maps

# LaTeX fonts of the thesis (lmodern); used in rc_context so that the other figures stay as they are
LATEX_RC = {"text.usetex": True, "font.family": "serif", "font.size": 10,
            "text.latex.preamble": r"\usepackage{lmodern}\usepackage[T1]{fontenc}"}


def plot_complex_ratios(z, show=True, path=None, real=False, map="color", title=None, colors="default"):
    """Plots complex spacing ratio statistics in the complex plane and both the absolute value |z| and arg(z) dependent histograms

    Args:
        z (complex float array): complex spacing ratios
        title (str, optional): figure title. Defaults to None (no title)
        colors (str, optional): "default" (matplotlib colours) or "mycolor" (the colours defined in thesis.tex:
            blue-red density map, blue |z| histogram, red arg(z) histogram). Defaults to "default".
    """

    if colors == "default":
        cmap, c_abs, c_arg = "coolwarm", "C1", "C2"
    elif colors == "mycolor":
        cmap = MYCMAP
        c_abs, c_arg = MYCOLORS["blue"], MYCOLORS["red"]
    else:
        raise ValueError(f"colors must be 'default' or 'mycolor', got {colors!r}")

    if not real:

        fig, ax = plt.subplots(1, 3, figsize=(12, 3))

        if map == "scatter":
            ax[0].scatter(z.real, z.imag, s=1, alpha=0.5)

        elif map == "color":
            xi, yi, zi = kde_grid(z)

            im = ax[0].pcolormesh(xi, yi, zi, cmap=cmap, shading='gouraud')
            plt.colorbar(im, ax=ax[0], label='Density')

        circle = plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='--')
        ax[0].add_artist(circle)
        ax[0].set_aspect('equal')
        ax[0].set_title("Complex spacing ratios")

        ax[1].hist(np.abs(z), bins=50, density=True, color=c_abs, alpha=0.7)
        ax[1].set_xlabel("|z|")
        ax[1].set_ylabel("P(|z|)")
        ax[1].set_title("Histogram of |z|")

        ax[2].hist(np.angle(z), bins=50, density=True, color=c_arg, alpha=0.7)
        ax[2].set_xlabel("arg(z)")
        ax[2].set_ylabel("P(arg z)")
        ax[2].set_title("Histogram of arg(z)")

    if real:
        fig, ax = plt.subplots(1, 1, figsize=(4, 3))

        ax.hist(z.real, bins=50, density=True, color=c_arg, alpha=0.7)
        ax.set_xlabel("r")
        ax.set_ylabel("P(r)")
        ax.set_title("Histogram of arg(z)")

    if title is not None:
        fig.suptitle(title, fontsize=9)

    plt.tight_layout()

    if show:
        plt.show()

    elif not show:

        filename=path[0]
        if len(path) > 0:
            subfolder = path[1] + "/"

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if filename != None:
            
            plt.savefig(f"figs/{subfolder}{filename}_{timestamp}.png")
        else:
            plt.savefig(f"figs/{subfolder}{timestamp}.png")


def plot_complex_ratios_slices(z, slices, show=True, bins=40, map="scatter", show_total=True):
    """Plots complex spacing ratios of each eigenvalue slice in its own row.
    The complex plane plot and the |z| and arg(z) histograms. The histograms of the total are drawn in gray for comparison

    Args:
        z (complex float array): all complex spacing ratios
        slices (list): slice dicts
        bins (int, optional): # of histogram bins. Defaults to 40.
        map (str, optional): "scatter" or "color" (KDE density) for the complex plane plot. Defaults to "scatter".
        show_total (bool, optional): add a last row with all ratios together. Defaults to True.
    """

    rows = [(f"slice {i+1}: [{s['range'][0]:.2f}, {s['range'][1]:.2f}]", s["z"]) for i, s in enumerate(slices)]
    if show_total:
        rows.append(("total", z))

    fig, ax = plt.subplots(len(rows), 3, figsize=(12, 3*len(rows)), sharex="col", sharey="col", squeeze=False)

    grid_lim = 1.2

    for a, (label, z_i) in zip(ax, rows):

        if map == "scatter":
            a[0].scatter(z_i.real, z_i.imag, s=1, alpha=0.5)

        elif map == "color" and len(z_i) > 2:
            xi, yi, zi = kde_grid(z_i, grid_lim)
            a[0].pcolormesh(xi, yi, zi, cmap='coolwarm', shading='gouraud')

        a[0].add_artist(plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='--'))
        a[0].set_xlim(-grid_lim, grid_lim)
        a[0].set_ylim(-grid_lim, grid_lim)
        a[0].set_aspect('equal')
        a[0].set_ylabel(label)

        if len(z_i):
            a[0].set_title(f"n = {len(z_i)}, <r> = {np.abs(z_i).mean():.3f}, "
                           f"-<cos θ> = {-np.cos(np.angle(z_i)).mean():.3f}", fontsize=9)

        if show_total and z_i is not z:
            a[1].hist(np.abs(z), bins=bins, range=(0, 1), density=True, histtype="step", color="gray", label="total", zorder=3)
            a[2].hist(np.angle(z), bins=bins, range=(-np.pi, np.pi), density=True, histtype="step", color="gray", label="total", zorder=3)

        a[1].hist(np.abs(z_i), bins=bins, range=(0, 1), density=True, color='C1', alpha=0.7)
        a[2].hist(np.angle(z_i), bins=bins, range=(-np.pi, np.pi), density=True, color='C2', alpha=0.7)
        a[1].set_ylabel("P(|z|)")
        a[2].set_ylabel("P(arg z)")

    ax[0, 1].set_title("Histogram of |z|")
    ax[0, 2].set_title("Histogram of arg(z)")
    if show_total and len(rows) > 1:
        ax[0, 2].legend(fontsize=7)

    ax[-1, 0].set_xlabel("Re z")
    ax[-1, 1].set_xlabel("|z|")
    ax[-1, 2].set_xlabel("arg(z)")

    plt.tight_layout()

    if show:
        plt.show()

    return fig


def plot_csr_window(window, show=True, others=None, normalize=False, title=None):
    """Plots <r> and -<cos θ> of the sliding window statistics against the window center,
    with horizontal reference lines for GinUE (chaos) and Poisson (regular)

    Args:
        window (dict): window dict from window_csr / csr_from_evals(..., width=...)
        others (list, optional): (window dict, label) of further curves drawn into the same axes,
            the curve of window is then labelled "data". Defaults to None
        normalize (bool, optional): window center divided by the largest eigenvalue size of each spectrum,
            for spectra of different scales. Defaults to False
        title (str, optional): line above the default title. Defaults to None

    For slice_by="rank" a second x axis on top shows the |λ| of window (the data) belonging to each rank.
    """

    xlabel = {"abs": "|λ|", "real": "|Re λ|", "rank": "rank of |λ|"}[window["slice_by"]]
    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

    curves = [(window, "data" if others else None)] + list(others or [])

    for a, key, ylabel, ref_idx, c in [(ax[0], "mean_abs", "<r>", 0, "C0"), (ax[1], "mean_cos", "-<cos θ>", 1, "C1")]:

        for i, (w, label) in enumerate(curves):
            x = w["center"] / w["key_max"] if normalize else w["center"]
            # a single curve keeps its color per panel, several curves get one color each
            a.plot(x, w[key], ".-", color=c if len(curves) == 1 else f"C{i}", label=label)

        for (name, ref), ls in zip(CSR_REF.items(), ["--", ":"]):
            a.axhline(ref[ref_idx], color="gray", ls=ls, lw=1, label=name)

        a.set_ylabel(ylabel)
        a.legend(fontsize=8)

    ax[0].set_title(("" if title is None else title + "\n") +
                    f"Sliding window statistics (width {window['width']:g}, step {window['step']:g})",
                    fontsize=None if title is None else 9)
    ax[1].set_xlabel(f"window center {xlabel} / max {xlabel}" if normalize else f"window center {xlabel}")

    if window["slice_by"] == "rank":
        # rank -> |λ| of the data (the rank order is the |λ| order), the curves of the other spectra are read off at the same rank
        a_sorted = np.abs(window["evals"])
        q = np.linspace(0, 1, len(a_sorted))
        top = ax[0].secondary_xaxis("top", functions=(lambda r: np.interp(r, q, a_sorted),
                                                      lambda v: np.interp(v, a_sorted, q)))
        top.set_xlabel("|λ| of data" if others else "|λ|", fontsize=8)

        # ticks at evenly spaced ranks, ticks evenly spaced in |λ| would pile up in the sparse tail
        ticks = np.interp(np.linspace(0, 1, 6), q, a_sorted)
        ticks[ticks < 1e-9 * a_sorted[-1]] = 0 # steady state, |λ| ~ 1e-13 from rounding
        top.set_xticks(ticks)
        top.set_xticklabels([f"{t:.3g}" for t in ticks], fontsize=8)

    plt.tight_layout()

    if show:
        plt.show()

    return fig


def _ratio_colors(colors):
    """Colors of the ratio figures (slider and slices): the series (data, GinUE, Poisson, ...), the marked eigenvalues,
    the base colormap of the density map and the colors it continues with above 2x Poisson"""

    if colors == "default":
        return [f"C{i}" for i in range(10)], "red", plt.cm.coolwarm, ["darkorange", "gold"]
    elif colors == "mycolor":
        return [MYCOLORS["blue"], MYCOLORS["purple"], MYCOLORS["yellow"]], MYCOLORS["red"], MYCMAP, [MYCOLORS["yellow"]]
    else:
        raise ValueError(f"colors must be 'default' or 'mycolor', got {colors!r}")


# Density map of the complex ratios, relative to Poisson (flat 1/π on the unit disk), the same color scale at every
# window and nearly as in complex_ratios_ideal of thesis-figs.py: linear from 0 (blue) to 1 = Poisson (the middle of the
# base colormap, white), and linear again from there to _DENSITY_MAX (red), the whole frame is colored, zero density
# outside the disk is blue; above that red -> orange -> yellow in log scale (up to 4 x _DENSITY_MAX), for the peaks the
# ideal spectra do not have. (complex_ratios_ideal has one linear scale, which puts white at _DENSITY_MAX / 2 = 0.875)
_DENSITY_MAX = 1.75 # density relative to Poisson of the full color of the base colormap: the maximum of the density of the
                    # ratios of ideal GinUE spectra (1.745), the vmax of complex_ratios_ideal


def _density_coord(x):
    """Color coordinate of _density_image for the density x relative to Poisson: 0 - 1 linearly to 0 - 1 (blue to the middle
    of the base colormap), 1 - _DENSITY_MAX linearly to 1 - 2 (to red), above it in log scale to 3 at 4 x _DENSITY_MAX"""

    x = np.asarray(x, dtype=float)

    return np.where(x <= 1, x, np.where(x <= _DENSITY_MAX, 1 + (x - 1) / (_DENSITY_MAX - 1),
                                        2 + np.log2(np.maximum(x, _DENSITY_MAX) / _DENSITY_MAX) / 2))


def _density_image(ax, base, tail, lim=1.2, n_grid=300):
    """Image of the density map of the complex ratios in ax, without data (set them with set_data(_density_color(z)))

    imshow with bilinear interpolation looks like pcolormesh(shading="gouraud") in plot_complex_ratios but draws
    several times faster

    Args:
        base (colormap): colormap of 0 - _DENSITY_MAX x Poisson
        tail (list): colors the colormap continues with above _DENSITY_MAX x Poisson, after base(1.0)
        lim (float, optional): the map spans [-lim, lim] in both directions. Defaults to 1.2 (as kde_grid)
        n_grid (int, optional): # of grid points along each axis. Defaults to 300 (as kde_grid)
    """

    half = lim / (n_grid - 1)
    hot = LinearSegmentedColormap.from_list("hot_tail", [base(1.0)] + tail)
    cmap = ListedColormap(np.vstack([base(np.linspace(0, 1, 512)), hot(np.linspace(0, 1, 256))]))

    return ax.imshow(np.zeros((n_grid, n_grid)), origin="lower", cmap=cmap, interpolation="bilinear",
                     extent=(-lim - half, lim + half, -lim - half, lim + half), vmin=0, vmax=3,
                     rasterized=True) # in a pdf the image is resampled (bilinear) at the dpi of savefig, not stored as 300 x 300 pixels


def _density_color(z, lim=1.2, n_grid=300):
    """Density of the complex ratios z on the color coordinate of _density_image"""

    _, _, zi = kde_grid(z, lim, n_grid)

    return _density_coord(np.pi * zi).T # relative to Poisson; kde_grid is indexed (x, y), imshow (row = y, column = x)


def _density_colorbar(fig, image, **kwargs):
    """Colorbar of _density_image, ticks at 0, 0.5, 1, 1.5, 2, 4 and 7 (= 4 x _DENSITY_MAX) x Poisson; kwargs go to
    fig.colorbar (ax or cax, orientation, ...)"""

    values = [0, 0.5, 1, 2, 4]
    cbar = fig.colorbar(image, ticks=_density_coord(values), extend="max", **kwargs)
    labels = [f"{v:g}" for v in values]
    if kwargs.get("orientation") == "horizontal":
        cbar.ax.set_xticklabels(labels, fontsize=7)
    else:
        cbar.ax.set_yticklabels(labels, fontsize=7)
    cbar.set_label("point density / Poisson", fontsize=8)

    return cbar


def _window_range(w, scale, pos):
    """Indices [lo, hi) of the ratios of window dict w in the window around pos (the keys are sorted); w is drawn
    on the x axis of the data stretched by scale, so pos is on that axis"""

    lo = np.searchsorted(w["key"] * scale, pos - scale * w["width"] / 2, side="left")
    hi = np.searchsorted(w["key"] * scale, pos + scale * w["width"] / 2, side="right")

    return lo, hi


def plot_csr_window_slider(window, others=None, title=None, bins=40, map="color", hist_lim=(3.5, 0.35), show=True, colors="default"):
    """Interactive sliding window statistics: the window curves on top, below them for the window at the slider
    position the complex spacing ratios in the complex plane, the |z| and arg(z) histograms and the eigenvalues
    of the window highlighted in the spectrum

    With window["mark"] (csr_from_evals(..., mark=...)) the eigenvalues with |z| < mark are drawn in red, a third
    curve on top shows their fraction per window and the circle |z| = mark is drawn in the complex plane.

    The slider only works in an interactive backend (script run from a terminal), not in saved figures.

    Args:
        window (dict): window dict of the data from window_csr / csr_from_evals(..., width=...), None = only the
            curves of <r> and -<cos θ> of the spectra of others on the x axis of the first of them (colors those of
            the others, GinUE, Poisson), no fraction of |z| < mark, no slider and no panels below
        others (list, optional): (window dict, label) of further spectra (e.g. GinUE, Poisson), their curves and
            histograms at the same position are drawn for comparison. The position is the same rank for
            slice_by="rank", otherwise it is scaled by the largest eigenvalue size of each spectrum. Defaults to None
        title (str, optional): figure title. Defaults to None
        bins (int, optional): # of histogram bins. Defaults to 40
        map (str, optional): "color" (KDE density relative to Poisson, the same color scale at every slider position)
            or "scatter" for the complex plane plot. Defaults to "color"
        hist_lim (tuple, optional): fixed upper y limits of the P(|z|) and P(arg z) histograms at every slider
            position, a bar above is cut off and its height shown in the title. Defaults to (3.5, 0.35)
            (a bit above GinUE, whose maxima are ~2.7 and ~0.25)
        show (bool, optional): Defaults to True
        colors (str, optional): "default" (matplotlib colours) or "mycolor" (the colours defined in thesis.tex:
            data blue, GinUE purple, Poisson yellow, marked eigenvalues red, the density map from blue through
            light gray to red and on to yellow). Defaults to "default"

    Returns:
        matplotlib.figure.Figure: the slider is kept as fig.slider, it stops responding once it is garbage collected
    """

    series, c_mark, base, tail = _ratio_colors(colors)

    curves =[(window, "data" if others else None)] + list(others or [])
    top_only = window is None # only the others: just their window curves, the first one gives the x axis
    if top_only:
        curves, series = curves[1:], series[1:] # the colors keep their meaning
        window = curves[0][0]
    scale = [window["key_max"] / w["key_max"] for w, _ in curves] # other spectra on the x axis of the data
    xlabel = {"abs": "|λ|", "real": "|Re λ|", "rank": "rank of |λ|"}[window["slice_by"]]
    mark = None if top_only else window.get("mark") # only the curves of <r> and -<cos θ> without the data

    # 12 columns, so that the top row can hold 2 or 3 curves above the 4 panels
    fig = plt.figure(figsize=(15, 3.8 if top_only else 8))
    gs = fig.add_gridspec(1 if top_only else 2, 12, height_ratios=[1] if top_only else [1, 1.3])
    n_top = 2 if mark is None else 3
    ax_top = [fig.add_subplot(gs[0, i * 12 // n_top:(i + 1) * 12 // n_top]) for i in range(n_top)]
    ax_r, ax_c = ax_top[:2]

    for a, key, ylabel, ref_idx in [(ax_r, "mean_abs", "<r>", 0), (ax_c, "mean_cos", "-<cos θ>", 1)]:

        for i, ((w, label), s) in enumerate(zip(curves, scale)):
            a.plot(w["center"] * s, w[key], ".-", ms=2, lw=0.8, color=series[i], label=label)

        for (name, ref), ls in zip(CSR_REF.items(), ["--", ":"]):
            a.axhline(ref[ref_idx], color="gray", ls=ls, lw=1, label=name)

        a.set_xlabel(f"window center {xlabel}")
        a.set_ylabel(ylabel)
        a.legend(fontsize=7)

    if mark is not None:
        # fraction of the ratios near z = 0 (the central peak) per window, the other spectra only if computed too
        ax_m = ax_top[2]
        for i, ((w, label), s) in enumerate(zip(curves, scale)):
            if w.get("frac_mark") is not None:
                ax_m.plot(w["center"] * s, w["frac_mark"], ".-", ms=2, lw=0.8, color=series[i], label=label)
        ax_m.axhline(mark**2, color="gray", ls=":", lw=1, label="Poisson")
        ax_m.set_ylim(bottom=0)
        ax_m.set_xlabel(f"window center {xlabel}")
        ax_m.set_ylabel(f"fraction of |z| < {mark:g}")
        ax_m.legend(fontsize=7)

    if top_only: # the curves are the whole figure, there is nothing for a slider to move
        if title is not None:
            fig.suptitle(title, fontsize=9)
        plt.tight_layout()
        if show:
            plt.show()
        return fig

    ax_z, ax_abs, ax_arg, ax_sp = [fig.add_subplot(gs[1, 3 * i:3 * (i + 1)]) for i in range(4)]

    # all artists below are created once, moving the slider only replaces their data (redrawing them is slow)

    # the whole spectrum once in gray, the eigenvalues of the window are drawn over it
    ev = window["evals"]
    ax_sp.plot(ev.real, ev.imag, ",", color="lightgray")
    highlight, = ax_sp.plot([], [], ".", ms=2, color=series[0])
    marked, = ax_sp.plot([], [], ".", ms=4, color=c_mark)
    ax_sp.set_xlabel("Re(λ)")
    ax_sp.set_ylabel("Im(λ)")
    ax_sp.set_title("eigenvalues of the window" + (f", red: |z| < {mark:g}" if mark is not None else ""), fontsize=9)

    # complex plane of the data
    lim, n_grid = 1.2, 300 # as in kde_grid
    if map == "color":
        density = _density_image(ax_z, base, tail, lim, n_grid)
        _density_colorbar(fig, density, ax=ax_z, fraction=0.046, pad=0.04)
    else:
        density, = ax_z.plot([], [], ".", ms=1, alpha=0.5, color=series[0])
    ax_z.add_artist(plt.Circle((0, 0), 1, color="gray", fill=False, linestyle="--"))
    if mark is not None:
        ax_z.add_artist(plt.Circle((0, 0), mark, color="k", fill=False, linestyle="--", lw=0.8))
    ax_z.set_xlim(-lim, lim)
    ax_z.set_ylim(-lim, lim)
    ax_z.set_aspect("equal")
    ax_z.set_title("complex spacing ratios" + (" (data)" if others else ""), fontsize=9)

    # histograms, the data filled and the other spectra as outlines
    edges_abs, edges_arg = np.linspace(0, 1, bins + 1), np.linspace(-np.pi, np.pi, bins + 1)
    hists = []
    for i, (_, label) in enumerate(curves):
        style = dict(fill=True, alpha=0.6) if i == 0 else dict(lw=1.5)
        hists.append((ax_abs.stairs(np.zeros(bins), edges_abs, color=series[i], label=label, **style),
                      ax_arg.stairs(np.zeros(bins), edges_arg, color=series[i], label=label, **style)))
    ax_abs.set_xlabel("|z|")
    ax_abs.set_ylabel("P(|z|)")
    ax_arg.set_xlabel("arg(z)")
    ax_arg.set_ylabel("P(arg z)")
    ax_abs.set_ylim(0, hist_lim[0])
    ax_arg.set_ylim(0, hist_lim[1])
    if others:
        ax_abs.legend(fontsize=7)

    bands = []

    def update(pos):

        # ratios of every spectrum in the window around pos, keys are sorted -> one slice per spectrum
        sel = []
        for (w, _), s in zip(curves, scale):
            lo, hi = _window_range(w, s, pos)
            sel.append((w["z"][lo:hi], lo, hi))

        z, lo, hi = sel[0]

        if map != "color":
            density.set_data(z.real, z.imag)
        elif len(z) > 2:
            density.set_data(_density_color(z, lim, n_grid))

        top_abs, top_arg = 0, 0
        for (z_i, _, _), (h_abs, h_arg) in zip(sel, hists):
            if len(z_i):
                p_abs = np.histogram(np.abs(z_i), bins=edges_abs, density=True)[0]
                p_arg = np.histogram(np.angle(z_i), bins=edges_arg, density=True)[0]
                h_abs.set_data(p_abs)
                h_arg.set_data(p_arg)
                top_abs, top_arg = max(top_abs, p_abs.max()), max(top_arg, p_arg.max())
        # the y range stays fixed, a cut off bar gets its height in the title
        for a, top, h_lim in [(ax_abs, top_abs, hist_lim[0]), (ax_arg, top_arg, hist_lim[1])]:
            a.set_title(f"highest bar {top:.2g} (cut off)" if top > h_lim else "", fontsize=8)

        highlight.set_data(ev.real[lo:hi], ev.imag[lo:hi])
        if mark is not None:
            small = np.abs(z) < mark
            marked.set_data(ev.real[lo:hi][small], ev.imag[lo:hi][small])

        for b in bands:
            b.remove()
        bands[:] = [a.axvspan(pos - window["width"] / 2, pos + window["width"] / 2, color="gray", alpha=0.3)
                    for a in ax_top]

        info = f"window {xlabel} in [{pos - window['width'] / 2:.3g}, {pos + window['width'] / 2:.3g}]"
        if window["slice_by"] == "rank" and len(z):
            info += f", |λ| in [{abs(ev[lo]):.3g}, {abs(ev[hi - 1]):.3g}]"
        if len(z):
            info += f":  n = {len(z)},  <|r|> = {np.abs(z).mean():.3f},  -<cos θ> = {-np.cos(np.angle(z)).mean():.3f}"
        if mark is not None and len(z):
            info += f",  marked {small.sum()} ({small.sum() / (len(z) * mark**2):.1f} x Poisson)"
        fig.suptitle(info if title is None else f"{title}\n{info}", fontsize=9)

        fig.canvas.draw_idle()

    # space for the title on top and the slider at the bottom
    plt.tight_layout(rect=(0, 0.05, 1, 0.94))

    # starts at the first window center (the smallest size, or + width/2 with include_start), snaps to the window grid
    slider = Slider(fig.add_axes([0.1, 0.015, 0.8, 0.025]), "window center", window["center"][0], window["key"][-1],
                    valinit=np.median(window["key"]), valstep=window["step"])
    slider.on_changed(update)
    update(slider.val)
    fig.slider = slider

    if show:
        plt.show()

    return fig


def _ratio_row(fig, specs, sel, series, base, tail, bins=40, hist_lim=(3.5, 0.35), title=None, labels=None,
               share=(None, None), xaxis=True, map="color", ideal=None):
    """One row of the static ratio figures (plot_csr_window_slices, plot_csr_total): the density map (or the points) of
    the complex ratios in the complex plane, the P(|z|) and the P(arg z) histogram

    The data are filled in the histograms, the other spectra are outlines over them, the ideal distributions lines.

    Args:
        fig (matplotlib.figure.Figure): figure to draw into
        specs (list): the three subplot specs (gridspec cells) of the map and the two histograms
        sel (list): complex ratios of the data followed by those of the other spectra
        series (list): colors of the spectra in sel
        base, tail: colors of the density map, see _ratio_colors
        bins (int, optional): # of histogram bins. Defaults to 40
        hist_lim (tuple, optional): upper y limits of the P(|z|) and P(arg z) histograms, the height of a bar cut
            off by it is written above the panel. Defaults to (3.5, 0.35)
        title (str, optional): title of the map. Defaults to None
        labels (list, optional): labels of the histograms of sel, for a legend. Defaults to None
        share (tuple, optional): the P(|z|) and P(arg z) axes of another row, whose x and y axes the histograms share.
            Defaults to (None, None)
        xaxis (bool, optional): label the x axes, otherwise they have no tick labels either (rows above the last one).
            Defaults to True
        map (str, optional): "color" (density map relative to Poisson, see _density_color) or "scatter" (the ratios of
            the data as points, no color scale). Defaults to "color"
        ideal (list, optional): lines drawn over the histograms, one tuple (label, linestyle, r, P(r), theta, P(theta))
            for each: the label is for the legend of the P(|z|) panel, the others are the arrays of the lines.
            Defaults to None

    Returns:
        (Axes, Axes, Axes, AxesImage): the map, P(|z|), P(arg z) and the image of the map (for the colorbar), None
            for "scatter"
    """

    lim = 1.2 # extent of the map, as in kde_grid
    edges_abs, edges_arg = np.linspace(0, 1, bins + 1), np.linspace(-np.pi, np.pi, bins + 1)

    # complex plane
    a = fig.add_subplot(specs[0])
    if map == "color":
        im = _density_image(a, base, tail, lim)
        im.set_data(_density_color(sel[0], lim))
    elif map == "scatter":
        im = None # no color scale, no colorbar
        # alpha 0.5 as in the slider, but many points would merge into a solid disk: the opacity falls as 1 / # of points, so
        # that the darkness is the density relative to the mean (as in the color map) whatever the number of points
        a.plot(sel[0].real, sel[0].imag, ".", ms=1, alpha=min(0.5, 4000 / max(len(sel[0]), 1)), color=series[0],
               rasterized=True) # a pdf would otherwise hold every point as an object
    else:
        raise ValueError(f"map must be 'color' or 'scatter', got {map!r}")
    if map == "scatter":
        # the unit circle over the points; the density map fades out at the edge of the disk by itself (as in complex_ratios_ideal)
        a.add_artist(plt.Circle((0, 0), 1, color="gray", fill=False, linestyle="--", zorder=3))
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.set_xticks([-1, 0, 1])
    a.set_yticks([-1, 0, 1])
    # matplotlib puts the label clear of the widest tick label, "-1", but the label is centred at the tick 0 (the ticks
    # -1 and 1 are far above and below it), so it can move in by the difference of the widths: as close to the map as
    # P(|z|) is to its histogram, where all the tick labels are one digit wide
    a.set_ylabel(r"$\mathrm{Im}\,z$", labelpad=-3.7)
    if title is not None:
        a.set_title(title, fontsize=8)

    # histograms
    a_abs = fig.add_subplot(specs[1], sharex=share[0], sharey=share[0])
    a_arg = fig.add_subplot(specs[2], sharex=share[1], sharey=share[1])

    for ax_h, f, edges, y_max, cols in [(a_abs, np.abs, edges_abs, hist_lim[0], slice(2, 4)),
                                        (a_arg, np.angle, edges_arg, hist_lim[1], slice(4, 6))]:

        for entry in ideal or []:
            x, y = entry[cols]
            ax_h.plot(x, y, color="k", ls=entry[1], lw=1, alpha=0.6, label=entry[0] if ax_h is a_abs else None)

        highest = (0, 0) # height and position of the highest bar of any spectrum
        for j, z_i in enumerate(sel):
            if len(z_i):
                p = np.histogram(f(z_i), bins=edges, density=True)[0]
                ax_h.stairs(p, edges, color=series[j], label=None if labels is None else labels[j],
                            **(dict(fill=True, alpha=0.6) if j == 0 else dict(lw=1.2)))
                if p.max() > highest[0]:
                    highest = (p.max(), (edges[p.argmax()] + edges[p.argmax() + 1]) / 2)

        ax_h.set_ylim(0, y_max)
        if highest[0] > y_max: # the bar is cut off, its height is written above it
            ax_h.text(highest[1], 1, rf"${highest[0]:.2g}\uparrow$", transform=ax_h.get_xaxis_transform(),
                      ha="center", va="bottom", fontsize=6)

    a_abs.set_ylabel(r"$P(r)$")
    a_arg.set_ylabel(r"$P(\theta)$")
    a_arg.set_xticks([-np.pi, 0, np.pi])
    a_arg.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])

    if xaxis:
        a.set_xlabel(r"$\mathrm{Re}\,z$")
        a_abs.set_xlabel(r"$r$")
        a_arg.set_xlabel(r"$\theta$")
    else:
        for a_h in (a, a_abs, a_arg):
            a_h.tick_params(labelbottom=False)

    return a, a_abs, a_arg, im


def plot_csr_window_slices(window, positions, others=None, bins=40, hist_lim=(3.5, 0.35), colors="default", map="color",
                           ideal=None, latex=False, path=None, show=True, legend_loc="lower left"):
    """Static version of plot_csr_window_slider for the thesis: the window curves on top with a vertical line at every
    chosen position, below them in one row per position the complex spacing ratios of that window in the complex plane,
    the |z| and arg(z) histograms, and at the bottom right (as wide as the right curve, next to the colorbar of the maps)
    the spectrum of the data with the eigenvalues of every slice highlighted

    The rows are lettered (a), (b), ... as the lines and the slices in the spectrum. In the spectrum the slices are in
    the color of the data, the points as large as those of the rest of the spectrum (gray), and unlike the slider the
    eigenvalues with |z| < window["mark"] are not marked. The maps share one color scale (as in the slider, one colorbar
    below them; the points of map="scatter" have none) and the histograms share the axes, so that the slices can be
    compared directly. The panels have the same size for any number of slices, the figure grows by one row per slice.
    A table of the slices is printed.

    Args:
        window (dict): window dict of the data from window_csr / csr_from_evals(..., width=...), None = only the
            window curves of the spectra of others, no slices and no spectrum (as in plot_csr_window_slider)
        positions (list): window centers of the slices, in the units of window["center"] (|λ|, |Re λ| or the rank,
            by slice_by), not used without window. Every position is moved to the nearest window center, so the
            slice is a window of the slider; positions outside the spectrum and windows with fewer than min_count
            ratios (np.nan statistics) are skipped with a warning
        others (list, optional): (window dict, label) of further spectra (e.g. GinUE, Poisson), their curves and
            histograms are drawn for comparison as in the slider. Defaults to None
        bins (int, optional): # of histogram bins. Defaults to 40
        hist_lim (tuple, optional): upper y limits of the P(|z|) and P(arg z) histograms, the height of a bar cut
            off by it is written above the panel. Defaults to (3.5, 0.35) (a bit above GinUE, whose maxima are
            ~2.7 and ~0.25)
        colors (str, optional): "default" (matplotlib colours) or "mycolor" (the colours defined in thesis.tex,
            see plot_csr_window_slider). Defaults to "default"
        map (str, optional): "color" (density map relative to Poisson, see plot_csr_window_slider) or "scatter" (the
            ratios of the window as points, no smoothing and no colorbar). Defaults to "color"
        ideal (list, optional): black lines over the histograms, as in plot_csr_total (one tuple (label, linestyle, r,
            P(r), theta, P(theta)) for each), here without a legend. Defaults to None
        latex (bool, optional): all labels in the LaTeX font of the thesis (LATEX_RC, needs LaTeX). Defaults to False
        path (str, optional): the figure is saved there, in the format of its extension (300 dpi for the raster
            parts). Defaults to None
        show (bool, optional): Defaults to True
        legend_loc (str, optional): position of the legend in the <r> panel (matplotlib loc, e.g. "lower left" or
            "lower right"); without window it is always "best". Defaults to "lower left"

    Returns:
        matplotlib.figure.Figure: closed if it was only saved (path given and show False)
    """

    series, _, base, tail = _ratio_colors(colors)

    curves = [(window, "data" if others else None)] + list(others or [])
    top_only = window is None # only the others: just their window curves, the first one gives the x axis
    if top_only:
        curves, series = curves[1:], series[1:] # the colors keep their meaning
        window = curves[0][0]
    scale = [window["key_max"] / w["key_max"] for w, _ in curves] # other spectra on the x axis of the data
    xlabel = {"abs": r"$|\lambda|$", "real": r"$|\mathrm{Re}\,\lambda|$", "rank": r"rank of $|\lambda|$"}[window["slice_by"]]
    center, step = window["center"], window["step"]

    # nearest windows of the slider
    idx = []
    for p in [] if top_only else positions:
        i = int(np.argmin(np.abs(center - p)))
        if abs(center[i] - p) > step / 2 * (1 + 1e-9): # inside the spectrum the nearest center is closer than that
            print(f"Warning: slice position {p:g} is outside the spectrum, window centers span [{center[0]:.4g}, {center[-1]:.4g}], skipped")
        elif np.isnan(window["mean_abs"][i]):
            print(f"Warning: the window at {center[i]:.4g} (position {p:g}) has only {window['n'][i]} ratios, less than min_count, skipped")
        elif i in idx:
            print(f"Warning: position {p:g} is in the same window ({center[i]:.4g}) as an earlier one, skipped")
        else:
            idx.append(i)

    if not idx and not top_only:
        raise ValueError("no slice position inside the spectrum with enough ratios")

    n_row = len(idx)
    letters = [chr(ord("a") + k) for k in range(n_row)]

    if not top_only:
        print(f"\nratio slices: window width {window['width']:.4g}")
        print(f"{'':<4} {'position':>10} {'window ' + window['slice_by']:>24} {'n':>7} {'<r>':>8} {'-<cos th>':>10}")

    with plt.rc_context(LATEX_RC if latex else {}):

        # below the rows of the slices the colorbar of the maps on the left and the spectrum under the histograms, from the
        # row of the colorbar down by h_sp rows of the slices more. The panels are as large whatever the # of slices (as
        # with two): the curves top_h high, the rows row_h (inches, the maps are square), so the figure grows by one row
        # per slice; h_top and h_bottom (the two parts with their labels) are only guesses, corrected after drawing
        top_h, row_h, h_sp = 1.48, 1.11, 0.7
        h_top, h_bottom = 2.3, 0 if top_only else 1.8 * (n_row + h_sp)
        fig = plt.figure(figsize=(7, h_top + h_bottom), constrained_layout=True)
        outer = fig.add_gridspec(1 if top_only else 2, 1, height_ratios=[h_top] if top_only else [h_top, h_bottom])
        top = outer[0].subgridspec(1, 2)
        if not top_only:
            bottom = outer[1].subgridspec(n_row + 2, 3, width_ratios=[1, 1.2, 1.2], height_ratios=[1] * n_row + [0.07, h_sp])

            # the whole spectrum of the data in gray, the eigenvalues of the slices are drawn over it in the row loop
            ev = window["evals"]
            ax_sp = fig.add_subplot(bottom[n_row:, 1:])
            ax_sp.plot(ev.real, ev.imag, ".", ms=1, mew=0, color="lightgray", rasterized=True)
            ax_sp.set_xlabel(r"$\mathrm{Re}\,\lambda$")
            ax_sp.set_ylabel(r"$\mathrm{Im}\,\lambda$")

        # window curves, the line of every slice in both
        ax_top = [fig.add_subplot(top[0, c]) for c in range(2)]
        panels = [(ax_top[0], "mean_abs", r"$\langle r \rangle$", 0), (ax_top[1], "mean_cos", r"$-\langle\cos\theta\rangle$", 1)]

        for a, key, ylabel, ref_idx in panels:

            for j, ((w, label), s) in enumerate(zip(curves, scale)):
                a.plot(w["center"] * s, w[key], ".-", ms=2, lw=0.8, color=series[j], label=label)

            for (name, ref), ls in zip(CSR_REF.items(), ["--", ":"]):
                a.axhline(ref[ref_idx], color="gray", ls=ls, lw=1, label=name)

            for letter, i in zip(letters, idx):
                a.axvline(center[i], color="k", ls="--", lw=0.8)
                a.text(center[i], 1, f"({letter})", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)

            a.set_xlabel(f"window center {xlabel}")
            a.set_ylabel(ylabel)

        if not top_only:
            # the spectrum as wide as a curve, under the right one: the layout gives it the cell under both histograms (its
            # height and the room for its labels), at drawing it is narrowed to the x extent of the right curve
            ax_sp.set_axes_locator(lambda ax, renderer: Bbox.from_extents(
                ax_top[1].get_position(original=True).x0, ax.get_position(original=True).y0,
                ax_top[1].get_position(original=True).x1, ax.get_position(original=True).y1))

        # opaque, the lines of the slices do not show through; without them anywhere off the curves
        ax_top[0].legend(fontsize=6.5, loc="best" if top_only else legend_loc, framealpha=1)

        # one row per slice: the map, the |z| histogram, the arg(z) histogram
        ax_abs0 = ax_arg0 = image = None
        for k, (letter, i) in enumerate(zip(letters, idx)):

            pos = center[i]
            interval = f"[{pos - window['width'] / 2:.3g}, {pos + window['width'] / 2:.3g}]"
            ranges = [_window_range(w, s, pos) for (w, _), s in zip(curves, scale)]
            sel = [w["z"][lo:hi] for (w, _), (lo, hi) in zip(curves, ranges)]
            z = sel[0]

            # the eigenvalues of the slice in the spectrum, as large as the gray ones, the letter above them
            lo, hi = ranges[0]
            ax_sp.plot(ev.real[lo:hi], ev.imag[lo:hi], ".", ms=1, mew=0, color=series[0], rasterized=True)
            ax_sp.text(ev.real[lo:hi].mean(), 1, f"({letter})", transform=ax_sp.get_xaxis_transform(),
                       ha="center", va="bottom", fontsize=8)

            print(f"({letter}) {pos:>10.4g} {interval:>24} "
                  f"{len(z):>7} {np.abs(z).mean():>8.4f} {-np.cos(np.angle(z)).mean():>10.4f}")

            # the axes of the histograms are shared along the columns, the x axes are labelled only in the last row
            a, a_abs, a_arg, im = _ratio_row(fig, [bottom[k, c] for c in range(3)], sel, series, base, tail, bins, hist_lim,
                                             title=f"({letter}) {xlabel} $\\in$ {interval}",
                                             share=(ax_abs0, ax_arg0), xaxis=k == n_row - 1, map=map, ideal=ideal)
            if k == 0:
                ax_abs0, ax_arg0, image = a_abs, a_arg, im # all maps have the same scale, one colorbar

        if image is not None: # map="color"
            _density_colorbar(fig, image, cax=fig.add_subplot(bottom[n_row, 0]), orientation="horizontal")

        if not top_only:
            # the layout keeps margins of fixed size for the labels and shares the rest out by the height ratios: drawn,
            # each part gets what its panels lack (the bottom one for all its rows, the colorbar and the spectrum grow
            # with them); the two parts move each other slightly, the second pass corrects that
            for _ in range(2):
                fig.draw_without_rendering()
                inch = fig.get_figheight()
                h_top += top_h - ax_top[0].get_position().height * inch
                h_bottom += sum(bottom.get_height_ratios()) * (row_h - ax_abs0.get_position().height * inch)
                outer.set_height_ratios([h_top, h_bottom])
                fig.set_figheight(h_top + h_bottom)

        if path is not None:
            fig.savefig(path, dpi=300, bbox_inches="tight")

        if show:
            plt.show()
        elif path is not None:
            plt.close(fig)

    return fig


def plot_csr_total(z, others=None, bins=40, hist_lim=(3.5, 0.35), colors="default", map="color", ideal=None, latex=False,
                   path=None, show=True):
    """Complex spacing ratios of the whole spectrum, without the sliding window, for the thesis: the density map (or the
    points) in the complex plane and the |z| and arg(z) histograms, in the style of one row of plot_csr_window_slices

    Args:
        z (complex np.ndarray): complex spacing ratios of the data (csr_from_evals)
        others (list, optional): (ratios, label) of further spectra (e.g. GinUE, Poisson), drawn as outlines over the
            histograms of the data, with a legend. Defaults to None
        bins (int, optional): # of histogram bins. Defaults to 40
        hist_lim (tuple, optional): upper y limits of the P(|z|) and P(arg z) histograms, the height of a bar cut
            off by it is written above the panel. Defaults to (3.5, 0.35) (a bit above GinUE, whose maxima are
            ~2.7 and ~0.25)
        colors (str, optional): "default" (matplotlib colours) or "mycolor" (the colours defined in thesis.tex,
            see plot_csr_window_slider). Defaults to "default"
        map (str, optional): "color" (density map relative to Poisson, see plot_csr_window_slider) or "scatter" (the
            ratios as points, no smoothing and no colorbar). Defaults to "color"
        ideal (list, optional): black lines over the histograms, one tuple (label, linestyle, r, P(r), theta, P(theta))
            for each, e.g. the ideal (large N) GinUE and Poisson distributions; they are in the legend. Defaults to None
        latex (bool, optional): all labels in the LaTeX font of the thesis (LATEX_RC, needs LaTeX). Defaults to False
        path (str, optional): the figure is saved there, in the format of its extension (300 dpi for the raster
            parts). Defaults to None
        show (bool, optional): Defaults to True

    Returns:
        matplotlib.figure.Figure: closed if it was only saved (path given and show False)
    """

    series, _, base, tail = _ratio_colors(colors)

    sel = [z] + [z_i for z_i, _ in others or []]

    with plt.rc_context(LATEX_RC if latex else {}):

        # the layout is set in inches instead of constrained_layout: the map is square (equal aspect), so in a taller cell
        # it would float in the middle, below the tops of the histograms, and its colorbar would be far from it
        # the figure width and the whitespace between the plots are fixed, the widths of the histograms and the height of
        # the figure follow from them
        width, side, gap, gap_cbar = 8.6, 1.8, 0.25, 0.1 # figure width, side of the map = height of all three panels, whitespace between
                                        # the plots: from the frame of a panel to the label of the y axis of the next one,
                                        # and from the label of the x axis of the map to its colorbar
        cbar_h = 0.1 # height of the colorbar
        edge, top = 0.1, 0.15 # whitespace around the figure, above the panels

        # the first layout is provisional, it is only drawn to measure how much room the labels take
        height = top + side + 1.2
        fig = plt.figure(figsize=(width, height))
        grid = fig.add_gridspec(1, 3, left=edge / width, right=1 - edge / width, top=1 - top / height, bottom=1.2 / height)

        a_map, a_abs, a_arg, im = _ratio_row(fig, [grid[0, c] for c in range(3)], sel, series, base, tail, bins, hist_lim, map=map, ideal=ideal)

        if map == "color":
            cax = fig.add_axes([0.1, 0.05, 0.2, 0.02])
            _density_colorbar(fig, im, cax=cax, orientation="horizontal")

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        def extent(artist):
            return artist.get_window_extent(renderer)

        # the labels of the y axes take different room (the tick labels are of different widths), so the room is measured
        # and the panels are placed so that the whitespace between them is the same
        room = [(extent(a).x0 - extent(a.yaxis.label).x0) / fig.dpi for a in (a_map, a_abs, a_arg)] # label -> frame, inches
        w_hist = (width - 2 * edge - sum(room) - side - 2 * gap) / 2

        # the same vertically: the x label of the map, then the whitespace, then the colorbar with its tick labels and label
        room_x = (extent(a_map).y0 - extent(a_map.xaxis.label).y0) / fig.dpi
        if map == "color":
            room_bar = (extent(cax).y0 - extent(cax.xaxis.label).y0) / fig.dpi
            below = edge + room_bar + cbar_h + gap_cbar + room_x
        else:
            below = edge + room_x
        height = top + side + below
        fig.set_size_inches(width, height)

        x_map = edge + room[0]
        x_abs = x_map + side + gap + room[1]
        x_arg = x_abs + w_hist + gap + room[2]
        for a, x, w in ((a_map, x_map, side), (a_abs, x_abs, w_hist), (a_arg, x_arg, w_hist)):
            a.set_position([x / width, below / height, w / width, side / height])

        if map == "color":
            # as wide as the map
            cax.set_position([x_map / width, (edge + room_bar) / height, side / width, cbar_h / height])

        if path is not None:
            fig.savefig(path, dpi=300, bbox_inches="tight")

        if show:
            plt.show()
        elif path is not None:
            plt.close(fig)

    return fig


def plot_NN_spacings(s_norm, funcs=None, bins=50, range=(0, 3), others=None, label="data", title=None, show=True,
                     cumulative=True, positions=None, colors="mycolor", latex=False, path=None):
    """Plots the distribution of unfolded nearest neighbour spacings of complex eigenvalues: the histogram P(s)
    with the reference distributions, and the cumulative distribution N(s) in log-log scale, where the level
    repulsion is the slope at small s (Poisson ~ s^2, GinUE ~ s^4) and pseudodegeneracies are an excess above
    the references

    Interactive sliding window version (as plot_csr_window_slider for the ratios): with a window dict in place of
    the spacings, i.e. window_csr of the spacings d sqrt(ρ) (normalized_nn_spacings(..., normalize=False)) and their
    eigenvalues, the two panels show the spacings of the window at the slider position, normalized to unit mean
    within the window. Above them are <s²> of the window and its mean NN distance in units of the local mean level
    distance (both tell Poisson from GinUE) against the window center, next to them the eigenvalues of the window
    highlighted in the spectrum. The slider only works in an interactive backend, not in saved figures.

    Histogram-only version, to be compared with the static ratio figures (plot_csr_total, plot_csr_window_slices):
    with cumulative=False only the histogram of s_norm and the reference curves, in the style of the ratio histograms
    (filled with the opacity of the ratio histograms, the references black as their ideal lines); with a window dict and
    positions one such panel per window in a row, the spacings of every window normalized to unit mean within it, the
    panels titled by the window as the rows of plot_csr_window_slices, and a table of the windows is printed. Neither
    has the cumulative distribution, the slider or the spectra of others.

    Args:
        s_norm (float array or dict): unfolded spacings with unit mean (see normalized_nn_spacings), or a window dict
            for the interactive version or the row of windows
        funcs (list, optional): (function, label) of the reference distributions P(s). Defaults to None (GinUE and 2D Poisson)
        bins (int, optional): # of histogram bins. Defaults to 50.
        range (tuple, optional): histogram range. Defaults to (0, 3).
        others (list, optional): (spacings, label) of further spectra drawn as outlines (e.g. simulated GinUE and
            Poisson spectra through the same unfolding), window dicts if s_norm is one: their window is at the same
            rank for slice_by="rank", otherwise at the position scaled by the largest eigenvalue size; not in the
            histogram-only version. Defaults to None
        label (str, optional): legend label of s_norm, used only with others. Defaults to "data"
        title (str, optional): figure title. Defaults to None
        show (bool, optional): Defaults to True
        cumulative (bool, optional): False = the histogram-only version (with spacings, a window dict needs positions).
            Defaults to True
        positions (list, optional): with a window dict, the centers of the windows of the histogram-only row (in the
            units of s_norm["center"], used as they are, each window s_norm["width"] wide). Defaults to None (slider)
        colors (str, optional): colours of the histogram-only version, "mycolor" (the colours defined in thesis.tex) or
            "default" (matplotlib colours), see _ratio_colors. Defaults to "mycolor"
        latex (bool, optional): histogram-only version: all labels in the LaTeX font of the thesis (LATEX_RC, needs LaTeX).
            Defaults to False
        path (str, optional): histogram-only version: the figure is saved there, in the format of its extension.
            Defaults to None

    Returns:
        matplotlib.figure.Figure: the slider is kept as fig.slider, it stops responding once it is garbage collected;
            the histogram-only one is closed if it was only saved (path given and show False)
    """

    windowed = isinstance(s_norm, dict)
    curves = [(s_norm, label if others else None)] + list(others or [])
    scale = [s_norm["key_max"] / w["key_max"] if windowed else 1 for w, _ in curves] # other spectra on the x axis of the data

    if funcs is None:
        funcs = [(p_ginUE, "GinUE"), (poisson2d, "Poisson")]

    if positions is not None or not (cumulative or windowed):

        # the panels: (spacings with unit mean, title)
        if positions is None:
            panels = [(np.asarray(s_norm), None)]
        else:
            xlabel = {"abs": r"$|\lambda|$", "real": r"$|\mathrm{Re}\,\lambda|$", "rank": r"rank of $|\lambda|$"}[s_norm["slice_by"]]
            print(f"\nspacing slices: window width {s_norm['width']:.4g}")
            print(f"{'':<4} {'window ' + s_norm['slice_by']:>24} {'n':>7} {'<s^2>':>8} {'<d sqrt(rho)>':>14}")
            panels = []
            for k, pos in enumerate(positions):
                letter = chr(ord("a") + k)
                interval = f"[{pos - s_norm['width'] / 2:.3g}, {pos + s_norm['width'] / 2:.3g}]"
                lo, hi = _window_range(s_norm, 1, pos)
                d = s_norm["z"][lo:hi]
                s = d / d.mean() if hi > lo else d
                print(f"({letter}) {interval:>24} {len(d):>7} {np.mean(s**2):>8.4f} {np.mean(d):>14.4f}")
                panels.append((s, f"({letter}) {xlabel} $\\in$ {interval}"))

        series = _ratio_colors(colors)[0]
        edges = np.linspace(range[0], range[1], bins + 1)
        x = np.linspace(range[0], range[1], 400)

        with plt.rc_context(LATEX_RC if latex else {}):

            fig, ax = plt.subplots(1, len(panels), figsize=(0.4 + 2.4 * len(panels), 1.9), sharey=True, squeeze=False,
                                   constrained_layout=True)

            for a, (s, name) in zip(ax[0], panels):
                # normalized by all spacings, not only by those inside range
                a.stairs(np.histogram(s, bins=edges)[0] / (max(len(s), 1) * (edges[1] - edges[0])), edges,
                         color=series[0], fill=True, alpha=0.6)
                for (f, ref), ls in zip(funcs, ["--", ":", "-."]):
                    a.plot(x, f(x), color="k", ls=ls, lw=1, alpha=0.6, label=ref)
                a.set_xlim(range)
                a.set_xlabel(r"$s$")
                if name is not None:
                    a.set_title(name, fontsize=8)

            ax[0, 0].set_ylabel(r"$P(s)$")
            ax[0, 0].legend(fontsize=6.5, loc="upper right")
            if title is not None:
                fig.suptitle(title, fontsize=9)

            if path is not None:
                fig.savefig(path, dpi=300, bbox_inches="tight")

            if show:
                plt.show()
            elif path is not None:
                plt.close(fig)

        return fig

    if windowed:
        fig = plt.figure(figsize=(15, 8))
        gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.3])
        ax_top = [fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:])]
        ax_h, ax_c, ax_sp = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in (0, 1, 2)]
    else:
        fig, (ax_h, ax_c) = plt.subplots(1, 2, figsize=(11, 4))

    # the artists are created once, update() below only sets their data (also when the slider moves)
    edges = np.linspace(range[0], range[1], bins + 1)
    hists, lines = [], []
    for i, (_, name) in enumerate(curves):
        style = dict(fill=True, alpha=0.6) if i == 0 else dict(lw=1.5)
        hists.append(ax_h.stairs(np.zeros(bins), edges, color=f"C{i}", label=name, **style))
        lines.append(ax_c.plot([], [], color=f"C{i}", lw=2 if i == 0 else 1.2, label=name)[0])

    # log grid, the cumulative distribution is needed down to the smallest spacings
    x = np.concatenate([[0], np.geomspace(1e-4, max(range[1], 6), 3000)])
    top = 0
    for (f, name), ls in zip(funcs, ["--", ":", "-."]):
        p = f(x)
        top = max(top, p.max())
        ax_h.plot(x, p, color="k", ls=ls, lw=1.2, label=name)
        ax_c.plot(x[1:], np.cumsum((p[1:] + p[:-1]) * np.diff(x) / 2), color="k", ls=ls, lw=1.2, label=name)

    ax_h.set_xlim(range)
    ax_h.set_xlabel("s")
    ax_h.set_ylabel("P(s)")
    ax_h.legend(fontsize=8)

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlabel("s")
    ax_c.set_ylabel("N(s), fraction of spacings below s")
    ax_c.set_title("cumulative distribution, slope at small s = level repulsion", fontsize=9)
    ax_c.grid(True, which="major", alpha=0.3)
    ax_c.legend(fontsize=8)

    if windowed:
        xlabel = {"abs": "|λ|", "real": "|Re λ|", "rank": "rank of |λ|"}[s_norm["slice_by"]]

        # curves over the window position; window_csr gives the mean of d sqrt(ρ), <s²> of the spacing with unit mean
        # in the window from cumulative sums over the same windows
        for i, ((w, name), sc) in enumerate(zip(curves, scale)):
            lo = np.searchsorted(w["key"], w["center"] - w["width"] / 2, side="left")
            hi = np.searchsorted(w["key"], w["center"] + w["width"] / 2, side="right")
            cs = np.concatenate([[0.0], np.cumsum(w["z"]**2)])
            with np.errstate(invalid="ignore", divide="ignore"):
                s2 = (cs[hi] - cs[lo]) / (hi - lo) / w["mean_abs"]**2
            ax_top[0].plot(w["center"] * sc, s2, ".-", ms=2, lw=0.8, color=f"C{i}", label=name)
            ax_top[1].plot(w["center"] * sc, w["mean_abs"], ".-", ms=2, lw=0.8, color=f"C{i}", label=name)

        for a, ylabel, name, ref_idx in [(ax_top[0], "<s²>", "second moment of the spacing with unit mean in the window", 0),
                                         (ax_top[1], "<d sqrt(ρ)>", "mean NN distance in local mean level distances", 1)]:
            a.set_title(name, fontsize=9)
            for (name, ref), ls in zip(SPACING_REF.items(), ["--", ":"]):
                a.axhline(ref[ref_idx], color="gray", ls=ls, lw=1, label=name)
            a.set_xlabel(f"window center {xlabel}")
            a.set_ylabel(ylabel)
            a.legend(fontsize=7)

        # the eigenvalues with a spacing once in gray, those of the window are drawn over them
        ev = s_norm["evals"]
        ax_sp.plot(ev.real, ev.imag, ",", color="lightgray")
        highlight, = ax_sp.plot([], [], ".", ms=2, color="C0")
        ax_sp.set_xlabel("Re(λ)")
        ax_sp.set_ylabel("Im(λ)")
        ax_sp.set_title("eigenvalues of the window (gray: all with a spacing in the statistics)", fontsize=9)

        # fixed axes at every slider position: a bar above is cut off (its height is shown in the title),
        # one spacing out of the fullest window at the bottom of the cumulative distribution
        ax_h.set_ylim(0, 1.25 * top)
        ax_c.set_xlim(1e-3, range[1])
        ax_c.set_ylim(0.5 / max(w["n"].max() for w, _ in curves), 2)

    bands = []

    def update(pos=None):

        # sorted spacings of every curve: all of them, or those of its window around pos with unit mean in the window
        # (the keys are sorted -> one slice per spectrum)
        samples = []
        for (c, _), sc in zip(curves, scale):
            if windowed:
                lo = np.searchsorted(c["key"] * sc, pos - sc * c["width"] / 2, side="left")
                hi = np.searchsorted(c["key"] * sc, pos + sc * c["width"] / 2, side="right")
                c = c["z"][lo:hi] / c["z"][lo:hi].mean() if hi > lo else c["z"][:0]
            samples.append(np.sort(np.asarray(c)))

        # normalized by all spacings, not only by those inside range
        top_bar = 0
        for s_i, h, line in zip(samples, hists, lines):
            p = np.histogram(s_i, bins=edges)[0] / (max(len(s_i), 1) * (edges[1] - edges[0]))
            h.set_data(p)
            line.set_data(s_i, np.arange(1, len(s_i) + 1) / max(len(s_i), 1))
            top_bar = max(top_bar, p.max())

        s = samples[0]
        info = f"n = {len(s)}, <s²> = {np.mean(s**2):.3f}" if len(s) else "no spacings"

        if not windowed:
            ax_h.set_title(f"unfolded NN spacings: {info}", fontsize=9)
            return top_bar

        ax_h.set_title("unfolded NN spacings of the window" +
                       (f", highest bar {top_bar:.2g} (cut off)" if top_bar > ax_h.get_ylim()[1] else ""), fontsize=9)

        lo = np.searchsorted(s_norm["key"], pos - s_norm["width"] / 2, side="left")
        hi = np.searchsorted(s_norm["key"], pos + s_norm["width"] / 2, side="right")
        highlight.set_data(ev.real[lo:hi], ev.imag[lo:hi])

        for b in bands:
            b.remove()
        bands[:] = [a.axvspan(pos - s_norm["width"] / 2, pos + s_norm["width"] / 2, color="gray", alpha=0.3)
                    for a in ax_top]

        info = f"window {xlabel} in [{pos - s_norm['width'] / 2:.3g}, {pos + s_norm['width'] / 2:.3g}]:  {info}"
        if hi > lo:
            info += f",  <d sqrt(ρ)> = {s_norm['z'][lo:hi].mean():.3f}"
        fig.suptitle(info if title is None else f"{title}\n{info}", fontsize=9)

        fig.canvas.draw_idle()

    if windowed:
        # space for the title on top and the slider at the bottom
        plt.tight_layout(rect=(0, 0.05, 1, 0.94))

        # starts at the first window center, snaps to the window grid
        slider = Slider(fig.add_axes([0.1, 0.015, 0.8, 0.025]), "window center", s_norm["center"][0], s_norm["key"][-1],
                        valinit=np.median(s_norm["key"]), valstep=s_norm["step"])
        slider.on_changed(update)
        update(slider.val)
        fig.slider = slider

    else:
        top = max(top, update())
        ax_h.set_ylim(0, 1.08 * top)

        # from the smallest spacing (not below 1e-3) and one spacing out of all
        ax_c.set_xlim(max(min(np.min(c) for c, _ in curves), 1e-3) * 0.8, range[1])
        ax_c.set_ylim(0.5 / max(len(c) for c, _ in curves), 2)

        if title is not None:
            fig.suptitle(title, fontsize=9)

        plt.tight_layout()

    if show:
        plt.show()

    return fig


def plot_spectrum(evals):
    """Plots eigenvalues in the complex plane

    Args:
        evals (complex float array): eigenvalues
    """

    evals = np.asarray(evals)

    plt.figure(figsize=(7,5))

    plt.scatter(evals.real, evals.imag, s=4, alpha=0.7)

    plt.axhline(0, color='black', alpha=0.5, linewidth=0.8)
    plt.axvline(0, color='black', alpha=0.5, linewidth=0.8)
    plt.grid(True, alpha=0.3)
    plt.xlabel("Re(λ)")
    plt.ylabel("Im(λ)")
    plt.title("Spectrum in the complex plane")
    
    plt.tight_layout()
    plt.show()


def kde_grid(z, grid_lim=1.2, n_grid=300, bw=0.15):
    """Fast (binned) gaussian KDE of complex points on a square grid

    Equivalent to gaussian_kde(..., bw_method=bw) evaluated on the grid, but instead of summing the kernels of all points at every grid point, the points are binned into a 2D histogram on the grid which is then smoothed by a gaussian filter of the same width

    Args:
        z (complex np.ndarray): points in the complex plane
        grid_lim (float, optional): grid spans [-grid_lim, grid_lim] in both directions. Defaults to 1.2.
        n_grid (int, optional): # of grid points along each axis. Defaults to 300.
        bw (float, optional): bandwidth factor as in gaussian_kde bw_method. Defaults to 0.15.

    Returns:
        tuple: xi, yi grid coordinates and zi density (as from np.mgrid)
    """

    centers = np.linspace(-grid_lim, grid_lim, n_grid)
    dx = centers[1] - centers[0]
    edges = np.append(centers - dx/2, centers[-1] + dx/2)

    hist, _, _ = np.histogram2d(z.real, z.imag, bins=[edges, edges])
    sigma = bw * np.array([z.real.std(ddof=1), z.imag.std(ddof=1)]) / dx
    zi = ndimage.gaussian_filter(hist, sigma, mode="constant") / (len(z) * dx**2)

    xi, yi = np.meshgrid(centers, centers, indexing="ij")

    return xi, yi, zi