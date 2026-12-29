import numpy as np
import matplotlib.pyplot as plt
from qm_statistics import *
from scipy import ndimage
from matplotlib.widgets import Slider
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.transforms import Bbox



MYCOLORS = {"red": "#DD214A", "yellow": "#BEA200", "blue": "#1292AF", "purple": "#A712AF"} # as in thesis.tex
MYCMAP = LinearSegmentedColormap.from_list("mycolor", [MYCOLORS["blue"], "#f2f2f2", MYCOLORS["red"]]) # density maps

# LaTeX fonts of the thesis (lmodern); used in rc_context so that the other figures stay as they are
LATEX_RC = {"text.usetex": True, "font.family": "serif", "font.size": 10,
            "text.latex.preamble": r"\usepackage{lmodern}\usepackage[T1]{fontenc}"}


def plot_complex_ratios(z, show=True, real=False, map="color", title=None, colors="default"):
    """Complex spacing ratios in the complex plane with the |z| and arg(z) histograms

    Args:
        z (complex float array): complex spacing ratios
        title (str, optional): figure title. Defaults to None (no title)
        colors (str, optional): "default" or "mycolor" (as in thesis.tex). Defaults to "default".
    """

    if colors == "default":
        cmap, c_abs, c_arg = "coolwarm", "C1", "C2"
    else:
        cmap = MYCMAP
        c_abs, c_arg = MYCOLORS["blue"], MYCOLORS["red"]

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


def _ratio_colors(colors):
    """Colors of the ratio figures (slider and slices): the series (data, GinUE, Poisson, ...), the marked eigenvalues,
    the base colormap of the density map and the colors it continues with above 2x Poisson"""

    if colors == "default":
        return [f"C{i}" for i in range(10)], "red", plt.cm.coolwarm, ["darkorange", "gold"]
    else:
        return [MYCOLORS["blue"], MYCOLORS["purple"], MYCOLORS["yellow"]], MYCOLORS["red"], MYCMAP, [MYCOLORS["yellow"]]


# Density map of the complex ratios relative to Poisson (1/π on the unit disk), one color scale everywhere: linear from
# 0 (blue) to 1 (white) to _DENSITY_MAX (red), above that in log scale on to yellow (up to 4 x _DENSITY_MAX)
_DENSITY_MAX = 1.75 # the maximum density of ideal GinUE ratios (1.745), as the vmax of complex_ratios_ideal


def _density_coord(x):
    """Color coordinate of a density x relative to Poisson: 0 - 1 -> 0 - 1, 1 - _DENSITY_MAX -> 1 - 2, log above (3 at 4 x)"""

    x = np.asarray(x, dtype=float)

    return np.where(x <= 1, x, np.where(x <= _DENSITY_MAX, 1 + (x - 1) / (_DENSITY_MAX - 1),
                                        2 + np.log2(np.maximum(x, _DENSITY_MAX) / _DENSITY_MAX) / 2))


def _density_image(ax, base, tail, lim=1.2, n_grid=300):
    """Image of the density map of the complex ratios in ax, without data (set them with set_data(_density_color(z)))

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
                     rasterized=True) # resampled at the dpi of savefig in a pdf


def _density_color(z, lim=1.2, n_grid=300):
    """Density of the complex ratios z on the color coordinate of _density_image"""

    _, _, zi = kde_grid(z, lim, n_grid)

    return _density_coord(np.pi * zi).T # relative to Poisson; kde_grid is indexed (x, y), imshow (row = y, column = x)


def _density_colorbar(fig, image, **kwargs):
    """Colorbar of _density_image (ticks 0, 0.5, 1, 2, 4 x Poisson); kwargs go to fig.colorbar (ax or cax, orientation, ...)"""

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
    """Interactive sliding window: the window curves on top; below, for the window at the slider, the ratios,
    the |z| and arg(z) histograms and the window in the spectrum (needs an interactive backend)

    With window["mark"] the eigenvalues with |z| < mark are drawn in red, with their fraction per window on top.

    Args:
        window (dict): window dict of the data (window_csr), None = only the curves of others
        others (list, optional): (window dict, label) of further spectra, drawn at the same position (the same rank,
            or scaled by the largest size). Defaults to None
        title (str, optional): figure title. Defaults to None
        bins (int, optional): # of histogram bins. Defaults to 40
        map (str, optional): "color" (density relative to Poisson) or "scatter". Defaults to "color"
        hist_lim (tuple, optional): fixed upper y limits of the |z| and arg(z) histograms. Defaults to (3.5, 0.35)
        show (bool, optional): Defaults to True
        colors (str, optional): "default" or "mycolor" (as in thesis.tex). Defaults to "default"

    Returns:
        matplotlib.figure.Figure: keeps the slider as fig.slider (it stops working once garbage collected)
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

    # starts at the first window center (the smallest size), snaps to the window grid
    slider = Slider(fig.add_axes([0.1, 0.015, 0.8, 0.025]), "window center", window["center"][0], window["key"][-1],
                    valinit=np.median(window["key"]), valstep=window["step"])
    slider.on_changed(update)
    update(slider.val)
    fig.slider = slider

    if show:
        plt.show()

    return fig


def _ratio_row(fig, specs, sel, series, base, tail, bins=40, hist_lim=(3.5, 0.35), title=None, share=(None, None),
               xaxis=True, map="color", ideal=None):
    """One row of the static ratio figures: the map of the ratios and the P(|z|) and P(arg z) histograms

    Args:
        fig (matplotlib.figure.Figure): figure to draw into
        specs (list): the three subplot specs (gridspec cells) of the map and the two histograms
        sel (list): complex ratios of the data followed by those of the other spectra
        series (list): colors of the spectra in sel
        base, tail: colors of the density map, see _ratio_colors
        bins (int, optional): # of histogram bins. Defaults to 40
        hist_lim (tuple, optional): upper y limits of the histograms (a cut bar gets its height written above).
            Defaults to (3.5, 0.35)
        title (str, optional): title of the map. Defaults to None
        share (tuple, optional): (P(|z|), P(arg z)) axes of another row to share. Defaults to (None, None)
        xaxis (bool, optional): label the x axes (else no tick labels). Defaults to True
        map (str, optional): "color" (density relative to Poisson) or "scatter". Defaults to "color"
        ideal (list, optional): lines (label, linestyle, r, P(r), theta, P(theta)) over the histograms. Defaults to None

    Returns:
        (Axes, Axes, Axes, AxesImage): the map, P(|z|), P(arg z) and the image of the map (None for "scatter")
    """

    lim = 1.2 # extent of the map, as in kde_grid
    edges_abs, edges_arg = np.linspace(0, 1, bins + 1), np.linspace(-np.pi, np.pi, bins + 1)

    # complex plane
    a = fig.add_subplot(specs[0])
    if map == "color":
        im = _density_image(a, base, tail, lim)
        im.set_data(_density_color(sel[0], lim))
    else:
        im = None # no color scale, no colorbar
        # alpha falls as 1 / # of points, so the darkness shows the density whatever the number of points
        a.plot(sel[0].real, sel[0].imag, ".", ms=1, alpha=min(0.5, 4000 / max(len(sel[0]), 1)), color=series[0],
               rasterized=True) # a pdf would otherwise hold every point as an object
    if map == "scatter":
        # the unit circle (the density map shows the edge by itself)
        a.add_artist(plt.Circle((0, 0), 1, color="gray", fill=False, linestyle="--", zorder=3))
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.set_xticks([-1, 0, 1])
    a.set_yticks([-1, 0, 1])
    # the label is centred at the tick 0, so it can move in past the widest tick label "-1"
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
                ax_h.stairs(p, edges, color=series[j], **(dict(fill=True, alpha=0.6) if j == 0 else dict(lw=1.2)))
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
    """Static version of plot_csr_window_slider for the thesis: the window curves with a line at every position,
    one row per position (ratios, |z| and arg(z) histograms) and the spectrum with the slices highlighted

    The maps share one color scale and the histograms their axes. A table of the slices is printed.

    Args:
        window (dict): window dict of the data (window_csr), None = only the curves of others
        positions (list): window centers of the slices in the units of window["center"], moved to the nearest
            center; positions outside the spectrum or with fewer than min_count ratios are skipped with a warning
        others (list, optional): (window dict, label) of further spectra, as in the slider. Defaults to None
        bins (int, optional): # of histogram bins. Defaults to 40
        hist_lim (tuple, optional): upper y limits of the histograms (a cut bar gets its height written above).
            Defaults to (3.5, 0.35)
        colors (str, optional): "default" or "mycolor" (as in thesis.tex). Defaults to "default"
        map (str, optional): "color" (density relative to Poisson) or "scatter". Defaults to "color"
        ideal (list, optional): black lines over the histograms, as in plot_csr_total (no legend). Defaults to None
        latex (bool, optional): LaTeX font of the thesis (LATEX_RC, needs LaTeX). Defaults to False
        path (str, optional): file to save to, format by its extension. Defaults to None
        show (bool, optional): Defaults to True
        legend_loc (str, optional): matplotlib loc of the legend in the <r> panel ("best" without window).
            Defaults to "lower left"

    Returns:
        matplotlib.figure.Figure: closed if it was only saved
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

    n_row = len(idx)
    letters = [chr(ord("a") + k) for k in range(n_row)]

    if not top_only:
        print(f"\nratio slices: window width {window['width']:.4g}")
        print(f"{'':<4} {'position':>10} {'window ' + window['slice_by']:>24} {'n':>7} {'<r>':>8} {'-<cos th>':>10}")

    with plt.rc_context(LATEX_RC if latex else {}):

        # panels of the same size for any # of slices (top_h, row_h in inches), the figure grows by a row per slice;
        # below the rows the colorbar and the spectrum (h_sp rows); h_top, h_bottom are guesses, corrected after drawing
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
            # the spectrum under the right curve, as wide as it (narrowed at drawing)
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
            # drawn twice: each part grows by what its panels lack of top_h / row_h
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
    """Complex spacing ratios of the whole spectrum for the thesis, as one row of plot_csr_window_slices

    Args:
        z (complex np.ndarray): complex spacing ratios of the data
        others (list, optional): (ratios, label) of further spectra, outlines over the histograms. Defaults to None
        bins (int, optional): # of histogram bins. Defaults to 40
        hist_lim (tuple, optional): upper y limits of the histograms (a cut bar gets its height written above).
            Defaults to (3.5, 0.35)
        colors (str, optional): "default" or "mycolor" (as in thesis.tex). Defaults to "default"
        map (str, optional): "color" (density relative to Poisson) or "scatter". Defaults to "color"
        ideal (list, optional): black lines (label, linestyle, r, P(r), theta, P(theta)) over the histograms, in the
            legend. Defaults to None
        latex (bool, optional): LaTeX font of the thesis (LATEX_RC, needs LaTeX). Defaults to False
        path (str, optional): file to save to, format by its extension. Defaults to None
        show (bool, optional): Defaults to True

    Returns:
        matplotlib.figure.Figure: closed if it was only saved
    """

    series, _, base, tail = _ratio_colors(colors)

    sel = [z] + [z_i for z_i, _ in others or []]

    with plt.rc_context(LATEX_RC if latex else {}):

        # layout in inches, not constrained_layout (the square map would float in a taller cell): the figure width and
        # the whitespace are fixed, the histogram widths and the figure height follow
        width, side, gap, gap_cbar = 8.6, 1.8, 0.25, 0.1 # figure width, side of the map, whitespace between panels and to the colorbar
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

        # the y labels take different room, measured so that the whitespace between the panels is the same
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

    Same as gaussian_kde(..., bw_method=bw) on the grid, by a gaussian filter of a 2D histogram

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