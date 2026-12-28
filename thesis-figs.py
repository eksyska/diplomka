import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from plot import kde_grid, MYCMAP, MYCOLORS, LATEX_RC, _ratio_row, _ratio_colors, _density_colorbar
from scipy.spatial import cKDTree
from qm_statistics import complex_spacing_ratios, remove_near_duplicates, p_ginUE


################## FIGURES ##################
# every figure has its own switch

show_spacing_distributions = False # P(s) of GOE, GUE, GSE and Poisson
show_complex_ratios = False        # complex spacing ratios of ideal Poisson and GinUE spectra (needs LaTeX)
show_complex_ratios_hists = True  # the same in two rows with the |z| and arg(z) histograms (needs LaTeX)
show_universality_classes = False  # NN spacing histograms of the classes A, AI† and AII† (needs LaTeX)
show_ginibre_classes = False      # the same for the non-Hermitian Dyson classes A, AI and AII (GinUE, GinOE, GinSE)
show_hermitian_classes = False     # the same for the Hermitian Dyson classes A, AI and AII (GUE, GOE, GSE), Wigner surmise
colors = "mycolor" # "default" or "mycolor" (as in thesis.tex)

############################################


def spacing_distributions_2D():

    s = np.linspace(0, 5, 500)

    P_orth = (np.pi / 2) * s * np.exp(-np.pi * s**2 / 4)

    P_unit = (32 / np.pi**2) * s**2 * np.exp(-4 * s**2 / np.pi)

    P_symp = (2**18 / (3**6 * np.pi**3)) * s**4 * np.exp(-64 * s**2 / (9 * np.pi))

    P_pois = np.exp(-s)

    plt.figure(figsize=(6, 4))
    plt.plot(s, P_orth, label="GOE", lw=2)
    plt.plot(s, P_unit, label="GUE", lw=2)
    plt.plot(s, P_symp, label="GSE", lw=2)
    plt.plot(s, P_pois, '--', label="Poisson", lw=2, color="black")

    plt.xlabel(r"$s$")
    plt.ylabel(r"$P(s)$")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()


def complex_ratios_ideal(size=1000, n_matrices=40, bulk=0.8, seed=1, colors="default", path=None, hists=False):
    """Density of the complex spacing ratios of ideal Poisson and GinUE spectra side by side, LaTeX font

    Both fill the unit disk uniformly; only the ratios of the eigenvalues with |λ| < bulk are kept.

    Args:
        size (int, optional): size of one GinUE matrix = # of Poisson points of one realization. Defaults to 1000
        n_matrices (int, optional): # of realizations pooled together. Defaults to 40
        bulk (float, optional): only the ratios of the eigenvalues with |λ| < bulk are used. Defaults to 0.8
        seed (int, optional): seed of the random generator. Defaults to 1
        colors (str, optional): "default" or "mycolor" (as in thesis.tex). Defaults to "default"
        path (str, optional): the figure is saved there (300 dpi) instead of shown. Defaults to None
        hists (bool, optional): two rows with the |z| and arg(z) histograms, as plot_csr_window_slices. Defaults to False
    """

    if colors == "default":
        cmap = "coolwarm"
    else:
        cmap = MYCMAP

    rng = np.random.default_rng(seed)
    poisson, ginue = [], []

    for _ in range(n_matrices):

        H = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) / np.sqrt(2 * size)
        points = np.sqrt(rng.uniform(size=size)) * np.exp(2j * np.pi * rng.uniform(size=size))

        for evals, ratios in [(points, poisson), (np.linalg.eigvals(H), ginue)]:
            z, centers = complex_spacing_ratios(evals, return_centers=True)
            ratios.append(z[np.abs(centers) < bulk])

    if hists:

        series, _, base, tail = _ratio_colors(colors) # series: data, GinUE, Poisson

        with plt.rc_context(LATEX_RC):

            # as the rows of plot_csr_window_slices, the last row holds the colorbar of the maps
            fig = plt.figure(figsize=(7, 4.1), constrained_layout=True)
            grid = fig.add_gridspec(3, 3, width_ratios=[1, 1.2, 1.2], height_ratios=[1, 1, 0.07])

            # the axes of the histograms are shared along the columns, the x axes are labelled only in the last row
            ax_abs0 = ax_arg0 = None
            for k, (name, ratios, color) in enumerate([("Poisson", poisson, series[2]), ("GinUE", ginue, series[1])]):
                _, a_abs, a_arg, image = _ratio_row(fig, [grid[k, c] for c in range(3)], [np.concatenate(ratios)], [color],
                                                    base, tail, title=f"({chr(ord('a') + k)}) {name}",
                                                    share=(ax_abs0, ax_arg0), xaxis=k == 1)
                if k == 0:
                    ax_abs0, ax_arg0 = a_abs, a_arg

            _density_colorbar(fig, image, cax=fig.add_subplot(grid[2, 0]), orientation="horizontal") # the same scale in both maps

            if path is None:
                plt.show()
            else:
                fig.savefig(path, dpi=300, bbox_inches="tight")
                plt.close(fig)

        return

    maps = [kde_grid(np.concatenate(ratios)) for ratios in (poisson, ginue)]
    vmax = max(zi.max() for _, _, zi in maps) # the same scale in both panels

    with plt.rc_context(LATEX_RC):

        fig, ax = plt.subplots(1, 2, figsize=(5.6, 3), sharey=True)

        for a, (xi, yi, zi), name in zip(ax, maps, ["Poisson", "GinUE"]):
            a.pcolormesh(xi, yi, zi, cmap=cmap, shading="gouraud", vmin=0, vmax=vmax)
            a.text(0.95, 0.04, r"\textbf{" + name + "}", transform=a.transAxes, ha="right", va="bottom", color="white")
            a.set_xlim(-1.2, 1.2) # the extent of kde_grid
            a.set_ylim(-1.2, 1.2)
            a.set_aspect("equal")
            a.set_xticks([-1, -0.5, 0, 0.5, 1])
            a.set_xlabel(r"$\mathrm{Re}\,z$")

        ax[0].set_ylabel(r"$\mathrm{Im}\,z$")

        plt.tight_layout()

        if path is None:
            plt.show()
        else:
            fig.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)


def universality_classes_spacings(size=500, n_matrices=40, bulk=0.8, bins=50, seed=1, colors="default", path=None,
                                  classes="universality"):
    """Histograms of the NN spacings of random matrices of three symmetry classes, LaTeX font

    Non-Hermitian classes with P_GinUE over them, Hermitian ones with the Wigner surmise. Only the bulk
    |λ| < bulk x radius is used (conjugation-symmetric spectra: upper half-plane without a strip along the real axis).

    Args:
        size (int, optional): # of (distinct) eigenvalues of one matrix; an AII†, AII or GSE matrix is 2 x size big. Defaults to 500
        n_matrices (int, optional): # of matrices of every class pooled together. Defaults to 40
        bulk (float, optional): only the eigenvalues with |λ| < bulk x the largest |λ| (the radius) are used. Defaults to 0.8
        bins (int, optional): # of histogram bins between 0 and 2.5 (3 for "hermitian"). Defaults to 50
        seed (int, optional): seed of the random generator. Defaults to 1
        colors (str, optional): "default" or "mycolor" (as in thesis.tex). Defaults to "default"
        path (str, optional): the figure is saved there (300 dpi) instead of shown. Defaults to None
        classes (str, optional): "universality" (A, AI†, AII†), "ginibre" (GinUE, GinOE, GinSE) or "hermitian"
            (GUE, GOE, GSE). Defaults to "universality"
    """

    if colors == "default":
        c_hist, c_curve = "C0", "C1"
    else:
        c_hist, c_curve = MYCOLORS["blue"], MYCOLORS["red"]

    if classes == "universality":
        names, conjugation = [r"A", r"AI$^\dagger$", r"AII$^\dagger$"], [False, False, False]
    elif classes == "ginibre":
        names, conjugation = [r"A", r"AI", r"AII"], [False, True, True]
    else:
        names, conjugation = [r"A", r"AI", r"AII"], [False, False, False]

    rng = np.random.default_rng(seed)
    sigma_y = np.kron(np.eye(size), np.array([[0, -1j], [1j, 0]]))
    spacings = {name: [] for name in names}

    for _ in range(n_matrices):

        G = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) / np.sqrt(2)
        H = (rng.normal(size=(2 * size, 2 * size)) + 1j * rng.normal(size=(2 * size, 2 * size))) / np.sqrt(2)

        # projections onto AI†: (X + X^T) / √2, AII†: (X + Σ^y X^T Σ^y) / √2, AII: (X + Σ^y X^* Σ^y) / √2, AI is real;
        # GUE, GOE, GSE: the same made Hermitian, (X + X^†) / √2
        if classes == "universality":
            matrices = [G, (G + G.T) / np.sqrt(2), (H + sigma_y @ H.T @ sigma_y) / np.sqrt(2)]
        elif classes == "ginibre":
            matrices = [G, rng.normal(size=(size, size)), (H + sigma_y @ H.conj() @ sigma_y) / np.sqrt(2)]
        else:
            R = rng.normal(size=(size, size))
            M = (H + H.conj().T) / np.sqrt(2)
            matrices = [(G + G.conj().T) / np.sqrt(2), (R + R.T) / np.sqrt(2), (M + sigma_y @ M.conj() @ sigma_y) / np.sqrt(2)]

        for name, X, conj in zip(names, matrices, conjugation):

            if classes == "hermitian":

                # GSE pairs removed, unfolded by the semicircle law (u = N x fraction of levels below, mean spacing 1)
                evals = remove_near_duplicates(np.linalg.eigvalsh(X))[0].real
                radius = 2 * np.sqrt(np.mean(evals**2))
                x = np.clip(evals, -radius, radius)
                u = len(evals) * (0.5 + x * np.sqrt(radius**2 - x**2) / (np.pi * radius**2) + np.arcsin(x / radius) / np.pi)
                d = np.diff(u)[np.abs(evals[:-1]) < bulk * radius]

            else:

                evals, _ = remove_near_duplicates(np.linalg.eigvals(X)) # the degenerate pairs of AII†, nothing in the others
                points = np.column_stack([evals.real, evals.imag])
                d = cKDTree(points).query(points, k=2)[0][:, 1] # k=1 is the point itself
                radius = np.abs(evals).max()
                keep = np.abs(evals) < bulk * radius

                if conj:
                    # upper half-plane without a strip of two mean level distances along the real axis
                    keep &= evals.imag > 2 * np.sqrt(np.pi * radius**2 / len(evals))

                d = d[keep]

            spacings[name].append(d / d.mean())

    s_max = 3 if classes == "hermitian" else 2.5
    edges = np.linspace(0, s_max, bins + 1)
    s = np.linspace(0, s_max, 300)

    if classes == "hermitian":
        # Wigner surmise of A (GUE), AI (GOE) and AII (GSE)
        curves = [32 / np.pi**2 * s**2 * np.exp(-4 * s**2 / np.pi),
                  np.pi / 2 * s * np.exp(-np.pi * s**2 / 4),
                  2**18 / (3**6 * np.pi**3) * s**4 * np.exp(-64 * s**2 / (9 * np.pi))]
        curve_label = "Wigner surmise"
    else:
        curves, curve_label = [p_ginUE(s)] * 3, r"$P_\mathrm{GinUE}$"

    with plt.rc_context(LATEX_RC):

        fig, ax = plt.subplots(1, 3, figsize=(7, 2.6), sharey=True)

        for a, (name, ss), p in zip(ax, spacings.items(), curves):
            # one filled outline, separate bars leave thin gaps
            a.hist(np.concatenate(ss), bins=edges, density=True, histtype="stepfilled",
                   facecolor=to_rgba(c_hist, 0.7), edgecolor="none", linewidth=1)
            a.plot(s, p, color=c_curve, lw=1.5, label=curve_label)
            a.text(0.05, 0.95, name, transform=a.transAxes, ha="left", va="top", fontsize=12)
            a.set_xlim(0, s_max)
            a.set_ylim(0, 1.6)
            a.set_xlabel(r"$s$")

        ax[0].set_ylabel(r"$P(s)$")
        ax[1].legend(frameon=False, loc="upper right") # the middle panel has free space there in every mode

        plt.tight_layout()

        if path is None:
            plt.show()
        else:
            fig.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)


if show_spacing_distributions:
    spacing_distributions_2D()

if show_complex_ratios:
    complex_ratios_ideal(colors=colors)

if show_complex_ratios_hists:
    complex_ratios_ideal(colors=colors, hists=True)

if show_universality_classes:
    universality_classes_spacings(colors=colors)

if show_ginibre_classes:
    universality_classes_spacings(colors=colors, classes="ginibre")

if show_hermitian_classes:
    universality_classes_spacings(colors=colors, classes="hermitian")
