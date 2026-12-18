import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from plot import kde_grid, MYCMAP, MYCOLORS, LATEX_RC, _ratio_row, _ratio_colors, _density_colorbar
from scipy.spatial import cKDTree
from qm_statistics import complex_spacing_ratios, remove_near_duplicates, p_ginUE


################## FIGURES ##################
# every figure has its own switch

show_spacing_distributions = False # P(s) of GOE, GUE, GSE and Poisson
show_complex_ratios = False        # complex spacing ratios of ideal Poisson and GinUE spectra, LaTeX fonts (needs LaTeX)
show_complex_ratios_hists = True  # the same in two rows (Poisson, GinUE) with their |z| and arg(z) histograms, in the style
                                   # of the ratio figures of analyze_evals.py, LaTeX fonts (needs LaTeX)
show_universality_classes = False  # NN spacing histograms of the classes A, AI† and AII†, LaTeX fonts (needs LaTeX)
show_ginibre_classes = False      # the same for the non-Hermitian Dyson classes A, AI and AII (GinUE, GinOE, GinSE)
show_hermitian_classes = False     # the same for the Hermitian Dyson classes A, AI and AII (GUE, GOE, GSE), Wigner surmise
colors = "mycolor" # colours of the LaTeX figures above: "default" or "mycolor" (as in thesis.tex)

############################################


def spacing_distributions_2D():

    s = np.linspace(0, 5, 500)

    P_orth = (np.pi / 2) * s * np.exp(-np.pi * s**2 / 4)

    P_unit = (32 / np.pi**2) * s**2 * np.exp(-4 * s**2 / np.pi)

    P_symp = (2**18 / (3**6 * np.pi**3)) * s**4 * np.exp(-64 * s**2 / (9 * np.pi))

    P_pois = np.exp(-s)

    # Plot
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
    """Plots the density of the complex spacing ratios in the complex plane for ideal (large N) Poisson and GinUE
    spectra side by side, on the same color scale, with all labels in the LaTeX font of the thesis

    Both spectra fill the unit disk with a uniform density: GinUE are the eigenvalues of random matrices with i.i.d.
    complex gaussian entries, Poisson are uncorrelated points drawn uniformly in the disk. The ratios are computed in
    the whole spectrum, but only those of the eigenvalues in the bulk |λ| < bulk are kept, so that the edge, where
    the neighbours are missing on one side (peak inversion), is left out.

    Args:
        size (int, optional): size of one GinUE matrix = # of Poisson points of one realization. Defaults to 1000
        n_matrices (int, optional): # of realizations pooled together. Defaults to 40
        bulk (float, optional): only the ratios of the eigenvalues with |λ| < bulk are used. Defaults to 0.8
        seed (int, optional): seed of the random generator. Defaults to 1
        colors (str, optional): "default" (matplotlib colours) or "mycolor" (the colours defined in thesis.tex).
            Defaults to "default"
        path (str, optional): the figure is saved there (png, 300 dpi) instead of shown. Defaults to None
        hists (bool, optional): Poisson and GinUE in two rows, the map with the |z| and arg(z) histograms next to it, in
            the style of the ratio figures of analyze_evals.py (plot_csr_window_slices): the density relative to Poisson
            with one colorbar, the histograms filled in the colors of the references there (Poisson yellow, GinUE purple
            with "mycolor"); the figure is saved in the format of the extension of path. Defaults to False
    """

    if colors == "default":
        cmap = "coolwarm"
    elif colors == "mycolor":
        cmap = MYCMAP
    else:
        raise ValueError(f"colors must be 'default' or 'mycolor', got {colors!r}")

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
    """Plots the histograms of the nearest-neighbour spacings of random matrices of three symmetry classes, all labels
    in the LaTeX font of the thesis: the three universality classes of non-Hermitian matrices A, AI† and AII†
    (classes="universality") or the three Dyson classes A, AI and AII of non-Hermitian matrices, i.e. GinUE, GinOE
    and GinSE (classes="ginibre"), both with the GinUE spacing distribution over them, or of Hermitian matrices,
    i.e. GUE, GOE and GSE (classes="hermitian"), with the Wigner surmise of the class over them

    The matrices have Gaussian elements under the constraint of the class (see the table of symmetry classes in the
    thesis): A has none (GinUE), AI† is complex symmetric, X = X^T, and AII† has X = Σ^y X^T Σ^y with Σ^y the Pauli
    matrix on every pair of rows. The spectrum of AII† is doubly degenerate (X is a product of two antisymmetric
    matrices), so one eigenvalue of every pair is removed and a matrix of twice the size is diagonalized.
    AI is a real matrix, X = X^*, and AII has X = Σ^y X^* Σ^y (a 2 x size matrix again). Their spectra are symmetric
    under complex conjugation, so only the upper half plane is used, without a strip along the real axis.
    The Hermitian classes are the same matrices made Hermitian: GUE X = X^†, GOE real symmetric and GSE X = X^†
    with X = Σ^y X^* Σ^y, whose levels are doubly degenerate (Kramers), so one of every pair is removed.

    The density of a non-Hermitian spectrum is uniform in a disk, so the spacings need no unfolding: they are the
    nearest-neighbour distances of the eigenvalues in the bulk |λ| < bulk x the largest |λ| (the edge is left out),
    divided by their mean, and the spacings of all matrices are pooled. The Hermitian levels are unfolded by the
    semicircle law (with the radius from the second moment) and the spacings are taken in the bulk |λ| < bulk x radius.
    The peak of AI† is lower and the peak of AII† is higher than the one of GinUE, while the Ginibre A, AI and AII
    all follow it.

    Args:
        size (int, optional): # of (distinct) eigenvalues of one matrix; an AII†, AII or GSE matrix is 2 x size big. Defaults to 500
        n_matrices (int, optional): # of matrices of every class pooled together. Defaults to 40
        bulk (float, optional): only the eigenvalues with |λ| < bulk x the largest |λ| (the radius) are used. Defaults to 0.8
        bins (int, optional): # of histogram bins between 0 and 2.5 (3 for "hermitian"). Defaults to 50
        seed (int, optional): seed of the random generator. Defaults to 1
        colors (str, optional): "default" (matplotlib colours) or "mycolor" (the colours defined in thesis.tex,
            blue histograms, red curve). Defaults to "default"
        path (str, optional): the figure is saved there (png, 300 dpi) instead of shown. Defaults to None
        classes (str, optional): "universality" (A, AI†, AII†), "ginibre" (A, AI, AII of non-Hermitian matrices)
            or "hermitian" (A, AI, AII of Hermitian matrices). Defaults to "universality"
    """

    if colors == "default":
        c_hist, c_curve = "C0", "C1"
    elif colors == "mycolor":
        c_hist, c_curve = MYCOLORS["blue"], MYCOLORS["red"]
    else:
        raise ValueError(f"colors must be 'default' or 'mycolor', got {colors!r}")

    if classes == "universality":
        names, conjugation = [r"A", r"AI$^\dagger$", r"AII$^\dagger$"], [False, False, False]
    elif classes == "ginibre":
        names, conjugation = [r"A", r"AI", r"AII"], [False, True, True]
    elif classes == "hermitian":
        names, conjugation = [r"A", r"AI", r"AII"], [False, False, False]
    else:
        raise ValueError(f"classes must be 'universality', 'ginibre' or 'hermitian', got {classes!r}")

    rng = np.random.default_rng(seed)
    sigma_y = np.kron(np.eye(size), np.array([[0, -1j], [1j, 0]]))
    spacings = {name: [] for name in names}

    for _ in range(n_matrices):

        G = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) / np.sqrt(2)
        H = (rng.normal(size=(2 * size, 2 * size)) + 1j * rng.normal(size=(2 * size, 2 * size))) / np.sqrt(2)

        # X -> (X + Σ^y X^T Σ^y) / √2 is a projection onto AII†, X -> (X + X^T) / √2 onto AI†,
        # X -> (X + Σ^y X^* Σ^y) / √2 onto AII, AI is real; the same matrices made Hermitian, X -> (X + X^†) / √2,
        # are GUE, GOE (X real) and GSE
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

                # real levels in ascending order (the degenerate pairs of GSE removed), unfolded by the semicircle law:
                # u = N x (the fraction of levels below the level) has a mean spacing 1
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
                    # the lower half plane repeats the upper one; the real eigenvalues follow their own statistics and
                    # the nearest neighbour of an eigenvalue close to the axis is its mirror image -> a strip of two
                    # mean level distances (the density is # of eigenvalues / π radius^2) is left out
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
            # one filled outline instead of separate bars (their anti-aliased edges leave thin gaps), with a solid border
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
