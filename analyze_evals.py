import os
import re
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter1d
from qm_statistics import *
from plot import *
from outputs import *
from config import CONFIGS


"""
Complex spacing ratios of the eigenvalues stored by test.py (data/evals/*.npz), pooled and in a sliding window.
compare_refs adds simulated GinUE and Poisson spectra.
Settings: DATA, FIGURES (a switch per figure), PARAMETERS.
"""

################## DATA ##################


# U = -1  gamma = 3.0
# U = -5  gamma = 3.5
# U = -10 gamma = 0.5
# U = -15 gamma = 2.0
# U = -20 gamma = 1.0
"""
    "data/evals/circulation_L3_N22_ncut22_J1_U-1_f0.7_det1_gamma(0.0, 0.0, 0.0, 3.0, 0.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-5_f0.7_det1_gamma(0.0, 0.0, 0.0, 0.1, 0.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-5_f0.7_det1_gamma(0.0, 0.0, 0.0, 0.5, 0.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-5_f0.7_det1_gamma(0.0, 0.0, 0.0, 2.5, 2.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-5_f0.7_det1_gamma(0.0, 0.0, 0.0, 3.5, 0.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-10_f0.7_det1_gamma(0.0, 0.0, 0.0, 0.5, 0.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-15_f0.7_det1_gamma(0.0, 0.0, 0.0, 1.0, 0.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-15_f0.7_det1_gamma(0.0, 0.0, 0.0, 2.0, 0.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-20_f0.7_det1_gamma(0.0, 0.0, 0.0, 1.0, 0.0, 0.3).npz",
    "data/evals/circulation_L3_N22_ncut22_J1_U-20_f0.7_det1_gamma(0.0, 0.0, 0.0, 2.0, 0.0, 0.3).npz",
"""
evals_files = [
    "data/evals/circulation_L3_N22_ncut22_J1_U-5_f0.7_det1_gamma(0.0, 0.0, 0.0, 3.5, 0.0, 0.3).npz",
]

kappas = None # list of sectors κ to use (None = all), added to the labels and file names


################## FIGURES ##################
# every figure has its own switch, one figure per data file unless said otherwise; the tables are printed whatever is shown

show_figs = False # True = the figures are only shown, False = they are only saved to figs/fig_dir (the sliders can only be shown)
compare_refs = False # GinUE and Poisson spectra through the same statistics, drawn into the figures below and the tables

fig_dir = "evals_analysis"
fig_format = "pdf" # "pdf" or "png"; files named after the data file, e.g. U-10gp1.0gm0.0_sliced.pdf
colors = "mycolor" # "default" or "mycolor" (as in thesis.tex)
ratio_map = "color" # "color" (density relative to Poisson, smoothed) or "scatter" (points, no colorbar)
ratio_ideal = True # black lines of the ideal GinUE and Poisson |z| and arg(z) distributions (ratio total and slices)

# complex spacing ratios
show_ratio_total = False  # ratios of the whole spectrum with |z| and arg(z) histograms (thesis figure, needs LaTeX)
show_ratio_slices = False # <r>, -<cos θ> in the sliding window and the ratios at slice_positions (thesis figure, needs LaTeX)
show_ratio_slider = False # the same, interactive: the ratios of the window at the slider position
show_pseudo = False       # pseudodegeneracies (|z| < mark_z): table, marked pairs in the spectrum, map, histograms

slice_positions = [9,15] # window centers of the ratio slices, in the units of slice_by
slice_legend = "lower left" # legend of the <r> panel of the ratio slices: "lower left" or "lower right" (off the curves)


################## PARAMETERS ##################

# sliding window
width = "auto" # window width, "auto" = smallest with min_count ratios in every window of the bulk
step = None # step of the window center, None = width/4
slice_by = "real" # "abs" |λ|, "real" |Re λ| or "rank" of |λ|
min_count = 1500 # windows with fewer ratios are np.nan


# pseudodegeneracies (show_pseudo; the ratio slider marks them too)
mark_z = 0.1 # ratios with |z| < mark_z are marked, None = no marking (not with show_pseudo)
mark_s = 0.3 # a marked eigenvalue is a "pair" if its NN is closer than mark_s x the local mean spacing, otherwise a "gap"
k_local = 10 # the local mean spacing is estimated from the distance to the k_local-th neighbour
map_z = 0.2 # looser threshold for the map of the excess over Poisson (enough counts per cell)
map_bins = (25, 25) # (Re, Im) cells of the map

############################################################

if not show_figs:
    os.makedirs(os.path.join("figs", fig_dir), exist_ok=True)


###################################### SPECTRA ######################################

spectra = [] # (label, block_evals, is_reference)
stems = {} # label -> the start of the names of the saved figures of the spectrum

for path in evals_files:

    block_evals, _ = load_block_evals(path)
    label = os.path.splitext(os.path.basename(path))[0]
    stem = label

    if kappas is not None:

        # sector label ([M or N_i, N_j,] κ[, π]); the config is the start of the file name
        cfg = CONFIGS[next(c for c in CONFIGS if label.startswith(c + "_L"))]
        pos = 2 if cfg.N_strong else 1 if cfg.N_weak else 0

        stored = sorted({k[pos] for k in block_evals})
        block_evals = {k: ev for k, ev in block_evals.items() if k[pos] in kappas}

        label += "_kappa" + "_".join(str(kappa) for kappa in sorted(kappas))

    # figure names: ..._U-10_..._gamma(g_loss, g_pump, g_deph, g_circ_p, g_circ_m, g_bpl) -> U-10gp1.0gm0.0
    U, gammas = re.search(r"_U(-?[\d.]+)_.*gamma\(([^)]*)\)", stem).groups()
    gammas = gammas.split(",")
    stem = f"U{U}gp{gammas[3].strip()}gm{gammas[4].strip()}"
    if kappas is not None and sorted(set(kappas) & set(stored)) != stored: # a part of the sectors only
        stem += "_kappa" + "_".join(str(kappa) for kappa in sorted(kappas))
    stems[label] = stem

    print(f"{label}: {len(block_evals)} blocks {list(block_evals)}, sizes {[len(ev) for ev in block_evals.values()]}")
    spectra.append((label, block_evals, False))

if len(set(stems.values())) < len(stems):
    print("Warning: some data files give the same figure names (only U, gamma_circ_p, gamma_circ_m), they overwrite each other")

# references and ideal GinUE ratios are computed once and stored in ref_dir
ref_dir = "data/evals_ref"
seed = 1

if compare_refs:

    # GinUE (unit disk), one block per realization
    ref_size = 2000 # size of one GinUE matrix = # of Poisson points of one realization
    n_realizations = 30 # ref_size * n_realizations should be comparable to the # of eigenvalues of one data file
    gin_path =os.path.join(ref_dir, f"GinUE_n{ref_size}_r{n_realizations}_seed{seed}.npz")

    if os.path.exists(gin_path):
        gin_evals, _ = load_block_evals(gin_path)
        print(f"GinUE eigenvalues loaded from {gin_path}")

    else:
        rng = np.random.default_rng(seed)
        blocks = {("GinUE", i): (rng.normal(size=(ref_size, ref_size)) + 1j * rng.normal(size=(ref_size, ref_size)))
                                / np.sqrt(2 * ref_size)
                  for i in range(n_realizations)}
        gin_evals = evals_from_blocks(blocks, save_path=gin_path)
        del blocks

    # Poisson: uniform in the unit disk (own generator)
    rng = np.random.default_rng(seed + 1)
    poi_evals = {("Poisson", i): np.sqrt(rng.uniform(size=ref_size)) * np.exp(2j * np.pi * rng.uniform(size=ref_size))
                 for i in range(n_realizations)}

    spectra += [("GinUE", gin_evals, True), ("Poisson", poi_evals, True)]


###################################### IDEAL RATIOS ######################################

ideal = None # lines of the ideal distributions of |z| and arg(z) for the ratio total figure, see plot_csr_total

if (show_ratio_total or show_ratio_slices) and ratio_ideal:

    # ideal GinUE: fine |z| and arg(z) histograms of many matrices (bulk |λ| < ideal_bulk), computed once
    ideal_size = 500
    ideal_matrices = 800 # ~ 6 minutes (once) for 500 x 500, 200 000 ratios
    ideal_bulk = 0.7
    n_fine = 100 # bins of the histograms
    ideal_path = os.path.join(ref_dir, f"GinUE_ideal_ratios_n{ideal_size}_r{ideal_matrices}_bulk{ideal_bulk:g}_seed{seed}.npz")

    if os.path.exists(ideal_path):
        with np.load(ideal_path) as stored:
            ideal_r, ideal_t, ideal_mean = stored["counts_r"], stored["counts_t"], stored["mean"]
        print(f"ideal GinUE ratios loaded from {ideal_path}")

    else:
        print(f"ideal GinUE ratios: diagonalizing {ideal_matrices} matrices {ideal_size} x {ideal_size} (only once) ...")
        rng = np.random.default_rng(seed + 2)
        ideal_r, ideal_t, ideal_sums = np.zeros(n_fine), np.zeros(n_fine), np.zeros(2)

        for _ in range(ideal_matrices):
            G = (rng.normal(size=(ideal_size, ideal_size)) + 1j * rng.normal(size=(ideal_size, ideal_size))) / np.sqrt(2 * ideal_size)
            zz, lam = complex_spacing_ratios(np.linalg.eigvals(G), return_centers=True)
            zz = zz[np.abs(lam) < ideal_bulk]
            ideal_r += np.histogram(np.abs(zz), bins=n_fine, range=(0, 1))[0]
            ideal_t += np.histogram(np.angle(zz), bins=n_fine, range=(-np.pi, np.pi))[0]
            ideal_sums += [np.abs(zz).sum(), -np.cos(np.angle(zz)).sum()]

        ideal_mean = ideal_sums / ideal_r.sum()
        os.makedirs(ref_dir, exist_ok=True)
        np.savez(ideal_path, counts_r=ideal_r, counts_t=ideal_t, mean=ideal_mean)

    print(f"ideal GinUE: {int(ideal_r.sum())} ratios, <r> = {ideal_mean[0]:.4f}, -<cos th> = {ideal_mean[1]:.4f} "
          f"(reference {CSR_REF['GinUE'][0]}, {CSR_REF['GinUE'][1]})")

    # densities, slightly smoothed; arg(z) symmetrized (GinUE is conjugation invariant); Poisson is exact
    ideal_t = (ideal_t + ideal_t[::-1]) / 2
    r_mid = (np.arange(n_fine) + 0.5) / n_fine
    t_mid = -np.pi + (np.arange(n_fine) + 0.5) * 2 * np.pi / n_fine
    ideal = [("GinUE (ideal)", "--", r_mid, gaussian_filter1d(ideal_r * n_fine / ideal_r.sum(), 2, mode="nearest"),
              t_mid, gaussian_filter1d(ideal_t * n_fine / (2 * np.pi * ideal_t.sum()), 2, mode="wrap")),
             ("Poisson (ideal)", ":", np.array([0, 1]), np.array([0, 2]), np.array([-np.pi, np.pi]), np.full(2, 1 / (2 * np.pi)))]


###################################### STATISTICS ######################################

summary = [] # (label, # of ratios, <r>, its error, -<cos θ>, its error)
windows = {} # label -> window dict
ratios = {} # label -> pooled complex ratios (the classic statistic)

for label, block_evals, is_ref in spectra:

    print(f"\n#### {label} ####")

    # ratios computed per block and pooled (the classic statistic) and in the sliding window; the references use
    # width="auto" (a width in units of the data means nothing for them)
    z, windows[label] = csr_from_evals(block_evals, width="auto" if is_ref else width, step=None if is_ref else step,
                                       slice_by=slice_by, min_count=min_count, mark=mark_z)
    ratios[label] = z
    n = len(z)
    summary.append((label, n, np.abs(z).mean(), np.abs(z).std() / np.sqrt(n),
                    -np.cos(np.angle(z)).mean(), np.cos(np.angle(z)).std() / np.sqrt(n)))


# printed before the figures, plt.show() blocks until they are closed
w = max(len(row[0]) for row in summary) + 10
print(f"\n{'spectrum':<{w}} {'# ratios':>8}   {'<r>':<17} {'-<cos th>':<17}")
for label, n, r, dr, c, dc in summary:
    print(f"{label:<{w}} {n:>8}   {r:.4f} +- {dr:.4f}  {c:.4f} +- {dc:.4f}")
for name, (r, c) in CSR_REF.items():
    print(f"{name + ' (theory)':<{w}} {'':>8}   {r:.4f}            {c:.4f}")

ref_windows = [(windows["GinUE"], "GinUE (simulated)"), (windows["Poisson"], "Poisson (simulated)")] if compare_refs else None

# spectra of the ratio slices and the ratio slider: the data, without a data file the references only (None)
slice_labels = [label for label, _, is_ref in spectra if not is_ref] or ([None] if compare_refs else [])


###################################### PSEUDODEGENERACIES ######################################

# |z| < mark_z because the NN is close (a "pair", s < mark_s) or the NNN is far (a "gap": sparse region, edge);
# s = NN distance / local mean spacing
pseudo = {} # label -> block -> per ratio and per pair arrays

if show_pseudo:

    for label, block_evals, is_ref in spectra:

        pseudo[label] = {}

        for block, ev in block_evals.items():

            z, lam, nn, s = complex_spacing_ratios(ev, return_nn=True, k_local=k_local)
            marked, close = np.abs(z) < mark_z, s < mark_s

            # groups of eigenvalues linked to their NN by s < mark_s (2 = doublet, 3 = triplet, ...)
            graph = coo_matrix((np.ones(close.sum()), (nn[close, 0], nn[close, 1])), shape=(len(ev), len(ev)))
            _, group = connected_components(graph, directed=False)

            # both eigenvalues of a doublet are usually marked, every pair is counted once
            pair = np.unique(np.sort(nn[marked & close], axis=1), axis=0)

            pseudo[label][block] = {"lam": lam, "z": z, "s": s, "marked": marked, "gap": marked & ~close,
                                    "pair": ev[pair], "pair_size": np.bincount(group)[group[pair[:, 0]]]}

    print(f"\n#### pseudodegeneracies: marked = |z| < {mark_z}, pair = NN closer than {mark_s} x local mean spacing ####")
    print("Poisson = expected # of marked for uncorrelated eigenvalues, gaps = marked but not a pair, "
          "2/3/4+ = pairs in groups of 2, 3, >= 4 close eigenvalues,\nhoriz / vert = fraction of pairs split "
          "within 15 deg along Re (decay rate) / Im (frequency), a random direction gives 0.17 each")

    for label, _, is_ref in spectra:

        res = pseudo[label]
        print(f"\n{label}")
        print(f"{'block':<14} {'n':>7} {'marked':>7} {'Poisson':>8} {'x':>6} {'gaps':>6} {'pairs':>6} {'2/3/4+':>12} "
              f"{'med|dlam|':>10} {'horiz':>6} {'vert':>6}")

        # every block of the data, only the total of the references (one block per realization)
        groups = ([] if is_ref else [(str(b), [b]) for b in res]) + [("all", list(res))]
        for name, blocks in groups:
            n = sum(len(res[b]["z"]) for b in blocks)
            n_marked = sum(res[b]["marked"].sum() for b in blocks)
            n_gap = sum(res[b]["gap"].sum() for b in blocks)
            pair = np.concatenate([res[b]["pair"] for b in blocks])
            size = np.concatenate([res[b]["pair_size"] for b in blocks])
            d = pair[:, 1] - pair[:, 0]
            angle = np.degrees(np.arctan2(np.abs(d.imag), np.abs(d.real))) # 0 = along Re λ, 90 = along Im λ
            sizes = f"{(size == 2).sum()}/{(size == 3).sum()}/{(size >= 4).sum()}"
            if len(d):
                split = f"{np.median(np.abs(d)):>10.3g} {(angle < 15).mean():>6.2f} {(angle > 75).mean():>6.2f}"
            else:
                split = f"{'-':>10} {'-':>6} {'-':>6}"
            print(f"{name:<14} {n:>7} {n_marked:>7} {n * mark_z**2:>8.1f} {n_marked / (n * mark_z**2):>6.2f} "
                  f"{n_gap:>6} {len(pair):>6} {sizes:>12} {split}")

    for label, block_evals, is_ref in spectra:

        if is_ref:
            continue

        res = pseudo[label]
        lam, z, s, marked, pair = [np.concatenate([r[key] for r in res.values()])
                                   for key in ("lam", "z", "s", "marked", "pair")]

        n_col = max(3, len(res))
        fig, ax = plt.subplots(2, n_col, figsize=(5 * n_col, 9))
        for a in list(ax[0, len(res):]) + list(ax[1, 3:]):
            a.axis("off")

        # spectrum of every block with the marked eigenvalues
        for a, (block, r) in zip(ax[0], res.items()):
            ev = block_evals[block]
            gap = r["lam"][r["gap"]]
            a.plot(ev.real, ev.imag, ",", color="lightgray")
            a.plot(gap.real, gap.imag, ".", ms=4, color="C2", label=f"gap (|z| < {mark_z:g}, s ≥ {mark_s:g}): {len(gap)}")
            a.plot(r["pair"].real.ravel(), r["pair"].imag.ravel(), ".", ms=3, color="C3",
                   label=f"pair (|z| < {mark_z:g}, s < {mark_s:g}): {len(r['pair'])}")
            a.set_xlabel("Re(λ)")
            a.set_ylabel("Im(λ)")
            a.set_title(f"block {block}", fontsize=9)
            a.legend(fontsize=7, loc="upper left", markerscale=2)

        # cells of the spectrum, # of ratios with |z| < map_z relative to Poisson (log2)
        a = ax[1, 0]
        n_all, re_edges, im_edges = np.histogram2d(lam.real, lam.imag, bins=map_bins)
        small = np.abs(z) < map_z
        n_small = np.histogram2d(lam.real[small], lam.imag[small], bins=(re_edges, im_edges))[0]
        expected = n_all * map_z**2
        with np.errstate(divide="ignore", invalid="ignore"):
            excess = np.log2(np.clip(n_small / expected, 2.0**-3, 2.0**3))
        excess[expected < 3] = np.nan # too few eigenvalues for a meaningful ratio
        a.set_facecolor("lightgray")
        mesh = a.pcolormesh(re_edges, im_edges, excess.T, cmap="coolwarm", vmin=-3, vmax=3)
        cbar = fig.colorbar(mesh, ax=a, ticks=range(-3, 4), extend="both")
        cbar.ax.set_yticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"], fontsize=7)
        cbar.set_label(f"# of |z| < {map_z:g} / Poisson", fontsize=8)
        a.set_xlabel("Re(λ)")
        a.set_ylabel("Im(λ)")
        a.set_title(f"ratios |z| < {map_z:g} relative to Poisson (all blocks)\n"
                    "blue = repulsion (chaos), red = clustering, gray = too few eigenvalues", fontsize=9)

        # normalized NN distances on log scales, the marked ones normalized as all (area = their fraction)
        a = ax[1, 1]
        s_edges = np.linspace(-4, 1, 51)
        s_norm = 1 / (len(s) * (s_edges[1] - s_edges[0]))
        x = np.log10(np.clip(s, 10**s_edges[0], 10**s_edges[-1])) # outside the range into the edge bins
        a.hist(x, bins=s_edges, weights=np.full(len(x), s_norm), color="C0", alpha=0.5, label="all eigenvalues")
        a.hist(x[marked], bins=s_edges, weights=np.full(marked.sum(), s_norm), color="C3", alpha=0.7,
               label=f"marked (|z| < {mark_z:g})")
        if compare_refs:
            for i, ref in enumerate(["GinUE", "Poisson"]):
                s_ref = np.concatenate([r["s"] for r in pseudo[ref].values()])
                a.hist(np.log10(np.clip(s_ref, 10**s_edges[0], 10**s_edges[-1])), bins=s_edges, density=True,
                       histtype="step", color=f"C{i + 1}", label=f"{ref} (simulated)")
        # 2D Poisson P(s) = π/2 s exp(-π s^2 / 4) (mean 1) as a density in log10 s
        s_th = 10**np.linspace(s_edges[0], s_edges[-1], 400)
        a.plot(np.log10(s_th), np.log(10) * np.pi / 2 * s_th**2 * np.exp(-np.pi * s_th**2 / 4), "k--", lw=1,
               label="Poisson (theory)")
        a.axvline(np.log10(mark_s), color="gray", ls=":", label=f"s = {mark_s:g}")
        a.set_yscale("log")
        a.set_ylim(1e-4, 5)
        a.set_xlabel("log10 s,  s = NN distance / local mean spacing")
        a.set_ylabel("density")
        a.set_title("how close the nearest neighbour is\n(pairs: s < 1, gaps: s ~ 1 or larger)", fontsize=9)
        a.legend(fontsize=7, loc="lower right")

        # direction of the splitting
        a = ax[1, 2]
        d = pair[:, 1] - pair[:, 0]
        if len(d):
            a.hist(np.degrees(np.arctan2(np.abs(d.imag), np.abs(d.real))), bins=np.linspace(0, 90, 19), density=True,
                   color="C3", alpha=0.7, label=f"pairs: {len(d)}")
        a.axhline(1 / 90, color="gray", ls="--", label="random direction")
        a.set_xlim(0, 90)
        a.set_xlabel("angle of λ_NN - λ to the real axis [°]")
        a.set_ylabel("density")
        a.set_title("splitting of the pairs\n0° = different decay rate, 90° = different frequency", fontsize=9)
        a.legend(fontsize=7)

        fig.suptitle(f"{label}\nred = the pairs of close eigenvalues behind the central peak of the ratios, "
                     f"green = |z| small only because the next-nearest neighbour is far", fontsize=9)
        plt.tight_layout()

        if show_figs:
            plt.show()
        else:
            fig.savefig(os.path.join("figs", fig_dir, f"{stems[label]}_pseudodegeneracies.{fig_format}"), dpi=300)
            plt.close("all")


###################################### RATIO FIGURES ######################################

if show_ratio_total:

    for label, _, is_ref in spectra:

        if is_ref:
            continue

        # the thesis figure
        plot_csr_total(ratios[label], others=[(ratios[name], f"{name} (simulated)") for name in ("GinUE", "Poisson")]
                       if compare_refs else None, colors=colors, map=ratio_map, ideal=ideal, latex=True, show=show_figs,
                       path=None if show_figs else os.path.join("figs", fig_dir, f"{stems[label]}.{fig_format}"))

if show_ratio_slices:

    for label in slice_labels:

        # the thesis figure
        plot_csr_window_slices(windows[label] if label else None, slice_positions, others=ref_windows, colors=colors,
                               map=ratio_map, ideal=ideal, latex=True, show=show_figs, legend_loc=slice_legend,
                               path=None if show_figs else
                               os.path.join("figs", fig_dir, f"{stems.get(label, 'refs')}_sliced.{fig_format}"))


###################################### INTERACTIVE ######################################

if show_figs:

    for label in slice_labels:

        if show_ratio_slider:
            plot_csr_window_slider(windows[label] if label else None, others=ref_windows,
                                   title=label or "GinUE and Poisson (simulated)", colors=colors, map=ratio_map)
