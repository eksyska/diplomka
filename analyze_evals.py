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
Complex spacing ratio statistics of eigenvalues stored by test.py (data/evals/*.npz), the classic
statistic and the sliding window version, and the distribution of the NN spacings unfolded by the
local density.

With compare_refs = True the same statistics are computed for GinUE (chaotic) and Poisson (regular)
spectra, so the curves of the data can be compared with the ideal ones, including their noise and
their behaviour at the spectrum edges. Without a data file (evals_files empty) the ratio slider and the ratio
slices show only the window curves (<r>, -<cos θ>) of the references.

The settings come in three parts: DATA (which files and which translation sectors κ of them), FIGURES (a switch
for every figure) and PARAMETERS (of the statistics).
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

kappas = None # translation sectors κ of the files to use, e.g. [0, 1] (None = all stored sectors); every sector is a block,
              # the ratios are computed in each block and pooled, so the other blocks are just left out. The selection is
              # added to the label of the spectrum (titles, file names of the saved figures)


################## FIGURES ##################
# every figure has its own switch, one figure per data file unless said otherwise; the tables are printed whatever is shown

show_figs = False # False = the figures are saved to figs/fig_dir instead of shown (the sliders can only be shown,
                 # the ratio slices and the ratio total are saved and shown)

# complex spacing ratios
show_ratio_total = False     # static: the ratios of the whole spectrum (the classic statistic, frac), no window: the complex plane
                             # and the |z| and arg(z) histograms; the thesis figure (LaTeX fonts, needs LaTeX): always saved
                             # to figs/fig_dir, also shown with show_figs
show_ratio_slider = False     # interactive: the ratios of the window at the slider position; without a data file
                             # (evals_files empty) only the window curves of the references (with compare_refs), no slider
show_ratio_slices = False     # static: the window curves, the ratios of the windows at slice_positions below them and the
                             # spectrum with the windows highlighted at the bottom right, the thesis figure (LaTeX fonts,
                             # needs LaTeX): always saved to figs/fig_dir, also shown with show_figs;
                             # without a data file only the window curves of the references (refs_sliced.pdf)

slice_positions = [9,15] # window centers of the ratio slices (show_ratio_slices) and of the spacing slices (show_spacing_slices),
                          # in the units of slice_by
slice_legend = "lower left" # legend of the <r> panel of the ratio slices: "lower left" or "lower right" (off the curves)

fig_dir = "evals_analysis"
fig_format = "pdf" # format of the saved figures: "pdf" (vector, for the thesis) or "png"; the files of a data file are named
                   # after its parameters, e.g. U-10gp1.0gm0.0.pdf for the ratio total, U-10gp1.0gm0.0_sliced.pdf
                   # (U, gamma_circ_p, gamma_circ_m)
colors = "mycolor" # colours of the ratio figures (density map, histograms, curves) and of the spacing total and slices:
                   # "default" or "mycolor" (as in thesis.tex)
ratio_map = "color" # complex plane of the ratio figures (total, slices, slider): "color" (density map relative to Poisson, smoothed
                    # by a Gaussian) or "scatter" (just the ratios as points, no smoothing and no colorbar)
ratio_ideal = True # ratio total and slices: black lines of the ideal (large N) GinUE (dashed) and Poisson (dotted) distributions
                   # of |z| and arg(z) over the histograms (with a legend only in the total); the GinUE one is computed
                   # once (ideal_* below) and stored in ref_dir


show_ratio_window = False    # <r> and -<cos θ> of the sliding window against the window position
show_pseudo = False          # pseudodegeneracies: the marked pairs in the spectrum, their map and histograms

# unfolded NN spacings (with all five off they are not computed and their table is not printed)
show_spacing_slider = False  # interactive: P(s) of the window at the slider position
show_spacings = True        # P(s) of the whole spectrum, only the histogram and the GinUE and Poisson curves in the style of
                             # the ratio histograms: always saved to figs/fig_dir, also shown with show_figs
show_spacing_slices = False  # P(s) of the windows of the ratio slices (the same eigenvalues), one panel per slice in a row,
                             # in the style of show_spacings: always saved to figs/fig_dir, also shown with show_figs
show_unfolding = False       # how far the unfolding can be trusted: density, map of the mean NN distance, kernel width scan
                             # and Poisson surrogate (the last two only for this figure, ~1 min per file of 64 000 eigenvalues)
show_unfolding_check = False # GinUE and Poisson references through the unfolding, one figure each (only with compare_refs)

# reference spectra
compare_refs = False         # GinUE and Poisson spectra through the same statistics, drawn into the figures above and the tables
show_ref_spectra = False     # one realization of GinUE and of Poisson side by side, one figure (only with compare_refs)


################## PARAMETERS ##################

frac = 1 # classic statistic: fraction of the eigenvalues with the smallest |λ| (1 = whole spectrum)

# sliding window (ratios and spacings)
width = "auto" # window width, "auto" = smallest width with at least min_count ratios in every window of the bulk
step = None # step of the window center, None = width/4
slice_by = "real" # "abs" for |λ|, "real" for |Re λ|, "rank" for the rank of |λ| (same # of ratios in every window)
min_count = 1500 # windows with fewer ratios are np.nan
include_start = False # True = the first window starts at the smallest λ (the steady state) and "auto" makes it hold
                      # min_count ratios too -> much wider windows, the spectrum is sparse there


# pseudodegeneracies (the central peak of the ratios); with mark_z their table is always printed and the ratio slider marks them
mark_z = 0.1 # ratios with |z| < mark_z are marked (Poisson: a fraction mark_z^2, GinUE ~0), None = no marking
mark_s = 0.3 # a marked eigenvalue is a "pair" if its NN is closer than mark_s x the local mean spacing, otherwise a "gap"
k_local = 10 # the local mean spacing is estimated from the distance to the k_local-th neighbour
map_z = 0.2 # looser threshold for the map of the excess over Poisson, so that its cells have enough counts
map_bins = (25, 25) # (Re, Im) cells of the map (also of the map of the mean NN distance in the unfolding figure)

# NN spacing distribution with unfolding (see normalized_nn_spacings)
n_smooth = 3 # width of the kernel of the smooth density in units of the local mean level distance
edge = 2 # eigenvalues closer than edge kernel widths to the edge of the spectrum are left out
real_strip = 2 # half-width of the strip left out around the real axis of a conjugation symmetric block, in local mean level distances
scan_smooth = (2, 3, 4, 5) # kernel widths of the scan in the unfolding figure (the result should not depend on it), None = no scan
deform_c = 1 # check of the unfolding (with compare_refs): reference spectra deformed by w = exp(deform_c z),
             # the density then changes by a factor e^(4 deform_c) across the spectrum as in the data
surrogate_jitter = 2 # check of the unfolding on the density of the data itself: uncorrelated points drawn from the density
                     # of the data smoothed over surrogate_jitter mean level distances have to give Poisson, None = no check

# reference spectra
ref_size = 2000 # size of one GinUE matrix = # of Poisson points of one realization
n_realizations = 30 # ref_size * n_realizations should be comparable to the # of eigenvalues of one data file
seed = 1
ref_dir = "data/evals_ref"

# ideal GinUE ratios (ratio_ideal): the ratios of the eigenvalues with |λ| < ideal_bulk of ideal_matrices random matrices of
# the size ideal_size, so that the edge of the spectrum, where the neighbours are missing on one side, is left out
ideal_size = 500
ideal_matrices = 800 # ~ 6 minutes (once) for 500 x 500, 200 000 ratios
ideal_bulk = 0.7

############################################################

if not show_figs or show_ratio_slices or show_ratio_total or show_spacings or show_spacing_slices:
    os.makedirs(os.path.join("figs", fig_dir), exist_ok=True)


###################################### SPECTRA ######################################

spectra = [] # (label, block_evals, is_reference)
stems = {} # label -> the start of the names of the saved figures of the spectrum

for path in evals_files:

    block_evals, _ = load_block_evals(path)
    label = os.path.splitext(os.path.basename(path))[0]
    stem = label

    if kappas is not None:

        # the sector label is ([M or N_i, N_j,] κ[, π]), π only where the parity is a symmetry (e.g. at γ+ = γ-);
        # the config of the file is the start of its name (test.py), the files store no parameters
        config_name = next((c for c in CONFIGS if label.startswith(c + "_L")), None)
        if config_name is None:
            raise ValueError(f"{label}: the name does not start with a known config {list(CONFIGS)}_L..., "
                             f"cannot tell where κ is in the sector label")
        cfg = CONFIGS[config_name]
        pos = 2 if cfg.N_strong else 1 if cfg.N_weak else 0

        stored = sorted({k[pos] for k in block_evals})
        if any(kappa not in stored for kappa in kappas):
            print(f"Warning: {label}: no sector with κ = {[kappa for kappa in kappas if kappa not in stored]}, stored κ: {stored}")

        block_evals = {k: ev for k, ev in block_evals.items() if k[pos] in kappas}
        if not block_evals:
            raise ValueError(f"{label}: no sector with κ in {list(kappas)}, stored κ: {stored}")

        label += "_kappa" + "_".join(str(kappa) for kappa in sorted(kappas))

    # the names of the saved figures are short, from the parameters in the name of the data file (test.py):
    # ..._U-10_..._gamma(g_loss, g_pump, g_deph, g_circ_p, g_circ_m, g_bpl) -> U-10gp1.0gm0.0
    match = re.search(r"_U(-?[\d.]+)_.*gamma\(([^)]*)\)", stem)
    gammas = match.group(2).split(",") if match else []
    if len(gammas) >= 5:
        stem = f"U{match.group(1)}gp{gammas[3].strip()}gm{gammas[4].strip()}"
    else:
        print(f"Warning: cannot read U and gamma from the name of {stem}, the figures are named after it")
    if kappas is not None and sorted(set(kappas) & set(stored)) != stored: # a part of the sectors only
        stem += "_kappa" + "_".join(str(kappa) for kappa in sorted(kappas))
    stems[label] = stem

    print(f"{label}: {len(block_evals)} blocks {list(block_evals)}, sizes {[len(ev) for ev in block_evals.values()]}")
    spectra.append((label, block_evals, False))

if len(set(stems.values())) < len(stems):
    print("Warning: some data files give the same name of the saved figures (only U, gamma_circ_p and gamma_circ_m are in it), "
          "they overwrite each other")

if compare_refs:

    # GinUE: i.i.d. complex gaussian entries with variance 1/n, the spectrum fills the unit disk;
    # diagonalized once and loaded afterwards. Every realization is one block, the ratios are computed within it
    gin_path = os.path.join(ref_dir, f"GinUE_n{ref_size}_r{n_realizations}_seed{seed}.npz")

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

    # Poisson: uncorrelated points uniform in the unit disk (own generator, independent of whether GinUE was loaded)
    rng = np.random.default_rng(seed + 1)
    poi_evals = {("Poisson", i): np.sqrt(rng.uniform(size=ref_size)) * np.exp(2j * np.pi * rng.uniform(size=ref_size))
                 for i in range(n_realizations)}

    spectra += [("GinUE", gin_evals, True), ("Poisson", poi_evals, True)]


###################################### IDEAL RATIOS ######################################

ideal = None # lines of the ideal distributions of |z| and arg(z) for the ratio total figure, see plot_csr_total

if (show_ratio_total or show_ratio_slices) and ratio_ideal:

    # ideal GinUE: as complex_ratios_ideal of thesis-figs.py, but with more ratios, because it is drawn as a line; only the
    # fine histograms of |z| and arg(z) are stored, the matrices are diagonalized once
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

    # the densities of the histograms, slightly smoothed (the angle is periodic); GinUE is invariant under complex
    # conjugation, so the distribution of the angle is symmetric and both halves of its histogram are averaged;
    # Poisson is exact, uniform in the disk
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

    # classic statistic, ratios computed per block and pooled
    z = csr_from_evals(block_evals, complex_spacing_ratios, frac=frac)
    ratios[label] = z
    n = len(z)
    summary.append((label, n, np.abs(z).mean(), np.abs(z).std() / np.sqrt(n),
                    -np.cos(np.angle(z)).mean(), np.cos(np.angle(z)).std() / np.sqrt(n)))

    # sliding window; a width / step in units of |λ| of the data means nothing for the unit-disk references,
    # they use width="auto" with the same min_count, i.e. windows with a comparable number of ratios
    _, windows[label] = csr_from_evals(block_evals, complex_spacing_ratios,
                                       width="auto" if is_ref else width, step=None if is_ref else step,
                                       slice_by=slice_by, min_count=min_count, include_start=include_start,
                                       mark=mark_z)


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
if not slice_labels and (show_ratio_slices or show_ratio_slider):
    print("Warning: no data file and compare_refs = False, the ratio slices and the ratio slider have nothing to draw")


###################################### PSEUDODEGENERACIES ######################################

# the eigenvalues behind the central peak of the ratios: |z| < mark_z either because the nearest neighbour is
# unusually close (a "pair", s < mark_s) or because the next-nearest one is unusually far (a "gap": sparse region,
# spectrum edge); s = NN distance / local mean spacing (see complex_spacing_ratios)
pseudo = {} # label -> block -> per ratio and per pair arrays

if mark_z is not None:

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

        if is_ref or not show_pseudo:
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

        # cells of the spectrum, # of ratios with |z| < map_z relative to Poisson (log2): blue = fewer (level repulsion),
        # white = as for uncorrelated eigenvalues, red = more (pseudodegeneracies)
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

        # normalized NN distances, log scales for the small-s tail (in log10 s: Poisson ~ s^2, GinUE ~ s^4),
        # the marked ones with the normalization of all, so that their area is their fraction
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

        # direction of the splitting: along Re λ = the two decay rates differ, along Im λ = the two frequencies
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


###################################### COMPARISON ######################################

if compare_refs and show_ref_spectra:

    # reference spectra side by side, one realization each (all realizations together would fill the disk evenly
    # and hide the difference: GinUE eigenvalues repel each other, Poisson points cluster and leave gaps)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    for a, (name, ref_evals) in zip(ax, [("GinUE", gin_evals), ("Poisson", poi_evals)]):
        ev = next(iter(ref_evals.values()))
        a.scatter(ev.real, ev.imag, s=4, alpha=0.7)
        a.add_artist(plt.Circle((0, 0), 1, color="gray", fill=False, linestyle="--"))
        a.set_aspect("equal")
        a.grid(True, alpha=0.3)
        a.set_xlabel("Re(λ)")
        a.set_ylabel("Im(λ)")
        a.set_title(f"{name}, {len(ev)} eigenvalues (one realization)")

    plt.tight_layout()

    if show_figs:
        plt.show()
    else:
        fig.savefig(os.path.join("figs", fig_dir, f"refs_spectrum.{fig_format}"), dpi=300)
        plt.close("all")

if show_ratio_total:

    for label, _, is_ref in spectra:

        if is_ref:
            continue

        # the thesis figure, saved and (with show_figs) shown, as the ratio slices
        plot_csr_total(ratios[label], others=[(ratios[name], f"{name} (simulated)") for name in ("GinUE", "Poisson")]
                       if compare_refs else None, colors=colors, map=ratio_map, ideal=ideal, latex=True, show=show_figs,
                       path=os.path.join("figs", fig_dir, f"{stems[label]}.{fig_format}"))

if show_ratio_window:

    for label, _, is_ref in spectra:

        if is_ref:
            continue

        # with the references: spectra of different scales -> window center relative to the largest eigenvalue size
        # (a rank already is)
        fig = plot_csr_window(windows[label], show=show_figs, normalize=compare_refs and slice_by != "rank", title=label,
                              others=ref_windows)

        if not show_figs:
            fig.savefig(os.path.join("figs", fig_dir, f"{stems[label]}_window_vs_refs.{fig_format}" if compare_refs
                                     else f"{stems[label]}_window.{fig_format}"), dpi=300)
            plt.close("all")


if show_ratio_slices:

    for label in slice_labels:

        # the thesis figure: the same (LaTeX) figure is saved and, with show_figs, shown, so that the sliders can stay on
        plot_csr_window_slices(windows[label] if label else None, slice_positions, others=ref_windows, colors=colors, map=ratio_map, ideal=ideal, latex=True, show=show_figs,
                               legend_loc=slice_legend, path=os.path.join("figs", fig_dir, f"{stems.get(label, 'refs')}_sliced.{fig_format}"))


###################################### NN SPACINGS ######################################

# distribution of the NN distances in units of the local mean level distance (unfolding by the smooth density,
# see normalized_nn_spacings), an independent check of the ratios, which need no unfolding
if show_spacings or show_spacing_slices or show_unfolding or show_unfolding_check or show_spacing_slider:

    # the scan over the kernel width is only shown in the unfolding figure
    widths = sorted(set(scan_smooth or ()) | {n_smooth}) if show_unfolding else [n_smooth]

    # reference distributions with unit mean spacing: cumulative distribution on a grid (for the KS distance) and <s^2>
    grid = np.concatenate([[0], np.geomspace(1e-4, 6, 3000)])
    dx = np.diff(grid)
    theory = {}
    for name, f in [("GinUE", p_ginUE), ("Poisson", poisson2d)]:
        p = f(grid)
        theory[name] = (np.concatenate([[0], np.cumsum((p[1:] + p[:-1]) * dx / 2)]),
                        np.sum((grid[1:]**2 * p[1:] + grid[:-1]**2 * p[:-1]) * dx) / 2)

    # mean of d sqrt(ρ) before the normalization: 1/2 for Poisson, sbar / sqrt(π) for GinUE (density 1/π, mean spacing sbar)
    p = grid * p_ginUE(grid, unit_mean=False)
    raw_ref = {"GinUE": np.sum((p[1:] + p[:-1]) * dx) / 2 / np.sqrt(np.pi), "Poisson": 0.5}

    sp_spectra = list(spectra)
    if compare_refs and (show_unfolding or show_unfolding_check):
        # the references once more with a density that varies as strongly as in the data: the map is conformal,
        # so the neighbourhood of every eigenvalue is only scaled and rotated and the spacing distribution has to stay
        sp_spectra += [(f"{name} deformed", {b: np.exp(deform_c * ev) for b, ev in ref.items()}, True)
                       for name, ref in [("GinUE", gin_evals), ("Poisson", poi_evals)]]

    spacings = {} # label -> kernel width -> spacings (unit mean over the kept ones), eigenvalues, density, flag, mean of d sqrt(ρ)
    n_file = {}   # label -> # of all eigenvalues
    rng = np.random.default_rng(seed + 2)

    # the surrogate of a data file is added to the end of the list once the density of the data is known
    while sp_spectra:

        label, block_evals, is_ref = sp_spectra.pop(0)

        # a block that is the complex conjugate of another one repeats its spacings, only one of the two is used
        # (the lower half of a block symmetric in itself is left out by normalized_nn_spacings)
        blocks = []
        for block, ev in block_evals.items():
            mirror = cKDTree(np.column_stack([ev.real, -ev.imag]))
            if is_ref or not any(len(block_evals[b]) == len(ev) and
                                 mirror.query(np.column_stack([block_evals[b].real, block_evals[b].imag]))[0].max()
                                 < 1e-6 * np.abs(ev).max() for b in blocks):
                blocks.append(block)

        n_file[label] = sum(len(ev) for ev in block_evals.values())
        spacings[label] = {}

        for a in widths:
            # spacings within every block, pooled before the normalization to unit mean
            s, lam, rho, flag = [np.concatenate(x) for x in
                                 zip(*[normalized_nn_spacings(block_evals[b], n_smooth=a, edge=edge, real_strip=real_strip,
                                                              normalize=False, full_output=True) for b in blocks])]
            raw = s[flag == 0].mean()
            spacings[label][a] = {"s": s / raw, "lam": lam, "rho": rho, "flag": flag, "raw": raw}

        if show_unfolding and surrogate_jitter is not None and not is_ref:
            # uncorrelated points with the density of the data: eigenvalues drawn at random, each moved by a gaussian
            # step of surrogate_jitter local mean level distances. Whatever the unfolding does wrong on the density
            # of the data (edges, gradients, stripes), it does to them too, and they have to come out as Poisson
            r = spacings[label][n_smooth]
            j = rng.integers(len(r["lam"]), size=len(r["lam"]))
            jitter = surrogate_jitter / np.sqrt(r["rho"][j]) * (rng.normal(size=len(j)) + 1j * rng.normal(size=len(j)))
            sp_spectra.append((label + " surrogate", {"surrogate": r["lam"][j] + jitter}, True))

    print(f"\n#### NN spacings unfolded by the local density: kernel width {n_smooth:g}, edge margin {edge:g} kernel widths, "
          f"real axis strip {real_strip:g} (in mean level distances) ####")
    print("conj = complex conjugate copies (blocks, lower half-plane) and the strip at the real axis, edge = left out "
          "at the spectrum edge,\n<d sqrt(rho)> = mean NN distance in local mean level distances, KS = largest distance "
          "of the cumulative distribution from the reference,\nKS noise = 95 % quantile of KS for independent spacings "
          "from the reference itself (neighbours share spacings, so it is a bit larger),\nsurrogate = uncorrelated "
          "points with the smooth density of the data, a faithful unfolding gives Poisson for them")

    w = max(len(label) for label in spacings) + 2
    print(f"\n{'spectrum':<{w}} {'eigvals':>8} {'conj':>7} {'edge':>7} {'used':>7}  {'<d sqrt(rho)>':>14} {'<s^2>':>7} "
          f"{'KS GinUE':>9} {'KS Poisson':>11} {'KS noise':>9}")

    for label, res in spacings.items():
        r = res[n_smooth]
        s = r["s"][r["flag"] == 0]
        ks = [stats.kstest(s, lambda x, cdf=cdf: np.interp(x, grid, cdf)).statistic for cdf, _ in theory.values()]
        print(f"{label:<{w}} {n_file[label]:>8} {n_file[label] - (r['flag'] != 2).sum():>7} {(r['flag'] == 1).sum():>7} "
              f"{len(s):>7}  {r['raw']:>14.4f} {np.mean(s**2):>7.4f} {ks[0]:>9.4f} {ks[1]:>11.4f} {1.36 / np.sqrt(len(s)):>9.4f}")

    for name, (_, s2) in theory.items():
        print(f"{name + ' (theory)':<{w}} {'':>8} {'':>7} {'':>7} {'':>7}  {raw_ref[name]:>14.4f} {s2:>7.4f}")

    if len(widths) > 1:
        print(f"\n<s^2> against the kernel width (# of spacings used)\n{'spectrum':<{w}} " + " ".join(f"{a:>15g}" for a in widths))
        for label, res in spacings.items():
            print(f"{label:<{w}} " + " ".join(f"{np.mean(res[a]['s'][res[a]['flag'] == 0]**2):>7.4f} ({(res[a]['flag'] == 0).sum():>5})"
                                              for a in widths))
        for name, (_, s2) in theory.items():
            print(f"{name + ' (theory)':<{w}} " + " ".join(f"{s2:>7.4f} {'':>7}" for a in widths))

    kept = {label: res[n_smooth]["s"][res[n_smooth]["flag"] == 0] for label, res in spacings.items()}
    sp_note = f"density smoothed over {n_smooth:g} mean level distances"

    # sliding window over the eigenvalue size as for the ratios (for the slider), with the spacings d sqrt(ρ) before
    # the normalization: every window normalizes its own and its mean tells Poisson (0.5) from GinUE (0.64) too.
    # Fewer spacings than ratios are left (conjugate copies, edge), so the windows of min_count spacings are wider
    sp_windows = {}
    if show_spacing_slider and show_figs:
        for label, _, is_ref in spectra:
            r = spacings[label][n_smooth]
            keep = r["flag"] == 0
            sp_windows[label] = window_csr(r["s"][keep] * r["raw"], r["lam"][keep], "auto" if is_ref else width,
                                           step=None if is_ref else step, slice_by=slice_by,
                                           min_count=min(min_count, keep.sum() // 4), include_start=include_start)

    if compare_refs and show_unfolding_check:

        # check of the unfolding: the references have to give their own distribution, the deformed ones too
        for name, f in [("GinUE", p_ginUE), ("Poisson", poisson2d)]:

            fig = plot_NN_spacings(kept[name], funcs=[(f, f"{name} (theory)")], show=show_figs, label="unit disk",
                                   others=[(kept[f"{name} deformed"], f"deformed by w = exp({deform_c:g} z)")],
                                   title=f"check of the unfolding: simulated {name} spectra ({sp_note})")

            if not show_figs:
                fig.savefig(os.path.join("figs", fig_dir, f"refs_spacings_{name}.{fig_format}"), dpi=300)
                plt.close("all")

    for label, _, is_ref in spectra:

        if is_ref:
            continue

        if show_spacings:
            # only the histogram and the reference curves, as the ratio total (the two-panel version with the cumulative
            # distribution and the simulated references: plot_NN_spacings(kept[label], others=...) without cumulative=False)
            plot_NN_spacings(kept[label], cumulative=False, colors=colors, latex=True, show=show_figs,
                             path=os.path.join("figs", fig_dir, f"{stems[label]}_spacings.{fig_format}"))

        if show_spacing_slices:
            # the windows of the ratio slices: the positions moved to the nearest window center of the ratios and skipped as
            # there, windows as wide, so that both figures show the same eigenvalues (with slice_by = "rank" only nearly,
            # the ranks count other eigenvalues: fewer have a spacing)
            w = windows[label]
            centers = []
            for p in slice_positions:
                i = int(np.argmin(np.abs(w["center"] - p)))
                if abs(w["center"][i] - p) <= w["step"] / 2 * (1 + 1e-9) and not np.isnan(w["mean_abs"][i]) \
                        and w["center"][i] not in centers:
                    centers.append(w["center"][i])
                else:
                    print(f"Warning: spacing slices: position {p:g} skipped, as in the ratio slices")

            r = spacings[label][n_smooth]
            keep = r["flag"] == 0
            if centers:
                plot_NN_spacings(window_csr(r["s"][keep] * r["raw"], r["lam"][keep], w["width"], slice_by=slice_by),
                                 positions=centers, colors=colors, latex=True, show=show_figs,
                                 path=os.path.join("figs", fig_dir, f"{stems[label]}_spacings_sliced.{fig_format}"))

        if not show_unfolding:
            continue

        # how far the unfolding can be trusted
        r = spacings[label][n_smooth]
        keep = r["flag"] == 0
        lam = r["lam"]
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))

        # smooth density at every eigenvalue, those left out at the edge in gray (the conjugate copies are not drawn)
        a = ax[0]
        a.plot(lam[r["flag"] == 1].real, lam[r["flag"] == 1].imag, ".", ms=1, color="lightgray")
        sc = a.scatter(lam[keep].real, lam[keep].imag, c=np.log10(r["rho"][keep]), s=1, cmap="viridis", linewidths=0)
        fig.colorbar(sc, ax=a).set_label("log10 of the smooth density ρ", fontsize=8)
        a.set_xlabel("Re(λ)")
        a.set_ylabel("Im(λ)")
        a.set_title(f"eigenvalues used: {keep.sum()} of {n_file[label]}\ngray = left out at the edge: {(r['flag'] == 1).sum()}",
                    fontsize=9)

        # mean NN distance in units of the local mean level distance per cell of the spectrum: a faithful unfolding of
        # a spectrum with the same statistics everywhere gives one value, 0.50 for Poisson and 0.64 for GinUE
        a = ax[1]
        raw = r["s"][keep] * r["raw"]
        n_cell, re_edges, im_edges = np.histogram2d(lam[keep].real, lam[keep].imag, bins=map_bins)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.histogram2d(lam[keep].real, lam[keep].imag, bins=(re_edges, im_edges), weights=raw)[0] / n_cell
        mean[n_cell < 30] = np.nan # too few spacings for a mean
        mid = (raw_ref["GinUE"] + raw_ref["Poisson"]) / 2
        a.set_facecolor("lightgray")
        mesh = a.pcolormesh(re_edges, im_edges, mean.T, cmap="coolwarm", vmin=mid - 0.17, vmax=mid + 0.17)
        cbar = fig.colorbar(mesh, ax=a, ticks=[raw_ref["Poisson"], mid, raw_ref["GinUE"]], extend="both")
        cbar.ax.set_yticklabels([f"{raw_ref['Poisson']:.2f} Poisson", f"{mid:.2f}", f"{raw_ref['GinUE']:.2f} GinUE"], fontsize=7)
        cbar.set_label("mean of d sqrt(ρ) in the cell", fontsize=8)
        a.set_xlabel("Re(λ)")
        a.set_ylabel("Im(λ)")
        a.set_title(f"mean NN distance in local mean level distances, all: {r['raw']:.3f}\n"
                    "one color = same statistics everywhere, gray = fewer than 30 spacings", fontsize=9)

        # the result against the kernel width, the references through the same unfolding
        a = ax[2]
        scan = [(label, "data", "C0", "o-")]
        if surrogate_jitter is not None:
            scan += [(label + " surrogate", "Poisson with the density of the data", "C3", "^:")]
        if compare_refs:
            scan += [("GinUE", "GinUE (simulated)", "C1", "o-"), ("GinUE deformed", "GinUE deformed", "C1", "s--"),
                     ("Poisson", "Poisson (simulated)", "C2", "o-"), ("Poisson deformed", "Poisson deformed", "C2", "s--")]
        for key, name, c, fmt in scan:
            a.plot(widths, [np.mean(spacings[key][x]["s"][spacings[key][x]["flag"] == 0]**2) for x in widths], fmt,
                   color=c, ms=4, lw=1.2, label=name)
        for (name, (_, s2)), ls in zip(theory.items(), ["--", ":"]):
            a.axhline(s2, color="k", ls=ls, lw=1, label=f"{name} (theory)")
        a.axvline(n_smooth, color="gray", lw=0.8)
        a.set_xlabel("kernel width of the smooth density [mean level distances]")
        a.set_ylabel("<s²>")
        a.set_title("dependence on the smoothing (vertical line = the width used)", fontsize=9)
        a.legend(fontsize=7)

        fig.suptitle(f"{label}\nunfolding of the NN spacings: {sp_note}", fontsize=9)
        plt.tight_layout()

        if show_figs:
            plt.show()
        else:
            fig.savefig(os.path.join("figs", fig_dir, f"{stems[label]}_spacings_unfolding.{fig_format}"), dpi=300)
            plt.close("all")


###################################### INTERACTIVE ######################################

if show_figs:

    for label in slice_labels:

        if show_ratio_slider:
            plot_csr_window_slider(windows[label] if label else None, others=ref_windows,
                                   title=label or "GinUE and Poisson (simulated)", colors=colors, map=ratio_map)

        if show_spacing_slider and label is not None:
            # the same for the unfolded NN spacings, the window dict makes plot_NN_spacings interactive
            plot_NN_spacings(sp_windows[label], bins=30, title=f"{label}\n{sp_note}",
                             others=[(sp_windows[name], f"{name} (simulated)") for name in ("GinUE", "Poisson")]
                             if compare_refs else None)
