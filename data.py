import os
import io
import sys
import csv
import glob
import time
import argparse
import contextlib
import numpy as np

from qm_statistics import *
from BoseHubbard import BoseHubbard
from config import *


"""
Scan of the complex spacing ratio statistics <|r|> and -<cos θ> over the (U, g_circ_p) plane.

Every grid point is appended to a CSV file right after it is computed, so a crashed or interrupted
run can be restarted with the same settings and it continues where it stopped (finished points are skipped).

With save_evals = True the eigenvalues of all blocks of every grid point are also stored, one .npz file
per point in the folder evals_dir. The statistics of any part of the spectrum (e.g. the eigenvalues closest
to zero) can then be computed afterwards without recomputing the scan, see csr_stats and plot_scan_selected.

The scans of the thesis are defined in runs.py and started there by name (python runs.py L3N8). The setting run_on
there decides where they are computed: on this computer (this file in one process through the whole grid)
or on a Slurm cluster (a job array whose tasks share the grid, see run_scan and chimera/README.md). runs.py calls
this file with command line arguments, see the end of the SCAN block. compute_scan = True below runs the SCAN block
as it is, on this computer.
"""

################## WHAT TO DO ##################

compute_scan = False # run the scan defined in SCAN below (finished points are skipped)

# every figure has its own switch, the scans they draw are listed in evals_dirs
show_scan_full = True     # <|r|> and -<cos θ> of the full spectrum (from the CSV files of evals_dirs), one column per scan
show_scan_selected = False # the same for the selected part of the spectrum (from the stored eigenvalues), see frac

colors = "mycolor" # colours of the heat maps: "default" (matplotlib RdBu_r) or "mycolor" (blue - light gray - red, as in thesis.tex)
latex = True # all text of the figures in the LaTeX font of the thesis (needs LaTeX installed)

# scans with stored eigenvalues (save_evals = True), CSV files of the full spectrum have the same name without "_evals"
evals_dirs = [
    "data/scan_U_gcircp_circulation_L4_N7_J1_gm0.0_evals",
]

frac = 1 # show_scan_selected: fraction of the eigenvalues with the smallest |λ| used for the statistics
min_count = 200 # show_scan_selected: grid points with fewer selected ratios are blank
kappas = [0,1] # show_scan_selected: translation sectors κ to use, e.g. [0, 1] (None = all stored sectors);
              # show_scan_full always uses all of them (the CSV only holds the pooled statistics)


################## SCAN (compute_scan) ##################

L = 4
N = 5

J = 1

f = 0.7 #driving
det = 1 #detuning

g_loss = 0.9 # loss
g_pump = 0.2 # pumping  /  kappa = g_loss - g_pump
g_deph = 0.0 # dephasing
g_circ_m = 0.0 # directed circulation minus
g_bpl = 0.3 # bond phase locking

config_name = "circulation"

# scanned grid
U_values = np.linspace(-25, 0, 101)
g_circ_p_values = np.linspace(0, 5, 81)

kappa_list = list(range(L)) # translation sectors κ computed

save_evals = True # store the eigenvalues of every grid point (needed for plot_scan_selected)

# Command line (used by runs.py): the arguments replace the settings above, switch compute_scan on and the figures off, e.g.
#   python data.py --L 3 --N 14 --g_circ_m 2 --U -20 0 81 --g 2 7 81
# (--U, --g: start, stop, number of points of np.linspace; settings that are not given keep the values above)
# --kappa computes a single sector κ, the big systems are split like this into one computation per block (runs.py point)
if len(sys.argv) > 1:
    parser = argparse.ArgumentParser(description="scan of data.py, the settings not given are taken from the SCAN block")
    parser.add_argument("--L", type=int, default=L)
    parser.add_argument("--N", type=int, default=N)
    parser.add_argument("--g_circ_m", type=float, default=g_circ_m)
    parser.add_argument("--U", type=float, nargs=3, metavar=("START", "STOP", "NUM"), help="U values")
    parser.add_argument("--g", type=float, nargs=3, metavar=("START", "STOP", "NUM"), help="g_circ_p values")
    parser.add_argument("--kappa", type=int, help="compute only this sector κ (the output name gets _k<κ>)")
    args = parser.parse_args()

    L, N, g_circ_m = args.L, args.N, args.g_circ_m
    if args.U is not None:
        U_values = np.linspace(args.U[0], args.U[1], int(args.U[2]))
    if args.g is not None:
        g_circ_p_values = np.linspace(args.g[0], args.g[1], int(args.g[2]))
    if args.kappa is not None:
        kappa_list = [args.kappa]
    compute_scan, show_scan_full, show_scan_selected = True, False, False

n_cut = N
n_local_max = n_cut
config = CONFIGS[config_name] #config encodes symmetries, driving and nullified gammas

# a scan of a single sector κ has its own files (_k<κ>), they never mix with the scans of all sectors
k_tag = f"_k{kappa_list[0]}" if len(kappa_list) == 1 else ""
out_path = f"data/scan_U_gcircp_{config_name}_L{L}_N{N}_J{J}_gm{g_circ_m}{k_tag}.csv"
evals_dir = os.path.splitext(out_path)[0] + "_evals"


############################################################

FIELDS = ["U", "g_circ_p", "r_mean", "cos_mean", "n_ratios", "time",
          "L", "N", "n_cut", "J", "f", "det", "g_loss", "g_pump", "g_deph", "g_circ_m", "g_bpl", "config"]


def _key(U, g):
    return (round(float(U), 10), round(float(g), 10))


def load_done(path):
    """Grid points already stored in the CSV file

    Returns:
        set: (U, g_circ_p) keys of finished points
    """

    if not os.path.exists(path):
        return set()

    with open(path, newline="") as fh:
        return {_key(row["U"], row["g_circ_p"]) for row in csv.DictReader(fh)}


def append_row(path, row):
    """Appends one row to the CSV file (with header if the file is new) and forces it to disk"""

    new_file = not os.path.exists(path) or os.path.getsize(path) == 0

    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())


###################################### EIGENVALUE STORAGE ######################################

def _evals_file(folder, U, g):
    # repr of a float round-trips exactly, the key is parsed back from the name in load_done_evals
    return os.path.join(folder, f"U={float(U)!r}_g={float(g)!r}.npz")


def save_point_evals(folder, U, g, block_evals, params):
    """Stores the eigenvalues of all blocks of one grid point

    The file is written atomically, see save_block_evals.

    Args:
        folder (str): folder of the scan
        U, g (float): grid point
        block_evals (dict): sector label -> eigenvalues
        params (dict): model parameters stored with the eigenvalues
    """

    save_block_evals(_evals_file(folder, U, g), block_evals, {"U": float(U), "g_circ_p": float(g), **params})


def load_point_evals(path):
    """Loads one grid point stored by save_point_evals

    Returns:
        (dict, dict): sector label (tuple) -> eigenvalues, and the stored parameters (incl. U, g_circ_p)
    """

    return load_block_evals(path)


def load_done_evals(folder, parity_g=None):
    """Grid points whose eigenvalues are already stored

    Args:
        folder (str): folder of the scan
        parity_g (float, optional): the points with g_circ_p = parity_g count as done only if their sectors κ = 0 were
            split by the reflection parity (stored parameter parity). With parity_g = g_circ_m (γ+ = γ-, where the
            parity is a symmetry, see BoseHubbard.build_L_blocks) the points stored before the split are computed
            again. Defaults to None (every stored point is done)

    Returns:
        set: (U, g_circ_p) keys of finished points
    """

    done = set()
    for path in glob.glob(os.path.join(folder, "U=*_g=*.npz")):
        U, g = os.path.basename(path)[2:-4].split("_g=")
        if parity_g is not None and float(g) == parity_g:
            with np.load(path) as data:
                if not ("parity" in data.files and data["parity"]):
                    continue
        done.add(_key(U, g))

    return done


###################################### STATISTICS ######################################

def compute_point(bh, fock_basis, L_basis):
    """Eigenvalues of all Liouvillian blocks for the current parameters of bh

    Returns:
        dict: sector label -> eigenvalues
    """

    # the block building prints every sector, keep the scan output readable
    with contextlib.redirect_stdout(io.StringIO()):
        blocks = bh.build_L_blocks(fock_basis, L_basis)

    return evals_from_blocks(blocks)


def csr_stats(block_evals, select=None, min_count=1):
    """Pooled <|r|> and -<cos θ> of the complex spacing ratios of all blocks of one grid point

    The ratios are always computed on the full spectrum of each block (a cut spectrum would give
    the eigenvalues at the cut wrong nearest neighbours), the selection is applied afterwards
    to the eigenvalue each ratio was computed for.

    Args:
        block_evals (dict): sector label -> eigenvalues
        select (callable, optional): select(centers, all_evals) -> bool mask over centers, where centers
            are the eigenvalues of the ratios and all_evals the pooled eigenvalues of all blocks of the point
            (see smallest_abs, abs_below, re_window). Defaults to None (all ratios)
        min_count (int, optional): fewer selected ratios give np.nan. Defaults to 1

    Returns:
        (float, float, int): <|r|>, -<cos θ>, number of selected ratios
    """

    z_all, centers_all = [], []

    for ev in block_evals.values():

        if len(ev) < 3:
            continue

        z, centers = complex_spacing_ratios(ev, return_centers=True)
        z_all.append(z.ravel())
        centers_all.append(centers.ravel())

    z = np.concatenate(z_all)

    if select is not None:
        mask = select(np.concatenate(centers_all), pool_evals(block_evals))
        z = z[mask]

    if len(z) < max(min_count, 1):
        return np.nan, np.nan, len(z)

    return np.abs(z).mean(), -np.cos(np.angle(z)).mean(), len(z)


# The selections below work on the pooled spectrum of a grid point (all blocks together), so one
# threshold in |λ| is shared by all blocks and every block contributes its own slow modes.
# A fraction per block would instead mix different |λ| ranges of blocks of different size.
#
# The steady state λ = 0 (one per block containing it) is removed from the centers by exclude_zero,
# it stays in the spectrum as a neighbour of the other eigenvalues. Exactly degenerate eigenvalues are
# handled inside complex_spacing_ratios (a ratio with zero NNN distance is dropped, a zero NN distance gives z = 0).

ZERO_TOL = 1e-8


def smallest_abs(p=0.2, exclude_zero=True):
    """Selection of the fraction p of the eigenvalues of a grid point with the smallest |λ|

    A fixed fraction is comparable across the grid even though the spectrum scale changes with U and the rates.
    """

    def select(centers, all_evals):
        mask = np.abs(centers) <= np.quantile(np.abs(all_evals), p)
        if exclude_zero:
            mask &= np.abs(centers) > ZERO_TOL
        return mask

    select.label = rf"${p * 100:g}\%$ smallest $|\lambda|$" # labels are in math mode, they are drawn by matplotlib or LaTeX
    return select


def abs_below(R, exclude_zero=True):
    """Selection of the eigenvalues with |λ| < R

    Warning: the spectrum scale changes with U and the rates, so a fixed R selects
    different parts of the spectrum in different grid points.
    """

    def select(centers, all_evals):
        mask = np.abs(centers) < R
        if exclude_zero:
            mask &= np.abs(centers) > ZERO_TOL
        return mask

    select.label = rf"$|\lambda| < {R:g}$"
    return select


def re_window(lo, hi):
    """Selection of the eigenvalues with lo <= |Re λ| <= hi (same fixed-scale warning as abs_below)"""

    def select(centers, all_evals):
        return (np.abs(centers.real) >= lo) & (np.abs(centers.real) <= hi)

    select.label = rf"${lo:g} \leq |\mathrm{{Re}}\,\lambda| \leq {hi:g}$"
    return select


###################################### SCAN ######################################

def run_scan():

    # Slurm job array: the task computes only its share of the grid, the points are dealt out to the tasks like cards
    # (point k goes to task k % #tasks, so any #tasks covers the whole grid). Parallel appends to one CSV file are not
    # safe on the shared disk -> every task writes its rows to its own file in the _parts folder, they are merged
    # after the run (python runs.py merge). Outside of a job array (on this computer): the whole grid, rows go to out_path.
    n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) % n_tasks
    csv_path = out_path if n_tasks == 1 else os.path.join(os.path.splitext(out_path)[0] + "_parts", f"task{task}.csv")
    # The points γ+ = γ- (g_circ_p = g_circ_m) are split by the reflection parity, the points stored before the split
    # are computed again (load_done_evals). Their new row is written after the old one and the last row of a point wins
    # (load_grid, runs.py merge). In a job array the old row can be in the file of another task, so the new rows
    # go to their own files, which the merge reads last.
    parity_path = out_path if n_tasks == 1 else os.path.join(os.path.dirname(csv_path), f"parity{task}.csv")

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    done_csv = load_done(csv_path) | load_done(parity_path)
    done = load_done_evals(evals_dir, parity_g=g_circ_m) if save_evals else done_csv

    grid = [(U, g) for U in U_values for g in g_circ_p_values][task::n_tasks]
    todo = [(U, g) for U, g in grid if _key(U, g) not in done]
    print(f"{evals_dir if save_evals else csv_path} (task {task} of {n_tasks}): "
          f"{len(grid) - len(todo)}/{len(grid)} points already done, {len(todo)} to compute")

    if not todo:
        return

    params = {"L": L, "N": N, "n_cut": n_cut, "J": J, "f": f, "det": det,
              "g_loss": g_loss, "g_pump": g_pump, "g_deph": g_deph, "g_circ_m": g_circ_m, "g_bpl": g_bpl,
              "config": config_name}

    # the basis does not depend on U and gamma -> built once, only the parameters of bh change
    bh = BoseHubbard(L, N, J, U_values[0], config, (f, det),
                     (g_loss, g_pump, g_deph, g_circ_p_values[0], g_circ_m, g_bpl),
                     n_local_max=n_local_max, n_cut=n_cut,
                     kappa_list=kappa_list, pi_list=[], N_pairs=[(N, N)])

    fock_basis = bh.build_basis(fixed_N=False)
    L_basis = bh.build_sym_basis(fock_basis)

    for i, (U, g) in enumerate(todo, 1):

        bh.U = U
        bh.gamma = (g_loss, g_pump, g_deph, g, g_circ_m, g_bpl)
        parity = bool(g == g_circ_m) # build_L_blocks splits the sectors κ = 0 by π, labels (N, N, κ, π)

        t0 = time.time()
        block_evals = None
        try:
            block_evals = compute_point(bh, fock_basis, L_basis)
            r_mean, cos_mean, n_ratios = csr_stats(block_evals)
        except Exception as e:
            # store the failed point as NaN so the scan goes on (delete the row to recompute it)
            print(f"  !! U = {U:.4g}, g_circ_p = {g:.4g} failed: {e!r}")
            r_mean, cos_mean, n_ratios = np.nan, np.nan, 0
        dt = time.time() - t0

        # points of an older run without eigenvalues are already in the CSV, their row is kept;
        # a point γ+ = γ- gets a new row in any case (its old row is from before the parity split)
        if parity or _key(U, g) not in done_csv:
            append_row(parity_path if parity else csv_path,
                       {"U": U, "g_circ_p": g, "r_mean": r_mean, "cos_mean": cos_mean,
                        "n_ratios": n_ratios, "time": round(dt, 3), **params})

        # written last: the point counts as done only when both the CSV row and the eigenvalues exist
        if save_evals and block_evals is not None:
            save_point_evals(evals_dir, U, g, block_evals, {**params, "parity": parity})

        print(f"[{i}/{len(todo)}] U = {U:.4g}, g_circ_p = {g:.4g}: <r> = {r_mean:.4f}, "
              f"-<cos th> = {cos_mean:.4f}  ({n_ratios} ratios, {dt:.1f} s){', split by parity' if parity else ''}")


###################################### LOADING ######################################

def _to_grid(points):
    """Arranges (U, g_circ_p, <|r|>, -<cos θ>) tuples into 2D arrays, missing points are np.nan
    (of more tuples of one point the last one is used: the CSV row of a recomputed point comes after the old one)"""

    U = np.unique([p[0] for p in points])
    g = np.unique([p[1] for p in points])
    R = np.full((len(U), len(g)), np.nan)
    C = np.full((len(U), len(g)), np.nan)

    for u, gg, r, c in points:
        i = np.searchsorted(U, u)
        j = np.searchsorted(g, gg)
        R[i, j] = r
        C[i, j] = c

    return U, g, R, C


def load_grid(path):
    """Loads the scan into 2D arrays for plotting (e.g. plt.pcolormesh(U, g, R.T))

    Returns:
        (np.ndarray, np.ndarray, np.2darray, np.2darray): U values, g_circ_p values,
            <|r|> and -<cos θ> with shape (len(U), len(g_circ_p)), missing points are np.nan
    """

    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))

    return _to_grid([(float(r["U"]), float(r["g_circ_p"]), float(r["r_mean"]), float(r["cos_mean"])) for r in rows])


def load_grid_selected(folder, select=None, min_count=200, kappas=None):
    """Recomputes <|r|> and -<cos θ> of every stored grid point from a selected part of its spectrum

    Args:
        folder (str): eigenvalue folder of the scan (evals_dir)
        select (callable, optional): selection, see csr_stats. Defaults to None (all eigenvalues)
        min_count (int, optional): grid points with fewer selected ratios are np.nan. Defaults to 200
        kappas (list of int, optional): only the blocks of these translation sectors κ are used (the spectrum that
            select works on is then the pooled spectrum of these blocks). Defaults to None (all sectors)

    Returns:
        (np.ndarray, np.ndarray, np.2darray, np.2darray): as load_grid
    """

    points = []
    for path in glob.glob(os.path.join(folder, "U=*_g=*.npz")):
        block_evals, params = load_point_evals(path)

        if kappas is not None:
            # sector label: ([M or N_i, N_j,] κ[, π]), π only where the parity is a symmetry (e.g. at γ+ = γ-)
            cfg = CONFIGS[params["config"]]
            pos = 2 if cfg.N_strong else 1 if cfg.N_weak else 0
            block_evals = {k: ev for k, ev in block_evals.items() if k[pos] in kappas}
            if not block_evals:
                raise ValueError(f"{path} has no sector with κ in {list(kappas)}")

        r, c, _ = csr_stats(block_evals, select=select, min_count=min_count)
        points.append((params["U"], params["g_circ_p"], r, c))

    if not points:
        raise ValueError(f"no stored eigenvalues in {folder}")

    return _to_grid(points)


def scan_label(path):
    """Title of a scan (CSV file or eigenvalue folder) built from its stored parameters: L, N, J and the fixed
    rates γ_- (g_circ_m) and γ_bpl (g_bpl, the bond phase locking)"""

    if os.path.isdir(path):
        _, row = load_point_evals(glob.glob(os.path.join(path, "U=*_g=*.npz"))[0])
    else:
        with open(path, newline="") as fh:
            row = next(csv.DictReader(fh))

    return (f"$L = {row['L']}$, $N = {row['N']}$, $J = {row['J']}$, "
            rf"$\gamma_- = {float(row['g_circ_m']):g}$, $\gamma_\mathrm{{bpl}} = {float(row['g_bpl']):g}$")


###################################### PLOTTING ######################################

def plot_grids(grids, titles, suptitle=None, show=True, save_path=None, colors="default", latex=False):
    """Heat maps of <|r|> (top row) and -<cos θ> (bottom row) over the (U, g_circ_p) plane, one column per grid

    The color scale is diverging around the Poisson value (white / light gray): red towards GinUE (chaos),
    blue below Poisson (level clustering). The limits are shared by all columns of a row,
    the reference values are marked in the colorbars.

    Args:
        grids (list): (U, g_circ_p, <|r|>, -<cos θ>) tuples from load_grid / load_grid_selected
        titles (list of str): column titles
        suptitle (str, optional): figure title. Defaults to None
        show (bool, optional): Defaults to True
        save_path (str, optional): file to save the figure to. Defaults to None (not saved)
        colors (str, optional): "default" (matplotlib RdBu_r) or "mycolor" (the colours defined in thesis.tex,
            see plot.MYCMAP). Defaults to "default"
        latex (bool, optional): all text in the LaTeX font of the thesis (plot.LATEX_RC, needs LaTeX). Defaults to False
    """

    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from plot import MYCMAP, LATEX_RC # imported here so that the scan itself does not need the plotting module

    if colors == "default":
        cmap = "RdBu_r"
    elif colors == "mycolor":
        cmap = MYCMAP
    else:
        raise ValueError(f"colors must be 'default' or 'mycolor', got {colors!r}")

    # the text is drawn when the figure is rendered, so saving and showing stay inside the context
    with plt.rc_context(LATEX_RC if latex else {}):

        fig, ax = plt.subplots(2, len(grids), figsize=(4.5 * len(grids) + 1, 7), squeeze=False,
                               sharex=True, sharey=True, layout="constrained")

        for k, ylabel in enumerate([r"$\langle r \rangle$", r"$-\langle\cos\theta\rangle$"]):

            r_gin, r_poi = CSR_REF["GinUE"][k], CSR_REF["Poisson"][k]
            vals = np.concatenate([grid[2 + k].ravel() for grid in grids])
            vals = vals[np.isfinite(vals)]
            norm = TwoSlopeNorm(vcenter=r_poi,
                                vmin=min(vals.min(initial=r_poi), r_poi - 1e-3),
                                vmax=max(vals.max(initial=r_gin), r_gin))

            for col, ((U, g, R, C), title) in enumerate(zip(grids, titles)):
                im = ax[k, col].pcolormesh(U, g, (R, C)[k].T, shading="nearest", cmap=cmap, norm=norm)
                if k == 0:
                    ax[k, col].set_title(title)

            cb = fig.colorbar(im, ax=ax[k, :], label=ylabel)
            # TwoSlopeNorm stretches both halves of the colorbar to the same length, so the ticks are unevenly spaced;
            # a linear axis keeps them evenly spaced (the light center of the colors is then off the middle)
            cb.ax.set_yscale("linear")
            # reference values as lines in the colorbar, labeled on its left side
            for (name, ref), ls in zip(CSR_REF.items(), ["--", ":"]):
                cb.ax.axhline(ref[k], color="k", ls=ls, lw=1.2)
                cb.ax.text(-0.15, ref[k], name, transform=cb.ax.get_yaxis_transform(),
                           va="center", ha="right", fontsize=7)

        for a in ax[-1, :]:
            a.set_xlabel(r"$U$")
        for a in ax[:, 0]:
            a.set_ylabel(r"$\gamma_+$")

        if suptitle is not None:
            fig.suptitle(suptitle)

        if save_path is not None:
            fig.savefig(save_path, dpi=200)

        if show:
            plt.show()

    return fig


def plot_scan(paths, show=True, save_path=None, colors="default", latex=False):
    """Heat maps of the full-spectrum statistics stored in scan CSV files, see plot_grids

    Args:
        paths (list of str): scan CSV files
    """

    return plot_grids([load_grid(p) for p in paths], [scan_label(p) for p in paths],
                      show=show, save_path=save_path, colors=colors, latex=latex)


def plot_scan_selected(folders, select, min_count=200, show=True, save_path=None, colors="default", latex=False,
                       kappas=None):
    """Heat maps of the statistics of a selected part of the spectra stored in eigenvalue folders, see plot_grids

    Args:
        folders (list of str): eigenvalue folders of the scans (evals_dir)
        select (callable): selection, e.g. smallest_abs(0.2), see csr_stats
        min_count (int, optional): grid points with fewer selected ratios are blank. Defaults to 200
        kappas (list of int, optional): translation sectors κ to use, see load_grid_selected. Defaults to None (all)
    """

    grids = [load_grid_selected(d, select=select, min_count=min_count, kappas=kappas) for d in folders]

    return plot_grids(grids, [scan_label(d) for d in folders],
                      show=show, save_path=save_path, colors=colors, latex=latex)


###################################### RUN ######################################

if compute_scan:
    run_scan()

if show_scan_full:
    plot_scan([d[:-len("_evals")] + ".csv" for d in evals_dirs], colors=colors, latex=latex)

if show_scan_selected:
    plot_scan_selected(evals_dirs, smallest_abs(frac), min_count=min_count, colors=colors, latex=latex, kappas=kappas)
