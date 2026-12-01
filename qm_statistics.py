import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy import stats, spatial, special

from math_funcs import *
from math_funcs import _ALL
from models import *
from outputs import *

########################## BLOCK SPLITTING ##########################

def evals_from_blocks(blocks, save_path=None):
    """Diagonalize prebuilt blocks

    Args:
        blocks (dict): label -> np.ndarray block matrix
        save_path (str, optional): .npz file to store the eigenvalues with their block labels to
            (see save_block_evals, load with load_block_evals). Defaults to None (not stored)

    Returns:
        dict: label -> np.ndarray eigenvalues
    """
    
    block_evals = {label: np.linalg.eigvals(block) for label, block in blocks.items()}

    if save_path is not None:
        save_block_evals(save_path, block_evals, {})
        print(f"eigenvalues stored to {save_path}")

    return block_evals


def pool_evals(block_evals):
    """Concatenate eigenvalues from blocks

    Args:
        block_evals (dict): label -> eigenvalues

    Returns:
        np.ndarray: concatenated eigenvalues
    """

    # dict -> list -> concatenate
    return np.concatenate(list(block_evals.values()))


def csr_from_evals(block_evals, csr_func, n_slices=None, width=None, step=None, slice_by="abs", min_count=200, frac=None,
                   include_start=False, mark=None):
    """Compute complex spacing ratios separately per block and pool results

    The ratios are always computed on the full block spectrum, the selection by frac and the slicing / windowing
    are done afterwards according to the size of the eigenvalue each ratio was computed for

    Args:
        block_evals (dict): label -> eigenvalues
        csr_func (callable): function that takes eigenvalues and returns complex spacing ratios,
            for slicing it has to accept return_centers=True and return (ratios, centers)
        n_slices (int, optional): number of eigenvalue slices of equal width. Defaults to None (no slicing)
        width (float or str, optional): width of the sliding window, "auto" to choose it from min_count (see window_csr). Defaults to None (no window)
        step (float, optional): step of the sliding window center. Defaults to None (width/4)
        slice_by (str, optional): eigenvalue size measure, "abs" for |λ|, "real" for |Re λ|, "rank" for the rank of |λ|
            (see _SLICE_KEYS). Defaults to "abs"
        min_count (int, optional): required number of ratios in a window, windows with fewer give np.nan. Defaults to 200
        frac (float, optional): keep only the ratios of the smallest frac (0-1] of eigenvalues by slice_by size
            (over all blocks together), applied before slicing / windowing. Defaults to None (all ratios)
        include_start (bool, optional): the first window starts at the smallest eigenvalue size (the steady state)
            and width="auto" makes it hold min_count ratios too (see window_csr). Defaults to False
        mark (float, optional): the window dict also gets the fraction of ratios with |z| < mark in every window
            (see window_csr). Defaults to None

    Returns:
        np.ndarray: pooled complex spacing ratios (if neither n_slices nor width is given)
        (np.ndarray, list): pooled ratios and list of slice dicts (see slice_csr) (if n_slices is given)
        (np.ndarray, dict): pooled ratios and window dict (see window_csr) (if width is given)
    """

    if n_slices is not None and width is not None:
        raise ValueError("give either n_slices or width, not both")

    sliced = n_slices is not None or width is not None
    need_centers = sliced or frac is not None

    all_ratios = []
    all_centers = []

    for evals in block_evals.values():

        if len(evals) < 3:
            continue

        if not need_centers:
            # compute statistics for all evals in a block together
            result = csr_func(evals)
            ratios = (result[0] if isinstance(result, tuple) else result).ravel()

        else:
            # keep the eigenvalue of each ratio for the selection / slicing
            ratios, centers = csr_func(evals, return_centers=True)
            ratios = ratios.ravel()
            all_centers.append(centers.ravel())

        all_ratios.append(ratios)

    if not all_ratios:
        raise ValueError("no blocks with at least 3 eigenvalues")

    pooled = np.concatenate(all_ratios)

    if frac is not None:
        centers = np.concatenate(all_centers)
        key = _SLICE_KEYS[slice_by][0](centers)
        cutoff = np.quantile(key, frac)
        keep = key <= cutoff
        print(f"keeping ratios of the smallest {frac:.0%} of {_SLICE_KEYS[slice_by][1]} "
              f"(<= {cutoff:.4g}): {keep.sum()} of {len(pooled)}")
        pooled, all_centers = pooled[keep], [centers[keep]]

    if not sliced:

        print(f"pooled <|r|> = {np.abs(pooled).mean():.4f}")
        print(f"pooled -<cos(arg(z))> = {-np.cos(np.angle(pooled)).mean():.4f}")

        return pooled

    centers = np.concatenate(all_centers)

    if n_slices is not None:
        slices = slice_csr(pooled, centers, n_slices, slice_by=slice_by)
        print_csr_slices(pooled, slices, slice_by=slice_by)
        return pooled, slices

    window = window_csr(pooled, centers, width, step=step, slice_by=slice_by, min_count=min_count,
                        include_start=include_start, mark=mark)
    print(f"sliding window over {_SLICE_KEYS[slice_by][1]}: width = {window['width']:.4g}, step = {window['step']:.4g}, "
          f"{len(window['center'])} windows, {np.sum(window['n'] >= min_count)} with >= {min_count} ratios")
    print(f"pooled <|r|> = {np.abs(pooled).mean():.4f}")
    print(f"pooled -<cos(arg(z))> = {-np.cos(np.angle(pooled)).mean():.4f}")
    return pooled, window


# "rank" is the fraction of eigenvalues with a smaller |λ| (0 to 1): a window of fixed width holds the same number
# of ratios everywhere, and spectra of different shapes (data vs GinUE disk) become comparable along the axis
_SLICE_KEYS = {
    "abs":  (lambda x: np.abs(x),      "|lam|"),
    "real": (lambda x: np.abs(x.real), "|Re lam|"),
    "rank": (lambda x: np.argsort(np.argsort(np.abs(x))) / max(len(x) - 1, 1), "rank of |lam|"),
}

# reference values (<|r|>, -<cos θ>) of the complex spacing ratios
CSR_REF = {
    "GinUE":   (0.7381, 0.2405),
    "Poisson": (2/3, 0.0),
}

# reference values (<s^2>, <d sqrt(ρ)>) of the unfolded NN spacings (see normalized_nn_spacings): the second moment
# of the spacing with unit mean and the mean NN distance in units of the local mean level distance
SPACING_REF = {
    "GinUE":   (1.0875, 0.6448),
    "Poisson": (4/np.pi, 0.5),
}


def slice_csr(z, centers, n_slices, slice_by="abs"):
    """Split complex spacing ratios into slices by the size of the eigenvalue they belong to,
    the interval (min, max) of eigenvalue sizes is divided into n_slices slices of equal width

    Args:
        z (complex np.ndarray): complex spacing ratios
        centers (complex np.ndarray): eigenvalue for which each ratio was computed (same length as z)
        n_slices (int): number of eigenvalue slices
        slice_by (str, optional): eigenvalue size measure, "abs" for |λ|, "real" for |Re λ|, "rank" for the rank of |λ|.
            Defaults to "abs"

    Returns:
        list: one dict per slice with keys "range" (lo, hi), "z", "n", "mean_abs", "mean_cos"
    """

    key = _SLICE_KEYS[slice_by][0](np.asarray(centers))
    edges = np.linspace(key.min(), key.max(), n_slices + 1)

    # slice index 0 .. n_slices-1, the last edge is included in the last slice
    idx = np.searchsorted(edges[1:-1], key, side="right")

    return [_slice_dict(z[idx == i], (edges[i], edges[i+1])) for i in range(n_slices)]


def window_csr(z, centers, width, step=None, slice_by="abs", min_count=200, edge_frac=0.05, include_start=False,
               mark=None):
    """Statistics of complex spacing ratios in a sliding window of eigenvalue sizes

    The window [c - width/2, c + width/2] is moved with its center c from the smallest
    (+ width/2 with include_start) to the largest eigenvalue size, in each position <|r|> and -<cos θ>
    are computed from the ratios whose eigenvalue lies in the window

    The unfolded NN spacings d sqrt(ρ) (normalized_nn_spacings(..., normalize=False)) can be given instead of the
    ratios, "mean_abs" is then their mean in the window (0.5 for Poisson, 0.6448 for GinUE) and "mean_cos" has
    no meaning; plot_NN_spacings shows the spacing distribution of the windows

    Args:
        z (complex np.ndarray): complex spacing ratios
        centers (complex np.ndarray): eigenvalue for which each ratio was computed (same length as z)
        width (float or str): window width, "auto" for the smallest width with at least min_count
            ratios in every window of the spectrum bulk (see auto_window_width)
        step (float, optional): step of the window center. Defaults to None (width/4)
        slice_by (str, optional): eigenvalue size measure, "abs" for |λ|, "real" for |Re λ|, "rank" for the rank of |λ|.
            Defaults to "abs"
        min_count (int, optional): windows with fewer ratios give np.nan. Defaults to 200
        edge_frac (float, optional): fraction of ratios at the spectrum edges ignored by width="auto"
            (only at the upper edge with include_start). Defaults to 0.05
        include_start (bool, optional): the first window is [smallest size, smallest size + width] instead of being
            centered at the smallest size, so it contains the steady state, and width="auto" makes it hold min_count
            ratios too (much wider windows, the spectrum is sparse there). Defaults to False
        mark (float, optional): also compute the fraction of ratios with |z| < mark in every window
            (Poisson gives mark^2, GinUE nearly 0). Defaults to None

    Returns:
        dict: "center" window centers, "n" number of ratios, "mean_abs" <|r|>, "mean_cos" -<cos θ> (arrays),
            "width", "step", "slice_by", "key_max" largest eigenvalue size (for a normalized x axis),
            "key", "z", "evals" eigenvalue sizes, ratios and their eigenvalues sorted by size (to select the ratios of any window),
            "mark" and "frac_mark" the fraction of |z| < mark per window (None without mark)
    """

    key = _SLICE_KEYS[slice_by][0](np.asarray(centers))
    order = np.argsort(key)
    key = key[order]

    if width == "auto":
        width = auto_window_width(key, min_count, edge_frac=edge_frac, include_start=include_start)

    if step is None:
        step = width / 4

    # cumulative sums with a leading 0, sum over sorted indices [lo, hi) = cs[hi] - cs[lo]
    cs_abs = np.concatenate([[0.0], np.cumsum(np.abs(z[order]))])
    cs_cos = np.concatenate([[0.0], np.cumsum(-np.cos(np.angle(z[order])))])

    # without include_start the first window is centered at the smallest size, half of it lies outside the spectrum
    start = key[0] + width/2 if include_start else key[0]
    mid = np.arange(start, key[-1] + step/2, step)
    lo = np.searchsorted(key, mid - width/2, side="left")
    hi = np.searchsorted(key, mid + width/2, side="right")
    n = hi - lo

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_abs = (cs_abs[hi] - cs_abs[lo]) / n
        mean_cos = (cs_cos[hi] - cs_cos[lo]) / n

    mean_abs[n < min_count] = np.nan
    mean_cos[n < min_count] = np.nan

    frac_mark = None
    if mark is not None:
        cs_mark = np.concatenate([[0.0], np.cumsum(np.abs(z[order]) < mark)])
        with np.errstate(invalid="ignore", divide="ignore"):
            frac_mark = (cs_mark[hi] - cs_mark[lo]) / n
        frac_mark[n < min_count] = np.nan

    return {"center": mid, "n": n, "mean_abs": mean_abs, "mean_cos": mean_cos,
            "width": width, "step": step, "slice_by": slice_by, "key_max": key[-1],
            "key": key, "z": z[order], "evals": np.asarray(centers)[order],
            "mark": mark, "frac_mark": frac_mark}


def auto_window_width(key, min_count, edge_frac=0.05, n_test=500, include_start=False):
    """Smallest window width such that every window centered in the spectrum bulk contains at least min_count ratios

    The bulk is the range between the edge_frac/2 and 1 - edge_frac/2 quantiles of the eigenvalue sizes,
    windows centered at the sparse spectrum edges are not required to be full (they get np.nan in window_csr)

    Args:
        key (np.ndarray): sorted eigenvalue sizes of the ratios
        min_count (int): required number of ratios in a window
        edge_frac (float, optional): fraction of ratios at the spectrum edges that is ignored. Defaults to 0.05
        n_test (int, optional): # of tested window centers. Defaults to 500
        include_start (bool, optional): the lower edge is not ignored, the first window [key[0], key[0] + width]
            (as in window_csr with include_start) and all windows up to the upper edge have to be full. Defaults to False

    Returns:
        float: window width
    """

    if len(key) < min_count:
        raise ValueError(f"only {len(key)} ratios in total, less than min_count = {min_count}")

    q_lo, q_hi = np.quantile(key, [edge_frac/2, 1 - edge_frac/2])

    def fewest(w):
        # with include_start the tested centers begin at the center of the first window, which depends on w
        mid = np.linspace(key[0] + w/2 if include_start else q_lo, q_hi, n_test)
        lo = np.searchsorted(key, mid - w/2, side="left")
        hi = np.searchsorted(key, mid + w/2, side="right")
        return (hi - lo).min()

    # the count only grows with the width -> bisection, a window of twice the full range always contains everything
    w_lo, w_hi = 0.0, 2 * (key[-1] - key[0])
    for _ in range(50):
        w = (w_lo + w_hi) / 2
        if fewest(w) >= min_count:
            w_hi = w
        else:
            w_lo = w

    return w_hi


def _slice_dict(z, rng):
    """Builds dictionary of complex spacing ratios of one slice together with their statistics

    Args:
        z (complex np.ndarray): complex spacing ratios
        rng (tuple): (lo, hi) eigenvalue size range of the slice

    Returns:
        dict: "range" (lo, hi), "z" ratios, "n" number of ratios, "mean_abs" <|r|>, "mean_cos" -<cos(arg z)> (both np.nan for an empty slice)
    """

    return {
        "range": rng,
        "z": z,
        "n": len(z),
        "mean_abs": np.abs(z).mean() if len(z) else np.nan,
        "mean_cos": -np.cos(np.angle(z)).mean() if len(z) else np.nan,
    }


def print_csr_slices(z, slices, slice_by="abs"):
    """Print a table of <|r|> and -<cos th> per slice together with the total and reference values

    Args:
        z (complex np.ndarray): all complex spacing ratios
        slices (list): slice dicts
        slice_by (str, optional): eigenvalue size measure, "abs" for |λ|, "real" for |Re λ|. Defaults to "abs"
    """

    label = _SLICE_KEYS[slice_by][1]
    print(f"complex spacing ratios sliced by {label} ({len(slices)} slices of equal width)")
    print(f"{'slice':>7} {label + ' range':>22} {'n':>8} {'<|r|>':>8} {'-<cos th>':>9}")

    for i, s in enumerate(slices):
        lo, hi = s["range"]
        rng = f"[{lo:.3f}, {hi:.3f}]"
        print(f"{i+1:>7} {rng:>22} {s['n']:>8} {s['mean_abs']:>8.4f} {s['mean_cos']:>9.4f}")

    print(f"{'total':>7} {'':>22} {len(z):>8} {np.abs(z).mean():>8.4f} {-np.cos(np.angle(z)).mean():>9.4f}")

    for name, (r_ref, c_ref) in CSR_REF.items():
        print(f"{name:>7} {'(reference)':>22} {'':>8} {r_ref:>8.4f} {c_ref:>9.4f}")


########################## COMPLEX SPACING RATIOS ##########################

def complex_spacing_ratios(evals, return_centers=False, return_nn=False, k_local=10):
    """Compute complex spacing ratios for a list/array of complex eigenvalues

    Args:
        evals (float np.array): Lindbladian eigenvalues
        return_centers (bool, optional): also return the eigenvalue each ratio was computed for. Defaults to False
        return_nn (bool, optional): also return the eigenvalues, the indices of the eigenvalue and of its nearest
            neighbour and the normalized NN distance s = NN distance / local mean spacing. Defaults to False
        k_local (int, optional): the local mean spacing is estimated from the distance to the k_local-th neighbour
            (only with return_nn). Defaults to 10

    Returns:
        float np.array: complex spacing ratios
        (float np.array, complex np.array): ratios and their eigenvalues (if return_centers)
        (float np.array, complex np.array, int np.array (n, 2), float np.array): ratios, their eigenvalues,
            [index of the eigenvalue, index of its NN] in evals and s (if return_nn)
    """

    evals = np.asarray(evals)
    pts = np.column_stack([evals.real, evals.imag])
    tree = cKDTree(pts)
    k_local = min(k_local, len(evals) - 1)
    # k=1 is self, k=2 NN, k=3 NNN, further neighbours only for the local spacing
    dists, indices = tree.query(pts, k=k_local + 1 if return_nn else 3)

    r1 = evals[indices[:, 1]] - evals
    r2 = evals[indices[:, 2]] - evals
    r1 = clean_num_error(r1)

    z = r1 / r2
    valid_mask = np.isfinite(z)
    z = z[valid_mask]

    if return_nn:
        # 2D Poisson process of density rho: pi rho d_k^2 ~ k and the mean NN spacing is 1 / (2 sqrt(rho)),
        # so the spacing comes without unfolding (the density of the spectrum varies a lot)
        s = dists[:, 1] / (dists[:, k_local] * np.sqrt(np.pi) / (2 * np.sqrt(k_local)))
        nn = np.column_stack([np.arange(len(evals)), indices[:, 1]])
        return z, evals[valid_mask], nn[valid_mask], s[valid_mask]

    if return_centers:
        return z, evals[valid_mask]

    return z



########################## SPACING STATISTICS ##########################

def level_spacings(evals, unfolding=False, degree=5):

    evals = np.sort(evals)

    if unfolding:
        evals = cut_edges(evals, 0.05)
        evals = polynomial_unfolding(evals, degree)

    # stretch the spectrum to get an exact average level density 1
    #evals = (evals - evals[0]) / (evals[-1] - evals[0]) * len(evals)

    spacings = np.diff(evals)
    #spacings = spacings[spacings > 1e-10]
    #spacings /= np.mean(spacings)  # makes ⟨s⟩ = 1

    return spacings

def normalized_nn_spacings(evals, n_smooth=3.0, edge=2.0, real_strip=2.0, normalize=True,
                           return_centers=False, full_output=False):
    """Nearest-neighbour spacings of complex eigenvalues, unfolded by the local smooth density

    A complex spectrum cannot be unfolded by a map λ -> N(λ) as a real one. Instead the distance d of every
    eigenvalue to its nearest neighbour is measured in units of the local mean level distance,
    s = d sqrt(ρ(λ)), and s is divided by its mean, so that <s> = 1.

    The smooth density ρ is a gaussian kernel estimate whose width follows the density itself,

        ρ(λ_i) = sum_{j != i} exp(-|λ_i - λ_j|^2 / 2σ_i^2) / (2π σ_i^2),    σ_i = n_smooth / sqrt(ρ(λ_i)),

    i.e. the density is smoothed over n_smooth local mean level distances everywhere (a fixed width would smooth
    over hundreds of levels in the dense parts of the spectrum and over none in the sparse ones). The eigenvalue
    itself is left out and its nearest neighbour is one of ~2π n_smooth^2 levels under the kernel, so the estimate
    hardly depends on the distance it normalizes.

    The NN distances are taken in the full spectrum. Only afterwards are eigenvalues left out of the statistics:
     - closer than edge kernel widths σ to the edge of the spectrum, where the kernel reaches outside and
       the density is underestimated. The edge are the eigenvalues with an empty sector wider than 90° among
       their nearest neighbours (the outermost layer, also around holes and isolated eigenvalues); a density
       gradient does not open such a sector, so the dense and the sparse parts of the bulk are treated alike
     - in a spectrum symmetric under complex conjugation, the eigenvalues closer than real_strip local mean
       level distances to the real axis (the real ones follow their own statistics, and the nearest neighbour
       of those next to the axis is their own mirror image), and the whole lower half-plane, which only
       repeats the spacings of the upper one

    Args:
        evals (complex np.ndarray): eigenvalues of one symmetry block
        n_smooth (float, optional): width σ of the kernel in units of the local mean level distance ρ^(-1/2),
            at least 1.5 (the edge is found among the neighbours under the kernel). Defaults to 3.0
        edge (float, optional): margin left out at the edge of the spectrum in units of σ. Defaults to 2.0
        real_strip (float, optional): half-width of the strip around the real axis left out of a conjugation
            symmetric spectrum, in units of the local mean level distance. Defaults to 2.0
        normalize (bool, optional): divide s by its mean over the eigenvalues that are kept. False returns
            d sqrt(ρ), whose mean is 1/2 for Poisson and 0.6448 for GinUE (to pool blocks before normalizing,
            or to compare parts of one spectrum). Defaults to True
        return_centers (bool, optional): also return the eigenvalue of each spacing. Defaults to False
        full_output (bool, optional): return the spacings of all eigenvalues together with the density and
            the reason why an eigenvalue was left out of the statistics. Defaults to False

    Returns:
        float np.ndarray: unfolded spacings of the eigenvalues kept in the statistics
        (float np.ndarray, complex np.ndarray): spacings and their eigenvalues (if return_centers)
        (float np.ndarray, complex np.ndarray, float np.ndarray, int np.ndarray): spacings of all eigenvalues,
            the eigenvalues, the smooth density at each of them and a flag: 0 = kept in the statistics,
            1 = left out at the edge, 2 = left out by the conjugation symmetry (if full_output)
    """

    evals = np.asarray(evals, dtype=np.complex128)
    pts = np.column_stack((evals.real, evals.imag))
    tree = cKDTree(pts)

    # neighbours within ~3σ: π (3σ)^2 ρ = 9π n_smooth^2 of them; column 0 is the eigenvalue itself
    k = min(int(np.ceil(9 * np.pi * n_smooth**2)), len(evals) - 1)
    dists, idx = tree.query(pts, k=k + 1)
    d2, r2 = dists[:, 1:]**2, dists[:, -1]**2

    # first guess from the distance to the k-th neighbour, then the width is made consistent with the density
    # it gives; the kernel is cut at the k-th neighbour, the missing tail is exact for a locally uniform density
    rho = k / (np.pi * r2)
    for _ in range(3):
        var = n_smooth**2 / rho
        rho = np.exp(-d2 / (2 * var[:, None])).sum(axis=1) / (2 * np.pi * var * (1 - np.exp(-r2 / (2 * var))))

    # widest sector without any of the 64 nearest neighbours, including the one across the cut of the angle at ±π;
    # uncorrelated bulk eigenvalues have one wider than 90° with a probability 64 * 0.75^63 ~ 1e-6
    ang = np.sort(np.angle(evals[idx[:, 1:65]] - evals[:, None]), axis=1)
    on_edge = np.maximum(np.diff(ang, axis=1).max(axis=1), 2 * np.pi - (ang[:, -1] - ang[:, 0])) > np.pi / 2

    flag = np.zeros(len(evals), dtype=int)
    if on_edge.any():
        flag[cKDTree(pts[on_edge]).query(pts)[0] <= edge * n_smooth / np.sqrt(rho)] = 1

    # every eigenvalue has its complex conjugate in the spectrum
    if tree.query(np.column_stack((evals.real, -evals.imag)))[0].max() < 1e-6 * np.abs(evals).max():
        flag[evals.imag <= real_strip / np.sqrt(rho)] = 2

    keep = flag == 0
    s = dists[:, 1] * np.sqrt(rho)

    if normalize:
        s = s / s[keep].mean()

    if full_output:
        return s, evals, rho, flag

    if return_centers:
        return s[keep], evals[keep]

    return s[keep]


def r_statistic(evals):
    evals = np.sort(evals)
    s = np.diff(evals)
    r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return np.mean(r)


def polynomial_unfolding(evals, degree, figure=True):
    """Unfolds the spectrum (smooth density given by a polynomial fit)

    Args:
        evals (float array): eigenvalues (sorted)
        degree (int): degree of the polynomial

    Returns:
        float-array: unfolded spectrum
    """
    
    p = np.polynomial.Polynomial.fit(evals, range(len(evals)), degree)

    if figure:
        plt.plot(evals, range(len(evals)), label="Data")
        plt.plot(*p.linspace(), label=f"Polynomial of degree {degree}")
        plt.title("Polynomial Unfolding")
        plt.legend()
        plt.show()

    return p(evals)

def cut_edges(evals, edge_frac):
    """Removes eigenvalues from the spectrum edge

    Args:
        evals (float array): eigenvalues
        edge_frac (float): fraction 0.0-0.5 of eigenvalues to remove from each side of the spectrum

    Returns:
        float array: cut spectrum
    """

    num_states = int(np.floor(len(evals)*edge_frac))
    return evals[num_states : -num_states]

########################## USEFUL FUNCS ##########################

def remove_near_duplicates(evals, eps=1e-8):
    """Remove eigenvalues that are closer than eps in the complex plane."""
    evals = np.asarray(evals, dtype=np.complex128)
    pts = np.column_stack([evals.real, evals.imag])
    tree = cKDTree(pts)
    pairs = tree.query_pairs(eps)
    
    to_remove = set()
    for i, j in pairs:
        # remove one of each nearly identical pair (e.g., keep lower index)
        to_remove.add(j if np.abs(evals[j]) >= np.abs(evals[i]) else i)
    
    mask = np.ones(len(evals), dtype=bool)
    mask[list(to_remove)] = False
    cleaned = evals[mask]
    return cleaned, len(to_remove)

def poisson(s):
    return np.exp(-s)

def poisson2d(s):
    """NN spacing distribution of uncorrelated points in the plane, P(s) = π/2 s exp(-π s^2 / 4) (unit mean spacing)"""
    return np.pi/2 * s * np.exp(-np.pi/4 * s**2)

def wigner(s):
    return np.pi/2 * s * np.exp(-np.pi/4 * s**2)

def p_ginUE(s, K=50, J=50, unit_mean=True):
    """NN spacing distribution of the Ginibre unitary ensemble

        p(s) = product_k(Γ(1+k, s^2) / k!) sum_j(2 s^(2j+1) e^(-s^2) / Γ(1+j, s^2)),

    for eigenvalues of density 1/π, where the mean spacing is sbar = 1.1429. With unit_mean the distribution
    of the spacing with unit mean is returned, P(s) = sbar p(sbar s), the one to compare unfolded spacings with.

    Args:
        s (float or np.ndarray): spacings
        K (int, optional): # of factors of the (infinite) product, enough for s^2 << K. Defaults to 50.
        J (int, optional): # of terms of the (infinite) sum, enough for s^2 << J. Defaults to 50.
        unit_mean (bool, optional): rescale to unit mean spacing. Defaults to True.

    Returns:
        float np.ndarray: probability density at s
    """

    s = np.asarray(s, dtype=float)

    if unit_mean:
        # mean spacing by the trapezoid rule, p is negligible above s = 3
        x = np.linspace(0, 5, 2001)
        xp = x * p_ginUE(x, K, J, unit_mean=False)
        sbar = np.sum((xp[1:] + xp[:-1]) * np.diff(x)) / 2
        return sbar * p_ginUE(sbar * s, K, J, unit_mean=False)

    s2 = s[..., None]**2
    n = np.arange(1, max(K, J) + 1)
    q = special.gammaincc(1 + n, s2) # Γ(1+n, s^2) / n!

    # the terms of the sum through their logarithm, s^(2j+1) / j! alone overflows;
    # far in the tail the product underflows to 0 and the terms to 0 / 0, the density there is 0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        terms = np.exp((2 * n[:J] + 1) * np.log(s[..., None]) - s2 - special.gammaln(1 + n[:J]) - np.log(q[..., :J]))
        p = np.prod(q[..., :K], axis=-1) * 2 * terms.sum(axis=-1)

    return np.nan_to_num(p)

