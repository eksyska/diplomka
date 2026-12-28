import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy import stats, spatial, special

from math_funcs import *
from models import *
from outputs import *

########################## BLOCK SPLITTING ##########################

def evals_from_blocks(blocks, save_path=None):
    """Diagonalize prebuilt blocks

    Args:
        blocks (dict): label -> np.ndarray block matrix
        save_path (str, optional): .npz file for the eigenvalues (see save_block_evals). Defaults to None (not stored)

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

    return np.concatenate(list(block_evals.values()))


def csr_from_evals(block_evals, csr_func, n_slices=None, width=None, step=None, slice_by="abs", min_count=200,
                   mark=None):
    """Complex spacing ratios of every block, pooled; optionally sliced or windowed by eigenvalue size

    The ratios are computed on the full spectrum of each block, the slicing comes afterwards.

    Args:
        block_evals (dict): label -> eigenvalues
        csr_func (callable): eigenvalues -> ratios; for slicing it must accept return_centers=True
        n_slices (int, optional): # of slices of equal width. Defaults to None (no slicing)
        width (float or str, optional): sliding window width or "auto" (see window_csr). Defaults to None (no window)
        step (float, optional): step of the window center. Defaults to None (width/4)
        slice_by (str, optional): "abs" |λ|, "real" |Re λ| or "rank" of |λ|. Defaults to "abs"
        min_count (int, optional): windows with fewer ratios give np.nan. Defaults to 200
        mark (float, optional): also the fraction of |z| < mark per window. Defaults to None

    Returns:
        np.ndarray: pooled ratios (no n_slices, no width)
        (np.ndarray, list): pooled ratios and slice dicts (n_slices, see slice_csr)
        (np.ndarray, dict): pooled ratios and window dict (width, see window_csr)
    """

    sliced = n_slices is not None or width is not None

    all_ratios = []
    all_centers = []

    for evals in block_evals.values():

        if len(evals) < 3:
            continue

        if not sliced:
            result = csr_func(evals)
            ratios = (result[0] if isinstance(result, tuple) else result).ravel()

        else:
            # keep the eigenvalue of each ratio for the slicing / windowing
            ratios, centers = csr_func(evals, return_centers=True)
            ratios = ratios.ravel()
            all_centers.append(centers.ravel())

        all_ratios.append(ratios)

    pooled = np.concatenate(all_ratios)

    if not sliced:

        print(f"pooled <|r|> = {np.abs(pooled).mean():.4f}")
        print(f"pooled -<cos(arg(z))> = {-np.cos(np.angle(pooled)).mean():.4f}")

        return pooled

    centers = np.concatenate(all_centers)

    if n_slices is not None:
        slices = slice_csr(pooled, centers, n_slices, slice_by=slice_by)
        print_csr_slices(pooled, slices, slice_by=slice_by)
        return pooled, slices

    window = window_csr(pooled, centers, width, step=step, slice_by=slice_by, min_count=min_count, mark=mark)
    print(f"sliding window over {_SLICE_KEYS[slice_by][1]}: width = {window['width']:.4g}, step = {window['step']:.4g}, "
          f"{len(window['center'])} windows, {np.sum(window['n'] >= min_count)} with >= {min_count} ratios")
    print(f"pooled <|r|> = {np.abs(pooled).mean():.4f}")
    print(f"pooled -<cos(arg(z))> = {-np.cos(np.angle(pooled)).mean():.4f}")
    return pooled, window


# "rank": fraction of eigenvalues with a smaller |λ| (0 to 1), a window of fixed width holds as many ratios everywhere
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

# reference values (<s^2>, <d sqrt(ρ)>) of the unfolded NN spacings (see normalized_nn_spacings)
SPACING_REF = {
    "GinUE":   (1.0875, 0.6448),
    "Poisson": (4/np.pi, 0.5),
}


def slice_csr(z, centers, n_slices, slice_by="abs"):
    """Splits the ratios into n_slices slices of equal width in the size of their eigenvalue

    Args:
        z (complex np.ndarray): complex spacing ratios
        centers (complex np.ndarray): eigenvalue of each ratio
        n_slices (int): # of slices
        slice_by (str, optional): "abs" |λ|, "real" |Re λ| or "rank" of |λ|. Defaults to "abs"

    Returns:
        list: one dict per slice with keys "range" (lo, hi), "z", "n", "mean_abs", "mean_cos"
    """

    key = _SLICE_KEYS[slice_by][0](np.asarray(centers))
    edges = np.linspace(key.min(), key.max(), n_slices + 1)

    # slice index 0 .. n_slices-1, the last edge is included in the last slice
    idx = np.searchsorted(edges[1:-1], key, side="right")

    return [_slice_dict(z[idx == i], (edges[i], edges[i+1])) for i in range(n_slices)]


def window_csr(z, centers, width, step=None, slice_by="abs", min_count=200, edge_frac=0.05, mark=None):
    """<|r|> and -<cos θ> in a sliding window of eigenvalue sizes, centers from the smallest to the largest size

    z can also be unfolded NN spacings (normalized_nn_spacings(..., normalize=False)): "mean_abs" is then their mean.

    Args:
        z (complex np.ndarray): complex spacing ratios
        centers (complex np.ndarray): eigenvalue of each ratio
        width (float or str): window width, or "auto" (see auto_window_width)
        step (float, optional): step of the window center. Defaults to None (width/4)
        slice_by (str, optional): "abs" |λ|, "real" |Re λ| or "rank" of |λ|. Defaults to "abs"
        min_count (int, optional): windows with fewer ratios give np.nan. Defaults to 200
        edge_frac (float, optional): edge fraction ignored by width="auto". Defaults to 0.05
        mark (float, optional): also the fraction of |z| < mark per window. Defaults to None

    Returns:
        dict: "center", "n", "mean_abs", "mean_cos" (per window), "width", "step", "slice_by", "key_max" (largest size),
            "key", "z", "evals" (sizes, ratios, eigenvalues sorted by size), "mark", "frac_mark" (None without mark)
    """

    key = _SLICE_KEYS[slice_by][0](np.asarray(centers))
    order = np.argsort(key)
    key = key[order]

    if width == "auto":
        width = auto_window_width(key, min_count, edge_frac=edge_frac)

    if step is None:
        step = width / 4

    # cumulative sums with a leading 0, sum over sorted indices [lo, hi) = cs[hi] - cs[lo]
    cs_abs = np.concatenate([[0.0], np.cumsum(np.abs(z[order]))])
    cs_cos = np.concatenate([[0.0], np.cumsum(-np.cos(np.angle(z[order])))])

    # the first window is centered at the smallest size
    mid = np.arange(key[0], key[-1] + step/2, step)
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


def auto_window_width(key, min_count, edge_frac=0.05, n_test=500):
    """Smallest window width with at least min_count ratios in every window centered in the bulk

    The bulk lies between the edge_frac/2 and 1 - edge_frac/2 quantiles of the sizes.

    Args:
        key (np.ndarray): sorted eigenvalue sizes of the ratios
        min_count (int): required # of ratios in a window
        edge_frac (float, optional): fraction of ratios at the edges that is ignored. Defaults to 0.05
        n_test (int, optional): # of tested window centers. Defaults to 500

    Returns:
        float: window width
    """

    if len(key) < min_count:
        raise ValueError(f"only {len(key)} ratios in total, less than min_count = {min_count}")

    q_lo, q_hi = np.quantile(key, [edge_frac/2, 1 - edge_frac/2])
    mid = np.linspace(q_lo, q_hi, n_test)

    def fewest(w):
        lo = np.searchsorted(key, mid - w/2, side="left")
        hi = np.searchsorted(key, mid + w/2, side="right")
        return (hi - lo).min()

    # bisection: the count grows with the width, twice the full range holds everything
    w_lo, w_hi = 0.0, 2 * (key[-1] - key[0])
    for _ in range(50):
        w = (w_lo + w_hi) / 2
        if fewest(w) >= min_count:
            w_hi = w
        else:
            w_lo = w

    return w_hi


def _slice_dict(z, rng):
    """Dict of the ratios of one slice and their statistics

    Args:
        z (complex np.ndarray): complex spacing ratios
        rng (tuple): (lo, hi) size range of the slice

    Returns:
        dict: "range", "z", "n", "mean_abs" <|r|>, "mean_cos" -<cos θ> (np.nan for an empty slice)
    """

    return {
        "range": rng,
        "z": z,
        "n": len(z),
        "mean_abs": np.abs(z).mean() if len(z) else np.nan,
        "mean_cos": -np.cos(np.angle(z)).mean() if len(z) else np.nan,
    }


def print_csr_slices(z, slices, slice_by="abs"):
    """Prints <|r|> and -<cos θ> per slice, of all ratios and the reference values

    Args:
        z (complex np.ndarray): all complex spacing ratios
        slices (list): slice dicts
        slice_by (str, optional): as in slice_csr. Defaults to "abs"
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
    """Complex spacing ratios z = (λ_NN - λ) / (λ_NNN - λ)

    Args:
        evals (complex np.ndarray): eigenvalues
        return_centers (bool, optional): also return the eigenvalue of each ratio. Defaults to False
        return_nn (bool, optional): also return the eigenvalues, the index pairs (eigenvalue, NN) and
            s = NN distance / local mean spacing. Defaults to False
        k_local (int, optional): neighbour that sets the local mean spacing (return_nn only). Defaults to 10

    Returns:
        complex np.ndarray: ratios
        (complex np.ndarray, complex np.ndarray): ratios and their eigenvalues (return_centers)
        (complex np.ndarray, complex np.ndarray, int np.ndarray (n, 2), float np.ndarray): ratios, eigenvalues,
            index pairs and s (return_nn)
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
        # local mean NN spacing 1 / (2 sqrt(ρ)), ρ = k_local / (π d_k^2) from the k_local-th neighbour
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
    """Nearest-neighbour spacings of complex eigenvalues, unfolded by the local density (<s> = 1)

    s = d sqrt(ρ), d the NN distance, ρ a Gaussian kernel density over n_smooth mean level distances.
    Eigenvalues at the spectrum edge (and, for a conjugation-symmetric spectrum, near the real axis and in
    the lower half-plane) are left out of the statistics.

    Args:
        evals (complex np.ndarray): eigenvalues of one block
        n_smooth (float, optional): kernel width in mean level distances, >= 1.5. Defaults to 3.0
        edge (float, optional): margin left out at the edge, in kernel widths. Defaults to 2.0
        real_strip (float, optional): half-width of the strip left out around the real axis, in mean level
            distances. Defaults to 2.0
        normalize (bool, optional): divide s by its mean (False: d sqrt(ρ), e.g. to pool blocks first). Defaults to True
        return_centers (bool, optional): also return the eigenvalue of each spacing. Defaults to False
        full_output (bool, optional): return all eigenvalues with density and flag (below). Defaults to False

    Returns:
        float np.ndarray: spacings of the kept eigenvalues
        (float np.ndarray, complex np.ndarray): spacings and their eigenvalues (return_centers)
        (float np.ndarray, complex np.ndarray, float np.ndarray, int np.ndarray): s, eigenvalues, ρ and flag of all
            eigenvalues: 0 kept, 1 edge, 2 conjugation symmetry (full_output)
    """

    evals = np.asarray(evals, dtype=np.complex128)
    pts = np.column_stack((evals.real, evals.imag))
    tree = cKDTree(pts)

    # neighbours within ~3σ: π (3σ)^2 ρ = 9π n_smooth^2 of them; column 0 is the eigenvalue itself
    k = min(int(np.ceil(9 * np.pi * n_smooth**2)), len(evals) - 1)
    dists, idx = tree.query(pts, k=k + 1)
    d2, r2 = dists[:, 1:]**2, dists[:, -1]**2

    # first guess from the k-th neighbour, then self-consistent; (1 - exp(...)) corrects the kernel cut at the k-th
    rho = k / (np.pi * r2)
    for _ in range(3):
        var = n_smooth**2 / rho
        rho = np.exp(-d2 / (2 * var[:, None])).sum(axis=1) / (2 * np.pi * var * (1 - np.exp(-r2 / (2 * var))))

    # edge: an empty sector wider than 90° among the 64 nearest neighbours (also the one across ±π)
    ang = np.sort(np.angle(evals[idx[:, 1:65]] - evals[:, None]), axis=1)
    on_edge = np.maximum(np.diff(ang, axis=1).max(axis=1), 2 * np.pi - (ang[:, -1] - ang[:, 0])) > np.pi / 2

    flag = np.zeros(len(evals), dtype=int)
    if on_edge.any():
        flag[cKDTree(pts[on_edge]).query(pts)[0] <= edge * n_smooth / np.sqrt(rho)] = 1

    # conjugation-symmetric spectrum: the strip around the real axis and the lower half-plane are left out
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
        # of each pair the one with the larger |λ| goes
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
    """NN spacing distribution of GinUE, p(s) = prod_k(Γ(1+k, s^2) / k!) sum_j(2 s^(2j+1) e^(-s^2) / Γ(1+j, s^2))

    p is for density 1/π (mean spacing 1.1429); unit_mean gives P(s) = sbar p(sbar s) with <s> = 1.

    Args:
        s (float or np.ndarray): spacings
        K (int, optional): # of factors of the product, enough for s^2 << K. Defaults to 50.
        J (int, optional): # of terms of the sum, enough for s^2 << J. Defaults to 50.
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

    # the terms through their logarithm (s^(2j+1) / j! overflows); 0 / 0 far in the tail becomes 0 (nan_to_num)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        terms = np.exp((2 * n[:J] + 1) * np.log(s[..., None]) - s2 - special.gammaln(1 + n[:J]) - np.log(q[..., :J]))
        p = np.prod(q[..., :K], axis=-1) * 2 * terms.sum(axis=-1)

    return np.nan_to_num(p)

