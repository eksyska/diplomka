import numpy as np
from scipy.spatial import cKDTree
from scipy import special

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


def csr_from_evals(block_evals, width=None, step=None, slice_by="abs", min_count=200, mark=None):
    """Complex spacing ratios of every block, pooled; optionally sliced or windowed by eigenvalue size

    The ratios are computed on the full spectrum of each block, the slicing comes afterwards.

    Args:
        block_evals (dict): label -> eigenvalues
        width (float or str, optional): sliding window width or "auto" (see window_csr). Defaults to None (no window)
        step (float, optional): step of the window center. Defaults to None (width/4)
        slice_by (str, optional): "abs" |λ|, "real" |Re λ| or "rank" of |λ|. Defaults to "abs"
        min_count (int, optional): windows with fewer ratios give np.nan. Defaults to 200
        mark (float, optional): also the fraction of |z| < mark per window. Defaults to None

    Returns:
        np.ndarray: pooled ratios (no width)
        (np.ndarray, dict): pooled ratios and window dict (width, see window_csr)
    """

    sliced = width is not None

    all_ratios = []
    all_centers = []

    for evals in block_evals.values():

        if len(evals) < 3:
            continue

        # keep the eigenvalue of each ratio for the slicing / windowing
        ratios, centers = complex_spacing_ratios(evals, return_centers=True)
        all_ratios.append(ratios.ravel())
        all_centers.append(centers.ravel())

    pooled = np.concatenate(all_ratios)

    if not sliced:
        return pooled

    centers = np.concatenate(all_centers)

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


def window_csr(z, centers, width, step=None, slice_by="abs", min_count=200, edge_frac=0.05, mark=None):
    """<|r|> and -<cos θ> in a sliding window of eigenvalue sizes, centers from the smallest to the largest size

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

