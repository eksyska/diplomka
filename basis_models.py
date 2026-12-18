import numpy as np
import scipy.sparse as sp
import qutip as qt
import itertools

from math_funcs import *



###################################### STATE CLASSES ######################################

class SymState:
    """Eigenstate of translation (and optionally parity)
    """

    def __init__(self, fock_states, coeffs, k, p=None):
        self.fock_states = tuple(fock_states)
        self.coeffs = np.asarray(coeffs, dtype=complex)
        self.k = k
        self.p = p
        self.n = sum(self.fock_states[0])
    
    def __repr__(self):
        string = ""
        for f_s in self.fock_states:
            string = f"{string} {str(f_s)}"
        return f"SymState(k={self.k}, p={self.p}): {string}"


class StateL:
    """Represents a state on Liouville space
    """

    def __init__(self, ket, bra):
        """
        Args:
            self.ket (SymState)
            self.bra (SymState)
        """
        self.ket = ket
        self.bra = bra
    
    @property
    def L(self):
        return len(self.ket.fock_states[0])

    @property
    def kappa(self):
        return (self.ket.k - self.bra.k) % self.L

    @property
    def N_i(self):
        return sum(self.ket.fock_states[0])

    @property
    def N_j(self):
        return sum(self.bra.fock_states[0])
    
    @property
    def M(self):
        return self.N_i - self.N_j

    def __repr__(self):
        return f"\nStateL(kappa={self.kappa}):\n ket: {self.ket} \n bra: {self.bra})"


class SymStateL:

    def __init__(self, states, coeffs, kappa, pi=None):
        self.states = tuple(states)
        self.coeffs = np.asarray(coeffs, dtype=complex)
        self.kappa = kappa
        self.pi = pi
        self.N_i = states[0].N_i
        self.N_j = states[0].N_j
        self.M = states[0].M

    def __str__(self):
        return (
            f"\n\nSYM STATE L (kappa={self.kappa}, pi={self.pi}):\n{self.states}"
        )
    
    __repr__ = __str__

    def to_sparse(self, fock_to_idx, dim, bra_fock_to_idx=None, dim_bra=None):
        """Vectorizes a SymStateL as a sparse (dim * dim_bra) column (row-major).

        Args:
            fock_to_idx (dict): ket Fock state -> index
            dim (int): ket basis dimension
            bra_fock_to_idx (dict, optional): bra Fock state -> index (default: same as ket)
            dim_bra (int, optional): bra basis dimension (default: dim)
        """
        if bra_fock_to_idx is None:
            bra_fock_to_idx = fock_to_idx
        if dim_bra is None:
            dim_bra = dim

        rows, data = [], []
        for state_l, coeff_l in zip(self.states, self.coeffs):
            ket, bra = state_l.ket, state_l.bra
            for f_k, c_k in zip(ket.fock_states, ket.coeffs):
                i = fock_to_idx[f_k]
                ket_val = coeff_l * c_k
                for f_b, c_b in zip(bra.fock_states, bra.coeffs):
                    j = bra_fock_to_idx[f_b]
                    rows.append(i * dim_bra + j)
                    data.append(ket_val * np.conj(c_b))

        v = sp.coo_matrix((data, (rows, [0] * len(rows))),
                          shape=(dim * dim_bra, 1), dtype=complex).tocsc()
        
        norm = np.sqrt(np.sum(np.abs(v.data) ** 2))
        if norm > 1e-12:
            v = v / norm
        return v


###################################### BASIS BUILDERS ######################################   

def build_bose_basis(L, N, n_cut, fixed_N=True, n_local_max=None):
    """Builds Bose basis in Fock space

    Args:
        L (int): number of sites
        N (int): total number of excitations
        n_cut (int): maximum number of excitations in a basis state (numerics)
        fixed_N (bool, optional): TRUE if all basis states have conserved # of excitations. Defaults to True.
        n_local_max (int): site cutoff. Default to None

    Returns:
        list: basis states (int tuples)
    """

    if n_local_max is None:
        n_local_max = N 

    all_configs = itertools.product(range(n_local_max+1), repeat=L)

    if fixed_N:
        basis = build_fixed_N_basis(L, N, n_local_max=n_local_max)

    else:
        basis = [cfg for cfg in all_configs if sum(cfg) <= n_cut]

    return basis


def build_fixed_N_basis(L, n, n_local_max=None):
    """Builds Bose basis in Fock space with sum_i n_i = n exactly. Generated recursively.

    Args:
        L (int): number of sites
        n (int): total number of excitations
        n_local_max (int): site cutoff. Defaults to None

    Returns:
        list: basis states (int tuples)
    """

    cap = n if n_local_max is None else min(n_local_max, n)
    basis = []

    def rec(prefix, remaining, sites_left):

        if sites_left == 1:
            if remaining <= cap:
                basis.append(tuple(prefix + [remaining]))
            return
        
        lo = max(0, remaining - cap * (sites_left - 1))  # the rest must be able to hold the remainder
        for x in range(lo, min(cap, remaining) + 1):
            rec(prefix + [x], remaining - x, sites_left - 1)

    rec([], n, L)

    return basis


def build_ket_orbits(fock_basis):
    """Find all translation orbits of single Fock states.
 
    Args:
        fock_basis (list of tuples): Fock basis states
 
    Returns:
        ket_orbits (list of lists): each entry is the orbit [s, T(s), T²(s), ...]
        ket_orbit_of (dict): state -> (orbit_index, position_within_orbit)
    """
    ket_orbits = []
    visited = set()

    for s in fock_basis:

        if s in visited:
            continue
        orb = []
        cur = s

        while True:
            orb.append(cur)
            visited.add(cur)
            cur = translate(cur)
            if cur == s:
                break

        # set ordering of the orbit (by rotating the list, largest state is first)
        max_idx = max(range(len(orb)), key=lambda i: orb[i])
        orb = orb[max_idx:] + orb[:max_idx]
        ket_orbits.append(orb)

    return ket_orbits


def build_translation_basis(fock_basis):
    """Builds translation invariant basis in Fock space

    Args:
        fock_basis (list of tuples): Fock basis states

    Returns:
        list of SymStates: translation invariant basis states in Fock space
    """

    L = len(fock_basis[0])
    orbits = build_ket_orbits(fock_basis)

    basis = []

    for orbit in orbits:

        period = len(orbit)

        for m in range(period):

            k = m * L // period

            coeffs = np.exp(2j * np.pi * k * np.arange(period) / L) / np.sqrt(period)
            basis.append(SymState(orbit, coeffs, k))

    return basis


def build_sym_L_basis(fock_basis, use_parity=True, N_pairs=None):
    """Builds translation and parity invariant basis in Lioville space

    The parity maps κ -> -κ, so only the sectors κ = 0 (and κ = L/2 for even L) get parity states (pi = ±1),
    the states of the other sectors are plain translation states (pi = None). Inside a sector the parity states
    are a unitary change of the translation basis: the sector gives the same eigenvalues with any rates,
    it splits into two independent blocks π = ±1 only where the parity is a symmetry.

    Args:
        fock_basis (list of tuples or dict): Fock basis states, or n -> fixed-N Fock basis (strong N symmetry,
            BoseHubbard.build_basis_by_N): the ket is then taken from the N_i basis and the bra from the N_j basis
        use_parity (bool): Basis will be parity symmetric. Defaults to True
        N_pairs (iterable of (N_i, N_j), optional): pairs to build if fock_basis is a dict. Defaults to None
            (all pairs of the dict)

    Returns:
        list of SymStateL: translation and parity invariant basis states in Lioville space
    """

    # translation bases of the kets and the bras: n -> basis, pairs (n of the ket, n of the bra)
    if isinstance(fock_basis, dict):
        t_bases = {n: build_translation_basis(b) for n, b in fock_basis.items() if len(b) > 0}
        if N_pairs is None or len(N_pairs) == 0:
            pairs = [(a, b) for a in t_bases for b in t_bases]
        else:
            pairs = [(int(a), int(b)) for a, b in N_pairs if int(a) in t_bases and int(b) in t_bases]
    else:
        t_bases = {None: build_translation_basis(fock_basis)}
        pairs = [(None, None)]

    if not t_bases:
        return []

    L = len(next(iter(t_bases.values()))[0].fock_states[0]) # read L from the first Fock state of the first basis

    if not use_parity:
        # no parity handling -> returns here, else continues with building parity symmetric Lioville basis
        return [
            SymStateL((StateL(ket, bra),), (1,), (ket.k - bra.k) % L, pi=None)
            for a, b in pairs
            for ket in t_bases[a]
            for bra in t_bases[b]
        ]

    # the parity keeps the number of bosons, the partner of a state is in the same basis
    t_lookup = {_key(ts): ts for t_basis in t_bases.values() for ts in t_basis}

    def parity_partner(sym_state):
        """Find the parity partner in translation invariant basis

        Args: 
            sym_state (SymState): translation invariant state to invert
            t_basis (list of SymStates): translation invariant basis states on Fock space
            L (int): number of sites

        Returns:
            partner (Symstate): parity partner to the original state
            phase (float): phase changed by inverting
        """

        inv_states = [invert(s) for s in sym_state.fock_states]
        target_key = (frozenset(inv_states), (-sym_state.k) % L)
        partner = t_lookup[target_key]

        naive_map = dict(zip(inv_states, sym_state.coeffs))
        partner_map = dict(zip(partner.fock_states, partner.coeffs))
        ref = partner.fock_states[0]
        phase = naive_map[ref] / partner_map[ref]

        return partner, phase

    sym_statesL = []
    seen = set()
    special_kappa = {0, L // 2} if L % 2 == 0 else {0} # kappa != 0 and kappa != L/2 (if L even)

    for a, b in pairs:

        for ket in t_bases[a]:

            ket_key = _key(ket)

            for bra in t_bases[b]:

                bra_key = _key(bra)
                pair_key = (ket_key, bra_key)
                if pair_key in seen:
                    continue

                kappa = (ket.k - bra.k) % L
                s_l = StateL(ket, bra)

                if kappa not in special_kappa:

                    sym_statesL.append(SymStateL((s_l,), (1,), kappa, pi=None))
                    seen.add(pair_key)
                    continue

                # kappa == 0 or kappa == L/2 (if L even)

                # find inverted state among translation symmetric states
                ket_partner, ket_phase = parity_partner(ket)
                bra_partner, bra_phase = parity_partner(bra)
                inv_key = (_key(ket_partner), _key(bra_partner))
                total_phase = ket_phase * np.conj(bra_phase)

                if inv_key == pair_key:
                    # parity maps the state on itself

                    p = 1 if total_phase.real > 0 else -1
                    sym_statesL.append(SymStateL((s_l,), (1,), kappa, pi=p))
                    seen.add(pair_key)

                else:
                    # parity maps the state on a different translation state

                    inv = StateL(ket_partner, bra_partner)
                    for p in (-1, 1):
                        coeffs = [1/np.sqrt(2), p * total_phase / np.sqrt(2)]
                        sym_statesL.append(SymStateL([s_l, inv], coeffs, kappa, pi=p))
                    seen.add(pair_key)
                    seen.add(inv_key)

    return sym_statesL


def _key(ss):
    """Hashable key to compare Symstates
    
    Args:
        ss (SymState)
    
    Returns:
        tuple (fock_states, k)
    """
    return (frozenset(ss.fock_states), ss.k)


###################################### SYMMETRY OPERATORS ######################################

def translate(state):
    """Translates a state

    Args:
        state (int tuple or list): input state

    Returns:
        tuple: translated state (int tuple)
    """

    state = tuple(state)
    return tuple(state[-1:] + state[:-1])


def invert(state):
    """Reflects a state"""
    state = tuple(state)
    return tuple(state[::-1])

