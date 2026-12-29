import numpy as np
import os
import ast
from models import *
from basis_models import *


###################################### EIGENVALUE STORAGE ######################################

def save_block_evals(path, block_evals, params):
    """Stores the eigenvalues of all blocks with their sector labels to one .npz file

    Written to a temporary file and renamed, so an interrupted run leaves no half-written file.

    Args:
        path (str): .npz file
        block_evals (dict): sector label -> eigenvalues
        params (dict): parameters stored with the eigenvalues (scalars or strings)
    """

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"

    labels = list(block_evals.keys())

    with open(tmp, "wb") as fh:
        np.savez(fh,
                 evals=np.concatenate([block_evals[k] for k in labels]),
                 block_sizes=np.array([len(block_evals[k]) for k in labels]),
                 sectors=np.array([repr(k) for k in labels]),
                 **params)
        fh.flush()
        os.fsync(fh.fileno())

    os.replace(tmp, path)


def load_block_evals(path):
    """Loads a file stored by save_block_evals

    Returns:
        (dict, dict): sector label (tuple) -> eigenvalues, and the stored parameters
    """

    with np.load(path) as data:
        splits = np.cumsum(data["block_sizes"])[:-1]
        sectors = [ast.literal_eval(k) for k in data["sectors"].tolist()]
        block_evals = dict(zip(sectors, np.split(data["evals"], splits)))
        params = {k: data[k].item() for k in data.files if k not in ("evals", "block_sizes", "sectors")}

    return block_evals, params
