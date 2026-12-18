"""
The computations of the thesis: scans of data.py over the (U, g_circ_p) plane and single points of the big systems,
each defined once below (RUNS, POINTS) and started by its name:

    python runs.py <run> [sbatch options]                       a scan of RUNS, e.g. python runs.py L3N8
    python runs.py point|point4 <U> <γ+> <γ-> [sbatch options]  one point of L = 3, N = 22 or L = 4, N = 10
    python runs.py merge                                        Slurm: CSV rows of the array tasks -> one CSV per scan
    python runs.py evals                                        sectors κ of the points -> one file per point in data/evals

Where they are computed is set by run_on below:
- local: on this computer, in this terminal. data.py goes through the whole grid in one process, one point after
  another (a point of POINTS: one sector κ after another, then evals). Every point is stored as soon as it is
  computed and finished points are skipped, so an interrupted run continues when the same command is given again.
- slurm: as jobs of a Slurm cluster, started on its login node with the Python environment active (the jobs use the
  same Python). A scan is one job array whose tasks share the grid (run_scan in data.py), a point is one job per
  sector κ. The results are the same files as from a local run. chimera/README.md describes the whole procedure
  on the MFF UK cluster Chimera.
"""

import os
import re
import sys
import glob
import shutil
import subprocess

from config import CONFIGS


################## WHERE THE COMPUTATIONS RUN ##################

# "local": on this computer, "slurm": as jobs of a Slurm cluster (started on its login node),
# "auto": slurm where the command sbatch exists (the login node of a cluster), local everywhere else.
# With "auto" the same file works on the laptop and on the cluster.
run_on = "auto"

# slurm: partition of the jobs. Chimera: ffa (at most 12 h); ffa-preempt covers the whole cluster, but the owner of
# its nodes can stop a job there (the same command sent again continues the run)
partition = "ffa"


################## RUNS ##################

# name: (arguments of data.py, number of Slurm array tasks, Slurm --time, Slurm --mem); a local run uses only the arguments.
# --U, --g: start, stop, number of points of np.linspace (U, g_circ_p); the settings not given are taken from data.py.
# The grids are U = linspace(-20, 0, 81) x g_circ_p = linspace(γ-, γ- + 5, 81) or their subsets (41 or 21 points),
# so a run can be refined later and the finished points are reused.
#
# Slurm: array task i of n computes the grid points k with k % n == i. Never change n of an unfinished run, it decides
# which points a task computes. The tasks are sized to <= ~70 min at laptop speed (one core, per point: L3N8 6 s,
# L3N11 104 s, L3N14 835 s, L4N7 547 s, L4N8 ~1 h estimated; the Chimera test node was ~7x faster, but the nodes
# differ) and the time limit covers even that. Peak memory: L3N14 1.6 GB, L4N7 1.0 GB, L3N11 < 0.5 GB,
# L4N8 ~3.5 GB (estimated); --mem has a margin of ~2x.
RUNS = {
    # 9 points of L3N11gm2 (reused by it), checks the environment and the time per point
    "test":      ("--L 3 --N 11 --g_circ_m 2 --U -20 0 3 --g 2 7 3",  3,   "0:30:00", "1G"),

    # L = 3, comparison of sizes (N = 8, 11, 14 have the same N mod 3)
    # 6561 points: 20 tasks x 329 points
    "L3N8":      ("--L 3 --N 8 --U -20 0 81 --g 0 5 81",              20,  "1:30:00", "1G"),
    # 6561 points: 200 tasks x 33 points
    "L3N11":     ("--L 3 --N 11 --U -20 0 81 --g 0 5 81",             200, "1:30:00", "1G"),
    # 41 x 41 = 1681 points: 420 tasks x <= 5 points
    "L3N14":     ("--L 3 --N 14 --U -20 0 41 --g 0 5 41",             420, "1:30:00", "3G"),
    # refinement of L3N14 to 81 x 81 = 6561 points (1681 done by L3N14): 999 tasks x <= 7 points (4 to 6 to compute,
    # 6 x 835 s = 84 min at laptop speed -> 2 h). The number of tasks is odd: the finished points all have an even
    # index in the grid, with an even number of tasks they would all be in the even tasks and the odd tasks would get
    # only new points. It stays below 1001, the default limit of Slurm for --array. The eigenvalue folder grows from
    # ~0.4 GB to ~1.5 GB.
    "L3N14fine": ("--L 3 --N 14 --U -20 0 81 --g 0 5 81",             999, "2:00:00", "3G"),

    # L = 4, N = 7: 41 x 41 = 1681 points (441 from an older scan if uploaded): 280 tasks x <= 7 points
    "L4N7":      ("--L 4 --N 7 --U -20 0 41 --g 0 5 41",              280, "1:30:00", "2G"),
    # refinement of L4N7 to 81 x 81 = 6561 points (1681 done by L4N7): 820 tasks x <= 9 points (~6 to compute)
    "L4N7fine":  ("--L 4 --N 7 --U -20 0 81 --g 0 5 81",              820, "1:30:00", "2G"),
    # L = 4, N = 8: 21 x 21 = 441 points: 441 tasks x 1 point (time and memory not measured: check the first tasks)
    "L4N8":      ("--L 4 --N 8 --U -20 0 21 --g 0 5 21",              441, "1:30:00", "6G"),
    # refinement of L4N8 to 41 x 41 (1240 more points): 841 tasks x <= 2 points
    "L4N8fine":  ("--L 4 --N 8 --U -20 0 41 --g 0 5 41",              841, "3:00:00", "6G"),

    # γ- = 2, γ+ from 2 to 7, 6561 points: 200 tasks x 33 points
    "L3N11gm2":  ("--L 3 --N 11 --g_circ_m 2 --U -20 0 81 --g 2 7 81", 200, "1:30:00", "1G"),
    # γ- = 4, γ+ from 4 to 9, 6561 points: 200 tasks x 33 points
    "L3N11gm4":  ("--L 3 --N 11 --g_circ_m 4 --U -20 0 81 --g 4 9 81", 200, "1:30:00", "1G"),
}


################## POINTS ##################

# Single points of the big systems, stored in data/evals like the files of test.py:
#   python runs.py point <U> <γ+> <γ->,  e.g. python runs.py point -5 2.5 2  (U = -5, γ+ = 2.5, γ- = 2)
# name: (L, N, Slurm --time, Slurm --mem). Every sector κ is computed by itself, so only one dense block is in memory:
# locally one sector after another, on Slurm one job each. `python runs.py evals` then joins the sectors of every point
# into one file (a local run does it at the end by itself). A sector already stored is skipped. On Slurm do not send
# the same point again while its jobs are waiting or running, they would compute the same blocks twice.
# --mem: the dense complex block and its copy in eigvals, 2 x 16 B x n^2, +25 % + 4 GB.
# --time: ~n^3 from L3N14 (~40 s per block of 4800 on Chimera), 2x + 30 min.
POINTS = {
    # blocks of 25392: 19 GB -> 27G, ~1.6 h -> 4 h
    "point":  (3, 22, "4:00:00", "27G"),
    # blocks of 20458 (κ even), 20440 (κ odd): 12.5 GB -> 20G, ~50 min -> 2.5 h. N = 10 is the largest N of L = 4 within
    # the needs of point, with about as many eigenvalues (81796, point 76176). N = 11 would be blocks of 33124:
    # 33 GB -> 46G, ~3.7 h -> 8 h.
    "point4": (4, 10, "2:30:00", "20G"),
}


############################################################

# data.py and the folder data are found next to this file
os.chdir(os.path.dirname(os.path.abspath(__file__)))

if run_on == "auto":
    run_on = "slurm" if shutil.which("sbatch") else "local"
if run_on not in ("local", "slurm"):
    sys.exit(f"run_on = {run_on!r}: use \"local\", \"slurm\" or \"auto\"")
if run_on == "slurm" and not shutil.which("sbatch"):
    sys.exit("run_on = \"slurm\", but there is no command sbatch here: start the run on the login node of the cluster")

name = sys.argv[1] if len(sys.argv) > 1 else None
extra = sys.argv[2:] # point: U, γ+, γ-; then options for sbatch, e.g. --mem=4G (they replace the values above)

# the computations: (job name, number of array tasks, --time, --mem, arguments of data.py)
if name in RUNS:
    args, n_tasks, time_limit, mem = RUNS[name]
    jobs = [(name, n_tasks, time_limit, mem, args.split())]

elif name in POINTS and len(extra) >= 3:
    L, N, time_limit, mem = POINTS[name]
    U, g, gm = extra[:3]
    extra = extra[3:]
    print(f"L = {L}, N = {N}, U = {U}, gamma_+ = {g}, gamma_- = {gm}: sectors kappa = 0 ... {L - 1}", flush=True)
    jobs = [(f"L{L}N{N}_U{U}_g{g}_gm{gm}_k{k}", 1, time_limit, mem,
             f"--L {L} --N {N} --U {U} {U} 1 --g {g} {g} 1 --g_circ_m {gm} --kappa {k}".split()) for k in range(L)]

elif name in ("merge", "evals"):
    jobs = []

else:
    print("usage: python runs.py " + "|".join(RUNS) + " [sbatch options]")
    print("       python runs.py point|point4 <U> <gamma_+> <gamma_-> [sbatch options]")
    print("       python runs.py merge|evals")
    sys.exit(1)

if extra and (run_on == "local" or not jobs):
    sys.exit(f"unknown arguments {extra} (options for sbatch are taken only by runs on Slurm)")

for job_name, n_tasks, time_limit, mem, args in jobs:

    if run_on == "local":
        # data.py in this terminal, through the whole grid (outside of a job array, see run_scan in data.py)
        code = subprocess.call([sys.executable, "-u", "data.py"] + args)
        if code != 0:
            sys.exit(code)

    else:
        # the job runs data.py with the same Python as this file (the environment with numpy, scipy, qutip, ...),
        # in this folder; its output goes to logs/<job name>_<job id>_<task>.out
        os.makedirs("logs", exist_ok=True)
        subprocess.run(["sbatch", f"--job-name={job_name}", f"--array=0-{n_tasks - 1}", f"--time={time_limit}",
                        f"--mem={mem}", f"--partition={partition}", f"--chdir={os.getcwd()}"] + extra
                       + ["chimera/scan.sbatch", sys.executable] + args, check=True)


if name == "merge":
    # CSV rows of all array tasks (and of an existing CSV) -> one CSV per scan, as data.py reads it; can be repeated.
    # The last row of a point wins: the rows of the points γ+ = γ- recomputed with the parity split (parity*.csv, see
    # run_scan in data.py) come last and replace the old ones. The rows keep the order in which they first appear.
    for parts in sorted(glob.glob("data/*_parts")):
        path = parts[:-len("_parts")] + ".csv"
        files = (([path] if os.path.exists(path) else [])
                 + sorted(glob.glob(os.path.join(parts, "task*.csv"))) + sorted(glob.glob(os.path.join(parts, "parity*.csv"))))
        rows = {} # (U, g_circ_p) as written -> the whole line; the header is the row ("U", "g_circ_p")
        for file in files:
            with open(file, newline="") as fh:
                for line in fh:
                    rows[tuple(line.split(",")[:2])] = line.rstrip("\n")
        with open(path + ".tmp", "w", newline="") as fh:
            fh.write("".join(row + "\n" for row in rows.values()))
        os.replace(path + ".tmp", path)
        print(f"{path}: {len(rows) - 1} points")


if name == "evals" or (name in POINTS and run_on == "local"):
    # sectors κ of the points (folders ..._k<κ>_evals) -> one file per point in data/evals, named as test.py names them;
    # can be repeated
    from outputs import load_block_evals, save_block_evals # imported only here: it loads qutip, which takes seconds

    for f0 in sorted(glob.glob("data/scan_*_k0_evals/U=*_g=*.npz")):
        L = int(re.search(r"_L(\d+)_", f0).group(1))
        files = [f0.replace("_k0_evals", f"_k{k}_evals") for k in range(L)]
        if not all(os.path.exists(f) for f in files):
            print("not finished:", f0)
            continue
        block_evals = {}
        for f in files:
            b, p = load_block_evals(f)
            block_evals.update(b)
        # rates that the config sets to zero are written as 0.0, as in the names of the N = 22 files
        gamma = [float(p[k]) for k in ("g_loss", "g_pump", "g_deph", "g_circ_p", "g_circ_m", "g_bpl")]
        for i in CONFIGS[p["config"]].zero_gamma_idx:
            gamma[i] = 0.0
        path = (f"data/evals/{p['config']}_L{p['L']}_N{p['N']}_ncut{p['n_cut']}_J{p['J']}_U{p['U']:g}"
                f"_f{p['f']}_det{p['det']}_gamma{tuple(gamma)}.npz")
        save_block_evals(path, block_evals, p)
        print(path)
