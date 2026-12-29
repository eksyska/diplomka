"""
The computations of the thesis (scans of data.py over (U, g_circ_p), single points of big systems), started by name:

    python runs.py <run> [sbatch options]                       a scan of RUNS, e.g. python runs.py L3N8
    python runs.py point|point4 <U> <γ+> <γ-> [sbatch options]  one point of L = 3, N = 22 or L = 4, N = 10
    python runs.py merge                                        Slurm: CSV rows of the array tasks -> one CSV per scan
    python runs.py evals                                        sectors κ of the points -> one file per point in data/evals

run_on: "local" runs data.py here, one point after another; "slurm" sends jobs from the login node of the cluster
(see chimera/README.md). Finished points are skipped, so an interrupted run continues with the same command.
"""

import os
import re
import sys
import glob
import shutil
import subprocess

from config import CONFIGS


################## WHERE THE COMPUTATIONS RUN ##################

# "local", "slurm" (from the login node of the cluster) or "auto" (slurm where the command sbatch exists)
run_on = "auto"

# slurm partition. Chimera: ffa (<= 12 h); ffa-preempt is larger, but its jobs can be stopped (resend to continue)
partition = "ffa"


################## RUNS ##################

# name: (arguments of data.py, # of Slurm array tasks, --time, --mem); a local run uses only the arguments.
# --U, --g: start, stop, # of points (np.linspace), other settings from data.py. The grids are subsets of 81 x 81
# (U from -20 to 0, g_circ_p from γ- to γ- + 5), so a refinement reuses the finished points.
# Slurm: task i of n computes the points k % n == i, never change n of an unfinished run.
# Per point (laptop, one core): L3N8 6 s, L3N11 104 s, L3N14 835 s / 1.6 GB, L4N7 547 s / 1.0 GB, L4N8 ~1 h / ~3.5 GB.
RUNS = {
    # 9 points of L3N11gm2, checks the environment and the time per point
    "test":      ("--L 3 --N 11 --g_circ_m 2 --U -20 0 3 --g 2 7 3",  3,   "0:30:00", "1G"),

    # L = 3, N = 8, 11, 14 (same N mod 3)
    # 6561 points: 20 tasks x 329 points
    "L3N8":      ("--L 3 --N 8 --U -20 0 81 --g 0 5 81",              20,  "1:30:00", "1G"),
    # 6561 points: 200 tasks x 33 points
    "L3N11":     ("--L 3 --N 11 --U -20 0 81 --g 0 5 81",             200, "1:30:00", "1G"),
    # 41 x 41 = 1681 points: 420 tasks x <= 5 points
    "L3N14":     ("--L 3 --N 14 --U -20 0 41 --g 0 5 41",             420, "1:30:00", "3G"),
    # refinement of L3N14 to 81 x 81: 999 tasks x <= 7 points (odd, so the finished points spread over all tasks;
    # Slurm allows at most 1001)
    "L3N14fine": ("--L 3 --N 14 --U -20 0 81 --g 0 5 81",             999, "2:00:00", "3G"),

    # L = 4, N = 7: 41 x 41 = 1681 points: 280 tasks x <= 7 points
    "L4N7":      ("--L 4 --N 7 --U -20 0 41 --g 0 5 41",              280, "1:30:00", "2G"),
    # refinement of L4N7 to 81 x 81: 820 tasks x <= 9 points
    "L4N7fine":  ("--L 4 --N 7 --U -20 0 81 --g 0 5 81",              820, "1:30:00", "2G"),
    # L = 4, N = 8: 21 x 21 = 441 points: 441 tasks x 1 point (time and memory not measured)
    "L4N8":      ("--L 4 --N 8 --U -20 0 21 --g 0 5 21",              441, "1:30:00", "6G"),
    # refinement of L4N8 to 41 x 41 (1240 more points): 841 tasks x <= 2 points
    "L4N8fine":  ("--L 4 --N 8 --U -20 0 41 --g 0 5 41",              841, "3:00:00", "6G"),

    # γ- = 2, γ+ from 2 to 7, 6561 points: 200 tasks x 33 points
    "L3N11gm2":  ("--L 3 --N 11 --g_circ_m 2 --U -20 0 81 --g 2 7 81", 200, "1:30:00", "1G"),
    # γ- = 4, γ+ from 4 to 9, 6561 points: 200 tasks x 33 points
    "L3N11gm4":  ("--L 3 --N 11 --g_circ_m 4 --U -20 0 81 --g 4 9 81", 200, "1:30:00", "1G"),
}


################## POINTS ##################

# Single points of the big systems, stored in data/evals like the files of test.py.
# name: (L, N, --time, --mem). One job per sector κ (locally one after another), `python runs.py evals` joins them
# (a local run does it by itself). On Slurm do not resend a point while its jobs wait or run (computed twice).
# --mem: 2 x 16 B x n^2 (block and its copy in eigvals) + 25 % + 4 GB; --time: 2x (~n^3, 40 s at n = 4800) + 30 min
POINTS = {
    # blocks of 25392: 19 GB -> 27G, ~1.6 h -> 4 h
    "point":  (3, 22, "4:00:00", "27G"),
    # blocks of 20458 (κ even), 20440 (κ odd): 12.5 GB -> 20G, ~50 min -> 2.5 h (N = 11 would need 46G, 8 h)
    "point4": (4, 10, "2:30:00", "20G"),
}


############################################################

# data.py and the folder data are found next to this file
os.chdir(os.path.dirname(os.path.abspath(__file__)))

if run_on == "auto":
    run_on = "slurm" if shutil.which("sbatch") else "local"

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

for job_name, n_tasks, time_limit, mem, args in jobs:

    if run_on == "local":
        # data.py in this terminal, the whole grid
        code = subprocess.call([sys.executable, "-u", "data.py"] + args)
        if code != 0:
            sys.exit(code)

    else:
        # data.py with this Python, output in logs/<job name>_<job id>_<task>.out
        os.makedirs("logs", exist_ok=True)
        subprocess.run(["sbatch", f"--job-name={job_name}", f"--array=0-{n_tasks - 1}", f"--time={time_limit}",
                        f"--mem={mem}", f"--partition={partition}", f"--chdir={os.getcwd()}"] + extra
                       + ["chimera/scan.sbatch", sys.executable] + args, check=True)


if name == "merge":
    # CSV rows of the array tasks (and of an existing CSV) -> one CSV per scan, can be repeated. The last row of a
    # point wins, so the recomputed rows of parity*.csv (see run_scan in data.py) replace the old ones.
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
    # sectors κ (folders ..._k<κ>_evals) -> one file per point in data/evals, named as by test.py; can be repeated
    from outputs import load_block_evals, save_block_evals # imported only here, it takes a while to load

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
        # rates the config sets to zero are 0.0 in the name, as in the N = 22 files
        gamma = [float(p[k]) for k in ("g_loss", "g_pump", "g_deph", "g_circ_p", "g_circ_m", "g_bpl")]
        for i in CONFIGS[p["config"]].zero_gamma_idx:
            gamma[i] = 0.0
        path = (f"data/evals/{p['config']}_L{p['L']}_N{p['N']}_ncut{p['n_cut']}_J{p['J']}_U{p['U']:g}"
                f"_f{p['f']}_det{p['det']}_gamma{tuple(gamma)}.npz")
        save_block_evals(path, block_evals, p)
        print(path)
