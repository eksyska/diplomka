#!/bin/bash
# One scan of data.py as a Slurm job array, submitted by runs.py (python runs.py <name>): every array task computes its
# share of the (U, g_circ_p) grid (see run_scan in data.py). The first argument is the Python that ran runs.py (the
# environment with numpy, scipy, qutip, ...), the others go to data.py. Job name, array size, time, memory, partition
# and the folder of the job are given to sbatch by runs.py, e.g.
#   sbatch --job-name=L3N8 --array=0-19 --time=1:30:00 --mem=1G --partition=ffa --chdir=$HOME/dipl \
#          chimera/scan.sbatch $HOME/venv-dipl/bin/python --L 3 --N 8 --U -20 0 81 --g 0 5 81
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/%x_%A_%a.out

# numpy / LAPACK may only use the reserved cores (otherwise its threads fight over them), 1 if Slurm does not say
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
echo "node $(hostname), task $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT, $OMP_NUM_THREADS thread(s)"

# module load ...   # only if the environment was made with a Python from `module load` (README.md, step 2): the same module here
python=$1
shift

# -u: unbuffered, every finished point shows up in the log at once
"$python" -u data.py "$@"
