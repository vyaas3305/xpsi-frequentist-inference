#!/bin/bash
#SBATCH --job-name=xpsi_PL
#SBATCH --error=PL_SN1_%J.err
#SBATCH --output=PL_SN1_%J.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --time=96:00:00
#SBATCH --partition=standard
#SBATCH --mail-type=ALL
#SBATCH --mail-user ep22btech11031@iith.ac.in

cd $SLURM_SUBMIT_DIR
echo "Job started in directory : $SLURM_SUBMIT_DIR"
echo "Number of nodes allocated :  $SLURM_JOB_NUM_NODES"
echo "The allocated nodes are : $SLURM_JOB_NODELIST"

# loading modules
module purge

# sourcing the xpsi conda environment
source ~/.bashrc
conda activate xpsi

# control options for threading
# Keep all threading backends at 1 -- X-PSI uses MPI for parallelism,
# not shared-memory threading.  Mixing the two causes oversubscription.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FI_PROVIDER=sockets
export FI_LOG_LEVEL=debug

# NOTE: Profile likelihood does NOT use MPI.
# The original Bayesian run used mpiexec.hydra because MultiNest/UltraNest
# distribute live-point evaluations across ranks.  The PL scan is a serial
# loop (one scipy.optimize.minimize call per radius grid point) -- launching
# it under MPI would spawn N identical independent processes all writing to
# the same output files and doing redundant work.
# We therefore call python directly with a single process.
python main_syntX_profilelikelihood_imin.py \
    --samp_num 2 \
    --profile_likelihood \
    --pl_n_radii 60 \
    --pl_r_min 6.0 \
    --pl_r_max 16.0 \
    --pl_output_dir ../Output_PL/syntX/syntX2/ \
    --pl_plot
