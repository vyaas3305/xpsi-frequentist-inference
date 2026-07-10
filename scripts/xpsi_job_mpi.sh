#!/bin/bash
#SBATCH --job-name=xpsi
#SBATCH --error=LP3000_SE0.1_SN1_%J.err
#SBATCH --output=LP3000_SE0.1_SN1_%J.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=48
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
#module load compiler/intel/2018_4

# sourcing the xpsi conda environment
source ~/.bashrc
conda activate xpsi

# control options for Intel MPI
#export I_MPI_FALLBACK=disable
#export I_MPI_FABRICS=shm:tcp
#export I_MPI_DEBUG=9
#export I_MPI_OFI_PROVIDER=sockets

# control options for threading
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export FI_PROVIDER=sockets
export FI_LOG_LEVEL=debug

# linking PyMultinest dependencies ~ moved to bashrc
#export LD_LIBRARY_PATH=/home/ep22btech11031.ep.iith/repos/multinest/MultiNest_v3.12_CMake/multinest/lib/:$LD_LIBRARY_PATH
#export LD_LIBRARY_PATH=/opt/ohpc/pub/utils/OpenBLAS/0.3.21/lib:${LD_LIBRARY_PATH}
#export LD_LIBRARY_PATH=/opt/ohpc/pub/compiler/gcc/7.5.0/lib64:${LD_LIBRARY_PATH}

mpiexec.hydra -n $SLURM_NTASKS python main_syntX.py --multinest --LP 3000 --SE 0.1 --samp_num 1
