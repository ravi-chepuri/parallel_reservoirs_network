#!/bin/bash
#
#SBATCH --job-name=parallel_rc          ## name of job
#SBATCH --partition=standard            ## no special requirements -> standard
#SBATCH --time=0-00:02:00               ## wall time (D-HH:MM:SS)
#
#SBATCH --ntasks=50                     ## number of tasks
#SBATCH --cpus-per-task=1               ## number of CPUs per task
#
#SBATCH --mem-per-cpu=4096              ## memory per CPU (MiB)
#SBATCH --oversubscribe                 ## willing to share node with other jobs
#SBATCH --export=NONE                   ## don't inherit environment from when sbatch was run
#
#SBATCH --output=%A_%a.out              ## output file to redirect stdout to (jobID_taskID.out)
#SBATCH --error=%A_%a.err               ## error file to redirect stderr to (jobID_taskID.err)

. ~/.bashrc

conda activate parallel_env  ## have installed mpi4py in this env with `conda install -c conda-forge mpi4py openmpi`
module load openmpi
which mpiexec

python - << 'EOF'
import mpi4py.MPI as MPI, inspect, os
so = inspect.getfile(MPI)
print("mpi4py.MPI .so:", so)
os.system(f"ldd {so} | grep libmpi")
EOF

srun --export=ALL python kuramoto_parallel_rc_driver.py
# srun --export=ALL python parallel_network_rc.py
# srun --export=ALL python mpitest.py
## --export=ALL needed so that processes on any new compute nodes also have conda env activated
