#!/bin/bash
#SBATCH --job-name=vasp_fm_afm
#SBATCH -p <sua_fila_cpu>
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --hint=nomultithread
#SBATCH --array=0-99%3
#SBATCH --output=/home/<user>/batches_dft/logs/slurm-%A_%a.out

# Ajuste os módulos conforme o seu cluster SLURM
module purge
module load openmpi/4.1.5-gcc-12.2.0
module load vasp/6.2.0

export OMP_NUM_THREADS=1
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

# Opções OpenMPI para evitar conflito de binding em nós compartilhados
export OMPI_MCA_hwloc_base_binding_policy=none
export OMPI_MCA_rmaps_base_oversubscribe=true

cd "$SLURM_SUBMIT_DIR"

material=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" materials.list)

if [ -z "$material" ]; then
    exit 0
fi

echo "Task ID  = $SLURM_ARRAY_TASK_ID"
echo "Material = $material"

BATCHES_DFT="${BATCHES_DFT:-/home/<user>/batches_dft}"
bash "$BATCHES_DFT/scripts/run_material.sh" "$material"
