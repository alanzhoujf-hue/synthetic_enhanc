#!/bin/bash
#SBATCH --job-name=run_lineage_cutsite_bw
#SBATCH --partition=shared-cpu
#SBATCH --output=/home/users/z/zhouji/synthetic_enhancer/logs/run_lineage_cutsite%j.out
#SBATCH --error=/home/users/z/zhouji/synthetic_enhancer/logs/run_lineage_cutsite%j.err
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G

# Create logs dir if missing
mkdir -p /home/users/z/zhouji/synthetic_enhancer/logs

# Load your shell config and conda env
source ~/.bashrc
conda activate crested_tf219

# Optional: move to your project directory
cd /home/users/z/zhouji/synthetic_enhancer

# Helpful debug info in logs
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "PWD:  $(pwd)"
echo "Python: $(which python)"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"

# Run your script
python 0_lineage_cutsite_bw.py
