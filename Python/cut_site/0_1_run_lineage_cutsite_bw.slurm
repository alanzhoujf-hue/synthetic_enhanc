#!/bin/bash
#SBATCH --job-name=run_lineage_cutsite_bw_mergedid_nonneuronal
#SBATCH --partition=shared-cpu
#SBATCH --output=/home/users/z/zhouji/mouse_multiome/P1_multiome/annotated_mergedid/logs/run_lineage_cutsite_mergedid_nonneuronal%j.out
#SBATCH --error=/home/users/z/zhouji/mouse_multiome/P1_multiome/annotated_mergedid/logs/run_lineage_cutsite_mergedid_nonneuronal%j.err
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G

# Create logs dir if missing

mkdir -p /home/users/z/zhouji/mouse_multiome/P1_multiome/annotated_mergedid/logs

# Load your shell config and conda env
source ~/.bashrc
conda activate scenicplus

# Optional: move to your project directory
cd /home/users/z/zhouji/synthetic_enhancer/Python/cut_site

# Helpful debug info in logs
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "PWD:  $(pwd)"
echo "Python: $(which python)"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"

# Run your script
python 0_1_lineage_cutsite_bw_mergedid_nonneuronal.py
