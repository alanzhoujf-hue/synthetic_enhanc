#!/bin/bash
#SBATCH --job-name=run_cut_site_bw
#SBATCH --partition=public-cpu
#SBATCH --output=/home/users/z/zhouji/synthetic_enhancer/logs/run_cut_site_bw_%j.out
#SBATCH --error=/home/users/z/zhouji/synthetic_enhancer/logs/run_cut_site_bw_%j.err
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G

# Create logs dir if missing
mkdir -p /home/users/z/zhouji/synthetic_enhancer/logs

# Load your shell config and conda env
source ~/.bashrc
conda activate crested

# Optional: move to your project directory
cd /home/users/z/zhouji/synthetic_enhancer

# Helpful debug info in logs
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "PWD:  $(pwd)"
echo "Python: $(which python)"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"

# Run your script
python make_cut_site_bw.py
