#!/bin/bash
#SBATCH --job-name=crested_cutsite_lineage_mergedid_nonneuronal_base_model_V1_EPOCH60
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:2
#SBATCH --constraint=nvidia_a100-pcie-40gb
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/users/z/zhouji/synthetic_enhancer/logs/crested_cutsite_lineage_mergedid_nonneuronal_base_model_V1_epoch_60%j.out
#SBATCH --error=/home/users/z/zhouji/synthetic_enhancer/logs/crested_cutsite_lineage_mergedid_nonneuronal_base_model_V1_epoch_60%j.err

mkdir -p /home/users/z/zhouji/synthetic_enhancer/logs

source ~/.bashrc
conda activate crested_tf219

TFENV=/home/users/z/zhouji/.conda/envs/crested_tf219
TFPY=$TFENV/bin/python

export PYTHONNOUSERSITE=1
unset PYTHONPATH

cd /home/users/z/zhouji/synthetic_enhancer/Python/cut_site

echo "Host: $(hostname)"
echo "Date: $(date)"
echo "PWD: $(pwd)"
echo "Python: $TFPY"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-NA}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-NA}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK:-NA}"
nvidia-smi

$TFPY -s 2_peak_regression_basemodel_cutsite_lineage_mergedid_nonneuronal.py














