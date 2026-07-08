#!/bin/bash
#SBATCH --job-name=run_model_finetuning
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:2
#SBATCH --constraint=nvidia_geforce_rtx_3080
#SBATCH --output=/home/users/z/zhouji/synthetic_enhancer/logs/run_model_finetuning%j.out
#SBATCH --error=/home/users/z/zhouji/synthetic_enhancer/logs/run_model_finetuning%j.err
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G

# Create logs dir if missing
mkdir -p /home/users/z/zhouji/synthetic_enhancer/logs

# Load your shell config and conda env
source ~/.bashrc
conda activate crested_tf219

TFENV=/home/users/z/zhouji/.conda/envs/crested_tf219
TFPY=$TFENV/bin/python

export PYTHONNOUSERSITE=1
unset PYTHONPATH
export KERAS_BACKEND=tensorflow
export TF_USE_CUDNN_FRONTEND=0 #Disable CUDNN frontend
export TF_GPU_ALLOCATOR=cuda_malloc_async #Use cuda_malloc_async allocator to save memory fragmentation and improve performance

# Optional: move to your project directory
cd /home/users/z/zhouji/synthetic_enhancer/Python/cut_site

# Helpful debug info in logs
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "PWD:  $(pwd)"
echo "Python: $(which python)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-NA}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK:-NA}"

nvidia-smi

# Run your script
$TFPY -s model_finetuning_4.py
