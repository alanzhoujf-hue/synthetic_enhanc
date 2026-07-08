#!/usr/bin/env python
# coding: utf-8

import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_USE_CUDNN_FRONTEND", "0")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import anndata as ad
import crested
import keras
import tensorflow as tf

genome = crested.Genome("/home/users/z/zhouji/mouse_multiome/P1_multiome/cistarget_database/mm39.fa", "/home/users/z/zhouji/mouse_multiome/P1_multiome/mm39.chrom.sizes")
crested.register_genome(genome)

ADATA_PATH = "/home/users/z/zhouji/synthetic_enhancer/datasets/P1_multiome_peak_cutsite_bylineage_specific.h5ad"
MODEL_PATH = "/home/users/z/zhouji/synthetic_enhancer/p1_mouse_ctx/lineage_cutsite_base/checkpoints/14.keras"
SAVE_DIR = Path("/home/users/z/zhouji/synthetic_enhancer/p1_mouse_ctx/lineage_cutsite_finetune_lr5e5")
SAVE_DIR.mkdir(parents=True, exist_ok=True)


BATCH_SIZE = 30
EPOCHS = 30
LR = 5e-5

# Load the pre-trained model and finetune with a lower learning rate

adata_specific = ad.read_h5ad(ADATA_PATH)

datamodule = crested.tl.data.AnnDataModule(
    adata_specific,
    batch_size=BATCH_SIZE,  # Recommended to go for a smaller batch size than in the base model
    max_stochastic_shift=3,
    always_reverse_complement=True,
)


strategy = tf.distribute.MirroredStrategy()
print("GPUs used:", strategy.num_replicas_in_sync)

if BATCH_SIZE % strategy.num_replicas_in_sync != 0:
    raise ValueError(
        f"batch_size={BATCH_SIZE} must be divisible by "
        f"num_replicas={strategy.num_replicas_in_sync}"
    )

with strategy.scope():
    #start from 14 epoch
    model = crested.utils.load_model(MODEL_PATH)

    old_config = crested.tl.default_configs("peak_regression_count")
    new_optimizer = keras.optimizers.Adam(learning_rate=LR) # Lower LR! learning_rate from base model can find in out report

    config = crested.tl.TaskConfig(
        new_optimizer,
        old_config.loss,
        old_config.metrics,
    )

    trainer = crested.tl.Crested(
        data=datamodule,
        model=model,
        config=config,
        project_name="p1_mouse_ctx",
        run_name="continue_from_epoch14_lr5e5",
        logger=None,
    )
    
    trainer.fit(
        epochs=EPOCHS,
        learning_rate_reduce_patience=5,
        early_stopping_patience=10,
        save_dir=str(SAVE_DIR),
    )



