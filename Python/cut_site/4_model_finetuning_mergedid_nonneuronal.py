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
ADATA_PATH = "/home/users/z/zhouji/synthetic_enhancer/datasets/P1_multiome_peak_cutsite_bylineage_mergedid_nonneuronal_specific.h5ad"

MODEL_PATH = f"/home/users/z/zhouji/synthetic_enhancer/p1_mouse_ctx/lineage_cutsite_base_mergedid_nonneuronal_60_all_epochs_v1/checkpoints/11.keras"

SAVE_DIR = Path(f"/home/users/z/zhouji/synthetic_enhancer/p1_mouse_ctx/lineage_cutsite_finetune_mergedid_nonneuronal_epochs_v1_lr1e5")

SAVE_DIR.mkdir(parents=True, exist_ok=True)


BATCH_SIZE = 20
EPOCHS = 60
LR = 1e-5


checkpoint_dir = SAVE_DIR / "checkpoints"

# Avoid accidentally continuing from an old run
if checkpoint_dir.exists() and any(checkpoint_dir.glob("*.keras")):
    raise RuntimeError(
        f"\nFound existing .keras checkpoints in:\n"
        f"{checkpoint_dir}\n\n"
        f"This script is intended to start a new 60-epoch run.\n"
        f"Please either:\n"
        f"1. change RUN_NAME to a new name, or\n"
        f"2. delete/move the old SAVE_DIR.\n"
        )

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
    #start from best epoch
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
        project_name="/home/users/z/zhouji/synthetic_enhancer/p1_mouse_ctx",
        run_name="lineage_cutsite_finetune_mergedid_nonneuronal_epochs_v1_lr1e5",
        logger=None,
    )

    log_dir = SAVE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    csv_logger = keras.callbacks.CSVLogger(
        str(log_dir / "training_log.csv"),
        append=False,
    )
    
    # Train
    # ------------------------------------------------------------------
    print("\nStarting training...")
    print(f"Will train for exactly {EPOCHS} epochs unless the job is killed.")
    print("Every epoch will be saved as a .keras checkpoint.")
    
    trainer.fit(
        epochs=EPOCHS,
        
        # Save model checkpoints
        model_checkpointing=True,
        model_checkpointing_best_only=False,   # save every epoch
        model_checkpointing_metric="val_loss",
        model_checkpointing_mode="min",
        
        # Do not stop early, so it can reach 60 epochs
        early_stopping=False,
        
        # Still allow learning-rate reduction
        learning_rate_reduce=True,
        learning_rate_reduce_patience=5,
        learning_rate_reduce_metric="val_loss",
        learning_rate_reduce_mode="min",

        save_dir=str(SAVE_DIR),

        # Save training history as CSV
        custom_callbacks=[csv_logger],
    )

# ------------------------------------------------------------------
# Print saved checkpoint files
# ------------------------------------------------------------------
print("\nTraining finished.")
print("Save dir:", SAVE_DIR)
print("Checkpoints dir:", checkpoint_dir)

ckpts = sorted(checkpoint_dir.glob("*.keras"))

print(f"\nNumber of saved .keras checkpoints: {len(ckpts)}")
if len(ckpts) > 0:
    print("Last few checkpoints:")
    for p in ckpts[-10:]:
        print("  ", p)

print("\nTraining log:")
print("  ", log_dir / "training_log.csv")

