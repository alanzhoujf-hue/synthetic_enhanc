#!/usr/bin/env python
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_USE_CUDNN_FRONTEND", "0")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import anndata as ad
import crested
import keras
import tensorflow as tf


ADATA_PATH = Path(
    "/home/users/z/zhouji/synthetic_enhancer/datasets/P1_multiome_peak_cutsite_bylineage.h5ad"
)
SAVE_DIR = Path(
    "/home/users/z/zhouji/synthetic_enhancer/p1_mouse_ctx/lineage_cutsite_base"
)

GENOME_FASTA = Path(
    "/home/users/z/zhouji/mouse_multiome/P1_multiome/cistarget_database/mm39.fa"
)

CHROM_SIZES = Path(
    "/home/users/z/zhouji/mouse_multiome/P1_multiome/mm39.chrom.sizes"
)

PROJECT_NAME = "p1_mouse_ctx"

RUN_NAME = "lineage_cutsite_base_60_all_epochs_v1"

SAVE_DIR = Path(
    f"/home/users/z/zhouji/synthetic_enhancer/p1_mouse_ctx/{RUN_NAME}"
)


BATCH_SIZE = 60
EPOCHS = 60
SEQ_LEN = 2114

def main():
    # ------------------------------------------------------------------
    # Make sure this is a new folder / new run
    # ------------------------------------------------------------------
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = SAVE_DIR / "checkpoints"

    # Avoid accidentally continuing from an old run
    if checkpoint_dir.exists() and any(checkpoint_dir.glob("*.keras")):
        raise RuntimeError(
            f"\nFound existing .keras checkpoints in:\n"
            f"{checkpoint_dir}\n\n"
            f"This script is intended to start a new 60-epoch run.\n"
            f"Please either:\n"
            f"1. change RUN_NAME to a new name, for example lineage_cutsite_base_60_all_epochs_v2, or\n"
            f"2. delete/move the old SAVE_DIR.\n"
        )

    # ------------------------------------------------------------------
    # Print environment information
    # ------------------------------------------------------------------
    print("Python executable:", os.sys.executable)
    print("KERAS_BACKEND:", os.environ.get("KERAS_BACKEND"))
    print("TF version:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    print("\nProject name:", PROJECT_NAME)
    print("Run name:", RUN_NAME)
    print("Save dir:", SAVE_DIR)

    # ------------------------------------------------------------------
    # Load AnnData
    # ------------------------------------------------------------------
    print("\nLoading AnnData:", ADATA_PATH)
    adata = ad.read_h5ad(ADATA_PATH)

    print("AnnData:", adata)
    print("Classes:", list(adata.obs_names))
    print("Number of classes:", adata.n_obs)

    print("\nSplits:")
    print(adata.var["split"].value_counts())

    # ------------------------------------------------------------------
    # Register genome
    # ------------------------------------------------------------------
    print("\nRegistering genome:")
    print("FASTA:", GENOME_FASTA)
    print("chrom.sizes:", CHROM_SIZES)

    genome = crested.Genome(
        str(GENOME_FASTA),
        str(CHROM_SIZES),
    )
    crested.register_genome(genome)

    # ------------------------------------------------------------------
    # Data module
    # ------------------------------------------------------------------
    datamodule = crested.tl.data.AnnDataModule(
        adata,
        batch_size=BATCH_SIZE,
        max_stochastic_shift=3,
        always_reverse_complement=True,
    )

    # ------------------------------------------------------------------
    # Multi-GPU strategy
    # ------------------------------------------------------------------
    strategy = tf.distribute.MirroredStrategy()
    print("\nReplicas:", strategy.num_replicas_in_sync)

    with strategy.scope():
        model = crested.tl.zoo.dilated_cnn(
            seq_len=SEQ_LEN,
            num_classes=adata.n_obs,
        )

        config = crested.tl.default_configs("peak_regression_count")
        print("Initial learning rate:", float(config.optimizer.learning_rate.numpy()))

        trainer = crested.tl.Crested(
            data=datamodule,
            model=model,
            config=config,
            project_name=PROJECT_NAME,
            run_name=RUN_NAME,
            logger=None,
        )

    # ------------------------------------------------------------------
    # Extra log file
    # ------------------------------------------------------------------
    log_dir = SAVE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    csv_logger = keras.callbacks.CSVLogger(
        str(log_dir / "training_log.csv"),
        append=False,
    )

    # ------------------------------------------------------------------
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

        # Save everything into the new folder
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


if __name__ == "__main__":
    main()





