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

BATCH_SIZE = 60
EPOCHS = 60
SEQ_LEN = 2114

def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Python executable:", os.sys.executable)
    print("KERAS_BACKEND:", os.environ.get("KERAS_BACKEND"))
    print("TF version:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Loading AnnData:", ADATA_PATH)

    adata = ad.read_h5ad(ADATA_PATH)
    print("AnnData:", adata)
    print("Classes:", list(adata.obs_names))
    print("Splits:")
    print(adata.var["split"].value_counts())

    #set the genome
    genome = crested.Genome("/home/users/z/zhouji/mouse_multiome/P1_multiome/cistarget_database/mm39.fa",
                            "/home/users/z/zhouji/mouse_multiome/P1_multiome/mm39.chrom.sizes")
    crested.register_genome(genome)

    datamodule = crested.tl.data.AnnDataModule(
        adata,
        batch_size=BATCH_SIZE,
        max_stochastic_shift=3,
        always_reverse_complement=True,
    )

    strategy = tf.distribute.MirroredStrategy()
    print("Replicas:", strategy.num_replicas_in_sync)

    with strategy.scope():
        model = crested.tl.zoo.dilated_cnn(
            seq_len=SEQ_LEN,
            num_classes=adata.n_obs,
        )

        config = crested.tl.default_configs("peak_regression_count")

        trainer = crested.tl.Crested(
            data=datamodule,
            model=model,
            config=config,
            project_name="p1_mouse_ctx",
            run_name="lineage_cutsite_base",
            logger=None,
        )

    trainer.fit(
        epochs=EPOCHS,
        learning_rate_reduce_patience=5,
        early_stopping_patience=10,
        save_dir=str(SAVE_DIR),
    )

    print("Training finished.")
    print("Save dir:", SAVE_DIR)
    print("Checkpoints dir:", SAVE_DIR / "checkpoints")

if __name__ == "__main__":
    main()





