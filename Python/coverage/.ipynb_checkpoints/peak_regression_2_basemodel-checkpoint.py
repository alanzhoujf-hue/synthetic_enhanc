import os
import anndata as ad
import crested
import numpy as np
import matplotlib.pyplot as plt
import keras

import sys, os, shutil
print(sys.executable)
print(os.environ.get("KERAS_BACKEND"))
print(os.environ.get("TF_USE_CUDNN_FRONTEND"))
print(shutil.which("ptxas"))
print("nvidia" in os.environ.get("LD_LIBRARY_PATH", ""))

import tensorflow as tf
print(tf.__version__)
print(tf.config.list_physical_devices("GPU"))

strategy = tf.distribute.MirroredStrategy()
print("GPUs used:", strategy.num_replicas_in_sync)

#set the genome
genome = crested.Genome("/home/users/z/zhouji/mouse_multiome/P1_multiome/cistarget_database/mm39.fa", "/home/users/z/zhouji/mouse_multiome/P1_multiome/mm39.chrom.sizes")
crested.register_genome(genome)

print(genome.fetch("chr1", 10000000, 10000010))

adata = ad.read_h5ad("/home/users/z/zhouji/synthetic_enhancer/datasets/P1_multiome_peak.h5ad")

datamodule = crested.tl.data.AnnDataModule(
    adata,
    batch_size=40, #2 GPU here
    max_stochastic_shift=3,
    always_reverse_complement=True,
)

strategy = tf.distribute.MirroredStrategy()
print("GPUs used:", strategy.num_replicas_in_sync)

with strategy.scope():
    model = crested.utils.load_model(
        "/home/users/z/zhouji/synthetic_enhancer/p1_mouse_ctx/coverage_tf219_multigpu/checkpoints/17.keras"
    )

    old_config = crested.tl.default_configs("peak_regression_count")
    new_optimizer = keras.optimizers.Adam(learning_rate=1e-4)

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
        run_name="base_continue_from_epoch17_lr1e4",
        logger=None,
    )

trainer.fit(
    epochs=5,
    model_checkpointing=True,
    model_checkpointing_best_only=True,
    model_checkpointing_metric="val_loss",
    model_checkpointing_mode="min",
    early_stopping_metric="val_loss",
    early_stopping_mode="min",
    learning_rate_reduce_metric="val_loss",
    learning_rate_reduce_mode="min",
    learning_rate_reduce_patience=2,
    early_stopping_patience=4,
)


