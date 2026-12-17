# Train a Blueprint

Open **Training → Projects** and choose an open tab, saved architecture or template. From Blocks, **Settings → Continue in Training** brings over the current graph and dataset. Selecting a project takes a snapshot. If you change the original, use **Change project** to pick it again.

Choose a dataset and start training. The built-in examples are for testing. With a folder of images, the image generator decodes only the selected batch. Other dataset formats may need to fit in memory.

**Samples per batch** controls how much data the device handles at once. **Batches per update** accumulates gradients. For example, four batches of eight samples contribute to one optimizer update of 32 samples. Some example adapters cap batch size at the number of available examples. Adversarial projects update two optimizers separately and use one batch per update.

Projects uses local PyTorch on CPU, Apple GPU or CUDA. The model, gradients and optimizer state must fit on one device. If activation memory is tight, reduce the batch size and increase accumulation. Set a local limit in **Research → Budget** before starting. Stopping early can lose progress because the checkpoint is written at completion.

When training finishes, choose **Open trained model in Blocks** and click **Run**. Keep the graph and weights together. Changing the graph invalidates the checkpoint. Managed jobs accept graph blocks only and cannot execute Python function blocks.

## CLI

Run these commands from a writable directory.

```sh
telos blueprint train --template audio --steps 60 --batch-size 4 --accumulation 2
telos blueprint train --project my-graph.json --device cpu
```

The final JSON includes a checkpoint path. Substitute that path below.

```sh
telos blueprint sample checkpoints/blueprint-EXAMPLE/weights.pt
```

CLI runs are independent of the Desktop budget.
