# Gemini 4 Neon — No-code architecture design in Télos Desktop

Implement a visual ML IDE in the existing Tauri app on `v2.0.0-rc1`. The product requirement is broad architecture coverage from the Desktop GUI. A user must be able to start with a blank Blueprint, build and inspect the model, train it from scratch, and use its trained outputs without writing Python, pasting JSON, importing a custom module, opening a terminal, or asking an agent to write code. Presets can teach and accelerate the workflow. Every part of a preset must be visible, editable, and independently constructible from the operator library.

## Start with the current code and its limits

- `desktop/public/studio.js` renders the Graph editor. It can connect built-in PyTorch modules and custom Python nodes. The custom Python node can remain available for existing projects. It does not satisfy this brief's visual coverage requirement.
- `telos/blueprints.py` builds the current feed-forward graph. Extend its typed values, operator schemas, graph execution and validation. Preserve earlier saved Blueprints.
- `desktop/public/blueprint-runner.js`, `desktop/src-tauri/src/main.rs`, and `telos/blueprint_runner.py` cover the existing image workflow. Reuse its functional pieces and give model, data, training, and inference their own visible settings and results.
- `examples/blueprints/image_ddpm.py` is the reference behavior for the first acceptance run. It predicts noise with a timestep-conditioned U-Net and samples through 64 reverse steps. The companion Graph currently wraps the Python implementation in a single node. Replace that demo with a graph whose denoiser, noise schedule, loss, and reverse sampler can each be opened and edited in Desktop.

## Build composable primitives

1. **Typed, shape-aware graph.** Offer typed tensor, scalar, tuple, dictionary, state and condition ports. Support symbolic batch, sequence and spatial axes, shape inference where available, and precise errors at the node and port. Make ports and parameters editable through forms. Give the user explicit views for shared weights, model inputs, outputs and intermediate tensors.
2. **Model operator library.** Include tensor indexing, gather/scatter, shape and axis operations, arithmetic, reductions, activations, embeddings, normalization, dense and convolutional layers, resampling, attention and masks, graph aggregation, state updates, routing and expert dispatch. Expose initialization, parameter sharing, frozen parameters and precision as visual settings.
3. **Reusable subgraphs and control flow.** Let users group operators into reusable modules with typed interfaces. Support conditionals, bounded loops and scans, explicit carried state, and parameter sharing across invocations. Represent recurrent models, iterative denoising, autoregressive decoding and routing in those constructs. Validate loop interfaces and expose iteration limits and diagnostics.
4. **Data, learning and inference.** Provide visual adapters for image, text, tabular, time-series and graph datasets. Compose targets, losses, optimizers, schedules, metrics and evaluation in the GUI. Bind checkpoints to the saved architecture and run settings. Surface progress, cancellation, logs, memory errors and export. Include visual inference for images, generated text, probabilities and numeric predictions, plus an inspectable tensor view.
5. **Make the library extensible in the editor.** Users should be able to build higher-level operators from existing primitives, test the subgraph, and save it to their library entirely in Desktop. If a family needs a primitive or data adapter users cannot express, implement it and expose it in the GUI. Keep the Code tab as an optional interface for existing users.

## Prove generality with working families

| Family | No-code acceptance run |
| --- | --- |
| MLP and convolutional networks | Build a classifier from blank, train, save a checkpoint, reopen, and inspect predictions. |
| Diffusion | Recreate the 32×32 RGB DDPM from blank. Build the timestep embedding, U-Net with skip connections, forward noising, loss, and reverse loop as editable graph components. Train from random weights on Shapes and export a nonblank generated PNG using that checkpoint. |
| Transformers and MoE | Build a small causal transformer with attention masking and generation. Swap a feed-forward block for top-k routed experts and inspect routing and expert utilization. Train both on a small text dataset. |
| Recurrence and state-space models | Build a sequence predictor with a scan over visible carried state. Test different sequence lengths and train it. |
| Graph neural networks | Build message aggregation and a graph-level classifier. Verify variable node counts and a training run. |
| Autoencoders and multimodal models | Build and train a VAE with reparameterization and reconstruction/KL losses. Demonstrate a small two-branch image/text model with a joint objective. |
| Adversarial and multi-model training | Build separate generator and discriminator graphs, schedule alternating updates, and verify which parameters each optimizer owns. |

These are release checks for different architectural mechanisms. They do not define the ceiling. Add a held-out architecture assembled by combining primitives from multiple rows to expose assumptions tied to the presets. Track each family as demonstrated, partial, or unsupported, with the exact missing primitive or execution capability.

## Native experience and evidence

Keep the Paper theme and Neon’s graph-first layout. Give canvas space to the model and put secondary controls in compact, contextual panels. Research remains optional. Use the existing image generation pass as a visual baseline. Show the training settings next to a real preview, keep the checkpoint details in a disclosure, and keep progress and results visible. Inspect the running state and the result in the native macOS window.

Begin with a working graphical DDPM as the first milestone. Then use the remaining families to test and extend the shared system. Save the Blueprint files and reproduce each run in the shipped GUI. Capture the blank-to-model editing flow, training, checkpoint reload, and inference. Automated tests and fixture runs can verify execution. Native captures must show the actual controls and generated outputs. Record the exact runs and their limitations. Keep commits small and scoped using `add:`, `fix:`, and `docs:`. Run the Desktop and Blueprint tests and build the native bundle.
