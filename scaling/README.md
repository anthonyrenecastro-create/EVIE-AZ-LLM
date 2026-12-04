# E.V.I.E. 2.5B scale-up (experimental)

The operator requested cloud training without a sovereignty requirement. This additive track preserves the original Alpha 002 model and uses its actual AZTransformer class with a wider/deeper configuration:

- 2,492,344,320 trainable parameters (232.48x the 10,720,512 research model).
- Width 3072, 22 blocks, 24 heads, head dimension 128, GELU expansion 4, tied 257-token byte embedding, RMSNorm, RoPE, context 1024.
- New random weights required: no direct checkpoint expansion or training transfer from Alpha 002.
- GPU path: one BF16-capable 80 GB-class GPU with at least 70 GiB free VRAM; no automatic paid jobs. FP32 model and AdamW optimizer, BF16 autocast, gradient accumulation, recomputation. Approx. 9.97 GB FP32 weights; 29.91 GB model + optimizer moments before checkpoint overhead. Reserve at least 35 GiB free on durable disk.
- Pilot default: 20 optimizer updates, 8 x 1023 predicted bytes per update = 163,680 byte predictions. Engineering validation only.

## Evidence

Original source class instantiated on meta device; exact parameter count confirmed. Small 426,752-parameter CPU trainer completed two updates and a resumed third update; weights matched uninterrupted three-step training exactly. Forward and gradient parity against original model verified on CPU. No allocation, training or quality evaluation at full size; GPU performance and memory fit unverified.

## Run

Open notebooks/EVIE_2p5B_GPU.ipynb in Colab or use a persistent GPU VM. The notebook verifies and extracts the original Alpha 002 ZIP. On a VM, extract the ZIP, copy scaling/evie_2p5b.py into the extracted AZ-LLM-Standalone directory under scaling/, then from that root run:

    PYTHONPATH=. python scaling/evie_2p5b.py --train /path/train.txt --val /path/validation.txt --out /durable/evie-pilot --steps 20 --confirm-data-rights

Use the same options and --resume with a larger total --steps to continue, after backing up resume.pt and resume.json. Verify corpus licensing and document-level disjointness. Store large checkpoints outside standard Git.

The previous checkpoint loader's 250M cap remains unchanged. The new runner uses its own resume format and has no production inference adapter, pVRAM acceleration, BlackBox integration, or full distributed pretraining support. This is a commissioning pilot, not a released trained model.
