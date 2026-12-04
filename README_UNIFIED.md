# E.V.I.E. T3n 2.5B — single active training path

Axiom Zeta Innovations | Engineering preview, not a trained 2.5B model.

Use `scaling/evie_t3n_2p5b.py` for new training. The archived conventional baseline is Git commit `0f75bd5c72e311d44cbade38066660ad20c5de65` on `baseline/evie-2p5b-locked`; no parallel baseline training is required. Earlier notebooks and runners are historical. The Git branch is a pinned recovery reference, not server-enforced protection.

## Integrated architecture

2,492,344,320 trainable parameters: 22 blocks, width 3072, 24 heads, context 1024 byte tokens. The four active T3n field residuals (Architect 1, Smoother 4, Foundation 7, Attractor 9) each use strength 0.05, two bounded Euler steps of 0.05, and the original field defaults. RoPE, tied embeddings, causal masking and the existing 257-token byte vocabulary are preserved. The new Foundation graph is deterministically fitted from the first 1 MiB of training bytes, using a co-occurrence window of two and up to eight neighbors per token. It never consumes validation data. This is a computational adaptation, not validation of physical field theories. No trainable parameters are added.

The remaining six T3n algorithms are retained as source, not activated by this runner: Messenger requires tokenizer migration; Filter requires optimizer validation; Transformer applies to fine-tuning; Regulator to cache management; Magnet to decoding; Finisher to compression. Cross-field tensor coupling is not active. No SNN added. The existing pVRAM, BlackBox and legacy inference API are preserved in the archive but are not integrated into this large-model runner. Do not evaluate active-field weights with the legacy inference path.

## Single workflow

1. Extract the combined ZIP (the repository contains the new primary source and notebook; the ZIP includes the original model, all dependencies and earlier evidence). Use a CUDA-enabled PyTorch runtime and NumPy. Use `python -m pytest -q tests experiments/t3n_evie` on CPU for verification. The optional CUDA test requires BF16 support.
2. Prepare separate UTF-8 text corpora at document level, licensed for training; reserve a third independent test set for later evaluation. The runner checks file hashes but does not prove document-level disjointness. Raw byte windows can cross document boundaries. No EOS is inserted by this pilot.
3. Commission the same integrated model at smoke size on the GPU before full allocation:

       PYTHONPATH=. python scaling/evie_t3n_2p5b.py --smoke --device cuda --train train.txt --val validation.txt --out /durable/evie-smoke --steps 2 --accum 2 --confirm-data-rights

4. On a BF16-capable 80 GB-class GPU with at least 70 GiB free VRAM, run a bounded pilot. Actual full-model fit is unverified. Reserve 35 GiB free for each new checkpoint, plus space for the previous checkpoint during replacement. Prefer persistent storage; Colab storage is ephemeral.

       PYTHONPATH=. python scaling/evie_t3n_2p5b.py --train train.txt --val validation.txt --out /durable/evie-t3n --steps 20 --confirm-data-rights

5. Continue with the same corpus files and settings and a larger total `--steps` plus `--resume`. The runner hashes its code/corpora and verifies the checkpoint and settings. Copy the file named by `latest.json`, the pointer and report to durable storage. Checkpoints include FP32 weights, optimizer states, graph, field configuration and RNG states. Previous checkpoint is retained until the new pointer is published; keep a separate backup. No full distributed trainer or production inference adapter is included. No automated paid allocation.

## Evidence

73 CPU tests passed, 3 skipped (environment-dependent); four active fields match the earlier reference adapter within numerical tolerances, preserve causal prefix behavior, and support activation recomputation and finite gradients. Meta-device parameter count verified. Four small-model updates produced validation NLL 5.57565 to 5.18271 on fixed byte windows; resumed 2+2 updates exactly matched uninterrupted model weights. This is only a mechanics test, not evidence of improved linguistic ability or T3n superiority. See `experiments/t3n_evie/UNIFIED_SMOKE.json`. Full 2.5B training, CUDA parity, peak GPU memory and throughput remain unverified.
