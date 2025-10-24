# Hyperparameter Experiments and Notes

This file lists small experiments you can run to compare architectures and hyperparameters.

1) Baseline (basic)
- Architecture: Embedding(100) -> LSTM(256) -> Dense
- Seq length: 20
- Epochs: 20
- Notes: Fast to train on small vocab, gives basic coherence over short spans.

2) Tuned (bidirectional + dropout)
- Architecture: Embedding(128) -> Bidirectional(LSTM(256)) + Dropout(0.3) -> Dense
- Try num_layers=2 for deeper memory.
- Effects: Bidirectional layers capture context in both directions during training which can improve prediction for small sequences; dropout helps regularize but may slow convergence.

3) Sequence length experiments
- Short (10-20): faster training, less long-range coherence.
- Long (40-100): better long-range dependencies but needs more model capacity and training time.

4) Embedding dimension
- 50-128: reasonable default.
- Larger embeddings (200+) may help for larger vocabularies.

5) Temperature sampling during generation
- temperature < 1.0: more conservative and repetitive outputs.
- temperature > 1.0: more diverse but risk of incoherence.

Recommended approach
- Start with the small sample and `--model_variant tuned --num_layers 1 --dropout 0.2` for quick checks.
- For final runs, use full dataset, increase `lstm_units` and `num_layers`, train longer, and evaluate generated samples at multiple temperatures.
