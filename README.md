# Character-Level Transformer

A small, independently written decoder-only Transformer for character-level next-token prediction. The model uses causal self-attention, learned position embeddings, residual connections, layer normalization, and a feed-forward network implemented with PyTorch modules.

## Requirements

- Python 3.10 or newer
- PyTorch 2.0 or newer
- A UTF-8 plain-text corpus for training

Install the dependency:

```powershell
python -m pip install -r requirements.txt
```

## Train

Save your own text corpus as `corpus.txt`, then train a model:

```powershell
python transformer_lm.py train --input corpus.txt --steps 1000
```

The corpus is split into training and validation portions. The model writes its checkpoint to `transformer.pt` and prints training and validation cross-entropy while training. Use `--help` to see options for model size, batch size, context length, and training duration.

## Generate text

Use characters that appear in the training corpus for the prompt:

```powershell
python transformer_lm.py sample --checkpoint transformer.pt --prompt "Once upon a time"
```

Sampling options include `--tokens`, `--temperature`, and `--top-k`. Use `--top-k 0` to sample from the full vocabulary.

## Notes

- No dataset or pretrained weights are included. Provide a corpus you are permitted to use.
- CUDA is used automatically when available; otherwise training runs on CPU.
- Character-level results depend on the corpus and are not directly comparable to word-tokenized language-model metrics.
