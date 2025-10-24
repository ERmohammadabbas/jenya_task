# LSTM Text Generator (Shakespeare example)

This project trains an LSTM-based text generator on a large text corpus (example: Shakespeare) and can generate new text from a seed.

Contents
- `train_text_generator.py` — main script: dataset download, preprocessing, model training, generation.
- `requirements.txt` — Python dependencies.
- `sample_outputs.txt` — example seed prompts and generated text samples.

Dataset
Use a public-domain text like Shakespeare's Complete Works from Project Gutenberg:

- URL: https://www.gutenberg.org/files/100/100-0.txt

Quick start (PowerShell on Windows)

1) Create and activate a virtualenv (recommended):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2) Install dependencies:

```powershell
pip install -r requirements.txt
```

3) Train the model (will download dataset if not present):

```powershell
python .\"train_text_generator.py" --mode train --dataset_url "https://www.gutenberg.org/files/100/100-0.txt" --epochs 30 --seq_length 30
```

Adjust `--epochs`, `--batch_size`, and `--seq_length` as needed.

4) Generate text (after training or using saved model/tokenizer):

```powershell
python .\"train_text_generator.py" --mode generate --seed "to be, or not to be" --gen_len 100 --temperature 0.8
```

Notes
- Using word-level tokenization with Keras Tokenizer; uses sparse categorical crossentropy for memory efficiency.
- For experimentation, change `--embedding_dim`, number of LSTM layers, `--seq_length`, and sampling temperature.

License
This repository is a small demo for interview/learning purposes.
