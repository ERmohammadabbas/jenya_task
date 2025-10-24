import os
import tempfile
from train_text_generator import clean_text


def test_quick_smoke_no_tf():
    """Quick smoke test that does not require TensorFlow: verify cleaning and sequence creation logic using a pure-Python tokenizer."""
    data_path = os.path.join(os.path.dirname(__file__), '..', 'sample_small.txt')
    data_path = os.path.abspath(data_path)
    assert os.path.exists(data_path), f"sample file missing: {data_path}"

    with open(data_path, 'r', encoding='utf-8') as f:
        raw = f.read()
    text = clean_text(raw)


    words = text.split()
    assert len(words) > 0

    # build simple vocab
    vocab = {}
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab) + 1

    seq_length = 5
    sequences = []
    token_ids = [vocab[w] for w in words]
    for i in range(seq_length, len(token_ids)):
        seq = token_ids[i - seq_length:i + 1]
        sequences.append(seq)

    assert len(sequences) > 0
