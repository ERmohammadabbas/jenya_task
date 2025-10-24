"""
train_text_generator.py

Usage:
  Train:  python train_text_generator.py --mode train --dataset_url <url> [--epochs 30]
  Gen:    python train_text_generator.py --mode generate --seed "seed text" [--gen_len 100]

This script downloads a dataset (if requested), preprocesses it (lowercase, strip punctuation),
tokenizes at the word level, creates sequences, defines an LSTM model, trains it, and can
generate text using temperature sampling.
"""

import argparse
import os
import re
import string
import pickle
import urllib.request
from urllib.error import URLError

try:
    from tqdm import tqdm
except Exception:
    # fallback no-op tqdm
    def tqdm(x, **kwargs):
        return x

import numpy as np



def download_file(url, out_path):
    """Download a file using requests if available, otherwise urllib as a fallback.

    This function avoids importing `requests` at module import time so tests that only
    import helper functions don't require requests to be installed.
    """
    if os.path.exists(out_path):
        print(f"Dataset already present at {out_path}")
        return out_path
    print(f"Downloading dataset from {url} -> {out_path}")
    try:
        import requests
        r = requests.get(url, stream=True)
        r.raise_for_status()
        with open(out_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1024):
                if chunk:
                    f.write(chunk)
        return out_path
    except Exception:
        try:
            urllib.request.urlretrieve(url, out_path)
            return out_path
        except URLError as e:
            raise RuntimeError(f"Failed to download dataset: {e}")


def clean_text(text):
    # lower, remove punctuation (keep simple whitespace separation)
    text = text.lower()
    # replace punctuation with spaces
    text = re.sub(r"[{}]".format(re.escape(string.punctuation)), " ", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def create_sequences(tokenizer, text, seq_length):
    # Convert whole cleaned text to sequence of token ids
    tokens = tokenizer.texts_to_sequences([text])[0]
    sequences = []
    for i in range(seq_length, len(tokens)):
        seq = tokens[i - seq_length:i + 1]  # input seq_length tokens + target
        sequences.append(seq)
    sequences = np.array(sequences)
    X = sequences[:, :-1]
    y = sequences[:, -1]
    return X, y


def build_model(vocab_size, seq_length, embedding_dim=100, lstm_units=256, num_layers=1):
    # import tf/keras here to avoid requiring TF at module import time
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, LSTM, Dense

    model = Sequential()
    model.add(Embedding(input_dim=vocab_size + 1, output_dim=embedding_dim, input_length=seq_length))
    for i in range(num_layers - 1):
        model.add(LSTM(lstm_units, return_sequences=True))
    model.add(LSTM(lstm_units))
    model.add(Dense(vocab_size + 1, activation='softmax'))
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


def build_tuned_model(vocab_size, seq_length, embedding_dim=128, lstm_units=256, num_layers=2, dropout=0.3, bidirectional=True):
    """Build a tuned model variant: embedding -> (Bi)LSTM layers with dropout -> dense

    This architecture is useful for experimentation (deeper, dropout, bidirectional).
    """
    # import here to avoid TF required at module import
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional

    model = Sequential()
    model.add(Embedding(input_dim=vocab_size + 1, output_dim=embedding_dim, input_length=seq_length))
    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        layer = LSTM(lstm_units, return_sequences=return_seq)
        if bidirectional:
            layer = Bidirectional(layer)
        model.add(layer)
        if dropout and dropout > 0:
            model.add(Dropout(dropout))
    model.add(Dense(vocab_size + 1, activation='softmax'))
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


def build_gru_model(vocab_size, seq_length, embedding_dim=128, gru_units=256, num_layers=1, dropout=0.0):
    """Build a GRU-based model variant."""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, GRU, Dense, Dropout

    model = Sequential()
    model.add(Embedding(input_dim=vocab_size + 1, output_dim=embedding_dim, input_length=seq_length))
    for i in range(num_layers - 1):
        model.add(GRU(gru_units, return_sequences=True))
        if dropout and dropout > 0:
            model.add(Dropout(dropout))
    model.add(GRU(gru_units))
    if dropout and dropout > 0:
        model.add(Dropout(dropout))
    model.add(Dense(vocab_size + 1, activation='softmax'))
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


def build_attention_model(vocab_size, seq_length, embedding_dim=128, lstm_units=256, num_layers=1, dropout=0.0):
    """Build an LSTM + simple attention model."""
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout, TimeDistributed

    inputs = Input(shape=(seq_length,))
    x = Embedding(input_dim=vocab_size + 1, output_dim=embedding_dim, input_length=seq_length)(inputs)
    for i in range(num_layers - 1):
        x = LSTM(lstm_units, return_sequences=True)(x)
        if dropout and dropout > 0:
            x = Dropout(dropout)(x)
    # final LSTM returns sequences for attention
    x = LSTM(lstm_units, return_sequences=True)(x)
    # simple attention: compute weights and context vector
    attn = Dense(1, activation='tanh')(x)
    attn = tf.keras.layers.Flatten()(attn)
    attn = tf.keras.layers.Activation('softmax')(attn)
    attn = tf.keras.layers.RepeatVector(lstm_units)(attn)
    attn = tf.keras.layers.Permute([2, 1])(attn)
    context = tf.keras.layers.Multiply()([x, attn])
    context = tf.keras.layers.Lambda(lambda z: tf.keras.backend.sum(z, axis=1))(context)
    if dropout and dropout > 0:
        context = Dropout(dropout)(context)
    outputs = Dense(vocab_size + 1, activation='softmax')(context)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-12) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


def generate_text(model, tokenizer, seed_text, seq_length, gen_len=100, temperature=1.0):
    result = []
    text = clean_text(seed_text)
    for _ in range(gen_len):
        token_list = tokenizer.texts_to_sequences([text])[0]
        token_list = token_list[-seq_length:]
        if len(token_list) < seq_length:
            token_list = [0] * (seq_length - len(token_list)) + token_list
        x = np.array(token_list)[None, :]
        preds = model.predict(x, verbose=0)[0]
        next_index = sample_with_temperature(preds, temperature)
        # map index to word (tokenizer index_word)
        next_word = tokenizer.index_word.get(next_index, '')
        if next_word == '':
            break
        text += ' ' + next_word
        result.append(next_word)
    return ' '.join(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'generate'], default='train')
    parser.add_argument('--dataset_url', type=str, default='https://www.gutenberg.org/files/100/100-0.txt')
    parser.add_argument('--dataset_path', type=str, default='shakespeare.txt')
    parser.add_argument('--seq_length', type=int, default=20)
    parser.add_argument('--embedding_dim', type=int, default=100)
    parser.add_argument('--lstm_units', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=1)
    parser.add_argument('--model_variant', choices=['basic', 'tuned'], default='basic', help='Which architecture variant to use')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout for tuned model')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--model_path', type=str, default='lstm_text_gen.h5')
    parser.add_argument('--tokenizer_path', type=str, default='tokenizer.pkl')
    parser.add_argument('--seed', type=str, default='to be or not to be')
    parser.add_argument('--gen_len', type=int, default=100)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--vocab_size', type=int, default=None, help='Limit vocabulary size (optional)')
    args = parser.parse_args()

    if args.mode == 'train':
        # download dataset if needed
        download_file(args.dataset_url, args.dataset_path)
        with open(args.dataset_path, 'r', encoding='utf-8', errors='ignore') as f:
            raw = f.read()
        text = clean_text(raw)

        # Fit tokenizer
        # import TF/Keras pieces here to avoid requiring them at module import time
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

        tokenizer = Tokenizer(num_words=args.vocab_size, oov_token=None, filters='')
        tokenizer.fit_on_texts([text])
        vocab_size = min(args.vocab_size, len(tokenizer.word_index)) if args.vocab_size else len(tokenizer.word_index)
        print(f"Vocab size: {vocab_size}")

        X, y = create_sequences(tokenizer, text, args.seq_length)
        print(f"Created {len(X)} sequences")

        # split
        split_at = int(0.9 * len(X))
        X_train, X_val = X[:split_at], X[split_at:]
        y_train, y_val = y[:split_at], y[split_at:]

        if args.model_variant == 'basic':
            model = build_model(vocab_size, args.seq_length, args.embedding_dim, args.lstm_units, args.num_layers)
        else:
            model = build_tuned_model(vocab_size, args.seq_length, embedding_dim=args.embedding_dim, lstm_units=args.lstm_units, num_layers=max(1, args.num_layers), dropout=args.dropout, bidirectional=True)
        model.summary()

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ModelCheckpoint(args.model_path, monitor='val_loss', save_best_only=True)
        ]

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks
        )

        # save tokenizer
        with open(args.tokenizer_path, 'wb') as f:
            pickle.dump(tokenizer, f)
        print(f"Saved tokenizer to {args.tokenizer_path} and model to {args.model_path}")

    elif args.mode == 'generate':
        # load model and tokenizer
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"Model not found at {args.model_path}. Train first.")
        if not os.path.exists(args.tokenizer_path):
            raise FileNotFoundError(f"Tokenizer not found at {args.tokenizer_path}. Train first.")
        import tensorflow as tf
        model = tf.keras.models.load_model(args.model_path)
        with open(args.tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)

        out = generate_text(model, tokenizer, args.seed, args.seq_length, args.gen_len, args.temperature)
        print('\n--- Generated text ---')
        print(args.seed + ' ' + out)
        print('--- end ---\n')


if __name__ == '__main__':
    main()
