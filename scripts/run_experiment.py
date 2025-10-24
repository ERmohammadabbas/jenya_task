"""Run a single experiment config for text generation models.

Usage:
  python scripts/run_experiment.py --config experiments/config.json

This script trains a model according to the config (which can select variants),
computes validation perplexity, saves model and tokenizer, and writes one-line sample outputs.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def compute_perplexity(model, X, y, batch_size=128):
    # returns exp(mean loss)
    loss = model.evaluate(X, y, batch_size=batch_size, verbose=0)
    # model.evaluate may return [loss, acc]
    if isinstance(loss, list):
        loss = loss[0]
    return float(np.exp(loss))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    from train_text_generator import clean_text, create_sequences

    data_path = cfg.get('dataset_path', 'sample_small.txt')
    with open(data_path, 'r', encoding='utf-8') as f:
        raw = f.read()
    text = clean_text(raw)

    # Tokenizer
    from tensorflow.keras.preprocessing.text import Tokenizer
    tokenizer = Tokenizer(num_words=cfg.get('vocab_size', None), oov_token=None, filters='')
    tokenizer.fit_on_texts([text])
    vocab_size = cfg.get('vocab_size', None) or len(tokenizer.word_index)

    seq_length = cfg.get('seq_length', 20)
    X, y = create_sequences(tokenizer, text, seq_length)

    # split
    split_at = int(0.9 * len(X))
    X_train, X_val = X[:split_at], X[split_at:]
    y_train, y_val = y[:split_at], y[split_at:]

    variant = cfg.get('variant', 'basic')
    # build model using train_text_generator helpers if available
    if variant == 'basic':
        model = __import__('train_text_generator').build_model(vocab_size, seq_length, embedding_dim=cfg.get('embedding_dim', 100), lstm_units=cfg.get('lstm_units', 128), num_layers=cfg.get('num_layers', 1))
    elif variant == 'tuned':
        model = __import__('train_text_generator').build_tuned_model(vocab_size, seq_length, embedding_dim=cfg.get('embedding_dim', 128), lstm_units=cfg.get('lstm_units', 128), num_layers=cfg.get('num_layers', 1), dropout=cfg.get('dropout', 0.2), bidirectional=cfg.get('bidirectional', True))
    elif variant == 'gru':
        model = __import__('train_text_generator').build_gru_model(vocab_size, seq_length, embedding_dim=cfg.get('embedding_dim', 128), gru_units=cfg.get('lstm_units', 128), num_layers=cfg.get('num_layers', 1), dropout=cfg.get('dropout', 0.2))
    elif variant == 'attention':
        model = __import__('train_text_generator').build_attention_model(vocab_size, seq_length, embedding_dim=cfg.get('embedding_dim', 128), lstm_units=cfg.get('lstm_units', 128), num_layers=cfg.get('num_layers', 1), dropout=cfg.get('dropout', 0.2))
    else:
        raise ValueError(f'Unknown variant: {variant}')

    # callbacks
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    out_dir = Path(cfg.get('out_dir', 'experiments'))
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_id = int(time.time())
    model_path = out_dir / f'model_{variant}_{exp_id}.h5'
    checkpoint = ModelCheckpoint(str(model_path), save_best_only=True, monitor='val_loss')
    early = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=cfg.get('epochs', 5), batch_size=cfg.get('batch_size', 64), callbacks=[checkpoint, early])

    # compute perplexity
    ppl = compute_perplexity(model, X_val, y_val, batch_size=cfg.get('batch_size', 64))

    # save tokenizer
    import pickle
    tok_path = out_dir / f'tokenizer_{variant}_{exp_id}.pkl'
    with open(tok_path, 'wb') as f:
        pickle.dump(tokenizer, f)

    # generate sample text
    from utils.sampling import sample_from_probs
    seed = cfg.get('seed', 'to be or not to be')
    # simple generation using model.predict per step
    generated = []
    cur = seed
    for _ in range(cfg.get('gen_len', 100)):
        token_list = tokenizer.texts_to_sequences([clean_text(cur)])[0]
        token_list = token_list[-seq_length:]
        if len(token_list) < seq_length:
            token_list = [0] * (seq_length - len(token_list)) + token_list
        x = np.array(token_list)[None, :]
        preds = model.predict(x, verbose=0)[0]
        idx = sample_from_probs(preds, temperature=cfg.get('temperature', 1.0), top_k=cfg.get('top_k', 0), top_p=cfg.get('top_p', 0.0))
        w = tokenizer.index_word.get(idx, '')
        if w == '':
            break
        generated.append(w)
        cur += ' ' + w

    sample_out = seed + ' ' + ' '.join(generated)

    # write experiment summary
    csv_path = out_dir / 'experiments.csv'
    header = 'exp_id,variant,config,ppl,model_path,tokenizer_path,sample\n'
    row = f'{exp_id},{variant},{json.dumps(cfg)},"{ppl}",{model_path},{tok_path},"{sample_out}\n"\n'
    if not csv_path.exists():
        csv_path.write_text(header)
    with open(csv_path, 'a', encoding='utf-8') as f:
        f.write(row)

    print('Experiment complete')
    print('exp_id:', exp_id)
    print('ppl:', ppl)
    print('model:', model_path)
    print('tokenizer:', tok_path)
    print('sample:', sample_out)


if __name__ == '__main__':
    main()
