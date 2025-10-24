import streamlit as st
import pickle
import os

st.set_page_config(page_title='LSTM Text Generator', layout='centered')

st.title('LSTM Text Generator')

st.markdown('Load a trained Keras model (`.h5`) and a `tokenizer.pkl` to generate text.')

model_path = st.text_input('Model path', 'lstm_text_gen.h5')
tokenizer_path = st.text_input('Tokenizer path', 'tokenizer.pkl')

seed = st.text_area('Seed text', 'to be or not to be')
seq_length = st.number_input('Sequence length', min_value=1, value=20)
gen_len = st.number_input('Generated tokens', min_value=1, value=100)
temperature = st.slider('Temperature', min_value=0.1, max_value=2.0, value=1.0)

if st.button('Generate'):
    try:
        import tensorflow as tf
    except Exception as e:
        st.error(f'Failed to import TensorFlow: {e}\nMake sure you installed dependencies in your environment.')
    else:
        try:
            model = tf.keras.models.load_model(model_path)
        except Exception as e:
            st.error(f'Failed to load model: {e}')
            model = None
        tokenizer = None
        try:
            with open(tokenizer_path, 'rb') as f:
                tokenizer = pickle.load(f)
        except Exception as e:
            st.error(f'Failed to load tokenizer: {e}')

        if model is not None and tokenizer is not None:
            from train_text_generator import generate_text, clean_text
            out = generate_text(model, tokenizer, seed, seq_length, gen_len, temperature)
            st.subheader('Generated text')
            st.write(seed + ' ' + out)

        # Fallback: if model or tokenizer missing, use a simple bigram generator on sample_small.txt
        if model is None or tokenizer is None:
            st.info('Using fallback generator (no model/tokenizer found). This uses a simple bigram model built from sample_small.txt if present.')
            try:
                from train_text_generator import clean_text
                # load sample text
                sample_path = 'sample_small.txt'
                if not os.path.exists(sample_path):
                    st.error(f'No sample text found at {sample_path}. Place a small text file there or train a model first.')
                else:
                    with open(sample_path, 'r', encoding='utf-8') as f:
                        txt = clean_text(f.read())
                    words = txt.split()
                    # build bigram probabilities
                    from collections import defaultdict
                    bigrams = defaultdict(list)
                    for a, b in zip(words, words[1:]):
                        bigrams[a].append(b)

                    # generate
                    out_words = []
                    cur = seed.split()[-1] if seed.split() else words[0]
                    for _ in range(gen_len):
                        choices = bigrams.get(cur, None)
                        if not choices:
                            # pick a random start
                            import random
                            cur = random.choice(words)
                            choices = bigrams.get(cur, words)
                        import random
                        nxt = random.choice(choices)
                        out_words.append(nxt)
                        cur = nxt
                    st.subheader('Generated (fallback)')
                    st.write(seed + ' ' + ' '.join(out_words))
            except Exception as e:
                st.error(f'Fallback generation failed: {e}')
