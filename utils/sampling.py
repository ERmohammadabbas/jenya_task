import numpy as np


def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-12) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


def top_k_top_p_filtering(probs, top_k=0, top_p=0.0):
    """Filter a probability distribution using top-k and/or nucleus (top-p) filtering.

    probs: 1D numpy array of probabilities (not logit)
    Returns filtered probs (still sum to 1)
    """
    probs = probs.copy()
    if top_k > 0:
        # keep only top_k
        indices = np.argsort(probs)[-top_k:]
        mask = np.ones_like(probs, dtype=bool)
        mask[:] = False
        mask[indices] = True
        probs[~mask] = 0.0

    if top_p > 0.0 and top_p <= 1.0:
        sorted_indices = np.argsort(-probs)
        sorted_probs = probs[sorted_indices]
        cumulative = np.cumsum(sorted_probs)
        # keep tokens until cumulative > top_p
        keep = cumulative <= top_p
        if not np.any(keep):
            # always keep at least one
            keep[0] = True
        mask = np.zeros_like(probs, dtype=bool)
        mask[sorted_indices[keep]] = True
        probs[~mask] = 0.0

    s = probs.sum()
    if s <= 0:
        # fallback to uniform
        probs = np.ones_like(probs) / len(probs)
    else:
        probs = probs / s
    return probs


def sample_from_probs(probs, temperature=1.0, top_k=0, top_p=0.0):
    if temperature != 1.0:
        probs = np.log(probs + 1e-12) / temperature
        exp_probs = np.exp(probs)
        probs = exp_probs / np.sum(exp_probs)
    probs = top_k_top_p_filtering(probs, top_k=top_k, top_p=top_p)
    return np.random.choice(len(probs), p=probs)
