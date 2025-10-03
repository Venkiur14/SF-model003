# verify.py
"""
Load backbone_embedding.keras (trained backbone) and verify a test image against up to 4 enrollment images.
Usage:
  python verify.py --backbone ../models/backbone_embedding.keras --genuine ../dataset/user_001/genuine/g1.png ../dataset/user_001/genuine/g2.png --test ../some_test.png
"""

import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from preprocess import preprocess_for_model
from sklearn.metrics.pairwise import cosine_similarity

EPS = 1e-10

def get_embedding(emb_model, path):
    img = preprocess_for_model(path)  # returns 0..255 RGB
    img = tf.keras.applications.efficientnet.preprocess_input(img)  # -1..1
    batch = tf.expand_dims(img, 0)
    emb = emb_model.predict(batch, verbose=0)[0]
    # ensure l2-normalize
    emb = emb / (np.linalg.norm(emb) + EPS)
    return emb

def enrollment_embeddings(emb_model, genuine_paths):
    embs = [get_embedding(emb_model, p) for p in genuine_paths]
    return np.stack(embs, axis=0)

def compute_scores(enrol_embs, test_emb):
    # cosine similarities between test and each enrollment embedding
    sims = (enrol_embs @ test_emb.T).reshape(-1)
    return sims

def dynamic_threshold_from_enrol(enrol_embs, scale=0.9):
    # compute pairwise enrolment similarities and return scaled mean
    if enrol_embs.shape[0] < 2:
        return 0.6
    sims = cosine_similarity(enrol_embs)
    # take upper triangle (exclude diag)
    idxs = np.triu_indices_from(sims, k=1)
    pair_sims = sims[idxs]
    mean_sim = float(np.mean(pair_sims))
    std_sim = float(np.std(pair_sims))
    # threshold is slightly lower than mean (conservative)
    return max(0.45, mean_sim * scale)

# (inside verify.py) -- replace verify(...) function or integrate the following logic

def verify(emb_model_path, genuine_paths, test_path, scale=0.88, global_threshold=None, verbose=True):
    emb_model = load_model(emb_model_path, compile=False)
    enrol_embs = enrollment_embeddings(emb_model, genuine_paths)
    test_emb = get_embedding(emb_model, test_path)
    sims = compute_scores(enrol_embs, test_emb)
    median_sim = float(np.median(sims))
    mean_sim = float(np.mean(sims))
    dynamic_th = dynamic_threshold_from_enrol(enrol_embs, scale)

    # combine with optional global threshold (from evaluate.py/EER). Accept if either threshold is met.
    if global_threshold is not None:
        decision = "Genuine" if (median_sim >= dynamic_th or median_sim >= float(global_threshold)) else "Forged"
    else:
        decision = "Genuine" if median_sim >= dynamic_th else "Forged"

    if verbose:
        print("Enrollment paths:", genuine_paths)
        print("Per-enrollment cosine sims:", [round(float(x), 4) for x in sims])
        print(f"median_sim={median_sim:.4f}, mean_sim={mean_sim:.4f}, dynamic_threshold={dynamic_th:.4f}")
        if global_threshold is not None:
            print(f"global_threshold={float(global_threshold):.4f}")
        print("Decision:", decision)
    return {"median_sim": median_sim, "mean_sim": mean_sim, "threshold": dynamic_th, "decision": decision}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, help="Path to backbone_embedding.keras (or .h5)")
    parser.add_argument("--genuine", nargs="+", required=True, help="Paths to up to 8 genuine enrolment images")
    parser.add_argument("--test", required=True, help="Test image path")
    parser.add_argument("--scale", type=float, default=0.88, help="Scale applied to enrol mean for threshold")
    args = parser.parse_args()
    res = verify(args.backbone, args.genuine, args.test, scale=args.scale, verbose=True)
