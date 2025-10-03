# verify.py
"""
Signature verification using backbone embedding model.
Usage example:
  python verify.py --backbone ../models/backbone_embedding.keras \
                   --genuine ../test_data/U017/genuine/g1.png ../test_data/U017/genuine/g2.png \
                   --test ../test_data/U017/test001g.png \
                   --global-threshold 0.6859
"""
import argparse
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Import the same preprocessing used for training
from preprocess import preprocess_for_model, IMG_SIZE

EPS = 1e-10

def get_embedding(emb_model, img_path):
    """
    Produces an L2-normalized embedding for a given image path using the embedding model.
    Uses the same preprocessing pipeline (preprocess_for_model) as training.
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    # preprocess_for_model expects a tf.string scalar; call with tf.constant for safety
    img_tensor = preprocess_for_model(tf.constant(img_path), target_size=IMG_SIZE)  # returns 0..255 RGB tensor
    # Apply EfficientNet preprocess_input (same as training)
    img_pre = tf.keras.applications.efficientnet.preprocess_input(img_tensor)  # -1..1
    # Add batch dim
    batch = tf.expand_dims(img_pre, axis=0)  # shape (1, H, W, 3)
    # Predict embedding
    emb = emb_model.predict(batch, verbose=0)
    emb = np.asarray(emb).reshape(-1)
    # ensure L2 normalization (backbone should already output normalized vectors, but be safe)
    norm = np.linalg.norm(emb) + EPS
    emb = emb / norm
    return emb

def enrollment_embeddings(emb_model, genuine_paths):
    """
    Compute embeddings for a list of enrollment (genuine) image paths.
    Returns numpy array shape (N, dim).
    """
    if len(genuine_paths) == 0:
        raise ValueError("No genuine enrollment images provided.")
    embs = []
    for p in genuine_paths:
        embs.append(get_embedding(emb_model, p))
    return np.stack(embs, axis=0)

def compute_scores(enrol_embs, test_emb):
    """
    Compute cosine similarities between each enrollment embedding and test embedding.
    Returns 1D numpy array length N.
    """
    # Embs are L2-normalized, so dot product = cosine similarity
    sims = np.dot(enrol_embs, test_emb)
    return sims.flatten()

def dynamic_threshold_from_enrol(enrol_embs, scale=0.88, floor=0.45):
    """
    Compute dynamic per-user threshold from pairwise enrollment similarities.
    Returns a conservative threshold (median * scale), with a small floor to avoid too low values.
    """
    n = enrol_embs.shape[0]
    if n < 2:
        return None  # caller should fall back to global threshold
    sims = []
    for i in range(n):
        for j in range(i+1, n):
            sims.append(float(np.dot(enrol_embs[i], enrol_embs[j])))
    sims = np.array(sims)
    median_sim = float(np.median(sims))
    thr = median_sim * scale
    return max(thr, floor)

def verify(emb_model_path, genuine_paths, test_path, scale=0.88, global_threshold=None, verbose=True):
    """
    Main verification function.
    - emb_model_path: path to backbone_embedding.keras
    - genuine_paths: list of up to N enrollment genuine images
    - test_path: path to test signature image
    - scale: per-user scale for dynamic threshold calculation
    - global_threshold: optional float (from evaluate.py EER) to combine with dynamic threshold
    """
    if not os.path.exists(emb_model_path):
        raise FileNotFoundError(f"Embedding model not found: {emb_model_path}")

    # Load embedding model (backbone)
    emb_model = load_model(emb_model_path, compile=False)

    # Compute enrollment embeddings
    enrol_embs = enrollment_embeddings(emb_model, genuine_paths)  # (N, dim)
    test_emb = get_embedding(emb_model, test_path)               # (dim,)

    # Compute per-enrol similarity scores
    sims = compute_scores(enrol_embs, test_emb)
    median_sim = float(np.median(sims))
    mean_sim = float(np.mean(sims))

    # Compute dynamic per-user threshold (if possible)
    dynamic_th = dynamic_threshold_from_enrol(enrol_embs, scale=scale)

    # Decision logic:
    # - If we have dynamic_th: Accept if median_sim >= dynamic_th OR median_sim >= global_threshold (if provided)
    # - If we don't have dynamic_th: Accept if median_sim >= global_threshold (if global_threshold provided),
    #   otherwise fallback to a default value (0.6).
    decision = "Forged"
    used_threshold = None

    if dynamic_th is not None:
        used_threshold = dynamic_th
        if median_sim >= dynamic_th:
            decision = "Genuine"
        elif global_threshold is not None and median_sim >= float(global_threshold):
            # allow global threshold to accept borderline cases
            decision = "Genuine"
    else:
        # no dynamic threshold (single enrolment); rely on global threshold or fallback
        if global_threshold is not None:
            used_threshold = float(global_threshold)
            decision = "Genuine" if median_sim >= float(global_threshold) else "Forged"
        else:
            # fallback default
            used_threshold = 0.6
            decision = "Genuine" if median_sim >= used_threshold else "Forged"

    if verbose:
        print("\n=== Signature Verification Report ===")
        print(f"Embedding model: {emb_model_path}")
        print("Enrollment images:")
        for p in genuine_paths:
            print("  -", p)
        print("Test image:", test_path)
        print("Cosine similarities (enrol vs test):", [round(float(x), 4) for x in sims])
        print(f"median_sim = {median_sim:.4f}, mean_sim = {mean_sim:.4f}")
        print(f"dynamic_threshold (scale={scale}) = {dynamic_th}")
        print(f"global_threshold = {global_threshold}")
        print(f"Used threshold = {used_threshold}")
        print("Decision:", decision)
        print("=====================================\n")

    return {
        "median_sim": median_sim,
        "mean_sim": mean_sim,
        "dynamic_threshold": dynamic_th,
        "global_threshold": global_threshold,
        "used_threshold": used_threshold,
        "decision": decision,
        "per_enrollment_scores": sims.tolist()
    }

def parse_args_and_run():
    parser = argparse.ArgumentParser(description="Verify signature using an embedding backbone.")
    parser.add_argument("--backbone", required=True, help="Path to backbone_embedding.keras (embedding model)")
    parser.add_argument("--genuine", nargs="+", required=True, help="Paths to genuine enrollment images (at least 1; 2+ recommended)")
    parser.add_argument("--test", required=True, help="Path to test signature image")
    parser.add_argument("--scale", type=float, default=0.88, help="Scale used to compute per-user dynamic threshold (default 0.88)")
    parser.add_argument("--global-threshold", type=float, default=None, help="Optional calibrated global threshold (from evaluate.py/EER)")
    parser.add_argument("--quiet", action="store_true", help="If set, minimal printing")
    args = parser.parse_args()

    result = verify(
        emb_model_path=args.backbone,
        genuine_paths=args.genuine,
        test_path=args.test,
        scale=args.scale,
        global_threshold=args.global_threshold,
        verbose=not args.quiet
    )

    # Print decision succinctly (exit code not set)
    print("FINAL DECISION:", result["decision"])

if __name__ == "__main__":
    parse_args_and_run()
