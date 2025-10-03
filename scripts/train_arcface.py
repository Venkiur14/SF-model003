# train_arcface.py
"""
Train ArcFace-style classifier on genuine signature images (one class per user).
Saves:
  - arcface_best.keras (best checkpoint by val_accuracy)
  - backbone_embedding.keras (backbone that outputs L2-normalized embeddings)
  - arcface_model_final.keras (final model)
"""

import os
import math
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

# Local imports - ensure this file is in the same folder as preprocess.py and dataset_utils.py
from dataset_utils import build_label_map, list_train_images
from preprocess import preprocess_for_model, IMG_SIZE

# ---------- ArcMarginProduct layer ----------
class ArcMarginProduct(layers.Layer):
    """Implements additive angular margin (ArcFace)"""
    def __init__(self, n_classes, s=30.0, m=0.5, **kwargs):
        super().__init__(**kwargs)
        self.n_classes = n_classes
        self.s = s
        self.m = m

    def build(self, input_shape):
        emb_dim = input_shape[0][-1]
        # Weight matrix (emb_dim, n_classes)
        self.W = self.add_weight(name='W',
                                 shape=(emb_dim, self.n_classes),
                                 initializer='glorot_uniform',
                                 trainable=True)

    def call(self, inputs):
        embeddings, labels = inputs  # embeddings: (B,emb), labels: (B,)
        # l2 normalize embeddings and weights
        x = tf.nn.l2_normalize(embeddings, axis=1)
        W = tf.nn.l2_normalize(self.W, axis=0)  # (emb_dim, n_classes)
        logits = tf.matmul(x, W)  # cos(theta)
        logits = tf.clip_by_value(logits, -1.0 + 1e-7, 1.0 - 1e-7)
        theta = tf.acos(logits)
        # cos(theta + m) for target classes
        target_logits = tf.cos(theta + self.m)
        one_hot = tf.one_hot(labels, depth=self.n_classes)
        output = logits * (1.0 - one_hot) + target_logits * one_hot
        output *= self.s
        return output

# ---------- Backbone ----------
def build_backbone(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), emb_dim=128):
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet', input_shape=input_shape)
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(emb_dim)(x)
    out = tf.nn.l2_normalize(x, axis=1)
    model = Model(base.input, out, name='backbone')
    return model

# ---------- Dataset pipeline ----------
def preprocess_and_batch(paths, labels, batch_size, shuffle=True, repeat=False):
    """
    Returns tf.data.Dataset that yields ((images, labels), labels) suitable for ArcFace model.fit.
    - preprocess_for_model expects a tf.string path and returns 0..255 RGB tensor.
    - we apply EfficientNet preprocess_input (scales to -1..1).
    """
    paths = list(paths)
    labels = list(labels)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=max(1024, len(labels)), reshuffle_each_iteration=True)

    def _map_fn(path, lab):
        # preprocess_for_model uses tf ops and accepts tf.string scalar
        img = preprocess_for_model(path)  # 0..255 RGB tensor (H,W,3)
        img = tf.keras.applications.efficientnet.preprocess_input(img)  # -1..1
        lab = tf.cast(lab, tf.int32)
        return img, lab

    ds = ds.map(lambda p, l: _map_fn(p, l), num_parallel_calls=tf.data.AUTOTUNE)
    if repeat:
        ds = ds.repeat()
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # Keras model inputs are [input_image, label_input]; so provide x=(images, labels) and y=labels
    ds = ds.map(lambda imgs, labs: ((imgs, labs), labs), num_parallel_calls=tf.data.AUTOTUNE)
    return ds

# ---------- Main ----------
def main(args):
    dataset_dir = args.dataset_dir
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    label_map, valid_users = build_label_map(dataset_dir, min_genuine=args.min_genuine)
    num_classes = len(label_map)
    if num_classes == 0:
        raise RuntimeError("No valid users found - increase dataset or lower --min-genuine")

    print(f"Found {num_classes} classes (users) for training.")

    X, y = list_train_images(label_map, dataset_dir)
    # Stratified split by labels
    train_paths, val_paths, train_labels, val_labels = train_test_split(X, y, test_size=args.val_frac, stratify=y, random_state=42)

    print(f"Total images: {len(X)}, Train: {len(train_paths)}, Val: {len(val_paths)}")

    # Prepare tf.data datasets
    train_ds = preprocess_and_batch(train_paths, train_labels, batch_size=args.batch_size, shuffle=True, repeat=True)
    val_ds = preprocess_and_batch(val_paths, val_labels, batch_size=args.batch_size, shuffle=False, repeat=False)

    # Build models
    backbone = build_backbone(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), emb_dim=args.emb_dim)
    # Full arcface model takes image and label input
    inp = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name='input_image')
    lbl = layers.Input(shape=(), dtype=tf.int32, name='label')
    emb = backbone(inp)
    arc_logits = ArcMarginProduct(num_classes, s=args.s, m=args.m)([emb, lbl])
    out = layers.Softmax(name='softmax')(arc_logits)
    model = Model([inp, lbl], out, name='arcface_model')

    model.compile(optimizer=optimizers.Adam(learning_rate=args.lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # Callbacks
    ckpt_path = os.path.join(save_dir, "arcface_best.keras")
    ckpt = ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True, verbose=1)
    es = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True, verbose=1)
    rl = ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=3, min_lr=1e-7, verbose=1)

    steps_per_epoch = int(math.ceil(len(train_paths) / args.batch_size))
    val_steps = int(math.ceil(len(val_paths) / args.batch_size)) if len(val_paths) > 0 else 0

    print("Starting training...")
    model.fit(
        train_ds,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds if val_steps > 0 else None,
        validation_steps=val_steps if val_steps > 0 else None,
        callbacks=[ckpt, es, rl],
        verbose=1
    )

    # Save backbone and final model
    backbone_save = os.path.join(save_dir, "backbone_embedding.keras")
    final_model_save = os.path.join(save_dir, "arcface_model_final.keras")
    backbone.save(backbone_save)
    model.save(final_model_save)
    print("Training complete. Models saved to:", save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="../dataset", help="Path to dataset folder")
    parser.add_argument("--save-dir", default="../models", help="Where to save models")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--s", type=float, default=30.0)
    parser.add_argument("--m", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-genuine", type=int, default=4)
    parser.add_argument("--val-frac", type=float, default=0.15)
    args = parser.parse_args()
    main(args)
