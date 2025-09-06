"""
train_libras.py

Fluxo:
1) Extrai landmarks de vídeos com MediaPipe
2) Gera sequências fixed-length com sliding window + augment
3) Treina modelo TensorFlow
4) Salva modelo e dá instruções para converter para TFJS
"""

import os
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, callbacks
import random
import json
import argparse
import math
import pathlib
import subprocess

# ---------- CONFIG ----------
SEQ_LEN = 30            # frames por sequência
STRIDE = 5              # stride do sliding window
FEATURE_DIM = (33 + 21 + 21) * 3  # pose(33) + handL(21) + handR(21) each with (x,y,z)
BATCH_SIZE = 32
EPOCHS = 60
RANDOM_SEED = 42
AUTOTUNE = tf.data.AUTOTUNE
# ----------------------------

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands


def convert_to_tfjs(model_path_h5, output_dir):
    try:
        subprocess.run([
            "tensorflowjs_converter",
            "--input_format=keras",
            model_path_h5,
            output_dir
        ], check=True)
        print(f"✅ Modelo convertido para TFJS em {output_dir}")
    except Exception as e:
        print("Erro na conversão para TFJS:", e)

def normalize_skeleton(features):
    """
    features: vetor (FEATURE_DIM,) com pose+hands concatenados (xyz).
    Normaliza centralizando no torso e escalando pela largura dos ombros.
    """
    features = features.reshape(-1, 3)  # (n_points, 3)
    pose = features[:33]  # primeiros 33 são corpo

    # torso center ~ média ombro_esq (11) e ombro_dir (12) e quadril_esq (23), quadril_dir (24)
    torso_ids = [11, 12, 23, 24]
    torso_center = pose[torso_ids].mean(axis=0)

    # largura ombros: distância entre 11 (esq) e 12 (dir)
    shoulder_width = np.linalg.norm(pose[11, :2] - pose[12, :2])  # só x,y
    if shoulder_width < 1e-6:
        shoulder_width = 1.0  # evita div zero

    # normalizar
    features = (features - torso_center) / shoulder_width
    return features.reshape(-1)

def extract_landmarks_from_frame(image, pose_solver, hands_solver):
    """
    Retorna vetor 1D de tamanho FEATURE_DIM com (pose + leftHand + rightHand) xyz.
    Se uma mão não for detectada, preenchido com zeros.
    As coordenadas são normalizadas em relação ao frame (x,y) e z é mantido/relativo.
    """
    h, w, _ = image.shape
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # process pose
    pose_res = pose_solver.process(image_rgb)
    # process hands
    hands_res = hands_solver.process(image_rgb)

    # pose landmarks (33) -> use x,y,z (z relativo)
    pose_vec = []
    if pose_res.pose_landmarks:
        for lm in pose_res.pose_landmarks.landmark:
            pose_vec.extend([lm.x, lm.y, lm.z])
    else:
        pose_vec = [0.0] * 33 * 3

    # hands: map which is left/right by landmark handedness if available
    left_vec = [0.0] * 21 * 3
    right_vec = [0.0] * 21 * 3
    if hands_res.multi_hand_landmarks and hands_res.multi_handedness:
        for hand_landmarks, handedness in zip(hands_res.multi_hand_landmarks, hands_res.multi_handedness):
            label = handedness.classification[0].label  # "Left" or "Right"
            tmp = []
            for lm in hand_landmarks.landmark:
                tmp.extend([lm.x, lm.y, lm.z])
            if label == 'Left':
                left_vec = tmp
            else:
                right_vec = tmp

    full = pose_vec + left_vec + right_vec
    arr = np.array(full, dtype=np.float32)
    arr = normalize_skeleton(arr)
    return arr

def extract_from_video(video_path, seq_len=SEQ_LEN, debug=False):
    """
    Extrai todos os frames de um vídeo e converte para uma lista de feature vectors.
    Retorna np.array shape (n_frames, FEATURE_DIM)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Erro abrindo:", video_path)
        return None

    mp_pose_sol = mp_pose.Pose(static_image_mode=False, model_complexity=1, min_detection_confidence=0.5)
    mp_hands_sol = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)

    features = []
    ret = True
    while ret:
        ret, frame = cap.read()
        if not ret:
            break
        feat = extract_landmarks_from_frame(frame, mp_pose_sol, mp_hands_sol)
        features.append(feat)

    cap.release()
    mp_pose_sol.close()
    mp_hands_sol.close()

    if debug:
        print(f"Video {video_path} -> frames: {len(features)}")
    if len(features) == 0:
        return None
    return np.stack(features, axis=0)  # (n_frames, FEATURE_DIM)

def sliding_windows(frames_array, seq_len=SEQ_LEN, stride=STRIDE):
    """
    frames_array: (n_frames, FEATURE_DIM)
    Retorna lista de janelas shape (seq_len, FEATURE_DIM)
    """
    n = frames_array.shape[0]
    windows = []
    if n < seq_len:
        # opcional: pad by repeating last frame
        pad = np.repeat(frames_array[-1:], seq_len - n, axis=0)
        w = np.concatenate([frames_array, pad], axis=0)
        windows.append(w)
        return windows

    for start in range(0, n - seq_len + 1, stride):
        windows.append(frames_array[start:start + seq_len])
    # última janela (garante cobertura final)
    if (n - seq_len) % stride != 0 and n >= seq_len:
        windows.append(frames_array[-seq_len:])
    return windows

# Simple augmentations
def augment_sequence(seq):
    """
    seq: (seq_len, feat)
    Augmentations: small gaussian noise; random temporal drop/upsample; horizontal flip
    """
    out = seq.copy()
    # gaussian noise
    if random.random() < 0.5:
        noise = np.random.normal(0, 0.002, out.shape)
        out = out + noise

    # temporal jitter: drop random frames and interpolate (tempo warp)
    if random.random() < 0.3:
        n_drop = random.randint(0, 3)
        if n_drop > 0:
            idx = sorted(random.sample(range(len(out)), n_drop))
            out = np.delete(out, idx, axis=0)
            # linear interp back to seq_len
            x_old = np.linspace(0, 1, out.shape[0])
            x_new = np.linspace(0, 1, seq.shape[0])
            out = np.array([np.interp(x_new, x_old, out[:,i]) for i in range(out.shape[1])]).T

    # horizontal flip: swap left and right hand features and flip x coordinate
    if random.random() < 0.2:
        out = out.copy()
        # flip x coordinates: every 3rd element starting at 0 is x (assuming ordering xyz xyz ...)
        out[:, 0::3] = 1.0 - out[:, 0::3]  # flip normalized x
        # swap left and right hand blocks (pose(33*3) first, then left(21*3), right(21*3))
        pose_size = 33 * 3
        hand_size = 21 * 3
        left = out[:, pose_size:pose_size + hand_size].copy()
        right = out[:, pose_size + hand_size:pose_size + hand_size + hand_size].copy()
        out[:, pose_size:pose_size + hand_size] = right
        out[:, pose_size + hand_size:pose_size + hand_size + hand_size] = left

    return out

def build_dataset_from_folder(dataset_root, seq_len=SEQ_LEN, stride=STRIDE, augment=False, debug=False):
    """
    Varre dataset_root/<label>/*.mp4 e gera X (N, seq_len, feat) e y (N,)
    Salva mapping de labels em label_map.json
    """
    random.seed(RANDOM_SEED)
    labels = sorted([d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))])
    label2idx = {l:i for i,l in enumerate(labels)}
    X = []
    y = []

    for label in labels:
        folder = os.path.join(dataset_root, label)
        videos = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        print(f"[{label}] videos: {len(videos)}")
        for v in videos:
            frames_feat = extract_from_video(v)
            if frames_feat is None:
                continue
            windows = sliding_windows(frames_feat, seq_len=seq_len, stride=stride)
            for w in windows:
                if augment and random.random() < 0.5:
                    w_aug = augment_sequence(w)
                    X.append(w_aug)
                    y.append(label2idx[label])
                # always add original window
                X.append(w)
                y.append(label2idx[label])
        if debug:
            print(f" after {label}: total sequences {len(X)}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    # salva mapping
    with open(os.path.join(dataset_root, "label_map.json"), "w") as f:
        json.dump(label2idx, f, indent=2)
    print("Dataset shapes:", X.shape, y.shape)
    return X, y, label2idx

def make_tfdata(X, y, batch_size=BATCH_SIZE, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), seed=RANDOM_SEED)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds

def build_model(seq_len=SEQ_LEN, feat=FEATURE_DIM, n_classes=10, dropout=0.35):
    inp = layers.Input(shape=(seq_len, feat))
    # normalize per-feature
    x = layers.LayerNormalization(epsilon=1e-6)(inp)

    # Conv1D temporal filters
    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    # BiLSTM stack
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)

    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def train_flow(dataset_root, output_dir="model_out", augment=True, debug=False):
    X, y, label2idx = build_dataset_from_folder(dataset_root, augment=augment, debug=debug)
    # train/val/test split
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_tmp)

    print("Splits:", X_train.shape, X_val.shape, X_test.shape)

    train_ds = make_tfdata(X_train, y_train, shuffle=True)
    val_ds = make_tfdata(X_val, y_val, shuffle=False)
    test_ds = make_tfdata(X_test, y_test, shuffle=False)

    n_classes = len(label2idx)
    model = build_model(seq_len=SEQ_LEN, feat=FEATURE_DIM, n_classes=n_classes)

    model.summary()

    os.makedirs(output_dir, exist_ok=True)
    chk = callbacks.ModelCheckpoint(os.path.join(output_dir, "best_model.h5"), save_best_only=True, monitor="val_accuracy", mode="max")
    es = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    rl = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4)

    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[chk, es, rl])
    # avaliar
    print("Avaliar no teste:")
    res = model.evaluate(test_ds)
    print(res)

    # salvar modelo Keras nativo
    model_path = os.path.join(output_dir, "libras_model.keras")
    model.save(model_path)

    # depois, converter para TFJS
    import subprocess
    subprocess.run([
        "tensorflowjs_converter",
        "--input_format=keras",
        model_path,
        os.path.join(output_dir, "tfjs_model")
    ], check=True)
            
    # salvar label_map
    with open(os.path.join(output_dir, "label_map.json"), "w") as f:
        json.dump(label2idx, f, indent=2)

    print("Model and label_map saved to", output_dir)
    return model, label2idx, history

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="pasta raiz do dataset")
    parser.add_argument("--out", type=str, default="model_out", help="pasta de saída")
    parser.add_argument("--no-augment", action="store_true", help="desabilita augment")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    train_flow(args.dataset, output_dir=args.out, augment=(not args.no_augment), debug=args.debug)
