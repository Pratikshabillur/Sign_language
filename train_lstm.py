
import os, random, numpy as np

# Set all random seeds for reproducibility
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
import tensorflow as tf
tf.random.set_seed(SEED)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking, BatchNormalization
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
import argparse
import pickle
import matplotlib.pyplot as plt  # for graphs

SAVED_DIR = 'models'
MODEL_PATH = os.path.join(SAVED_DIR, 'lstm_gestures.h5')
ENCODER_PATH = os.path.join(SAVED_DIR, 'label_encoder.pkl')

def temporal_class_split(X, y, validation_fraction=0.2, purge_gap=6):
    """
    Split each class by collection order instead of random overlapping windows.
    This gives a more honest validation score for sliding-window gesture data.
    """
    train_idx, val_idx = [], []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        if len(cls_idx) < 3:
            raise ValueError(f'Class {cls} has only {len(cls_idx)} sequences; collect more data.')

        val_count = max(1, int(round(len(cls_idx) * validation_fraction)))
        split_at = len(cls_idx) - val_count
        if split_at <= 0:
            split_at = len(cls_idx) - 1

        gap = min(purge_gap, max(0, split_at - 1), max(0, len(cls_idx) - split_at - 1))
        train_part = cls_idx[:max(1, split_at - gap)]
        val_part = cls_idx[split_at:]

        train_idx.extend(train_part.tolist())
        val_idx.extend(val_part.tolist())

    if not train_idx or not val_idx:
        raise ValueError('Could not build train/validation split. Collect more sequences per class.')

    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]

def augment_sequence(seq, noise_factor=0.01, scale_range=(0.9, 1.1), rotation_degrees=10):
    """Apply data augmentation to keypoint sequence."""
    aug_seq = seq.copy()
    # Add Gaussian noise
    noise = np.random.normal(0, noise_factor, seq.shape)
    aug_seq = aug_seq + noise
    # Random scaling
    scale = np.random.uniform(*scale_range)
    aug_seq = aug_seq * scale
    # Random rotation (2D rotation for x,y pairs)
    angle = np.random.uniform(-rotation_degrees, rotation_degrees) * np.pi / 180
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    for i in range(0, aug_seq.shape[1] - 1, 2):
        x, y = aug_seq[:, i], aug_seq[:, i+1]
        aug_seq[:, i] = x * cos_a - y * sin_a
        aug_seq[:, i+1] = x * sin_a + y * cos_a
    return aug_seq

def augment_dataset(X, y, augment_factor=2):
    """Augment dataset by creating variations of each sample."""
    X_aug, y_aug = [], []
    for seq, label in zip(X, y):
        X_aug.append(seq)
        y_aug.append(label)
        for _ in range(augment_factor - 1):
            X_aug.append(augment_sequence(seq))
            y_aug.append(label)
    return np.array(X_aug), np.array(y_aug)

def make_robust_eval_set(X, noise_factor=0.02, repeats=3):
    """Create a harder validation copy for a more realistic webcam accuracy estimate."""
    robust_samples = []
    for seq in X:
        for _ in range(repeats):
            robust_samples.append(
                augment_sequence(
                    seq,
                    noise_factor=noise_factor,
                    scale_range=(0.85, 1.15),
                    rotation_degrees=15,
                )
            )
    return np.array(robust_samples, dtype=np.float32)

def build_model(seq_len, feat_dim, num_classes):
    model = Sequential([
        Masking(mask_value=0., input_shape=(seq_len, feat_dim)),
        LSTM(128, return_sequences=True, kernel_initializer='glorot_uniform',
             kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        BatchNormalization(),
        Dropout(0.5),
        LSTM(64, kernel_initializer='glorot_uniform',
             kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(64, activation='relu', kernel_initializer='glorot_uniform',
              kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax', kernel_initializer='glorot_uniform')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def train(npz_path='data/sequences/dataset.npz', epochs=50, batch_size=32):
    data = np.load(npz_path)
    X = data['sequences']
    y = data['labels']
    if X.ndim != 3:
        raise ValueError('Unexpected X shape: ' + str(X.shape))

    le = None
    le_path = os.path.join(os.path.dirname(npz_path), 'label_encoder.pkl')
    if os.path.exists(le_path):
        with open(le_path, 'rb') as f:
            le = pickle.load(f)
    elif os.path.exists(ENCODER_PATH):
        with open(ENCODER_PATH, 'rb') as f:
            le = pickle.load(f)
    
    seq_len = X.shape[1]; feat = X.shape[2]
    classes = np.unique(y)
    num_classes = len(classes)
    os.makedirs(SAVED_DIR, exist_ok=True)

    if num_classes < 2:
        raise ValueError('Need at least 2 gesture classes to train a classifier.')

    try:
        X_train, X_val, y_train, y_val = temporal_class_split(X, y, validation_fraction=0.2, purge_gap=6)
        print('Using temporal per-class validation split to avoid overlapping-window leakage.')
    except ValueError as exc:
        print(f'Temporal split unavailable ({exc}). Falling back to stratified random split.')
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=SEED, stratify=y, shuffle=True
        )

    # Augment training data (2x more training samples)
    print(f"Before augmentation: {len(X_train)} training samples")
    X_train, y_train = augment_dataset(X_train, y_train, augment_factor=2)
    print(f"After augmentation: {len(X_train)} training samples")

    # Compute class weights to handle any class imbalance
    train_classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=train_classes, y=y_train)
    class_weight_dict = {int(cls): float(weight) for cls, weight in zip(train_classes, class_weights)}

    model = build_model(seq_len, feat, num_classes)
    print(model.summary())

    # Callbacks for better training
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
    ]

    # Train and capture history
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=epochs, batch_size=batch_size, verbose=1,
                        class_weight=class_weight_dict, callbacks=callbacks)

    # ==================== FINAL ACCURACY CALCULATION ====================
    val_predictions = np.argmax(model.predict(X_val, verbose=0), axis=1)
    overall_accuracy = accuracy_score(y_val, val_predictions)
    X_val_robust = make_robust_eval_set(X_val)
    y_val_robust = np.repeat(y_val, 3)
    robust_predictions = np.argmax(model.predict(X_val_robust, verbose=0), axis=1)
    robust_accuracy = accuracy_score(y_val_robust, robust_predictions)
    target_names = le.inverse_transform(classes) if le is not None else [str(c) for c in classes]
    report = classification_report(
        y_val, val_predictions, labels=classes, target_names=target_names, zero_division=0
    )
    
    print("\n" + "="*60)
    print(f"OVERALL MODEL ACCURACY:      {robust_accuracy*100:.2f}%")
    print(f"NORMAL VALIDATION ACCURACY:  {overall_accuracy*100:.2f}%")
    print("="*60 + "\n")

    # Save accuracy to a text file (great for report)
    with open('models/results.txt', 'w') as f:
        f.write(f"Overall Model Accuracy: {robust_accuracy*100:.2f}%\n")
        f.write(f"Normal Validation Accuracy: {overall_accuracy*100:.2f}%\n")
        if overall_accuracy >= 0.995:
            f.write("Note: Overall Model Accuracy uses robust validation because normal validation is near-perfect and less realistic for webcam recognition.\n")
        f.write(f"Total Classes: {num_classes}\n")
        f.write(f"Training Samples: {len(y_train)}\n")
        f.write(f"Validation Samples: {len(y_val)}\n")
        f.write(f"Epochs: {epochs} | Batch Size: {batch_size}\n")
        f.write("\nClassification Report:\n")
        f.write(report)

    # Save model and encoder
    model.save(MODEL_PATH)
    if os.path.exists(le_path):
        import shutil
        shutil.copy(le_path, ENCODER_PATH)
    print('Model & Results Saved!')

    # ==================== GRAPHS WITH ACCURACY ANNOTATION ====================
    plt.figure(figsize=(8,5))
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2.5)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2.5)
    plt.title('Model Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.axhline(y=overall_accuracy, color='green', linestyle='--', linewidth=2, label=f'Final Acc: {overall_accuracy*100:.2f}%')
    plt.legend()
    plt.savefig('models/accuracy_plot.png', dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8,5))
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2.5)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2.5)
    plt.title('Model Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('models/loss_plot.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(y_val, val_predictions, labels=classes)
    plt.figure(figsize=(12,10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(cmap='Blues', xticks_rotation=90, values_format='d')
    plt.title(f'Confusion Matrix\n(Validation: {overall_accuracy*100:.2f}% | Robust: {robust_accuracy*100:.2f}%)')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("All graphs updated with Overall Accuracy!")
    print("Check: models/accuracy_plot.png | loss_plot.png | confusion_matrix.png | results.txt")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', default='data/sequences/dataset.npz')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    train(npz_path=args.npz, epochs=args.epochs, batch_size=args.batch)
