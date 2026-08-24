import os, numpy as np, pandas as pd, pickle
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

SEQ_LEN = 30

def build_sequences_from_keypoints(keypoints_root='data/keypoints', out_npz='data/sequences/dataset.npz', stride=5):
    keypoints_root = Path(keypoints_root)
    if not keypoints_root.exists():
        raise FileNotFoundError(f'Keypoints folder not found: {keypoints_root}')

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    classes = sorted([p.name for p in keypoints_root.iterdir() if p.is_dir()])
    if not classes:
        raise ValueError(f'No class folders found in {keypoints_root}')

    X = []
    y = []
    sources = []
    for c in classes:
        files = sorted(keypoints_root.joinpath(c).glob('*.npy'))
        if len(files) < SEQ_LEN:
            print(f'Skipping {c}: only {len(files)} frames, need at least {SEQ_LEN}.')
            continue

        # load and convert to sequence list
        kps = [np.load(str(f)) for f in files]
        # For each contiguous window of length SEQ_LEN create sequence (overlapping stride 5 for more data)
        for i in range(0, len(kps) - SEQ_LEN + 1, stride):
            seq = kps[i:i+SEQ_LEN]
            if len(seq) != SEQ_LEN:
                continue
            # flatten each frame to (34,) coords (x,y for 17 keypoints)
            seq_flat = []
            for frame_kp in seq:
                coords = []
                for (y_coord, x_coord, score) in frame_kp:
                    coords.extend([float(x_coord), float(y_coord)])
                seq_flat.append(coords)
            X.append(seq_flat)
            y.append(c)
            sources.append(f'{c}:{i}')
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    if len(X)==0:
        raise ValueError('No sequences found. Collect more data or reduce SEQ_LEN.')
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    # save label encoder
    with open(out_path.parent / 'label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    np.savez_compressed(out_npz, sequences=X, labels=y_enc, sources=np.array(sources))
    print('Saved dataset to', out_npz, 'with', X.shape[0], 'sequences and classes:', list(le.classes_))

if __name__ == '__main__':
    build_sequences_from_keypoints()
