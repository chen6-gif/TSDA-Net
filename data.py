from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import scipy.io as scio
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances_argmin
from sklearn.preprocessing import MinMaxScaler


SEED_IV_LABELS = np.array(
    [
        [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
        [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
        [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
    ],
    dtype=np.int64,
)


@dataclass
class SessionData:
    subject: int
    session: int
    windows: np.ndarray
    trials: np.ndarray
    neighbors: np.ndarray
    geometry: np.ndarray

    def __len__(self) -> int:
        return len(self.windows)


@dataclass
class LabeledSource:
    data: SessionData
    labels: np.ndarray


def build_context_indices(segment_ids: np.ndarray, length: int = 17) -> np.ndarray:
    segment_ids = np.asarray(segment_ids)
    if segment_ids.ndim != 1 or len(segment_ids) == 0 or length < 1 or length % 2 == 0:
        raise ValueError("Expected nonempty 1D segment_ids and positive odd length")
    result = np.empty((len(segment_ids), length), dtype=np.int64)
    offsets = np.arange(-(length // 2), length // 2 + 1)
    for seg in np.unique(segment_ids):
        rows = np.flatnonzero(segment_ids == seg)
        clipped = np.clip(np.arange(len(rows))[:, None] + offsets, 0, len(rows) - 1)
        result[rows] = rows[clipped]
    return result


def list_session_files(dataset: str, session: int, data_root: Path) -> dict[int, Path]:
    files = sorted((Path(data_root) / str(session)).glob("*.mat"))
    by_subject = {}
    for path in files:
        subject = int(path.stem.split("_")[0])
        by_subject[subject] = path
    if set(by_subject) != set(range(1, 16)):
        raise ValueError(f"Expected 15 subjects in {Path(data_root) / str(session)}")
    return by_subject


def load_label_table(dataset: str, session: int, data_root: Path) -> np.ndarray:
    if dataset == "seediv":
        return SEED_IV_LABELS[session - 1]
    labels = np.asarray(scio.loadmat(Path(data_root) / "label.mat")["label"]).reshape(-1)
    return labels.astype(np.int64) + 1


def load_session_mat(
    path: Path,
    dataset: str,
    session: int,
    subject: int,
    context_length: int = 17,
) -> SessionData:
    mat = scio.loadmat(path, verify_compressed_data_integrity=True)
    keys = sorted(
        (int(m.group(1)), key)
        for key in mat
        for m in [re.fullmatch(r"de_LDS(\d+)", key)]
        if m
    )
    expected = 15 if dataset == "seed" else 24
    if [trial for trial, _ in keys] != list(range(1, expected + 1)):
        raise ValueError(f"Unexpected trial keys in {path}")

    blocks, trials = [], []
    for trial, key in keys:
        block = np.asarray(mat[key], dtype=np.float64)
        blocks.append(block.transpose(1, 0, 2))
        trials.append(np.full(block.shape[1], trial, dtype=np.int64))

    raw = np.concatenate(blocks, axis=0)
    trials_arr = np.concatenate(trials, axis=0)
    flat = raw.reshape(len(raw), 310)
    std = flat.std(axis=0, ddof=0)
    safe_std = np.where(std > 1e-12, std, 1.0)
    normalized = np.clip((flat - flat.mean(axis=0)) / (3.0 * safe_std), -1.0, 1.0)
    geometry = MinMaxScaler(feature_range=(-1.0, 1.0)).fit_transform(flat)

    return SessionData(
        subject=subject,
        session=session,
        windows=normalized.reshape(-1, 62, 5).astype(np.float32),
        trials=trials_arr,
        neighbors=build_context_indices(trials_arr, context_length),
        geometry=geometry,
    )


def cluster_purity(labels: np.ndarray, clusters: np.ndarray) -> float:
    mask = clusters >= 0
    if not mask.any():
        return 0.0
    correct = sum(
        int(np.unique(labels[clusters == k], return_counts=True)[1].max())
        for k in np.unique(clusters[mask])
    )
    return correct / int(mask.sum())


def calibrate_dbscan(sources: dict[int, LabeledSource]) -> dict[str, float | int]:
    ref = sources[min(sources)]
    best_purity = -1.0
    best_params = None
    for eps in np.arange(1.0, 5.1, 0.5):
        for min_samples in range(3, 7):
            clusters = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(ref.data.geometry)
            n_valid = len(np.unique(clusters[clusters >= 0]))
            noise_ratio = float((clusters < 0).mean())
            if n_valid < 2 or noise_ratio > 0.5:
                continue
            purity = cluster_purity(ref.labels, clusters)
            if purity > best_purity:
                best_purity = purity
                best_params = {"eps": float(eps), "min_samples": min_samples}
    if best_params is None:
        best_params = {"eps": 3.0, "min_samples": 3}
    return best_params


def attach_noise(geometry: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    valid = np.unique(clusters[clusters >= 0])
    if len(valid) == 0:
        return np.zeros(len(geometry), dtype=np.int64)
    out = clusters.copy()
    noise = out < 0
    if noise.any():
        centroids = np.stack([geometry[out == k].mean(axis=0) for k in valid])
        out[noise] = valid[pairwise_distances_argmin(geometry[noise], centroids)]
    return np.unique(out, return_inverse=True)[1].astype(np.int64)


def cluster_target_session(
    target: SessionData,
    dbscan_params: dict[str, float | int],
    context_length: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    raw_clusters = DBSCAN(**dbscan_params).fit_predict(target.geometry)
    clusters = attach_noise(target.geometry, raw_clusters)
    target_neighbors = build_context_indices(clusters, context_length)
    return clusters, target_neighbors


def majority_vote(predictions: np.ndarray, clusters: np.ndarray, num_classes: int) -> np.ndarray:
    voted = np.empty_like(predictions)
    for k in np.unique(clusters):
        mask = clusters == k
        voted[mask] = np.bincount(predictions[mask], minlength=num_classes).argmax()
    return voted


def prepare_loso_split(
    dataset: str,
    session: int,
    target_subject: int,
    data_root: Path,
    context_length: int = 17,
) -> tuple[dict[int, LabeledSource], SessionData, np.ndarray, int]:
    files = list_session_files(dataset, session, data_root)
    table = load_label_table(dataset, session, data_root)
    sources = {}
    for subject in sorted(set(files) - {target_subject}):
        sess = load_session_mat(files[subject], dataset, session, subject, context_length)
        sources[subject] = LabeledSource(sess, table[sess.trials - 1].copy())
    target = load_session_mat(files[target_subject], dataset, session, target_subject, context_length)
    target_labels = table[target.trials - 1].copy()
    num_classes = 3 if dataset == "seed" else 4
    return sources, target, target_labels, num_classes


class SessionSampler:
    def __init__(self, subjects: list[int], target_clusters: np.ndarray, seed: int = 42):
        self.source_rng = np.random.default_rng(seed)
        self.target_rng = np.random.default_rng(seed + 1000)
        self.order = self.source_rng.permutation(sorted(subjects)).tolist()
        self.cursor = 0
        self.target_clusters = target_clusters

    def sample_sources(
        self,
        sources: dict[int, LabeledSource],
        num_subjects: int = 6,
        centers_per_subject: int = 64,
    ) -> tuple[list[tuple[int, np.ndarray]], np.ndarray]:
        chosen = [self.order[(self.cursor + i) % len(self.order)] for i in range(num_subjects)]
        self.cursor = (self.cursor + num_subjects) % len(self.order)
        views = []
        group_pieces = []
        offset = 0
        for subject in chosen:
            sess = sources[subject].data
            n = min(centers_per_subject, len(sess))
            ids = self.source_rng.choice(len(sess), n, replace=False)
            views.append((subject, ids))
            trials = sess.trials[ids]
            group_pieces.append(trials + offset)
            offset += int(trials.max()) + 1
        return views, np.concatenate(group_pieces)

    def sample_target_views(
        self,
        num_target_windows: int,
        num_views: int = 2,
        view_size: int = 64,
        shared_anchors: int = 32,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        n = min(view_size, num_target_windows)
        a = min(shared_anchors, n)
        shared = self.target_rng.choice(num_target_windows, a, replace=False)
        rest = np.setdiff1d(np.arange(num_target_windows), shared)
        views, group_ids = [], []
        for _ in range(num_views):
            ids = np.concatenate([shared, self.target_rng.choice(rest, n - a, replace=False)])
            ids = self.target_rng.permutation(ids)
            views.append(ids)
            group_ids.append(self.target_clusters[ids])
        return views, group_ids
