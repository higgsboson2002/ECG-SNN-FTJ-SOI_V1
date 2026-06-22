"""Dataset splitting helpers for subject-dependent and independent evaluation."""

import numpy as np
from sklearn.model_selection import train_test_split


def stratified_split(labels: np.ndarray, test_size: float = 0.25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    return train_test_split(indices, test_size=test_size, random_state=seed, stratify=labels)


def leave_one_subject_out(subject_ids: np.ndarray, test_subject: int) -> tuple[np.ndarray, np.ndarray]:
    subject_ids = np.asarray(subject_ids)
    test = np.flatnonzero(subject_ids == test_subject)
    train = np.flatnonzero(subject_ids != test_subject)
    if not len(test) or not len(train):
        raise ValueError("both train and test subjects are required")
    return train, test
