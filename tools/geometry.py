import numpy as np


def matches(states, target):
    delta = np.asarray(states) - target
    delta[:, 2] = (delta[:, 2] + np.pi) % (2*np.pi) - np.pi
    return np.flatnonzero(np.max(np.abs(delta), axis=1) < 1e-7)


def measure(path, entry):
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    indices = matches(path, entry)
    indices = [i for i in indices if np.max(np.abs(path[:i+1, 3:] - entry[3:])) < 1e-7]
    assert indices and np.ptp(lengths[indices]) < 1e-7
    prefix = lengths[indices[0]]
    approach = lengths[-1] - prefix
    chord = np.linalg.norm(path[-1, :2] - entry[:2])
    assert approach >= chord - 1e-7
    return dict(prefix=prefix, approach=approach, chord=chord, excess=approach-chord)
