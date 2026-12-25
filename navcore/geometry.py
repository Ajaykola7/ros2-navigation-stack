"""Planar poses as arrays (..., 3): x, y, heading."""

import numpy as np


def wrap(angle):
    """Into [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def compose(a, b):
    """Pose b, given relative to a, in the frame a is given in."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([a[..., 0] + c * b[..., 0] - s * b[..., 1], a[..., 1] + s * b[..., 0] + c * b[..., 1], wrap(a[..., 2] + b[..., 2])], -1)


def relative(a, b):
    """Pose b seen from a: compose(a, relative(a, b)) == b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(b[..., 2] - a[..., 2])], -1)


def move(pose, v, w, dt):
    """Drive at speed v and turn rate w for dt seconds, along an exact arc."""
    pose = np.asarray(pose, float)
    half = 0.5 * np.asarray(w) * dt
    chord = np.asarray(v) * dt * np.sinc(half / np.pi)
    return np.stack([pose[..., 0] + chord * np.cos(pose[..., 2] + half), pose[..., 1] + chord * np.sin(pose[..., 2] + half),
                     wrap(pose[..., 2] + 2 * half)], -1)
