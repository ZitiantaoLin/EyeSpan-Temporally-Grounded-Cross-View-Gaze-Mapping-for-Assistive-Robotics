"""Chapter 4 metrics: localization error, error rate, jitter.
(Computational cost, ms/frame, is measured in eyespan_pipeline.run_sequence.)

Error is the Euclidean distance (px) between the predicted and the annotated
target location in the 224 x 224 exo image. All metrics are aggregated per frame.
"""

import numpy as np

IMG_SIZE = 224
DIAG = np.hypot(IMG_SIZE, IMG_SIZE)          # 316.8 px


def point_errors(pred, gt):
    """pred, gt: arrays of shape (N, 2). Returns per-frame error (N,)."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    return np.hypot(pred[:, 0] - gt[:, 0], pred[:, 1] - gt[:, 1])


def localization_error(err):
    """Typical accuracy: mean and median error."""
    return {'MeanErr': float(np.mean(err)), 'MedErr': float(np.median(err))}


def error_rate(err, levels=(0.30, 0.40, 0.50)):
    """Share of frames (%) whose error exceeds 30 / 40 / 50 % of the image diagonal
    (95 / 127 / 158 px at 224 x 224). At these scales the prediction has usually
    left the target object, so the three levels describe successively deeper
    regions of the tail of the error distribution."""
    return {f'>{int(l * 100)}%': float((err > DIAG * l).mean() * 100) for l in levels}


def stable_segments(frames, gt, tol_px=12, min_len=3):
    """Stable fixation segments from the annotation: runs of >= min_len consecutive
    annotated frames in which the target moves <= tol_px. Computed per sequence.

    frames: sorted annotated frame indices; gt: (N, 2) target locations.
    Returns a list of segments, each a list of frame indices.
    """
    frames, gt = np.asarray(frames), np.asarray(gt, float)
    if len(frames) < min_len:
        return []
    step = np.bincount(np.diff(frames)).argmax()        # regular annotation interval
    segs, cur = [], [frames[0]]
    for i in range(1, len(frames)):
        consecutive = abs(frames[i] - cur[-1] - step) <= 1
        still = np.hypot(*(gt[i] - gt[i - 1])) <= tol_px
        if consecutive and still:
            cur.append(frames[i])
        else:
            if len(cur) >= min_len:
                segs.append(cur)
            cur = [frames[i]]
    if len(cur) >= min_len:
        segs.append(cur)
    return segs


def jitter_displacements(pred_by_frame, segments):
    """Frame-to-frame displacement of the prediction inside stable segments.
    The target is not moving there, so any movement of the prediction is jitter.

    pred_by_frame: {frame_index: (x, y)}. Returns a list of displacements (px);
    pool these over all sequences and average to get Jitter. Use the same
    segments for every method.
    """
    d = []
    for seg in segments:
        pts = [pred_by_frame[f] for f in seg if f in pred_by_frame]
        d += [float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(pts[:-1], pts[1:])]
    return d


def summarize(err):
    """Localization error and error rate for one method."""
    err = np.asarray(err, float)
    return {'N': len(err), **localization_error(err), **error_rate(err)}


def baseline_predictions(n, seed=42):
    """Content-independent reference points: image centre and uniform random."""
    rng = np.random.RandomState(seed)
    return {'center': np.full((n, 2), IMG_SIZE / 2.0), 'random': rng.uniform(0, IMG_SIZE, (n, 2))}
