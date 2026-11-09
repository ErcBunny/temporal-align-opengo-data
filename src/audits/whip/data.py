"""Read published WHIP action archives in memory, without extracting or caching datasets."""

import io
import tarfile

import numpy as np

FPS = 30.0
# Indices in the official WHIP DATASET_KEYPOINTS, not its reduced MODEL_KEYPOINTS.
JOINT_IDS = {'Hips': 0, 'LeftLeg': 60, 'LeftFoot': 61, 'LeftToeBase': 62,
             'RightLeg': 65, 'RightFoot': 66, 'RightToeBase': 67}


def iter_takes(root, subject=None, take=None):
    """All action archives, including held-out actors and actions; no training-window duplication."""
    for path in sorted(root.glob('*/actions/*.tar')):
        sequence = path.parent.parent.name
        if subject is not None and sequence != subject:
            continue
        if take is None or path.stem == take:
            yield sequence, path.stem, path


def load_take(path):
    """Published frame zero is nominally common to motion and both insoles, at 30 Hz.

    The release stores each foot's channel dictionary as a NumPy object scalar;
    pickle is enabled only for this required input. Only trusted dataset archives
    should be supplied. No author code is imported at runtime.
    """
    with tarfile.open(path) as archive:
        n = int(archive.extractfile('n_frames.txt').read())
        with np.load(io.BytesIO(archive.extractfile('body_tracking/joints_3D.npz').read()),
                     allow_pickle=False) as source:
            positions = np.asarray(source['translations'], dtype=float)
        with np.load(io.BytesIO(archive.extractfile('insoles/readings.npz').read()),
                     allow_pickle=True) as source:
            raw = {side: source[side].item() for side in ('left', 'right')}
    if n < 2 or positions.shape != (n, 69, 3):
        raise ValueError('WHIP n_frames and 69-joint translations disagree')
    insoles = {}
    for foot, side in (('L_Foot', 'left'), ('R_Foot', 'right')):
        channels = {key: np.asarray(value, dtype=float) for key, value in raw[side].items()}
        required = {'acceleration': 3, 'angular_vel': 3, 'pressure': 16, 'force': 1, 'cop': 2}
        if set(channels) != set(required) or any(channels[k].shape != (n, width)
                                               for k, width in required.items()):
            raise ValueError(f'WHIP {side} channels disagree with the published frame grid')
        insoles[foot] = dict(acc=channels['acceleration'], gyr=channels['angular_vel'],
                            force=channels['force'][:, 0], channels=channels)
    return dict(fps=FPS, joints={name: positions[:, j] for name, j in JOINT_IDS.items()}, insoles=insoles,
                info=dict(file=f'{path.parent.parent.name}/actions/{path.name}', n_frames=n))
