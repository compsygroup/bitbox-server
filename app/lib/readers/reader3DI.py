import pandas as pd
import pyarrow.parquet as pq

_LE_IDX = {
    'lb': (0, 5),
    'rb': (5, 10),
    'no': (10, 13),
    'le': (13, 20),
    're': (20, 27),
    'mo': (27, 50),
}
_LOCAL_EXP_COLS = [
    f'{key}{i}'
    for key, (start, end) in _LE_IDX.items()
    for i in range(end - start)
]


def read_rectangles(file):
    cols = ['frame', 'timestamp', 'track_id', 'confidence', 'x', 'y', 'w', 'h']
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': '3di',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'rectangle',
        'format': 'for each tracked face frame (rows) [frame, timestamp, track_id, confidence, x, y, w, h]',
        'dimension': 2,
        'data': data
    }


def read_pose(file):
    cols = ['frame', 'timestamp', 'track_id', 'tx', 'ty', 'tz', 'rx', 'ry', 'rz']
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': '3di',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'pose',
        'format': 'for each tracked face frame (rows) [frame, timestamp, track_id, tx, ty, tz, rx, ry, rz]',
        'dimension': 3,
        'data': data
    }


def read_landmarks2d(file):
    lmk_cols = [f'{c}{i}' for i in range(51) for c in ('x', 'y')]
    cols = ['frame', 'timestamp', 'track_id'] + lmk_cols
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': '3di',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'landmark',
        'format': 'for each tracked face frame (rows) [frame, timestamp, track_id, x0, y0, ..., x50, y50]',
        'schema': 'ibug51',
        'dimension': 2,
        'data': data
    }


def read_landmarks3d(file):
    lmk_cols = [f'can_{c}{i}' for i in range(51) for c in ('x', 'y', 'z')]
    cols = ['frame', 'timestamp', 'track_id'] + lmk_cols
    data = pd.read_parquet(file, columns=cols)
    data.columns = ['frame', 'timestamp', 'track_id'] + [f'{c}{i}' for i in range(51) for c in ('x', 'y', 'z')]

    return {
        'backend': '3di',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'landmark-can',
        'format': 'for each tracked face frame (rows) [frame, timestamp, track_id, x0, y0, z0, ..., x50, y50, z50]',
        'schema': 'ibug51',
        'dimension': 3,
        'data': data
    }


def read_expression(file):
    schema_cols = set(pq.read_schema(file).names)

    if 'ge0' in schema_cols:
        backend = '3di'
        schema = '3di-g79'
        exp_cols = [f'ge{i}' for i in range(79)]
        fmt = 'for each tracked face frame (rows) [frame, timestamp, track_id, ge0, ..., ge78]'
    elif 'lb0' in schema_cols:
        backend = 'facialbasis'
        schema = 'facialbasis-l50'
        exp_cols = _LOCAL_EXP_COLS
        fmt = 'for each tracked face frame (rows) [frame, timestamp, track_id, lb0, lb1, ...]'
    else:
        raise ValueError("Unrecognized expression schema.")

    cols = ['frame', 'timestamp', 'track_id'] + exp_cols
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': backend,
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'expression',
        'format': fmt,
        'schema': schema,
        'dimension': 3,
        'data': data
    }