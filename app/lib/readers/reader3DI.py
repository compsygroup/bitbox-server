import pandas as pd
import numpy as np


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


def read_landmarks(file):
    _data = np.loadtxt(file, ndmin=2)
    num_cols = _data.shape[1]

    if num_cols == 102:  # 51 * 2
        schema = 'ibug51'
        axes = 'xy'
        dim = 2
        lm_type = 'landmark'
        fmt = 'for each frame (rows) [x, y] values of the detected landmarks'
    elif num_cols == 153:  # 51 * 3
        schema = 'ibug51'
        axes = 'xyz'
        dim = 3
        lm_type = 'landmark-can'
        fmt = 'for each frame (rows) [x, y, z] values of the canonicalized landmarks'
    else:
        raise ValueError("Unrecognized landmark schema.")

    num_landmarks = num_cols // dim
    column_list = [f'{c}{i}' for i in range(num_landmarks) for c in axes]
    data = pd.DataFrame(_data, columns=column_list)

    return {
        'backend': '3di',
        'frame count': data.shape[0],
        'type': lm_type,
        'format': fmt,
        'schema': schema,
        'dimension': dim,
        'data': data
    }


def read_expression(file):
    if file.endswith('.parquet'):
        cols = ['frame', 'timestamp', 'track_id'] + [f'ge{i}' for i in range(79)]
        data = pd.read_parquet(file, columns=cols)
        return {
            'backend': '3di',
            'frame count': int(data['frame'].nunique()) if not data.empty else 0,
            'type': 'expression',
            'format': 'for each tracked face frame (rows) [frame, timestamp, track_id, ge0, ..., ge78]',
            'schema': '3di-g79',
            'dimension': 3,
            'data': data
        }

    _data = np.loadtxt(file, ndmin=2)
    num_coeff = _data.shape[1]

    if num_coeff == 79:
        backend = '3di'
        schema = '3di-g79'
        column_list = ['ge' + str(i) for i in range(num_coeff)]
        fmt = 'for each frame (rows) [ge0, ge1, ..., ge78] values corresponding to global expression coefficients'
    elif num_coeff == 50:
        backend = 'facialbasis'
        schema = 'facialbasis-l50'
        le_idx = {'lb': (0, 5),
                  'rb': (5, 10),
                  'no': (10, 13),
                  'le': (13, 20),
                  're': (20, 27),
                  'mo': (27, 50)}
        column_list = []
        for key, value in le_idx.items():
            for i, _ in enumerate(range(value[0], value[1])):
                column_list.append(f'{key}{i}')
        fmt = 'for each frame (rows) [lb0, lb1, ...] values corresponding to localized expression coefficients'
    else:
        raise ValueError("Unrecognized expression schema.")

    data = pd.DataFrame(_data, columns=column_list)

    return {
        'backend': backend,
        'frame count': data.shape[0],
        'type': 'expression',
        'format': fmt,
        'schema': schema,
        'dimension': 3,
        'data': data
    }