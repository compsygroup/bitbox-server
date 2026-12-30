import pandas as pd

_AU_INTENSITY = [
    'AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r', 'AU07_r',
    'AU09_r', 'AU10_r', 'AU12_r', 'AU14_r', 'AU15_r', 'AU17_r',
    'AU20_r', 'AU23_r', 'AU25_r', 'AU26_r', 'AU45_r',
]
_AU_PRESENCE = [
    'AU01_c', 'AU02_c', 'AU04_c', 'AU05_c', 'AU06_c', 'AU07_c',
    'AU09_c', 'AU10_c', 'AU12_c', 'AU14_c', 'AU15_c', 'AU17_c',
    'AU20_c', 'AU23_c', 'AU25_c', 'AU26_c', 'AU28_c', 'AU45_c',
]

def read_confidence(file):
    cols = ['frame', 'face_id', 'timestamp', 'confidence', 'success']
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'openface',
        'frame count': data.shape[0],
        'type': 'confidence',
        'format': 'for each frame (rows) [frame, face_id, timestamp, confidence, success]',
        'dimension': 1,
        'data': data
    }

def read_landmarks2d(file):
    cols = [f'x_{i}' for i in range(68)] + [f'y_{i}' for i in range(68)]
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'openface',
        'frame count': data.shape[0],
        'type': 'landmark',
        'format': 'for each frame (rows) [x_0..x_67, y_0..y_67] values of the detected landmarks',
        'schema': 'multipie68',
        'dimension': 2,
        'data': data
    }
    
def read_landmarks3d(file):
    cols = [f'X_{i}' for i in range(68)] + [f'Y_{i}' for i in range(68)] + [f'Z_{i}' for i in range(68)]
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'openface',
        'frame count': data.shape[0],
        'type': 'landmark-can',
        'format': 'for each frame (rows) [X_0..X_67, Y_0..Y_67, Z_0..Z_67] values of the 3D landmarks',
        'schema': 'multipie68',
        'dimension': 3,
        'data': data
    }

def read_pose(file):
    cols = ['pose_Tx', 'pose_Ty', 'pose_Tz', 'pose_Rx', 'pose_Ry', 'pose_Rz']
    data = pd.read_parquet(file, columns=cols)
    data.columns = ['tx', 'ty', 'tz', 'rx', 'ry', 'rz']

    return {
        'backend': 'openface',
        'frame count': data.shape[0],
        'type': 'pose',
        'format': 'for each frame (rows) [tx, ty, tz, rx, ry, rz] values of the detected face pose',
        'dimension': 3,
        'data': data
    }

def read_gaze(file):
    cols = (
        ['gaze_0_x', 'gaze_0_y', 'gaze_0_z', 'gaze_1_x', 'gaze_1_y', 'gaze_1_z', 'gaze_angle_x', 'gaze_angle_y']
        + [f'eye_lmk_x_{i}' for i in range(56)]
        + [f'eye_lmk_y_{i}' for i in range(56)]
        + [f'eye_lmk_X_{i}' for i in range(56)]
        + [f'eye_lmk_Y_{i}' for i in range(56)]
        + [f'eye_lmk_Z_{i}' for i in range(56)]
    )
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'openface',
        'frame count': data.shape[0],
        'type': 'gaze',
        'format': 'for each frame (rows) gaze vectors, angles, and 2D/3D eye landmarks',
        'dimension': 3,
        'data': data
    }

def read_expression(file):
    cols = _AU_INTENSITY + _AU_PRESENCE
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'openface',
        'frame count': data.shape[0],
        'type': 'expression',
        'format': 'for each frame (rows) AU intensity (_r) and presence (_c) values',
        'schema': 'openface-au',
        'dimension': 1,
        'data': data
    }