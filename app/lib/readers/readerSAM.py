import pandas as pd
import pyarrow.parquet as pq


def _select_cols(file, base_cols, prefixes=()):
    all_cols = pq.read_schema(file).names
    cols = [c for c in base_cols if c in all_cols]
    for p in prefixes:
        cols.extend(c for c in all_cols if c.startswith(p))
    return cols


def read_rectangles(file):
    cols = ['frame', 'timestamp', 'track_id', 'score', 'x1', 'y1', 'x2', 'y2']
    df = pd.read_parquet(file, columns=cols)
    data = pd.DataFrame({
        'frame': df['frame'],
        'timestamp': df['timestamp'],
        'track_id': df['track_id'],
        'score': df['score'],
        'x': df['x1'],
        'y': df['y1'],
        'w': df['x2'] - df['x1'],
        'h': df['y2'] - df['y1'],
    })

    return {
        'backend': 'sam3d',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'rectangle',
        'format': 'for each tracked person frame (rows) [frame, timestamp, track_id, score, x, y, w, h]',
        'dimension': 2,
        'data': data
    }


def read_keypoints2d(file):
    cols = _select_cols(file, ['frame', 'timestamp', 'track_id'], prefixes=('kp2d_',))
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'sam3d',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'keypoints2d',
        'format': 'for each tracked person frame (rows) [frame, timestamp, track_id, kp2d_x_i, kp2d_y_i, ...]',
        'dimension': 2,
        'data': data
    }


def read_keypoints3d(file):
    cols = _select_cols(file, ['frame', 'timestamp', 'track_id'], prefixes=('kp3d_',))
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'sam3d',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'keypoints3d',
        'format': 'for each tracked person frame (rows) [frame, timestamp, track_id, kp3d_x_i, kp3d_y_i, kp3d_z_i, ...]',
        'dimension': 3,
        'data': data
    }


def read_joints3d(file):
    cols = _select_cols(file, ['frame', 'timestamp', 'track_id'], prefixes=('joint3d_',))
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'sam3d',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'joints3d',
        'format': 'for each tracked person frame (rows) [frame, timestamp, track_id, joint3d_x_i, joint3d_y_i, joint3d_z_i, ...]',
        'dimension': 3,
        'data': data
    }


def read_pose(file):
    cols = _select_cols(
        file,
        ['frame', 'timestamp', 'track_id', 'tx', 'ty', 'tz', 'focal_length'],
        prefixes=('global_rot_', 'body_pose_', 'hand_pose_', 'shape_', 'scale_', 'expr_'),
    )
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'sam3d',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'pose',
        'format': 'for each tracked person frame (rows) camera translation, focal length, and MHR pose/shape parameters',
        'dimension': 3,
        'data': data
    }