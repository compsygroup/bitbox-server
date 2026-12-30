import pandas as pd

def read_speech(file):
    cols = ['frame', 'timestamp', 'track_id', 'score', 'is_speaking']
    data = pd.read_parquet(file, columns=cols)

    return {
        'backend': 'talknet',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'speech',
        'format': 'for each tracked face frame (rows) [frame, timestamp, track_id, score, is_speaking]',
        'dimension': 1,
        'data': data
    }

def read_rectangles(file):
    cols = ['frame', 'track_id', 'x1', 'y1', 'x2', 'y2']
    df = pd.read_parquet(file, columns=cols)
    data = pd.DataFrame({
        'frame': df['frame'],
        'track_id': df['track_id'],
        'x': df['x1'],
        'y': df['y1'],
        'w': df['x2'] - df['x1'],
        'h': df['y2'] - df['y1'],
    })

    return {
        'backend': 'talknet',
        'frame count': int(data['frame'].nunique()) if not data.empty else 0,
        'type': 'rectangle',
        'format': 'for each tracked face frame (rows) [frame, track_id, x, y, w, h] values of the detected rectangles',
        'dimension': 2,
        'data': data
    }