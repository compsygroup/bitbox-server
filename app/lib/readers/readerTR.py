import pandas as pd


def read_rectangles(file):
    cols = ["frame", "timestamp", "track_id", "confidence", "x", "y", "w", "h"]
    data = pd.read_parquet(file, columns=cols)

    return {
        "backend": "trace",
        "frame count": int(data["frame"].nunique()) if not data.empty else 0,
        "type": "rectangle",
        "format": "for each detected face frame (rows) [frame, timestamp, track_id, confidence, x, y, w, h]",
        "dimension": 2,
        "data": data,
    }


def read_landmarks(file):
    lmk_cols = [f"{c}{i}" for i in range(51) for c in ("x", "y")]
    cols = ["frame", "timestamp", "track_id"] + lmk_cols
    data = pd.read_parquet(file, columns=cols)

    return {
        "backend": "trace",
        "frame count": int(data["frame"].nunique()) if not data.empty else 0,
        "type": "landmark",
        "format": "for each detected face frame (rows) [frame, timestamp, track_id, x0, y0, ..., x50, y50]",
        "schema": "ibug51",
        "dimension": 2,
        "data": data,
    }


def read_tracks(file):
    df = pd.read_parquet(file, columns=["frame", "track_id", "w", "h"])
    if df.empty:
        data = pd.DataFrame(columns=["track_id", "n_frames", "median_area"])
    else:
        df["area"] = df["w"] * df["h"]
        data = (
            df.groupby("track_id", as_index=False)
            .agg(n_frames=("frame", "count"), median_area=("area", "median"))
        )

    return {
        "backend": "trace",
        "frame count": int(df["frame"].nunique()) if not df.empty else 0,
        "type": "tracks",
        "format": "track-level summary [track_id, n_frames, median_area]",
        "dimension": 1,
        "data": data,
    }