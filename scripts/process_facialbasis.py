import argparse
import json
import os
import subprocess
import numpy as np
import pandas as pd

LE_IDX = {
    "lb": (0, 5),
    "rb": (5, 10),
    "no": (10, 13),
    "le": (13, 20),
    "re": (20, 27),
    "mo": (27, 50),
}
LOCAL_EXP_COLS = [
    f"{key}{i}"
    for key, (start, end) in LE_IDX.items()
    for i in range(end - start)
]


def _safe_remove(path: str):
    if os.path.exists(path):
        os.remove(path)


def main():
    parser = argparse.ArgumentParser(description="Multi-person FacialBasis processor using TRACE")
    parser.add_argument("out_dir", type=str)
    parser.add_argument("video_path", type=str)
    args, extra_args = parser.parse_known_args()

    os.makedirs(args.out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.video_path))[0]

    # Run TRACE
    subprocess.run(
        ["python", "-m", "facetrace.cli", args.video_path, "-o", args.out_dir],
        cwd="/app/Trace",
        check=True,
    )

    tracks_json = os.path.join(args.out_dir, f"{base_name}_tracks.json")
    with open(tracks_json, "r") as f:
        raw = json.load(f)

    start_frame = int(raw.get("start_frame", 0))
    fps = raw.get("src_fps")
    tracks = raw.get("tracks", {})

    dfs = []
    for idx, tid in enumerate(sorted(tracks.keys(), key=lambda k: int(k))):
        tdata = tracks[tid]
        id_label = f"id{idx:02d}"
        id_dir = os.path.join(args.out_dir, id_label)
        os.makedirs(id_dir, exist_ok=True)

        # Write headerless landmarks file
        lmks_arr = np.asarray(tdata["landmarks"], dtype=np.float64).reshape(len(tdata["landmarks"]), -1)
        lmk_path = os.path.join(id_dir, f"{base_name}_{id_label}.landmarks")
        np.savetxt(lmk_path, lmks_arr, fmt="%.4f")

        exp_path = os.path.join(id_dir, f"{base_name}_{id_label}.expressions")
        local_exp_path = os.path.join(id_dir, f"{base_name}_{id_label}.local_expressions")
        pose_path = os.path.join(id_dir, f"{base_name}_{id_label}.poses")
        can_path = os.path.join(id_dir, f"{base_name}_{id_label}.landmarks_can")

        # Run FacialBasis pipeline for this ID
        subprocess.run(
            [
                "python",
                "-W", "ignore:`torch.cuda.amp.custom_fwd:FutureWarning",
                "-W", "ignore:You are using `torch.load` with `weights_only=False`:FutureWarning",
                "process_video.py",
                args.video_path,
                lmk_path,
                exp_path,
                pose_path,
                *extra_args,
            ],
            cwd="/app/FacialBasis",
            check=True,
        )
        subprocess.run(
            ["python", "compute_local_exp_coefficients.py", exp_path, local_exp_path],
            cwd="/app/FacialBasis",
            check=True,
        )
        subprocess.run(
            ["python", "produce_canonicalized_3Dlandmarks.py", exp_path, can_path, "BFMmm-23660"],
            cwd="/app/FacialBasis",
            check=True,
        )

        # Collect outputs for this ID
        poses = np.loadtxt(pose_path, ndmin=2)
        exps = np.loadtxt(local_exp_path, ndmin=2)
        can_lmks = np.loadtxt(can_path, ndmin=2)

        n_frames = min(len(tdata["det_conf"]), poses.shape[0], exps.shape[0], can_lmks.shape[0])
        frames = np.arange(start_frame, start_frame + n_frames, dtype=np.int64)
        timestamps = np.round(frames / fps, 4) if fps else np.full(n_frames, np.nan)
        confs = np.asarray(tdata["det_conf"][:n_frames], dtype=np.float64)
        bboxes = np.asarray(tdata["bboxes"][:n_frames], dtype=np.float64)

        data = {
            "frame": frames,
            "timestamp": timestamps,
            "track_id": np.full(n_frames, idx, dtype=np.int64),
            "confidence": confs,
            "x": bboxes[:, 0],
            "y": bboxes[:, 1],
            "w": bboxes[:, 2],
            "h": bboxes[:, 3],
            "rvec_x": poses[:n_frames, 3],
            "rvec_y": poses[:n_frames, 4],
            "rvec_z": poses[:n_frames, 5],
        }

        for j in range(51):
            data[f"x{j}"] = lmks_arr[:n_frames, 2 * j]
            data[f"y{j}"] = lmks_arr[:n_frames, 2 * j + 1]

        for j in range(51):
            data[f"can_x{j}"] = can_lmks[:n_frames, 3 * j]
            data[f"can_y{j}"] = can_lmks[:n_frames, 3 * j + 1]
            data[f"can_z{j}"] = can_lmks[:n_frames, 3 * j + 2]

        for j, col in enumerate(LOCAL_EXP_COLS):
            data[col] = exps[:n_frames, j]

        id_df = pd.DataFrame(data)
        id_df = id_df[id_df["confidence"] > 0.0]
        dfs.append(id_df)

        # Remove redundant per-ID files
        for p in (lmk_path, exp_path, local_exp_path, pose_path, can_path):
            _safe_remove(p)

    out_parquet = os.path.join(args.out_dir, f"{base_name}.parquet")
    agg_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    agg_df.to_parquet(out_parquet, index=False)
    _safe_remove(tracks_json)


if __name__ == "__main__":
    main()