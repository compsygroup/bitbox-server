import argparse
import json
import os
import subprocess
import numpy as np
import pandas as pd


def str2bool(v):
    if isinstance(v, bool):
        return v
    return v.lower() in ("yes", "true", "t", "y", "1")


def _safe_remove(path: str):
    if os.path.exists(path):
        pass
        #os.remove(path)


def main():
    parser = argparse.ArgumentParser(description="Multi-person 3DI processor using TRACE")
    parser.add_argument("out_dir", type=str)
    parser.add_argument("video_path", type=str)
    parser.add_argument("--landmark_model", default="global4", type=str)
    parser.add_argument("--cfgid", default=1, type=int)
    parser.add_argument("--undistort", default=False, type=str2bool)
    parser.add_argument("--smooth_pose_exp", default=True, type=str2bool)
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

    morphable_model = "BFMmm-19830"
    cfg_bn = f"{morphable_model}.cfg{args.cfgid}.{args.landmark_model}"
    bbn = f"{base_name}_undistorted" if args.undistort else base_name

    forward_args = [
        "--landmark_model", args.landmark_model,
        "--cfgid", str(args.cfgid),
        "--undistort", str(args.undistort),
        "--smooth_pose_exp", str(args.smooth_pose_exp),
        *extra_args,
    ]

    dfs = []
    for idx, tid in enumerate(sorted(tracks.keys(), key=lambda k: int(k))):
        tdata = tracks[tid]
        id_label = f"id{idx:02d}"
        id_dir = os.path.join(args.out_dir, id_label)
        os.makedirs(id_dir, exist_ok=True)

        # Write headerless [x0, y0, ..., x50, y50] landmarks file
        lmks_arr = np.asarray(tdata["landmarks"], dtype=np.float64).reshape(len(tdata["landmarks"]), -1)
        lmk_path = os.path.join(id_dir, f"{base_name}_{id_label}.landmarks")
        np.savetxt(lmk_path, lmks_arr, fmt="%.4f")

        # Run single-person 3DI
        subprocess.run(
            ["python", "process_3di_single_person.py", id_dir, args.video_path, lmk_path, *forward_args],
            cwd="/app/3DI",
            check=True,
        )

        # Collect outputs for this ID
        cfg_dir = os.path.join(id_dir, cfg_bn)
        pose_file = os.path.join(cfg_dir, f"{bbn}.poses_smooth" if args.smooth_pose_exp else f"{bbn}.poses")
        exp_file = os.path.join(cfg_dir, f"{bbn}.expressions_smooth" if args.smooth_pose_exp else f"{bbn}.expressions")
        can_file = os.path.join(cfg_dir, f"{bbn}.canonical_lmks")

        poses = np.loadtxt(pose_file, ndmin=2)[:, [0, 1, 2, 7, 6, 8]]
        exps = np.loadtxt(exp_file, ndmin=2)
        can_lmks = np.loadtxt(can_file, ndmin=2) if os.path.exists(can_file) else None

        n_frames = min(len(tdata["det_conf"]), poses.shape[0], exps.shape[0])
        if can_lmks is not None:
            n_frames = min(n_frames, can_lmks.shape[0])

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
            "tx": poses[:n_frames, 0],
            "ty": poses[:n_frames, 1],
            "tz": poses[:n_frames, 2],
            "rx": poses[:n_frames, 3],
            "ry": poses[:n_frames, 4],
            "rz": poses[:n_frames, 5],
        }

        for j in range(51):
            data[f"x{j}"] = lmks_arr[:n_frames, 2 * j]
            data[f"y{j}"] = lmks_arr[:n_frames, 2 * j + 1]

        if can_lmks is not None:
            for j in range(51):
                data[f"can_x{j}"] = can_lmks[:n_frames, 3 * j]
                data[f"can_y{j}"] = can_lmks[:n_frames, 3 * j + 1]
                data[f"can_z{j}"] = can_lmks[:n_frames, 3 * j + 2]

        for j in range(exps.shape[1]):
            data[f"ge{j}"] = exps[:n_frames, j]

        id_df = pd.DataFrame(data)
        id_df = id_df[id_df["confidence"] > 0.0]
        dfs.append(id_df)

        # Remove redundant files, keep identity/shape/texture/illum files
        for p in (
            lmk_path,
            can_file,
            os.path.join(cfg_dir, f"{bbn}.poses"),
            os.path.join(cfg_dir, f"{bbn}.poses_smooth"),
            os.path.join(cfg_dir, f"{bbn}.expressions"),
            os.path.join(cfg_dir, f"{bbn}.expressions_smooth"),
        ):
            _safe_remove(p)

    out_parquet = os.path.join(args.out_dir, f"{base_name}.parquet")
    agg_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    agg_df.to_parquet(out_parquet, index=False)
    _safe_remove(tracks_json)


if __name__ == "__main__":
    main()