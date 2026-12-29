import argparse
import gc
import os
import sys
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mask_utils

sys.path.insert(0, "/app/SAM-3D-Body")

from sam3.model_builder import build_sam3_video_predictor
from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body, load_sam_3d_body_hf
from tools.build_fov_estimator import FOVEstimator


def track_people_sam3(
    video_path: str,
    width: int,
    height: int,
    prompt: str = "person",
    prompt_frame: int = 0,
    score_thr: float = 0.3,
    checkpoint_path: str | None = None,
) -> Dict[int, Dict[str, Any]]:
    """Stage 1: Run SAM 3 video tracking and store RLE-compressed masks per frame."""
    kwargs: Dict[str, Any] = {"gpus_to_use": [0]}
    if checkpoint_path:
        kwargs["checkpoint_path"] = checkpoint_path

    predictor = build_sam3_video_predictor(**kwargs)
    session_id = None
    tracks_by_frame: Dict[int, Dict[str, Any]] = {}

    try:
        resp = predictor.handle_request(
            request=dict(type="start_session", resource_path=video_path)
        )
        session_id = resp["session_id"]

        predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=prompt_frame,
                text=prompt,
            )
        )

        for r in predictor.handle_stream_request(
            request=dict(type="propagate_in_video", session_id=session_id)
        ):
            fidx = int(r["frame_index"])
            out = r["outputs"]

            obj_ids = np.asarray(out["out_obj_ids"], dtype=np.int64)
            probs = np.asarray(out["out_probs"], dtype=np.float32)
            boxes_xywh = np.asarray(out["out_boxes_xywh"], dtype=np.float32)
            masks = np.asarray(out["out_binary_masks"], dtype=bool)

            if len(obj_ids) == 0:
                continue
            if masks.ndim == 4:
                masks = masks[:, 0]

            kept_ids: List[int] = []
            kept_probs: List[float] = []
            kept_boxes: List[List[float]] = []
            kept_rles: List[Dict[str, Any]] = []

            for oid, prob, box, m in zip(obj_ids, probs, boxes_xywh, masks):
                if prob < score_thr or not m.any():
                    continue

                x, y, w, h = box.tolist()
                x1 = float(np.clip(x * width, 0, width - 1))
                y1 = float(np.clip(y * height, 0, height - 1))
                x2 = float(np.clip((x + w) * width, 0, width - 1))
                y2 = float(np.clip((y + h) * height, 0, height - 1))

                if x2 <= x1 or y2 <= y1:
                    ys, xs = np.where(m)
                    x1, y1 = float(xs.min()), float(ys.min())
                    x2, y2 = float(xs.max()), float(ys.max())

                rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
                kept_ids.append(int(oid))
                kept_probs.append(float(prob))
                kept_boxes.append([x1, y1, x2, y2])
                kept_rles.append(rle)

            if kept_ids:
                tracks_by_frame[fidx] = {
                    "track_ids": kept_ids,
                    "probs": kept_probs,
                    "bboxes": np.asarray(kept_boxes, dtype=np.float32),
                    "rles": kept_rles,
                }
    finally:
        if session_id is not None:
            predictor.handle_request(
                request=dict(type="close_session", session_id=session_id)
            )
        if hasattr(predictor, "shutdown"):
            predictor.shutdown()
        del predictor
        gc.collect()
        torch.cuda.empty_cache()

    return tracks_by_frame


def build_estimator(args: argparse.Namespace, device: torch.device) -> SAM3DBodyEstimator:
    """Load SAM-3D-Body + MoGe2 FOV estimator (no extra detector/segmentor)."""
    if args.checkpoint_path:
        model, model_cfg = load_sam_3d_body(
            args.checkpoint_path, device=device, mhr_path=args.mhr_path
        )
    else:
        model, model_cfg = load_sam_3d_body_hf(args.hf_repo_id, device=device)

    fov_estimator = FOVEstimator(name="moge2", device=device, path=args.fov_path)
    return SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )


def flatten_person_record(
    frame_idx: int,
    timestamp: float,
    track_id: int,
    det_score: float,
    bbox: np.ndarray,
    out: Dict[str, Any],
) -> Dict[str, float]:
    """Extract kinematic/MHR fields for one tracked person (drops pred_vertices)."""
    row: Dict[str, Any] = {
        "frame": frame_idx,
        "timestamp": round(timestamp, 4),
        "track_id": track_id,
        "score": det_score,
        "x1": float(bbox[0]),
        "y1": float(bbox[1]),
        "x2": float(bbox[2]),
        "y2": float(bbox[3]),
    }

    cam_t = np.asarray(out["pred_cam_t"]).reshape(-1)
    row["tx"], row["ty"], row["tz"] = float(cam_t[0]), float(cam_t[1]), float(cam_t[2])
    row["focal_length"] = float(np.asarray(out["focal_length"]).reshape(-1)[0])

    if "pred_keypoints_3d" in out and out["pred_keypoints_3d"] is not None:
        kp3d = np.asarray(out["pred_keypoints_3d"], dtype=np.float32)
        for i, (x, y, z) in enumerate(kp3d):
            row[f"kp3d_x_{i}"] = float(x)
            row[f"kp3d_y_{i}"] = float(y)
            row[f"kp3d_z_{i}"] = float(z)

    if "pred_keypoints_2d" in out and out["pred_keypoints_2d"] is not None:
        kp2d = np.asarray(out["pred_keypoints_2d"], dtype=np.float32)
        for i, (x, y) in enumerate(kp2d):
            row[f"kp2d_x_{i}"] = float(x)
            row[f"kp2d_y_{i}"] = float(y)

    if "pred_joint_coords" in out and out["pred_joint_coords"] is not None:
        jc = np.asarray(out["pred_joint_coords"], dtype=np.float32)
        for i, (x, y, z) in enumerate(jc):
            row[f"joint3d_x_{i}"] = float(x)
            row[f"joint3d_y_{i}"] = float(y)
            row[f"joint3d_z_{i}"] = float(z)

    param_keys = [
        ("global_rot", "global_rot"),
        ("body_pose_params", "body_pose"),
        ("hand_pose_params", "hand_pose"),
        ("shape_params", "shape"),
        ("scale_params", "scale"),
        ("expr_params", "expr"),
    ]
    for src_key, prefix in param_keys:
        val = out.get(src_key)
        if val is not None:
            flat = np.asarray(val, dtype=np.float32).reshape(-1)
            for i, v in enumerate(flat):
                row[f"{prefix}_{i}"] = float(v)

    return row


def main():
    parser = argparse.ArgumentParser(description="SAM 3 tracked SAM-3D-Body video processor")
    parser.add_argument("input", type=str, help="Path to input video")
    parser.add_argument("output", type=str, help="Path to output .parquet file")
    parser.add_argument("--prompt", type=str, default="person")
    parser.add_argument("--prompt_frame", type=int, default=0)
    parser.add_argument("--score_thr", type=float, default=0.3)
    parser.add_argument("--sam3_checkpoint", type=str, default=None)
    parser.add_argument("--hf_repo_id", type=str, default="facebook/sam-3d-body-dinov3")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--mhr_path", type=str, default=None)
    parser.add_argument("--fov_path", type=str, default="microsoft/moge-2-vitl-normal")
    parser.add_argument("--inference_type", type=str, default="full", choices=["full", "body"])
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"[1/2] Tracking '{args.prompt}' with SAM 3 ({total_frames} frames, {width}x{height} @ {fps:.2f} fps)...")
    tracks_by_frame = track_people_sam3(
        video_path=args.input,
        width=width,
        height=height,
        prompt=args.prompt,
        prompt_frame=args.prompt_frame,
        score_thr=args.score_thr,
        checkpoint_path=args.sam3_checkpoint,
    )
    print(f"[1/2] Done. Frames with tracked people: {len(tracks_by_frame)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[2/2] Running SAM-3D-Body on tracked masks...")
    estimator = build_estimator(args, device)

    rows: List[Dict[str, Any]] = []
    cam_int = None
    cap = cv2.VideoCapture(args.input)
    frame_idx = 0
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            tracked = tracks_by_frame.get(frame_idx)
            if tracked is not None:
                img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                masks = np.stack(
                    [mask_utils.decode(rle) for rle in tracked["rles"]], axis=0
                ).astype(np.uint8)
                bboxes = tracked["bboxes"]

                with torch.no_grad():
                    outputs = estimator.process_one_image(
                        img_rgb,
                        bboxes=bboxes,
                        masks=masks,
                        cam_int=cam_int,
                        use_mask=True,
                        inference_type=args.inference_type,
                    )

                if cam_int is None and outputs:
                    f = float(np.asarray(outputs[0]["focal_length"]).reshape(-1)[0])
                    cam_int = torch.tensor(
                        [[[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]]],
                        dtype=torch.float32,
                        device=device,
                    )
                    estimator.fov_estimator = None
                    gc.collect()
                    torch.cuda.empty_cache()

                ts = frame_idx / fps
                for tid, score, bbox, person_out in zip(
                    tracked["track_ids"], tracked["probs"], bboxes, outputs
                ):
                    rows.append(
                        flatten_person_record(frame_idx, ts, tid, score, bbox, person_out)
                    )

            frame_idx += 1
    finally:
        cap.release()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(args.output, index=False)
    print(f"[2/2] Saved {len(df)} rows ({df.shape[1] if not df.empty else 0} cols) to {args.output}")


if __name__ == "__main__":
    main()