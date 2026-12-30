import os
from typing import Dict, Any, Callable, Tuple, List, Union
from lib.readers import reader3DI, readerFB, readerOF, readerTN, readerSAM, readerTR

def get_3di_map(base_name: str) -> Dict[str, Tuple[Union[str, List[str]], Callable]]:
    return {
        "rectangle": (f"{base_name}.face_rects", reader3DI.read_rectangles),
        "landmark": (f"{base_name}.landmarks.global4", reader3DI.read_landmarks),
        "landmark-can": (f"BFMmm-19830.cfg1.global4/{base_name}.canonical_lmks", reader3DI.read_landmarks),
        "pose": (f"BFMmm-19830.cfg1.global4/{base_name}.poses_smooth", reader3DI.read_pose),
        "expression": (f"BFMmm-19830.cfg1.global4/{base_name}.expressions_smooth", reader3DI.read_expression),
    }

def get_fb_map(base_name: str) -> Dict[str, Tuple[Union[str, List[str]], Callable]]:
    return {
        "landmark": (f"{base_name}.landmarks", reader3DI.read_landmarks),
        "landmark-can": (f"{base_name}.landmarks_can", reader3DI.read_landmarks),
        "pose": ([f"{base_name}.poses", f"{base_name}.landmarks"], readerFB.read_pose),
        "expression": (f"{base_name}.expressions", reader3DI.read_expression),
    }

def get_of_map(base_name: str) -> Dict[str, Tuple[Union[str, List[str]], Callable]]:
    p = f"{base_name}.parquet"
    return {
        "confidence": (p, readerOF.read_confidence),
        "landmark": (p, readerOF.read_landmarks2d),
        "landmark-can": (p, readerOF.read_landmarks3d),
        "pose": (p, readerOF.read_pose),
        "gaze": (p, readerOF.read_gaze),
        "expression": (p, readerOF.read_expression),
    }

def get_tn_map(base_name: str) -> Dict[str, Tuple[Union[str, List[str]], Callable]]:
    p = f"{base_name}.parquet"
    return {
        "speech": (p, readerTN.read_speech),
        "rectangle": (p, readerTN.read_rectangles),
    }

def get_sam_map(base_name: str) -> Dict[str, Tuple[Union[str, List[str]], Callable]]:
    p = f"{base_name}.parquet"
    return {
        "rectangle": (p, readerSAM.read_rectangles),
        "keypoints2d": (p, readerSAM.read_keypoints2d),
        "keypoints3d": (p, readerSAM.read_keypoints3d),
        "joints3d": (p, readerSAM.read_joints3d),
        "pose": (p, readerSAM.read_pose),
    }

def get_tr_map(base_name: str) -> Dict[str, Tuple[Union[str, List[str]], Callable]]:
    p = f"{base_name}.parquet"
    return {
        "rectangle": (p, readerTR.read_rectangles),
        "landmark": (p, readerTR.read_landmarks),
        "tracks": (p, readerTR.read_tracks),
    }

READER_REGISTRY: Dict[str, Callable] = {
    "3di": get_3di_map,
    "facialbasis": get_fb_map,
    "openface": get_of_map,
    "talknet": get_tn_map,
    "sam3d": get_sam_map,
    "trace": get_tr_map,
}

def build_manifest(job_data: Dict[str, Any], output_base: str) -> List[Dict[str, Any]]:
    processor = job_data["processor"].lower()
    if processor not in READER_REGISTRY:
        raise ValueError(f"No reader registered for processor: {processor}")

    job_id = job_data["id"]
    rel_output_dir = job_data["output_dir"].lstrip("/")
    manifest = []

    for idx, f_path in enumerate(job_data["file_paths"]):
        rel_no_ext = os.path.splitext(f_path.lstrip("/"))[0]
        base_name = os.path.basename(rel_no_ext)
        measure_map = READER_REGISTRY[processor](base_name)
        measures = {}

        for measure, (sub_paths, _) in measure_map.items():
            paths = sub_paths if isinstance(sub_paths, (list, tuple)) else [sub_paths]
            rel_paths = [os.path.join(rel_output_dir, rel_no_ext, job_data["processor"], p) for p in paths]
            if all(os.path.exists(os.path.join(output_base, rp)) for rp in rel_paths):
                measures[measure] = {
                    "path": rel_paths[0] if len(rel_paths) == 1 else rel_paths,
                    "url": f"/jobs/{job_id}/results/{idx}/{measure}"
                }

        manifest.append({
            "file_idx": idx,
            "file_path": f_path,
            "measures": measures
        })

    return manifest

def read_measure(job_data: Dict[str, Any], file_idx: int, measure: str, output_base: str) -> Dict[str, Any]:
    processor = job_data["processor"].lower()
    if processor not in READER_REGISTRY:
        raise ValueError(f"No reader registered for processor: {processor}")

    files = job_data["file_paths"]
    if file_idx < 0 or file_idx >= len(files):
        raise IndexError("file_idx out of range")

    rel_no_ext = os.path.splitext(files[file_idx].lstrip("/"))[0]
    base_name = os.path.basename(rel_no_ext)
    measure_map = READER_REGISTRY[processor](base_name)

    if measure not in measure_map:
        raise KeyError(f"Unsupported measure '{measure}' for processor '{processor}'")

    sub_paths, reader_func = measure_map[measure]
    paths = sub_paths if isinstance(sub_paths, (list, tuple)) else [sub_paths]
    rel_output_dir = job_data["output_dir"].lstrip("/")
    full_paths = [os.path.join(output_base, rel_output_dir, rel_no_ext, job_data["processor"], p) for p in paths]

    for fp in full_paths:
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Output file not found: {fp}")

    return reader_func(*full_paths)