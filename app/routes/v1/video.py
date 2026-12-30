import os
import uuid
from fastapi import APIRouter, BackgroundTasks, HTTPException
from lib import jobs, system
from lib.models import ProcessRequest, JobResponse

router = APIRouter()

# {
#   "file_paths": "multi_face01.mp4",
#   "output_dir": "",
#   "processor": "trace",
#   "parameters": {}
# }

# --------------------------------------------------------------
# Processor functions
# --------------------------------------------------------------
def run_3di() -> tuple[str, bool]:
    """Returns the 3DI command template and whether it requires a GPU."""
    activate_cmd = "source /envs/bitbox/bin/activate && cd /app/3DI"
    cmd_template = f"{activate_cmd} && python process_video_bitbox.py {{output}} {{input}} {{params}}"
    return cmd_template, True

def run_facialbasis() -> tuple[str, bool]:
    """Returns the FacialBasis command template and whether it requires a GPU."""
    activate_cmd = "source /envs/bitbox/bin/activate && cd /app/FacialBasis"
    cmd_template = (
        f"{activate_cmd} && "
        f"python face_alignment/process_video.py {{input}} {{output}}/ && "
        "f={output}/{base_name}.landmarks && awk -F',' 'NR>1 {{$1=\"\"; print substr($0,2)}}' \"$f\" > \"$f.tmp\" && mv \"$f.tmp\" \"$f\" && "
        "python -W 'ignore:`torch.cuda.amp.custom_fwd:FutureWarning' "
        "-W 'ignore:You are using `torch.load` with `weights_only=False`:FutureWarning' "
        f"process_video.py {{input}} {{output}}/{{base_name}}.landmarks {{output}}/{{base_name}}.expressions {{output}}/{{base_name}}.poses {{params}} && "
        f"python compute_local_exp_coefficients.py {{output}}/{{base_name}}.expressions {{output}}/{{base_name}}.local_expressions && "
        f"python produce_canonicalized_3Dlandmarks.py {{output}}/{{base_name}}.expressions {{output}}/{{base_name}}.landmarks_can 'BFMmm-23660'"
    )
    return cmd_template, True

def run_openface() -> tuple[str, bool]:
    """Returns the OpenFace command template and whether it requires a GPU."""
    activate_cmd = "source /envs/bitbox/bin/activate"
    convert_cmd = (
        "python -c \"import os, pandas as pd; p='{output}/{base_name}'; "
        "df=pd.read_csv(p+'.csv', skipinitialspace=True); "
        "df.columns=df.columns.str.strip(); "
        "df.to_parquet(p+'.parquet', index=False); "
        "os.remove(p+'.csv')\""
    )
    cmd_template = (
        f"{activate_cmd} && "
        f"/app/OpenFace/build/bin/FeatureExtraction -f {{input}} -out_dir {{output}} -2Dfp -3Dfp -pose -aus -gaze {{params}} && "
        f"{convert_cmd}"
    )
    return cmd_template, False

def run_talknet() -> tuple[str, bool]:
    """Returns the TalkNet-ASD command template and whether it requires a GPU."""
    activate_cmd = "source /envs/bitbox/bin/activate && cd /app/TalkNet-ASD"
    convert_cmd = (
        "python -c \""
        "import pickle, pandas as pd; "
        "p='{output}/{base_name}/pywork'; "
        "tracks=pickle.load(open(p+'/tracks.pckl','rb')); "
        "scores=pickle.load(open(p+'/scores.pckl','rb')); "
        "rows=[(int(f), round(int(f)/25.0, 3), tid, float(sc), int(sc>=0), *map(float, b)) "
        "for tid,(t,s) in enumerate(zip(tracks,scores)) "
        "for f,b,sc in zip(t['track']['frame'], t['track']['bbox'], s)]; "
        "pd.DataFrame(rows, columns=['frame','timestamp','track_id','score','is_speaking','x1','y1','x2','y2'])"
        ".to_parquet('{output}/{base_name}.parquet', index=False)\""
    )
    cmd_template = (
        f"{activate_cmd} && "
        f"ln -sf {{input}} {{output}}/ && "
        f"python demoTalkNet.py --videoFolder {{output}} --videoName {{base_name}} {{params}} && "
        f"{convert_cmd} && "
        f"rm -rf {{output}}/{{base_name}} {{output}}/$(basename {{input}})"
    )
    return cmd_template, True

def run_sam3d() -> tuple[str, bool]:
    """Returns the SAM-3D-Body command template and whether it requires a GPU."""
    activate_cmd = "source /envs/bitbox/bin/activate"
    extra_args = (
        "--checkpoint_path /app/SAM-3D-Body/checkpoints/sam-3d-body-dinov3/model.ckpt "
        "--mhr_path /app/SAM-3D-Body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt "
        "--sam3_checkpoint /app/SAM-3D-Body/checkpoints/sam3/sam3.pt "
        "--fov_path /app/SAM-3D-Body/checkpoints/moge-2-vitl-normal/model.pt"
    )
    cmd_template = (
        f"{activate_cmd} && "
        f"python /app/SAM-3D-Body/process_sam3dbody.py {{input}} {{output}}/{{base_name}}.parquet {extra_args} {{params}}"
    )
    return cmd_template, True

def run_trace() -> tuple[str, bool]:
    """Returns the TRACE command template and whether it requires a GPU."""
    activate_cmd = "source /envs/bitbox/bin/activate && cd /app/Trace"
    convert_cmd = (
        "python -c \""
        "import os, json, pandas as pd; "
        "jp='{output}/{base_name}_tracks.json'; "
        "raw=json.load(open(jp)); "
        "sf=int(raw.get('start_frame',0)); fps=raw.get('src_fps'); "
        "rows=[[sf+i, round((sf+i)/fps,4) if fps else None, int(tid), float(c), *map(float,b), *(float(v) for pt in l for v in pt)] "
        "for tid,td in raw.get('tracks',{{}}).items() "
        "for i,(c,b,l) in enumerate(zip(td['det_conf'],td['bboxes'],td['landmarks'])) if c>0.0]; "
        "cols=['frame','timestamp','track_id','confidence','x','y','w','h']+[f'{{a}}{{i}}' for i in range(51) for a in ('x','y')]; "
        "pd.DataFrame(rows, columns=cols).to_parquet('{output}/{base_name}.parquet', index=False); "
        "os.remove(jp)\""
    )
    cmd_template = (
        f"{activate_cmd} && "
        f"python -m facetrace.cli {{input}} -o {{output}} {{params}} && "
        f"{convert_cmd}"
    )
    return cmd_template, True

PROCESSOR_REGISTRY = {
    "3di": run_3di,
    "facialbasis": run_facialbasis,
    "openface": run_openface,
    "talknet": run_talknet,
    "sam3d": run_sam3d,
    "trace": run_trace,
}

# --------------------------------------------------------------
# API endpoints
# --------------------------------------------------------------
@router.post("/process", response_model=JobResponse)
async def process_video(request: ProcessRequest, background_tasks: BackgroundTasks):
    processor_key = request.processor.lower()
    if processor_key not in PROCESSOR_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unsupported processor: {request.processor}")

    videos = request.file_paths if isinstance(request.file_paths, list) else [request.file_paths]
    job_id = str(uuid.uuid4())
    
    # Initialize Job in DB
    jobs.create_job(job_id, request.processor, videos, request.output_dir)
    
    # Generate command template and GPU requirement
    cmd_template, use_gpu = PROCESSOR_REGISTRY[processor_key]()
    
    # Pass the template to the generic job manager
    background_tasks.add_task(
        system.execute_job, 
        job_id, 
        request, 
        cmd_template,
        use_gpu
    )
    
    return {
        "job_id": job_id, 
        "status": "pending", 
        "file_paths": videos,
        "output_dir": request.output_dir,
        "total_files": len(videos), 
        "completed_files": 0
    }