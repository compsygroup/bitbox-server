import os
import uuid
from fastapi import APIRouter, BackgroundTasks, HTTPException
from lib import jobs, system
from lib.models import ProcessRequest, JobResponse

router = APIRouter()

# {
#   "file_paths": "elaine.mp4",
#   "output_dir": "",
#   "processor": "facialbasis",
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
        f"process_video.py {{input}} {{output}}/{{base_name}}.landmarks {{output}}/{{base_name}}.expressions {{output}}/{{base_name}}.poses && "
        f"python compute_local_exp_coefficients.py {{output}}/{{base_name}}.expressions {{output}}/{{base_name}}.local_expressions && "
        f"python produce_canonicalized_3Dlandmarks.py {{output}}/{{base_name}}.expressions {{output}}/{{base_name}}.landmarks_can 'BFMmm-23660'"
    )
    return cmd_template, True

PROCESSOR_REGISTRY = {
    "3di": run_3di,
    "facialbasis": run_facialbasis,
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