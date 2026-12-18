import os
import uuid
from fastapi import APIRouter, BackgroundTasks, HTTPException
from lib import jobs, system
from lib.models import ProcessRequest, JobResponse

router = APIRouter()

# {
#   "file_paths": "elaine.mp4",
#   "output_dir": "processed",
#   "processor": "3di",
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


PROCESSOR_REGISTRY = {
    "3di": run_3di,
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