import os
import json
import io

from fastapi import FastAPI, HTTPException, Query, Response

from lib import jobs, system, readers
from lib.models import JobResponse

from routes.v1.api import api_router as api_router_v1

STATUS_FILE = "/app/models/processor_status.json"

# Initialize the database on startup
jobs.init_jobs_db()

app = FastAPI(title="BitBox Backend")

# Mount API versions
app.include_router(api_router_v1)

@app.get("/")
def read_root():
    return {"message": "Welcome to the BitBox API. Use /docs for API documentation."}


# returns the status of the system and the processors
@app.get("/system/status", tags=["System"])
def system_status():
    if os.path.exists(STATUS_FILE):
        with open(STATUS_FILE, "r") as f:
            status_data = json.load(f)
        return {
            "status": "online",
            "processors": status_data['processors']
        }
    else:
        return {
            "status": "offline",
            "error": f"Status file not found at {STATUS_FILE}. Ensure entrypoint.sh executed successfully."
        }


# returns the status of a specific job
@app.get("/jobs/{job_id}", response_model=JobResponse, tags=["Jobs"])
def get_job_status(job_id: str):
    """Generic endpoint to check the status of any background job."""
    job_data = jobs.get_job(job_id)
        
    if not job_data:
        raise HTTPException(status_code=404, detail="Job not found")
        
    return {
        "job_id": job_data["id"], 
        "status": job_data["status"], 
        "file_paths": job_data["file_paths"],
        "output_dir": job_data["output_dir"],
        "logs": job_data["logs"], 
        "total_files": job_data["total_files"], 
        "completed_files": job_data["completed_files"]
    }


# returns the results of a specific job, including the manifest of output files
@app.get("/jobs/{job_id}/results", tags=["Jobs"])
def get_job_results(job_id: str):
    job_data = jobs.get_job(job_id)
    if not job_data:
        raise HTTPException(status_code=404, detail="Job not found")

    if job_data["status"] != "completed":
        return {
            "job_id": job_id,
            "status": job_data["status"],
            "total_files": job_data["total_files"],
            "completed_files": job_data["completed_files"],
            "results": None
        }

    try:
        manifest = readers.build_manifest(job_data, system.OUTPUT_BASE)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "job_id": job_id,
        "status": job_data["status"],
        "processor": job_data["processor"],
        "results": manifest
    }

    
# stream the results of a specific measure for a specific file in a job   
@app.get("/jobs/{job_id}/results/{file_idx}/{measure}", tags=["Jobs"])
def get_job_measure(
    job_id: str,
    file_idx: int,
    measure: str,
    format: str = Query("parquet", pattern="^(parquet|json)$")
):
    job_data = jobs.get_job(job_id)
    if not job_data:
        raise HTTPException(status_code=404, detail="Job not found")

    if job_data["status"] != "completed":
        raise HTTPException(status_code=409, detail=f"Job is not completed (status: {job_data['status']})")

    try:
        result = readers.read_measure(job_data, file_idx, measure, system.OUTPUT_BASE)
    except (ValueError, IndexError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    if format == "json":
        result["data"] = result["data"].replace({float("nan"): None}).to_dict(orient="split")
        return result

    # Requires pyarrow or fastparquet in the container environment
    df = result.pop("data")
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)

    base_name = os.path.splitext(os.path.basename(job_data["file_paths"][file_idx]))[0]
    headers = {
        "Content-Disposition": f"attachment; filename={base_name}_{measure}.parquet",
        "X-Bitbox-Metadata": json.dumps(result)
    }
    
    return Response(content=buf.getvalue(), media_type="application/octet-stream", headers=headers)