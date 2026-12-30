from typing import List, Union, Dict, Any, Optional
from pydantic import BaseModel

class ProcessRequest(BaseModel):
    file_paths: Union[str, List[str]]
    output_dir: str
    processor: str
    parameters: Optional[Dict[str, Any]] = None

class JobResponse(BaseModel):
    job_id: str
    status: str
    file_paths: List[str]
    output_dir: str
    total_files: int
    completed_files: int
    logs: Optional[str] = None