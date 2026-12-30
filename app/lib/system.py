import os
import asyncio
from typing import Callable, Dict, Any, Optional
from lib import jobs
from lib.models import ProcessRequest

INPUT_BASE = "/app/data/input"
OUTPUT_BASE = "/app/data/output"

# --------------------------------------------------------------
# GPU Load Balancer
# --------------------------------------------------------------
async def get_best_gpu(threshold_pct: float = 80.0) -> Optional[int]:
    """Parses nvidia-smi to find the GPU with the lowest memory usage."""
    try:
        process = await asyncio.create_subprocess_shell(
            "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, _ = await process.communicate()
        
        gpus = []
        for line in stdout.decode().strip().split('\n'):
            if not line: continue
            idx, mem_used, mem_total = map(int, line.split(','))
            mem_pct = (mem_used / mem_total) * 100
            gpus.append((idx, mem_pct))
            
        if not gpus:
            return 0
            
        gpus.sort(key=lambda x: x[1])
        best_gpu_idx, best_mem_pct = gpus[0]
        
        if best_mem_pct < threshold_pct:
            return best_gpu_idx
        return None
        
    except Exception:
        return 0

async def wait_for_gpu(threshold_pct: float = 80.0, check_interval: int = 5) -> int:
    """Blocks asynchronously until a GPU drops below the memory threshold."""
    while True:
        gpu_idx = await get_best_gpu(threshold_pct)
        if gpu_idx is not None:
            return gpu_idx
        await asyncio.sleep(check_interval)

# --------------------------------------------------------------
# System Execution
# --------------------------------------------------------------
def resolve_path(base: str, user_path: str) -> str:
    clean_path = user_path.lstrip("/")
    return os.path.join(base, clean_path)

def build_cli_params(params: Dict[str, Any]) -> str:
    if not params:
        return ""
    
    cmd_parts = []
    for key, val in params.items():
        if val is None or val == "":
            cmd_parts.append(key)
        else:
            if isinstance(val, str) and val.startswith("/"):
                val = resolve_path(INPUT_BASE, val)
            cmd_parts.append(f"{key}={val}")
    return " ".join(cmd_parts)

async def run_shell_command(cmd: str, gpu: Optional[bool] = False) -> str:
    run_env = os.environ.copy()
    if gpu:
        """Waits for an available GPU, executes the command, and auto-injects CUDA_VISIBLE_DEVICES."""
        gpu_idx = await wait_for_gpu(threshold_pct=80.0, check_interval=5)
        run_env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    
    logs = f"[Executing command: {cmd}]\n"    
    process = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=run_env,
        executable="/bin/bash"
    )
    stdout, stderr = await process.communicate()
    
    #logs += stdout.decode() + stderr.decode()
    logs += stderr.decode()
    if process.returncode != 0:
        raise Exception(f"Command failed with exit code {process.returncode}:\n{logs}")
        
    # Prepend the assigned GPU to the logs for visibility
    if gpu:
        logs = f"[Executed on GPU {gpu_idx}]\n{logs}"
    
    return logs

async def execute_job(job_id: str, request: ProcessRequest, cmd_template: str, gpu: bool = False):
    try:
        files = request.file_paths if isinstance(request.file_paths, list) else [request.file_paths]
        params_str = build_cli_params(request.parameters or {})
        base_output = resolve_path(OUTPUT_BASE, request.output_dir)
        
        for idx, f_path in enumerate(files):
            full_input = resolve_path(INPUT_BASE, f_path)
            rel_no_ext = os.path.splitext(f_path.lstrip("/"))[0]
            base_name = os.path.basename(rel_no_ext)
            full_output = os.path.join(base_output, rel_no_ext, request.processor)
            os.makedirs(full_output, exist_ok=True)
            
            cmd = cmd_template.format(
                input=full_input,
                output=full_output,
                base_name=base_name,
                params=params_str
            )
            logs = await run_shell_command(cmd, gpu=gpu)
            
            jobs.update_job_progress(job_id, idx + 1, f"--- Completed {f_path} ---\n{logs}\n")
                
        jobs.update_job_status(job_id, "completed")
            
    except Exception as e:
        jobs.fail_job(job_id, str(e))