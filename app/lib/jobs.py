import json
import sqlite3
from typing import Optional, Dict, Any, List

DB_PATH = "/app/models/jobs.db"

def init_jobs_db():
    """Initializes the SQLite database and creates the jobs table."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT,
                processor TEXT,
                file_paths TEXT,
                output_dir TEXT,
                logs TEXT,
                total_files INTEGER,
                completed_files INTEGER,
                result TEXT
            )
        """)

def create_job(job_id: str, processor: str, file_paths: List[str], output_dir: str):
    """Creates a new pending job record."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT INTO jobs (id, status, processor, file_paths, output_dir, logs, total_files, completed_files) 
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, "pending", processor, json.dumps(file_paths), output_dir, "", len(file_paths), 0)
        )

def update_job_status(job_id: str, status: str):
    """Updates the overall status of a job (e.g., 'completed')."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))

def update_job_progress(job_id: str, completed_files: int, new_logs: str = ""):
    """Increments the completed file count and appends new logs."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE jobs SET completed_files = ?, logs = logs || ? WHERE id = ?",
            (completed_files, new_logs, job_id)
        )

def fail_job(job_id: str, error_log: str):
    """Marks a job as failed and appends the fatal error log."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE jobs SET status = 'failed', logs = logs || ? WHERE id = ?", 
            (f"\nERROR: {error_log}\n", job_id)
        )

def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves job status and metadata."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
        row = cursor.fetchone()
        
    if row:
        data = dict(row)
        data["file_paths"] = json.loads(data["file_paths"]) if data["file_paths"] else []
        return data
    return None