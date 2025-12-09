import os
import shutil
import uuid
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from .tasks import upscale_image, app as celery_app

app = FastAPI(title="Image Upscaler Microservice")

UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "./data/uploads")
OUTPUT_FOLDER = os.getenv("OUTPUT_FOLDER", "./data/outputs")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.post("/upscale")
async def request_upscale(
    file: UploadFile = File(...),
    mode: str = Form("mock"),
    scale: int = Form(4)
):
    """
    Submit an image for upscaling.
    files: image file
    mode: "mock" (POC), "fidelity" (SwinIR), "aesthetic" (Real-ESRGAN)
    scale: integer scale factor (default 4)
    """
    # 1. Generate Job ID
    job_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    if not ext:
        ext = ".png"
        
    input_filename = f"{job_id}{ext}"
    input_path = os.path.join(UPLOAD_FOLDER, input_filename)
    output_filename = f"{job_id}_upscaled{ext}"
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)

    # 2. Save uploaded file
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # 3. Enqueue Job
    task = upscale_image.delay(input_path, output_path, mode, scale)
    
    return {
        "job_id": task.id,
        "mode": mode,
        "input": input_filename,
        "status": "queued"
    }

@app.get("/status/{job_id}")
def get_status(job_id: str):
    """
    Check the status of a job.
    """
    task = celery_app.AsyncResult(job_id)
    
    if task.state == 'PENDING':
        response = {
            'state': task.state,
            'status': 'Pending...'
        }
    elif task.state != 'FAILURE':
        response = {
            'state': task.state,
            'result': task.result
        }
        if task.state == 'PROCESSING':
             if isinstance(task.info, dict):
                 response.update(task.info)

    else:
        # something went wrong in the background job
        response = {
            'state': task.state,
            'status': str(task.info),  # this is the exception raised
        }
        
    return response

@app.get("/download/{filename}")
def download_file(filename: str):
    file_path = os.path.join(OUTPUT_FOLDER, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path)
    raise HTTPException(status_code=404, detail="File not found")
