from fastapi import FastAPI, Request, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List
import shutil
import os
import uuid
import subprocess
import math

app = FastAPI()

# Setup directories
UPLOAD_DIR = "uploads"
PROCESSED_DIR = "processed"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/processed", StaticFiles(directory=PROCESSED_DIR), name="processed")
templates = Jinja2Templates(directory="templates")

class Keyframe(BaseModel):
    t: float
    x: int
    y: int
    w: int
    h: int

class ProcessRequest(BaseModel):
    filename: str
    keyframes: List[Keyframe]

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    file_extension = os.path.splitext(file.filename)[1]
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}{file_extension}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    return JSONResponse(content={"filename": f"{file_id}{file_extension}", "url": f"/uploads/{file_id}{file_extension}"})



def process_video_frames(input_path: str, output_path: str, keyframes: List[Keyframe]):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0:
        # Fallback if frame count is not available
        total_frames = 1000  # Just a guess to init arrays, we will append dynamically or re-read

    # Sort keyframes
    kf = sorted(keyframes, key=lambda k: k.t)
    
    # Target resolution for output video
    target_w = kf[0].w
    target_h = kf[0].h
    
    # Pre-calculate trajectory for all frames to apply global smoothing
    # 1. Generate naive linear path first
    
    # If total_frames is unknown, we might need to read once to count, or just handle streaming.
    # For smoothing, we really need the future. Let's assume we can get total_frames.
    
    # Vectors for x, y, w, h
    path_x = np.zeros(total_frames)
    path_y = np.zeros(total_frames)
    path_w = np.zeros(total_frames)
    path_h = np.zeros(total_frames)
    
    for i in range(total_frames):
        t = i / fps
        
        cx, cy, cw, ch = 0, 0, 0, 0
        
        if t <= kf[0].t:
            cx, cy, cw, ch = kf[0].x, kf[0].y, kf[0].w, kf[0].h
        elif t >= kf[-1].t:
            cx, cy, cw, ch = kf[-1].x, kf[-1].y, kf[-1].w, kf[-1].h
        else:
             for k in range(len(kf) - 1):
                if kf[k].t <= t <= kf[k+1].t:
                    k1 = kf[k]
                    k2 = kf[k+1]
                    ratio = (t - k1.t) / (k2.t - k1.t)
                    
                    # Simple Ease-in-out for smoother transition between keyframes
                    # Smoothstep: t * t * (3 - 2 * t)
                    ratio = ratio * ratio * (3 - 2 * ratio)
                    
                    cx = k1.x + (k2.x - k1.x) * ratio
                    cy = k1.y + (k2.y - k1.y) * ratio
                    cw = k1.w + (k2.w - k1.w) * ratio
                    ch = k1.h + (k2.h - k1.h) * ratio
                    break
        
        path_x[i] = cx
        path_y[i] = cy
        path_w[i] = cw
        path_h[i] = ch

    # 2. Apply Smoothing (Moving Average)
    # This helps even if keyframes are jerky or sparse/dense
    window_size = int(fps * 0.5) # 0.5 second smoothing window
    if window_size % 2 == 0: window_size += 1
    if window_size < 3: window_size = 3
    
    if total_frames > window_size:
        # Simple convolution with normalized box kernel
        kernel = np.ones(window_size) / window_size
        # mode='same' keeps the array size, but edges might be distorted. 
        # Better to pad edges with edge values.
        pad_width = window_size // 2
        
        def smooth_array(arr):
             padded = np.pad(arr, (pad_width, pad_width), mode='edge')
             smoothed = np.convolve(padded, kernel, mode='valid')
             # Due to 'valid' and padding, we might be off by 1 depending on implementation. 
             # With pad_width on both sides, 'valid' returns len(arr).
             return smoothed[:len(arr)] 
             
        path_x = smooth_array(path_x)
        path_y = smooth_array(path_y)
        path_w = smooth_array(path_w)
        path_h = smooth_array(path_h)

    # Temp output
    temp_output_path = output_path.replace(".mp4", "_temp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_output_path, fourcc, fps, (target_w, target_h))
    
    if not out.isOpened():
        cap.release()
        raise RuntimeError("Could not create video writer")

    print(f"Processing {total_frames} frames with smoothing...")
    
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
            
        current_x = int(path_x[i])
        current_y = int(path_y[i])
        current_w = int(path_w[i])
        current_h = int(path_h[i])
        
        # Boundary checks
        current_x = max(0, min(current_x, width - 1))
        current_y = max(0, min(current_y, height - 1))
        current_w = max(1, min(current_w, width - current_x))
        current_h = max(1, min(current_h, height - current_y))
        
        # Crop
        crop_img = frame[current_y:current_y+current_h, current_x:current_x+current_w]
        
        # Resize using Lanczos for better quality
        if crop_img.shape[0] != target_h or crop_img.shape[1] != target_w:
            if crop_img.shape[0] > 0 and crop_img.shape[1] > 0:
                resized_img = cv2.resize(crop_img, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            else:
                 # Handle potentially empty crop (0x0)
                resized_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        else:
            resized_img = crop_img
            
        out.write(resized_img)

    cap.release()
    out.release()
    print("Video processing (visual) complete.")
    
    # Audio Muxing
    import imageio_ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    
    print("Muxing audio...")
    mux_cmd = [
        ffmpeg_exe, "-y",
        "-i", temp_output_path,
        "-i", input_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        output_path
    ]
    
    try:
        subprocess.run(mux_cmd, check=True, stderr=subprocess.PIPE)
        os.remove(temp_output_path)
    except subprocess.CalledProcessError as e:
        print(f"Audio muxing failed: {e.stderr.decode()}")
        if os.path.exists(temp_output_path):
             if os.path.exists(output_path): os.remove(output_path)
             os.rename(temp_output_path, output_path)

    return f"Processed {total_frames} frames"


@app.post("/process")
async def process_video(data: ProcessRequest):
    input_path = os.path.join(UPLOAD_DIR, data.filename)
    if not os.path.exists(input_path):
        raise HTTPException(status_code=404, detail="File not found")

    output_filename = f"processed_{data.filename}"
    output_path = os.path.join(PROCESSED_DIR, output_filename)
    
    if not data.keyframes:
         raise HTTPException(status_code=400, detail="No keyframes provided")

    try:
        # Use ThreadPoolExecutor to run blocking OpenCV code to avoid blocking async loop
        # For simplicity here we'll just run it, but in production use run_in_executor
        process_video_frames(input_path, output_path, data.keyframes)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": "Processing failed", "details": str(e)})

    return {"url": f"/processed/{output_filename}", "command": "OpenCV Frame-by-Frame"}



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

