import os
import cv2
import numpy as np
from celery import Celery
from .core.tiler import tiled_upscale
from .strategies.mock import MockStrategy
from .strategies.fidelity import FidelityStrategy
from .strategies.aesthetic import AestheticStrategy

# Configuration
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/0")
UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "./data/uploads")
OUTPUT_FOLDER = os.getenv("OUTPUT_FOLDER", "./data/outputs")

# Initialize Celery
app = Celery('upscale_tasks', broker=CELERY_BROKER_URL, backend=CELERY_RESULT_BACKEND)

# Strategy Factory
STRATEGIES = {
    "mock": MockStrategy(),
    "fidelity": FidelityStrategy(),
    "aesthetic": AestheticStrategy(),
}

# Pre-load models (in a real worker, we might lazy load or load on startup)
for s in STRATEGIES.values():
    s.load_model()

@app.task(bind=True)
def upscale_image(self, input_path: str, output_path: str, mode: str, scale: int):
    """
    Background task to upscale an image.
    """
    self.update_state(state='PROCESSING', meta={'status': 'Loading image...'})
    
    # 1. Load Image
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
        
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Could not read image file.")
    
    # 2. Select Strategy
    strategy = STRATEGIES.get(mode)
    if not strategy:
        raise ValueError(f"Unknown mode: {mode}")

    # 3. Define the atomic predict function for the tiler
    def atomic_predict(tile):
        return strategy.predict(tile, scale=scale)

    # 4. Run Tiled Upscale
    self.update_state(state='PROCESSING', meta={'status': 'Upscaling...'})
    result = tiled_upscale(img, atomic_predict, tile_size=512, overlap=32, scale=scale)
    
    # 5. Save Output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, result)
    
    return {"status": "completed", "output_path": output_path, "url": f"/download/{os.path.basename(output_path)}"}
