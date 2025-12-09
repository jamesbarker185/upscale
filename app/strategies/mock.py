import numpy as np
import cv2
import time
from .base import UpscaleStrategy

class MockStrategy(UpscaleStrategy):
    def load_model(self):
        print("Mock model loaded (no-op).")

    def predict(self, img: np.ndarray, scale: int) -> np.ndarray:
        # Simulate processing time
        time.sleep(0.1) 
        
        # Simple bicubic resize as a "mock" upscale
        h, w = img.shape[:2]
        return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
