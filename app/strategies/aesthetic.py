import os
import numpy as np
import torch
from .base import UpscaleStrategy

class AestheticStrategy(UpscaleStrategy):
    def __init__(self, model_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path or os.getenv('MODEL_PATH_AESTHETIC', '/weights/RealESRGAN_x4plus.pth')
        self.model = None
        self.upsampler = None

    def load_model(self):
        if self.model:
            return

        print(f"Loading Aesthetic Model (Real-ESRGAN) from {self.model_path} on {self.device}...")
        
        if not os.path.exists(self.model_path):
            print(f"WARNING: Model weights not found at {self.model_path}. Please download them.")
            # We explicitly do NOT fallback to mock here, we want to fail or warn.
            # For the sake of the 'Local POC' conversation, we might just return, but let's be strict.
            if self.device == 'cpu':
                print("Running on CPU - this might be slow.")
        
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            
            # Standard Real-ESRGAN x4 Plus arch
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            
            self.upsampler = RealESRGANer(
                scale=4,
                model_path=self.model_path,
                model=model,
                tile=0, # We handle tiling externally in our 'Tiler' (or we could let this lib do it)
                tile_pad=10,
                pre_pad=0,
                half=(self.device == 'cuda'), # fp16 only on cuda
                device=self.device
            )
            self.model = model
            print("Aesthetic Model Loaded.")
            
        except ImportError as e:
            print(f"Error loading RealESRGAN dependencies: {e}")
            print("Make sure 'realesrgan' and 'basicsr' are installed.")
        except Exception as e:
            print(f"Error initializing RealESRGAN: {e}")

    def predict(self, img: np.ndarray, scale: int) -> np.ndarray:
        if not self.upsampler:
            raise RuntimeError("Aesthetic model not loaded.")
        
        # RealESRGANer.enhance returns (output, img_mode)
        # We need to make sure we don't double-tile. 
        # Since we use our own tiler, we set tile=0 in init.
        output, _ = self.upsampler.enhance(img, outscale=scale)
        return output
