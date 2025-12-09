import os
import numpy as np
import cv2
import torch
from .base import UpscaleStrategy

class FidelityStrategy(UpscaleStrategy):
    def __init__(self, model_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path or os.getenv('MODEL_PATH_FIDELITY', '/weights/SwinIR-M_x4.pth')
        self.model = None

    def load_model(self):
        if self.model:
            return

        print(f"Loading Fidelity Model (SwinIR) from {self.model_path} on {self.device}...")
        
        if not os.path.exists(self.model_path):
            print(f"WARNING: Model weights not found at {self.model_path}.")
            
        try:
            # Import here to avoid global dependency issues
            from ..core.models.swinir import SwinIR
            
            # SwinIR-M parameters (standard for the x4 model)
            model = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8,
                           img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                           mlp_ratio=2, upsampler='pixelshuffle', resi_connection='1conv')
            
            if os.path.exists(self.model_path):
                pretrained_model = torch.load(self.model_path, map_location=self.device)
                
                # Handling different saving conventions (params vs params_ema)
                param_key_g = 'params_ema' if 'params_ema' in pretrained_model else 'params'
                model.load_state_dict(pretrained_model[param_key_g] if param_key_g in pretrained_model else pretrained_model, strict=True)
            else:
                print("Skipping weight load (file validation only).")

            model.to(self.device)
            model.eval()
            self.model = model
            print("Fidelity Model Loaded.")
            
        except ImportError:
            print("Error: Could not import SwinIR definition from app.core.models.swinir")
        except Exception as e:
            print(f"Error loading SwinIR: {e}")

    def predict(self, img: np.ndarray, scale: int) -> np.ndarray:
        if not self.model:
             # Basic fallback if model failed to load but user requested it? 
             # No, better to error or simpler resize.
             # For robustness in POC without weights, let's just resize.
             print("Fidelity model not active, falling back to resize.")
             return cv2.resize(img, (img.shape[1]*scale, img.shape[0]*scale), interpolation=cv2.INTER_CUBIC)

        # Preprocess
        # SwinIR expects [0, 1] float, CHW, RGB
        img = img.astype(np.float32) / 255.
        img = np.transpose(img if img.shape[2] == 1 else img[:, :, [2, 1, 0]], (2, 0, 1))  # BGR to RGB, HWC to CHW
        img = torch.from_numpy(img).float().unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            output = self.model(img)

        # Postprocess
        output = output.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        output = np.transpose(output[[2, 1, 0], :, :], (1, 2, 0)) # CHW RGB to HWC BGR
        output = (output * 255.0).round().astype(np.uint8)
        
        return output
