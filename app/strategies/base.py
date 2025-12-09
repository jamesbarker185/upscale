from abc import ABC, abstractmethod
import numpy as np

class UpscaleStrategy(ABC):
    @abstractmethod
    def load_model(self):
        """Loads model weights into memory."""
        pass

    @abstractmethod
    def predict(self, img: np.ndarray, scale: int) -> np.ndarray:
        """Runs inference on a single image/tile."""
        pass
