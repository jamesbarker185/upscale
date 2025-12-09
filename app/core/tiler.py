import numpy as np
import cv2

def blend_tiles(tiles, coords, canvas_shape, overlap):
    """
    Merges tiles back into a single image with weighted blending.
    
    Args:
        tiles: List of numpy arrays (H, W, C)
        coords: List of (y, x) top-left coordinates for each tile
        canvas_shape: (H, W, C) for the output image
        overlap: Overlap size in pixels
    """
    canvas = np.zeros(canvas_shape, dtype=np.float32)
    weights = np.zeros(canvas_shape, dtype=np.float32)
    
    for tile, (y, x) in zip(tiles, coords):
        h, w, c = tile.shape
        
        # Simple linear fade (pyramid) weights for blending
        # 1.0 in center, fading to 0 near edges
        # We can use a distance transform or simple slicing for the ramp
        
        # For this POC, we'll use a constant weight of 1 in the center 
        # and linear fade in the overlap regions.
        # A simpler approach that works well is just:
        mask = np.ones((h, w, c), dtype=np.float32)
        
        # Feather Top
        if y > 0: 
            mask[:overlap, :, :] *= np.linspace(0, 1, overlap)[:, None, None]
        # Feather Bottom (if not at very bottom of global canvas - complex to detect here without index)
        # Simplified: Just rely on the "start" of the next tile overlaying this one.
        
        # BETTER STRATEGY for Tiling: gradient mask for every tile, then normalize.
        # Create a 2D weight map
        y_ramp = np.linspace(0, 1, h)
        y_ramp = np.minimum(y_ramp, y_ramp[::-1]) * 2 # peak at 1
        y_ramp = np.minimum(y_ramp, 1) # clip to 1
        
        x_ramp = np.linspace(0, 1, w)
        x_ramp = np.minimum(x_ramp, x_ramp[::-1]) * 2
        x_ramp = np.minimum(x_ramp, 1)
        
        # Outer product to get 2D ramp
        weight_2d = y_ramp[:, None] * x_ramp[None, :]
        weight_3d = weight_2d[:, :, None]
        
        # Add to canvas
        canvas[y:y+h, x:x+w] += tile * weight_3d
        weights[y:y+h, x:x+w] += weight_3d
        
    # Normalize
    weights[weights < 1e-5] = 1.0 # Avoid div/0
    result = canvas / weights
    return np.clip(result, 0, 255).astype(np.uint8)


def tiled_upscale(image: np.ndarray, upscale_func, tile_size=512, overlap=32, scale=4) -> np.ndarray:
    """
    Splits image into tiles, executes upscale_func on them, and blends back.
    
    Args:
        image: Input image (H, W, C)
        upscale_func: Function accepting (H, W, C) -> returning (H*scale, W*scale, C)
        tile_size: Input tile size
        overlap: Input overlap size
        scale: Scaling factor
    """
    h, w, c = image.shape
    
    # Calculate output size
    out_h, out_w = h * scale, w * scale
    
    coords = []
    input_tiles = []
    
    step = tile_size - overlap
    if step <= 0:
        raise ValueError("Tile size must be larger than overlap")

    # Generate tiles
    for y in range(0, h, step):
        for x in range(0, w, step):
            y1 = y
            x1 = x
            y2 = min(y + tile_size, h)
            x2 = min(x + tile_size, w)
            
            # If we are at the edge, we might want to shift back to keep tile size constant
            # (padding is another option, but shifting is easier for inference consistency)
            if y2 - y1 < tile_size and h > tile_size:
                y1 = h - tile_size
                y2 = h
            if x2 - x1 < tile_size and w > tile_size:
                x1 = w - tile_size
                x2 = w
                
            tile = image[y1:y2, x1:x2]
            input_tiles.append(tile)
            coords.append((y1 * scale, x1 * scale))
            
            # Use a 'seen' set or break logic to avoid infinite loops specifically at edges 
            # if step logic is tricky, but the range + min() works generally.
            # With the "shift back" logic, we need to be careful not to duplicate too many tiles.
            # For this simple implementation, we'll stick to range-based and handle edge cases by processing whatever size we got.
            # Relaxing strict tile_size enforcement for the mock generic upscaler.
    
    # Run Inference
    print(f"Processing {len(input_tiles)} tiles...")
    output_tiles = []
    for i, t in enumerate(input_tiles):
        res = upscale_func(t)
        output_tiles.append(res)
        
    # Stitch
    final_image = blend_tiles(output_tiles, coords, (out_h, out_w, c), overlap * scale)
    
    return final_image
