import cv2, os
import numpy as np
from tqdm import tqdm
import os

base_dir = os.path.dirname(os.path.dirname(__file__))  # one level up from /src
input_root = os.path.join(base_dir, "data", "retinal", "raw")
output_root = os.path.join(base_dir, "data", "processed", "retinal")

os.makedirs(output_root, exist_ok=True)
target_size = (512, 512)

for cls in os.listdir(input_root):
    in_path = os.path.join(input_root, cls)
    out_path = os.path.join(output_root, cls)
    os.makedirs(out_path, exist_ok=True)
    
    for file in tqdm(os.listdir(in_path), desc=f"Processing {cls}"):
        img = cv2.imread(os.path.join(in_path, file))
        if img is None:
            continue
        
        # Crop circular region (remove black borders)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = gray > 10
        img = img[np.ix_(mask.any(1), mask.any(0))]

        # Resize
        img = cv2.resize(img, target_size)
        
        # CLAHE on green channel
        g = img[:,:,1]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img[:,:,1] = clahe.apply(g)
        
        # Normalize [0,1]
        img = img / 255.0
        
        # Save normalized image (optional as npy or jpg)
        cv2.imwrite(os.path.join(out_path, file), (img*255).astype(np.uint8))
