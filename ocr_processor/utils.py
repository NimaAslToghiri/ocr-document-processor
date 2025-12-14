"""
Utility functions for image processing and text manipulation
"""
import os
import math
import cv2
import numpy as np
from PIL import Image
from skimage.transform import rotate
from skimage.color import rgb2gray
from deskew import determine_skew
from typing import Tuple, Optional


def load_image(image_path: str) -> np.ndarray:
    """
    Load image from file path and convert to RGB numpy array
    
    Args:
        image_path: Path to image file
        
    Returns:
        RGB image as numpy array
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image cannot be loaded
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    try:
        img = Image.open(image_path).convert("RGB")
        return np.array(img)
    except Exception as e:
        raise ValueError(f"Failed to load image: {str(e)}")


def deskew_image(img_np: np.ndarray, min_angle: float = 0.5) -> Tuple[np.ndarray, float]:
    """
    Detect and correct image skew using deskew library
    
    Args:
        img_np: Input image as numpy array
        min_angle: Minimum angle threshold for correction
        
    Returns:
        Tuple of (deskewed image, detected angle)
    """
    if len(img_np.shape) == 3:
        grayscale = rgb2gray(img_np)
    else:
        grayscale = img_np

    angle = determine_skew(grayscale)

    if angle is None or abs(angle) < min_angle:
        return img_np, 0.0

    print(f"Deskewing: Rotating by {angle:.2f} degrees")
    rotated = rotate(img_np, angle, resize=True, preserve_range=True)
    return rotated.astype(np.uint8), angle


def rotate_90(img: np.ndarray, steps: int) -> np.ndarray:
    """
    Rotate image by 90-degree increments
    
    Args:
        img: Input image
        steps: Number of 90-degree rotations (0-3)
        
    Returns:
        Rotated image
    """
    steps = steps % 4
    if steps == 0:
        return img
    if steps == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if steps == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if steps == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def determine_skew_angle_hough(image: np.ndarray) -> float:
    """
    Detect skew angle using Hough Line Transform
    
    Args:
        image: Input RGB image
        
    Returns:
        Detected skew angle in degrees
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, 
        threshold=100, 
        minLineLength=100, 
        maxLineGap=20
    )

    if lines is None:
        print("No lines detected, assuming 0 skew.")
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angles.append(angle)

    if not angles:
        return 0.0

    median_angle = np.median(angles)
    print(f"Detected dominant text angle: {median_angle:.2f} degrees")
    return median_angle


def rotate_image_fine(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate image by arbitrary angle with canvas expansion
    
    Args:
        image: Input image
        angle: Rotation angle in degrees
        
    Returns:
        Rotated image with expanded canvas
    """
    if abs(angle) < 0.5:
        return image

    (h, w) = image.shape[:2]
    (cX, cY) = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)

    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))

    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY

    return cv2.warpAffine(image, M, (nW, nH), borderValue=(255, 255, 255))


def extract_crop_from_geometry(
    image: np.ndarray, 
    geometry: list, 
    padding: int = 10
) -> Optional[np.ndarray]:
    """
    Extract cropped region from image based on geometry coordinates
    
    Args:
        image: Source image
        geometry: List of coordinate points [(x1,y1), (x2,y2), ...]
        padding: Padding pixels to add around crop
        
    Returns:
        Cropped image region or None if invalid
    """
    h, w = image.shape[:2]
    
    xs = [pt[0] * w for pt in geometry]
    ys = [pt[1] * h for pt in geometry]
    
    x0, y0 = int(min(xs)), int(min(ys))
    x1, y1 = int(max(xs)), int(max(ys))
    
    x0 = max(0, x0 - padding)
    y0 = max(0, y0 - padding)
    x1 = min(w, x1 + padding)
    y1 = min(h, y1 + padding)
    
    crop = image[y0:y1, x0:x1]
    
    if crop.size == 0:
        return None
    
    return crop


def save_image(image: np.ndarray, output_path: str) -> bool:
    """
    Save image to file
    
    Args:
        image: Image array to save
        output_path: Destination file path
        
    Returns:
        True if successful, False otherwise
    """
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Convert RGB to BGR for OpenCV
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
            
        cv2.imwrite(output_path, image_bgr)
        return True
    except Exception as e:
        print(f"Failed to save image: {str(e)}")
        return False