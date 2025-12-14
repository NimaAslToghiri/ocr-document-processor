"""
Main document processing pipeline
"""
import os
import time
from typing import List, Dict, Any, Optional
import numpy as np

from .config import OCRConfig
from .models import ModelManager
from .utils import (
    load_image, deskew_image, rotate_90,
    extract_crop_from_geometry, save_image
)


class OCRResult:
    """Container for OCR processing results"""
    
    def __init__(self):
        self.text: Optional[str] = None
        self.confidence: float = 0.0
        self.orientation: int = 0  # Degrees: 0, 90, 180, 270
        self.crop_image: Optional[np.ndarray] = None
        self.crop_path: Optional[str] = None
        self.processing_time: float = 0.0
        self.skew_angle: float = 0.0
        
    def is_valid(self) -> bool:
        """Check if result contains valid text"""
        return self.text is not None and len(self.text) > 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary"""
        return {
            "text": self.text,
            "confidence": self.confidence,
            "orientation": self.orientation,
            "processing_time": self.processing_time,
            "skew_angle": self.skew_angle,
            "crop_path": self.crop_path
        }
    
    def __str__(self) -> str:
        if not self.is_valid():
            return "OCRResult: No valid text found"
        return (f"OCRResult(text='{self.text}', confidence={self.confidence:.4f}, "
                f"orientation={self.orientation}°, time={self.processing_time:.2f}s)")


class DocumentProcessor:
    """Main document processing pipeline"""
    
    def __init__(self, config: OCRConfig = None):
        """
        Initialize document processor
        
        Args:
            config: OCRConfig instance. If None, uses default configuration
        """
        self.config = config or OCRConfig()
        self.model_manager = ModelManager(self.config)
        self.models_loaded = False
    
    def initialize(self):
        """Load OCR models"""
        if not self.models_loaded:
            self.model_manager.load_models()
            self.models_loaded = True
    
    def process_image(
        self, 
        image_path: str,
    ) -> OCRResult:
        """
        Process a single image file
        
        Args:
            image_path: Path to image file
            use_advanced_recognition: Use advanced PaddleOCR parameters
            
        Returns:
            OCRResult object containing extraction results
        """
        if not self.models_loaded:
            raise RuntimeError("Models not initialized. Call initialize() first.")
        
        start_time = time.time()
        result = OCRResult()
        
        print(f"\nProcessing: {os.path.basename(image_path)}")
        
        # Load image
        try:
            original = load_image(image_path)
        except Exception as e:
            print(f"Error loading image: {str(e)}")
            return result
        
        # Deskew image
        print("Deskewing image...")
        deskew_start = time.time()
        deskewed, skew_angle = deskew_image(original, self.config.min_skew_angle)
        result.skew_angle = skew_angle
        deskew_time = time.time() - deskew_start
        print(f"Deskew completed in {deskew_time:.2f}s")
        
        # Try different orientations
        for rot_steps in range(4):
            angle_deg = rot_steps * 90
            print(f"\n--- Checking Orientation: {angle_deg}° ---")
            
            # Rotate image
            current_img = rotate_90(deskewed, rot_steps)
            
            # Detect text regions
            print("Detecting text regions with DocTR...")
            detect_start = time.time()
            candidates = self.model_manager.detect_text_regions(current_img)
            detect_time = time.time() - detect_start
            print(f"Detection completed in {detect_time:.2f}s - Found {len(candidates)} candidates")
            
            if not candidates:
                print("No candidates found at this orientation")
                continue
            
            # Verify each candidate
            print(f"Verifying candidates with PaddleOCR...")
            for idx, candidate in enumerate(candidates):
                print(f"  Candidate {idx + 1}/{len(candidates)}: '{candidate['text']}' "
                      f"(conf: {candidate['confidence']:.2f})")
                
                # Extract crop
                crop = extract_crop_from_geometry(
                    current_img, 
                    candidate['geometry'],
                    self.config.crop_padding
                )
                
                if crop is None:
                    continue
                
                # Recognize text
                recog_start = time.time()
                final_text, final_conf = self.model_manager.recognize_text(crop)
                recog_time = time.time() - recog_start
                
                print(f"Recognition: '{final_text}' (conf: {final_conf:.2f}, "
                      f"time: {recog_time:.2f}s)")
                
                # Validate result
                if (final_text and 
                    self.config.validate_text(final_text) and 
                    final_conf >= self.config.paddle_confidence):
                    
                    print(f"\n>>> MATCH FOUND! <<<")
                    print(f"Text: {final_text}")
                    print(f"Confidence: {final_conf:.4f}")
                    print(f"Orientation: {angle_deg}°")
                    
                    # Save result
                    result.text = final_text
                    result.confidence = final_conf
                    result.orientation = angle_deg
                    result.crop_image = crop
                    
                    # Save crop if enabled
                    if self.config.save_crops:
                        filename = f"{final_text}_{angle_deg}deg.png"
                        save_path = os.path.join(self.config.output_dir, filename)
                        if save_image(crop, save_path):
                            result.crop_path = save_path
                            print(f"Crop saved: {save_path}")
                    
                    result.processing_time = time.time() - start_time
                    return result
        
        # No valid text found
        print("\nNo valid text found in any orientation")
        result.processing_time = time.time() - start_time
        return result
    
    def process_batch(
        self, 
        image_paths: List[str],
        use_advanced_recognition: bool = False
    ) -> List[OCRResult]:
        """
        Process multiple images
        
        Args:
            image_paths: List of image file paths
            use_advanced_recognition: Use advanced PaddleOCR parameters
            
        Returns:
            List of OCRResult objects
        """
        if not self.models_loaded:
            self.initialize()
        
        results = []
        total = len(image_paths)
        
        print(f"\n{'='*60}")
        print(f"Processing {total} images")
        print(f"{'='*60}")
        
        for idx, path in enumerate(image_paths, 1):
            print(f"\n[{idx}/{total}] Processing: {path}")
            result = self.process_image(path)
            results.append(result)
            
            if result.is_valid():
                print(f"✓ Success: {result.text}")
            else:
                print(f"✗ Failed: No valid text found")
        
        # Summary
        successful = sum(1 for r in results if r.is_valid())
        print(f"\n{'='*60}")
        print(f"Batch Processing Complete")
        print(f"Success: {successful}/{total} ({successful/total*100:.1f}%)")
        print(f"{'='*60}")
        
        return results
    
    def cleanup(self):
        """Release model resources"""
        self.model_manager.unload_models()
        self.models_loaded = False