"""
OCR Model wrapper classes
"""
import re
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from doctr.models import ocr_predictor
from paddleocr import PaddleOCR
import torch

from .config import OCRConfig


class ModelManager:
    """Manages OCR model lifecycle and predictions"""
    
    def __init__(self, config: OCRConfig):
        """
        Initialize model manager with configuration
        
        Args:
            config: OCRConfig instance
        """
        self.config = config
        self.device = 'cuda' if config.use_gpu and torch.cuda.is_available() else 'cpu'
        self.doctr_model = None
        self.paddle_ocr = None
        
        print(f"Device: {self.device}")
    
    def load_models(self):
        """Load DocTR and PaddleOCR models"""
        print("Loading OCR models...")
        
        # Load DocTR
        print("Loading DocTR model...")
        self.doctr_model = ocr_predictor(
            det_arch=self.config.doctr_det_arch,
            reco_arch=self.config.doctr_reco_arch,
            pretrained=True,
            detect_orientation=self.config.detect_orientation,
            assume_straight_pages=self.config.assume_straight_pages,
        ).to(self.device)
        print("DocTR loaded successfully")
        
        # Load PaddleOCR
        print("Loading PaddleOCR model...")
        self.paddle_ocr = PaddleOCR(
            lang=self.config.paddle_lang,
            use_angle_cls=self.config.use_angle_cls,
            # use_gpu=self.config.use_gpu
        )
        print("PaddleOCR loaded successfully")
        
        print("All models loaded")
    
    def detect_text_regions(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect text regions using DocTR
        
        Args:
            image: Input image
            
        Returns:
            List of detected text regions with geometry and confidence
        """
        if self.doctr_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        
        result = self.doctr_model([image])
        json_out = result.export()
        
        candidates = []
        
        for page in json_out.get("pages", []):
            for block in page["blocks"]:
                for line in block["lines"]:
                    for word in line["words"]:
                        raw_text = word["value"].strip()
                        confidence = word.get("confidence", 0)
                        
                        # Apply basic filtering
                        if confidence > self.config.doctr_confidence:
                            candidates.append({
                                "text": raw_text,
                                "confidence": confidence,
                                "geometry": word["geometry"]
                            })
        
        return candidates

    def recognize_text(self, crop_img: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Advanced text recognition with additional PaddleOCR parameters
        
        Args:
            crop_img: Cropped image region
            
        Returns:
            Tuple of (recognized text, confidence score)
        """
        if self.paddle_ocr is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        
        try:
            results = self.paddle_ocr.predict(
                crop_img,
                use_doc_orientation_classify=self.config.use_doc_orientation_classify,
                use_doc_unwarping=self.config.use_doc_unwarping,
                use_textline_orientation=self.config.use_textline_orientation,
                text_det_unclip_ratio=self.config.text_det_unclip_ratio,
                text_det_box_thresh=self.config.text_det_box_thresh,
                text_rec_score_thresh=self.config.text_rec_score_thresh,
                return_word_box=False
            )
            
            if results is None:
                return None, 0.0
            
            candidates = []
            
            # Parse different result formats
            if isinstance(results, list) and len(results) > 0 and results[0] is not None:
                if isinstance(results[0], list):
                    for line in results[0]:
                        try:
                            text, conf = line[1]
                            cleaned = self.config.clean_text(text) if self.config.allowed_chars else text.strip()
                            
                            if self.config.validate_text(cleaned):
                                candidates.append((cleaned, float(conf)))
                        except:
                            continue
                            
                elif isinstance(results[0], dict):
                    rec_texts = results[0].get("rec_texts", [])
                    rec_scores = results[0].get("rec_scores", [])
                    
                    for text, score in zip(rec_texts, rec_scores):
                        cleaned = self.config.clean_text(text) if self.config.allowed_chars else text.strip()
                        
                        if self.config.validate_text(cleaned):
                            candidates.append((cleaned, float(score)))
            
            if not candidates:
                return None, 0.0
            
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0]
            
        except Exception as e:
            print(f"Advanced recognition error: {str(e)}")
            return None, 0.0
    
    def unload_models(self):
        """Free model resources"""
        if self.doctr_model is not None:
            del self.doctr_model
            self.doctr_model = None
        
        if self.paddle_ocr is not None:
            del self.paddle_ocr
            self.paddle_ocr = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print("Models unloaded")