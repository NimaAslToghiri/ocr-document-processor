"""
Configuration module for OCR Document Processor
"""
from dataclasses import dataclass, field
from typing import Optional, Pattern
import re


@dataclass
class OCRConfig:
    """Configuration for OCR processing pipeline"""
    
    # Model settings
    doctr_det_arch: str = 'db_resnet50'
    doctr_reco_arch: str = 'crnn_vgg16_bn'
    paddle_lang: str = 'en'
    use_gpu: bool = True
    
    # Processing settings
    detect_orientation: bool = True
    assume_straight_pages: bool = False
    use_angle_cls: bool = True
    
    # Confidence thresholds
    doctr_confidence: float = 0.20
    paddle_confidence: float = 0.80
    
    # Text validation settings
    text_pattern: Optional[Pattern] = None
    min_text_length: Optional[int] = None
    max_text_length: Optional[int] = None
    allowed_chars: Optional[str] = None
    
    # PaddleOCR advanced settings
    use_doc_orientation_classify: bool = True
    use_doc_unwarping: bool = False
    use_textline_orientation: bool = True
    text_det_unclip_ratio: float = 2.2
    text_det_box_thresh: float = 0.5
    text_rec_score_thresh: float = 0.5
    
    # Image processing
    crop_padding: int = 10
    min_skew_angle: float = 0.5
    
    # Output settings
    save_crops: bool = True
    output_dir: str = "ocr_output"
    
    def __post_init__(self):
        """Validate configuration after initialization"""
        if self.doctr_confidence < 0 or self.doctr_confidence > 1:
            raise ValueError("doctr_confidence must be between 0 and 1")
        if self.paddle_confidence < 0 or self.paddle_confidence > 1:
            raise ValueError("paddle_confidence must be between 0 and 1")
        if self.min_text_length and self.max_text_length:
            if self.min_text_length > self.max_text_length:
                raise ValueError("min_text_length cannot be greater than max_text_length")
    
    @classmethod
    def for_10char_code(cls) -> 'OCRConfig':
        """Preset configuration for 10-character alphanumeric codes"""
        return cls(
            text_pattern=re.compile(r'^[A-Za-z0-9]{10}$'),
            min_text_length=10,
            max_text_length=10,
            allowed_chars='A-Za-z0-9',
            doctr_confidence=0.20,
            paddle_confidence=0.80
        )
    
    @classmethod
    def for_any_text(cls) -> 'OCRConfig':
        """Preset configuration for general text extraction"""
        return cls(
            text_pattern=None,
            min_text_length=None,
            max_text_length=None,
            allowed_chars=None,
            doctr_confidence=0.30,
            paddle_confidence=0.70
        )
    
    @classmethod
    def for_numeric_only(cls, length: Optional[int] = None) -> 'OCRConfig':
        """Preset configuration for numeric-only text"""
        pattern = None
        if length:
            pattern = re.compile(rf'^\d{{{length}}}$')
        
        return cls(
            text_pattern=pattern,
            min_text_length=length,
            max_text_length=length,
            allowed_chars='0-9',
            doctr_confidence=0.25,
            paddle_confidence=0.85
        )
    
    def validate_text(self, text: str) -> bool:
        """
        Validate if text meets the configured criteria
        
        Args:
            text: Text string to validate
            
        Returns:
            True if text meets all criteria, False otherwise
        """
        if not text:
            return False
        
        # Check length constraints
        if self.min_text_length and len(text) < self.min_text_length:
            return False
        if self.max_text_length and len(text) > self.max_text_length:
            return False
        
        # Check pattern match
        if self.text_pattern and not self.text_pattern.match(text):
            return False
        
        # Check allowed characters
        if self.allowed_chars:
            pattern = re.compile(f'^[{self.allowed_chars}]+$')
            if not pattern.match(text):
                return False
        
        return True
    
    def clean_text(self, text: str) -> str:
        """
        Clean text based on allowed characters
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text string
        """
        if not self.allowed_chars:
            return text.strip()
        
        # Remove any characters not in allowed_chars
        pattern = re.compile(f'[^{self.allowed_chars}]')
        return pattern.sub('', text).upper()