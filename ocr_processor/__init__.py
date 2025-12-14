"""
OCR Document Processor
A flexible OCR pipeline for text extraction from images with rotation and skew correction
"""

__version__ = "1.0.0"
__author__ = "Nima Asl Toghiri"

from .config import OCRConfig
from .processor import DocumentProcessor, OCRResult
from .models import ModelManager

__all__ = [
    "OCRConfig",
    "DocumentProcessor",
    "OCRResult",
    "ModelManager"
]