"""
Example usage of the OCR Document Processor
"""
from ocr_processor import OCRConfig, DocumentProcessor

def example_10char_code():
    """Example: Extract 10-character alphanumeric codes"""
    print("\n" + "="*60)
    print("Example 1: 10-Character Code Extraction")
    print("="*60)
    
    # Use preset configuration for 10-char codes
    config = OCRConfig.for_10char_code()
    
    # Create processor
    processor = DocumentProcessor(config)
    processor.initialize()
    
    # Process image
    result = processor.process_image(r"C:\Users\ayan\Downloads\OCR\examples\sample_images\ed9d6b9b00444fbfa88dd3ca99003590_2.jpeg")
    
    if result.is_valid():
        print(f"\nExtracted Code: {result.text}")
        print(f"Confidence: {result.confidence:.2%}")
        print(f"Orientation: {result.orientation}°")
    else:
        print("\nNo code found")
    
    # Cleanup
    processor.cleanup()


def example_any_text():
    """Example: Extract any text without restrictions"""
    print("\n" + "="*60)
    print("Example 2: General Text Extraction")
    print("="*60)
    
    # Use preset for general text
    config = OCRConfig.for_any_text()
    
    processor = DocumentProcessor(config)
    processor.initialize()
    
    result = processor.process_image("path/to/document.jpg")
    
    print(result)
    processor.cleanup()


def example_numeric_only():
    """Example: Extract numeric codes of specific length"""
    print("\n" + "="*60)
    print("Example 3: Numeric Code Extraction")
    print("="*60)
    
    # Extract 8-digit numbers only
    config = OCRConfig.for_numeric_only(length=8)
    
    processor = DocumentProcessor(config)
    processor.initialize()
    
    result = processor.process_image("path/to/invoice.jpg")
    
    if result.is_valid():
        print(f"\nInvoice Number: {result.text}")
    
    processor.cleanup()


def example_custom_config():
    """Example: Custom configuration"""
    print("\n" + "="*60)
    print("Example 4: Custom Configuration")
    print("="*60)
    
    import re
    
    # Custom config: Uppercase letters only, 5-15 characters
    config = OCRConfig(
        text_pattern=re.compile(r'^[A-Z]{5,15}$'),
        min_text_length=5,
        max_text_length=15,
        allowed_chars='A-Z',
        doctr_confidence=0.30,
        paddle_confidence=0.75,
        save_crops=True,
        output_dir="custom_output"
    )
    
    processor = DocumentProcessor(config)
    processor.initialize()
    
    result = processor.process_image("path/to/document.jpg")
    
    print(result)
    processor.cleanup()


def example_batch_processing():
    """Example: Process multiple images"""
    print("\n" + "="*60)
    print("Example 5: Batch Processing")
    print("="*60)
    
    config = OCRConfig.for_10char_code()
    processor = DocumentProcessor(config)
    processor.initialize()
    
    # Process multiple images
    image_paths = [
        "document1.jpg",
        "document2.jpg",
        "document3.jpg"
    ]
    
    results = processor.process_batch(image_paths)
    
    # Print summary
    for i, result in enumerate(results, 1):
        print(f"\nDocument {i}: {result}")
    
    processor.cleanup()


def example_advanced_settings():
    """Example: Advanced PaddleOCR settings"""
    print("\n" + "="*60)
    print("Example 6: Advanced OCR Settings")
    print("="*60)
    
    config = OCRConfig(
        # Text validation
        min_text_length=8,
        max_text_length=12,
        allowed_chars='A-Z0-9',
        
        # Model settings
        use_gpu=True,
        
        # Advanced PaddleOCR parameters
        use_doc_orientation_classify=True,
        use_textline_orientation=True,
        text_det_unclip_ratio=2.5,  # Higher = more aggressive detection
        text_det_box_thresh=0.3,     # Lower = more sensitive
        text_rec_score_thresh=0.6,   # Recognition threshold
        
        # Thresholds
        doctr_confidence=0.15,
        paddle_confidence=0.85,
        
        # Processing
        crop_padding=15,
        min_skew_angle=0.3
    )
    
    processor = DocumentProcessor(config)
    processor.initialize()
    
    # Use advanced recognition
    result = processor.process_image(
        "difficult_document.jpg",
        use_advanced_recognition=True
    )
    
    print(result)
    processor.cleanup()


if __name__ == "__main__":
    # Run examples
    print("\nOCR Document Processor - Examples\n")
    
    # Uncomment the examples you want to run:
    example_10char_code()
    # example_any_text()
    # example_numeric_only()
    # example_custom_config()
    # example_batch_processing()
    # example_advanced_settings()
    
    print("\nTo run examples, uncomment the desired function calls in the main block.")
