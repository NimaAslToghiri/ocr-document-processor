"""
Command-line interface for OCR Document Processor
"""
import argparse
import json
import sys
from pathlib import Path

from ocr_processor import OCRConfig, DocumentProcessor


def main():
    parser = argparse.ArgumentParser(
        description="OCR Document Processor - Extract text from images with rotation correction"
    )
    
    # Input/Output arguments
    parser.add_argument(
        "input",
        help="Input image path or directory"
    )
    parser.add_argument(
        "-o", "--output",
        default="ocr_output",
        help="Output directory for crops (default: ocr_output)"
    )
    
    # Preset configurations
    preset_group = parser.add_mutually_exclusive_group()
    preset_group.add_argument(
        "--preset",
        choices=["10char", "any", "numeric"],
        help="Use preset configuration"
    )
    preset_group.add_argument(
        "--numeric-length",
        type=int,
        help="Extract numeric codes of specific length"
    )
    
    # Text validation
    parser.add_argument(
        "--min-length",
        type=int,
        help="Minimum text length"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        help="Maximum text length"
    )
    parser.add_argument(
        "--allowed-chars",
        help="Allowed characters (e.g., 'A-Z0-9')"
    )
    parser.add_argument(
        "--pattern",
        help="Regex pattern for text validation"
    )
    
    # Confidence thresholds
    parser.add_argument(
        "--doctr-confidence",
        type=float,
        default=0.20,
        help="DocTR detection confidence threshold (default: 0.20)"
    )
    parser.add_argument(
        "--paddle-confidence",
        type=float,
        default=0.80,
        help="PaddleOCR recognition confidence threshold (default: 0.80)"
    )
    
    # Processing options
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU acceleration"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save cropped regions"
    )
    parser.add_argument(
        "--advanced",
        action="store_true",
        help="Use advanced PaddleOCR recognition"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all images in directory"
    )
    
    # Output format
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Create configuration
    if args.preset == "10char":
        config = OCRConfig.for_10char_code()
    elif args.preset == "any":
        config = OCRConfig.for_any_text()
    elif args.preset == "numeric":
        config = OCRConfig.for_numeric_only()
    elif args.numeric_length:
        config = OCRConfig.for_numeric_only(length=args.numeric_length)
    else:
        import re
        config = OCRConfig(
            text_pattern=re.compile(args.pattern) if args.pattern else None,
            min_text_length=args.min_length,
            max_text_length=args.max_length,
            allowed_chars=args.allowed_chars,
            doctr_confidence=args.doctr_confidence,
            paddle_confidence=args.paddle_confidence,
            use_gpu=not args.no_gpu,
            save_crops=not args.no_save,
            output_dir=args.output
        )
    
    # Override output directory
    config.output_dir = args.output
    config.save_crops = not args.no_save
    config.use_gpu = not args.no_gpu
    
    # Create processor
    processor = DocumentProcessor(config)
    
    try:
        processor.initialize()
        
        # Process input
        input_path = Path(args.input)
        
        if input_path.is_file():
            # Single file
            result = processor.process_image(str(input_path), args.advanced)
            
            if args.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                if result.is_valid():
                    print(f"\n✓ Text: {result.text}")
                    print(f"  Confidence: {result.confidence:.2%}")
                    print(f"  Orientation: {result.orientation}°")
                    print(f"  Processing time: {result.processing_time:.2f}s")
                    if result.crop_path:
                        print(f"  Saved to: {result.crop_path}")
                else:
                    print("\n✗ No valid text found")
                    sys.exit(1)
        
        elif input_path.is_dir() or args.batch:
            # Directory - batch processing
            if not input_path.is_dir():
                print(f"Error: {input_path} is not a directory")
                sys.exit(1)
            
            # Find all images
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
            image_files = [
                str(f) for f in input_path.iterdir()
                if f.suffix.lower() in image_extensions
            ]
            
            if not image_files:
                print(f"No images found in {input_path}")
                sys.exit(1)
            
            print(f"Found {len(image_files)} images")
            
            results = processor.process_batch(image_files, args.advanced)
            
            if args.json:
                output = {
                    "total": len(results),
                    "successful": sum(1 for r in results if r.is_valid()),
                    "results": [r.to_dict() for r in results]
                }
                print(json.dumps(output, indent=2))
            else:
                successful = sum(1 for r in results if r.is_valid())
                print(f"\n{'='*60}")
                print(f"Results: {successful}/{len(results)} successful")
                print(f"{'='*60}")
                
                for i, result in enumerate(results, 1):
                    if result.is_valid():
                        print(f"{i}. ✓ {result.text} (conf: {result.confidence:.2%})")
                    else:
                        print(f"{i}. ✗ Failed")
        
        else:
            print(f"Error: {input_path} not found")
            sys.exit(1)
    
    finally:
        processor.cleanup()


if __name__ == "__main__":
    main()