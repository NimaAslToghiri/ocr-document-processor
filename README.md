# OCR Document Processor

A flexible, modular OCR pipeline for extracting text from images with automatic rotation correction and skew detection.

## Features

- 🔄 **Automatic Rotation Detection**: Tries all 4 orientations (0°, 90°, 180°, 270°)
- 📐 **Skew Correction**: Fixes diagonal text alignment
- 🎯 **Flexible Text Validation**: Configure custom patterns, lengths, and character sets
- 🔧 **Modular Architecture**: Easy to extend and customize
- 📦 **Batch Processing**: Process multiple images efficiently
- ⚡ **GPU Support**: Accelerated processing with CUDA
- 🎨 **Multiple Presets**: Ready-to-use configurations for common use cases

## Installation

### From Source
```bash
git clone https://github.com/nimaasltoghiri/ocr-document-processor.git
cd ocr-document-processor
pip install -r requirements.txt
pip install -e .
```

## Quick Start

### Example 1: Extract 10-Character Codes
```python
from ocr_processor import OCRConfig, DocumentProcessor

# Use preset for 10-character alphanumeric codes
config = OCRConfig.for_10char_code()
processor = DocumentProcessor(config)
processor.initialize()

# Process image
result = processor.process_image("document.jpg")

if result.is_valid():
    print(f"Code: {result.text}")
    print(f"Confidence: {result.confidence:.2%}")
    print(f"Orientation: {result.orientation}°")

processor.cleanup()
```

### Example 2: General Text Extraction
```python
# Extract any text without restrictions
config = OCRConfig.for_any_text()
processor = DocumentProcessor(config)
processor.initialize()

result = processor.process_image("document.jpg")
print(result)

processor.cleanup()
```

### Example 3: Custom Configuration
```python
import re

# Create custom validation rules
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
result = processor.process_image("document.jpg")
processor.cleanup()
```

## Configuration Options

### OCRConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `doctr_confidence` | float | 0.20 | Minimum confidence for DocTR detection |
| `paddle_confidence` | float | 0.80 | Minimum confidence for PaddleOCR recognition |
| `text_pattern` | Pattern | None | Regex pattern for text validation |
| `min_text_length` | int | None | Minimum text length |
| `max_text_length` | int | None | Maximum text length |
| `allowed_chars` | str | None | Allowed characters (e.g., 'A-Z0-9') |
| `crop_padding` | int | 10 | Padding around detected regions |
| `save_crops` | bool | True | Save cropped regions |
| `output_dir` | str | "ocr_output" | Output directory for crops |

### Preset Configurations

```python
# 10-character alphanumeric codes
config = OCRConfig.for_10char_code()

# General text extraction
config = OCRConfig.for_any_text()

# Numeric-only codes
config = OCRConfig.for_numeric_only(length=8)
```

## Batch Processing

```python
processor = DocumentProcessor(OCRConfig.for_10char_code())
processor.initialize()

image_paths = ["doc1.jpg", "doc2.jpg", "doc3.jpg"]
results = processor.process_batch(image_paths)

for i, result in enumerate(results, 1):
    print(f"Document {i}: {result}")

processor.cleanup()
```

## Project Structure

```
ocr-document-processor/
├── ocr_processor/
│   ├── __init__.py          # Package initialization
│   ├── config.py            # Configuration classes
│   ├── models.py            # Model wrappers
│   ├── processor.py         # Main processing pipeline
│   └── utils.py             # Utility functions
├── examples/
│   └── example_usage.py     # Usage examples
├── tests/
│   └── test_processor.py    # Unit tests
├── requirements.txt         # Dependencies
├── setup.py                 # Package setup
└── README.md               # Documentation
```

## Models Used

- **DocTR**: Document text detection and orientation
- **PaddleOCR**: Text recognition with high accuracy

## Performance Tips

1. **GPU Acceleration**: Set `use_gpu=True` in config (requires CUDA)
2. **Batch Processing**: Process multiple images in one session
3. **Adjust Thresholds**: Lower confidence for difficult images
4. **Crop Padding**: Increase padding for better recognition

## Advanced Usage

### Custom Text Validation

```python
def custom_validator(text: str) -> bool:
    # Custom validation logic
    return text.startswith('ABC') and len(text) == 12

config = OCRConfig()
# Apply custom validation in your processing logic
```

### Advanced PaddleOCR Settings

```python
config = OCRConfig(
    use_doc_orientation_classify=True,
    text_det_unclip_ratio=2.5,
    text_det_box_thresh=0.3,
    text_rec_score_thresh=0.6
)

processor = DocumentProcessor(config)
processor.initialize()

# Use advanced recognition
result = processor.process_image(
    "difficult_doc.jpg",
    use_advanced_recognition=True
)
```

## Troubleshooting

### Low Recognition Accuracy
- Increase `crop_padding` (default: 10)
- Lower `paddle_confidence` threshold
- Enable `use_advanced_recognition=True`
- Check image quality and resolution

### Memory Issues
- Process images in smaller batches
- Reduce image resolution before processing
- Call `processor.cleanup()` between batches

### No Text Detected
- Check `doctr_confidence` (try lowering to 0.15)
- Verify image contains readable text
- Ensure correct image format (RGB)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [DocTR](https://github.com/mindee/doctr) for document text detection
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) for text recognition
- [deskew](https://github.com/sbrunner/deskew) for skew detection

## Citation

If you use this software in your research, please cite:

```bibtex
@software{ocr_document_processor,
  author = {Nima Asl Toghiri},
  title = {OCR Document Processor},
  year = {2025},
  url = {https://github.com/nimaasltoghiri/ocr-document-processor}
}
```