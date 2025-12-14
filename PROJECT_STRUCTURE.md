# Project Directory Structure

```
ocr-document-processor/
│
├── ocr_processor/              # Main package directory
│   ├── __init__.py            # Package initialization & exports
│   ├── config.py              # Configuration classes and presets
│   ├── models.py              # OCR model wrappers (DocTR, PaddleOCR)
│   ├── processor.py           # Main processing pipeline
│   └── utils.py               # Image processing utilities
│
├── examples/                   # Usage examples
│   ├── example_usage.py       # Comprehensive examples
│   └── sample_images/         # Sample test images (optional)
│
├── tests/                      # Unit tests
│   ├── __init__.py
│   ├── test_config.py         # Config tests
│   ├── test_utils.py          # Utility function tests
│   └── test_processor.py      # Integration tests
│
├── cli.py                      # Command-line interface
├── requirements.txt            # Python dependencies
├── setup.py                    # Package setup configuration
├── README.md                   # Main documentation
├── LICENSE                     # License file (MIT recommended)
├── .gitignore                  # Git ignore rules
└── CHANGELOG.md               # Version history

```

## File Descriptions

### Core Package (`ocr_processor/`)

- **`__init__.py`**: Exports main classes and functions
- **`config.py`**: OCRConfig class with validation rules and presets
- **`models.py`**: ModelManager class wrapping DocTR and PaddleOCR
- **`processor.py`**: DocumentProcessor and OCRResult classes
- **`utils.py`**: Image processing functions (deskew, rotate, crop, etc.)

### Examples (`examples/`)

- **`example_usage.py`**: 6+ usage examples covering different scenarios
- **`sample_images/`**: Optional directory for test images

### Tests (`tests/`)

- Unit tests for each module
- Integration tests for full pipeline
- Sample fixtures for testing

### Root Files

- **`cli.py`**: Command-line interface for easy usage
- **`requirements.txt`**: All Python dependencies
- **`setup.py`**: Package installation configuration
- **`README.md`**: Comprehensive documentation
- **`LICENSE`**: Open-source license
- **`.gitignore`**: Excludes unnecessary files from Git

## Installation Structure

After installation, the package can be imported as:

```python
from ocr_processor import OCRConfig, DocumentProcessor, OCRResult
```

## Usage

### As a Python Package
```python
from ocr_processor import OCRConfig, DocumentProcessor

config = OCRConfig.for_10char_code()
processor = DocumentProcessor(config)
processor.initialize()
result = processor.process_image("document.jpg")
processor.cleanup()
```

### As a CLI Tool
```bash
python cli.py document.jpg --preset 10char
python cli.py images/ --batch --json
```

## Development Setup

```bash
# Clone repository
git clone https://github.com/nimaasltoghiri/ocr-document-processor.git
cd ocr-document-processor

# Install in development mode
pip install -e .

# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/
```