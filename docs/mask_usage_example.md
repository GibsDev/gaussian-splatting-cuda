# Mask Support in LichtFeld Studio

This document explains how to use image masks for training with LichtFeld Studio.

## Overview

LichtFeld Studio now supports image masks following nerfstudio's approach, where masks are applied to both the rendered image and ground truth image during loss computation. This allows you to exclude certain regions (like sky, moving objects, etc.) from training.

## COLMAP Convention (Automatic Detection)

Masks are automatically detected following COLMAP conventions. Simply place your masks in a `masks/` directory at the dataset root, preserving the exact directory structure and adding `.png` to the original filename:

```
dataset/
├── images/
│   ├── subfolder/
│   │   ├── IMG_001.jpg
│   │   └── IMG_002.jpg
│   └── IMG_003.jpg
├── masks/                    # Masks directory at dataset root
│   ├── subfolder/
│   │   ├── IMG_001.jpg.png   # Original filename + .png
│   │   └── IMG_002.jpg.png
│   └── IMG_003.jpg.png
└── sparse/
    └── ...
```

**Key Points:**
- Masks directory is always `dataset/masks/`
- Directory structure inside `masks/` mirrors `images/`
- Mask filename = original image filename + `.png`
- No command line arguments needed - detection is automatic

## Supported Mask Formats

- **File format**: PNG only (following COLMAP convention)
- **Naming pattern**: `{original_filename}.png` (e.g., `image.jpg` → `image.jpg.png`)
- **Directory structure**: Must mirror the images directory structure exactly

## Command Line Usage

### Basic Usage (Fully Automatic)
```bash
./build/LichtFeld-Studio -d /path/to/dataset -o output/
```
The system automatically detects and uses masks if present in the `masks/` directory.

## Mask Format Requirements

- **Values**: Masks should be binary or grayscale
- **Interpretation**: Pixels with values > 128 are considered valid (foreground)
- **Channels**: Multi-channel masks use only the first channel
- **Resolution**: Masks should match the corresponding image resolution

## How It Works

1. **Mask Detection**: During dataset loading, the system searches for mask files matching each image
2. **Mask Loading**: Masks are loaded on-demand during training
3. **Loss Computation**: Following nerfstudio's approach:
   - Both rendered image and ground truth are multiplied by the mask
   - Loss is computed only on the masked (valid) regions
   - This excludes masked regions from training entirely

## Example Training Commands

### COLMAP Dataset with Automatic Mask Detection
```bash
./build/LichtFeld-Studio \
    -d data/garden \
    -o output/garden_masked \
    --eval \
    --save-eval-images \
    -i 30000
```

### Blender Dataset with Automatic Mask Detection
```bash
./build/LichtFeld-Studio \
    -d data/blender_scene \
    -o output/blender_masked \
    --strategy mcmc \
    --max-cap 500000
```

## Technical Details

- Mask loading uses the same resize factor as images
- Masks are converted to boolean tensors on GPU
- Memory usage: Masks consume additional GPU memory during training
- Performance: Minimal impact on training speed

## Troubleshooting

- **No masks found**: 
  - Ensure `masks/` directory exists at dataset root
  - Check that directory structure mirrors `images/` exactly
  - Verify mask filenames are `{original_filename}.png`
- **Memory issues**: Reduce batch size or image resolution
- **Wrong mask regions**: Verify mask values (>128 = valid, ≤128 = masked)

## Examples

### Correct Structure
```
garden_dataset/
├── images/
│   ├── DSC_001.JPG
│   ├── DSC_002.JPG
│   └── subfolder/
│       └── DSC_003.JPG
├── masks/
│   ├── DSC_001.JPG.png    ✓ Correct
│   ├── DSC_002.JPG.png    ✓ Correct
│   └── subfolder/
│       └── DSC_003.JPG.png ✓ Correct
└── sparse/
    └── ...
```

### Incorrect Examples
```
# Wrong - missing directory structure
masks/
├── DSC_001.JPG.png
├── DSC_002.JPG.png
└── DSC_003.JPG.png    ✗ Should be in subfolder/

# Wrong - incorrect naming
masks/
├── DSC_001.png        ✗ Should be DSC_001.JPG.png
└── DSC_002_mask.png   ✗ Should be DSC_002.JPG.png
```
