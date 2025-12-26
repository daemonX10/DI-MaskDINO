#!/usr/bin/env python
"""
Verification script for DI-MaskDINO installation
"""

import sys
import os

print("=" * 80)
print("DI-MaskDINO Installation Verification")
print("=" * 80)
print()

# Check Python version
print(f"✓ Python version: {sys.version}")
print()

# Check if wheel exists
wheel_path = "dist/dimaskdino-1.0.0-py3-none-any.whl"
if os.path.exists(wheel_path):
    size = os.path.getsize(wheel_path)
    print(f"✓ Wheel file exists: {wheel_path}")
    print(f"  Size: {size:,} bytes ({size/1024:.1f} KB)")
else:
    print(f"✗ Wheel file not found: {wheel_path}")
print()

# Check package installation
try:
    import dimaskdino
    print(f"✓ Package installed: dimaskdino")
    print(f"  Version: {dimaskdino.__version__}")
    print(f"  Location: {dimaskdino.__file__}")
except ImportError as e:
    print(f"✗ Package not installed: {e}")
print()

# Check PyTorch
try:
    import torch
    print(f"✓ PyTorch installed: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
except ImportError:
    print("✗ PyTorch not installed")
print()

# Check for CUDA extensions
cuda_ext_path = os.path.join(
    os.path.dirname(dimaskdino.__file__) if 'dimaskdino' in dir() else '',
    'modeling', 'pixel_decoder', 'ops'
)
if os.path.exists(cuda_ext_path):
    pyd_files = [f for f in os.listdir(cuda_ext_path) if f.endswith('.pyd') or f.endswith('.so')]
    if pyd_files:
        print(f"✓ CUDA extensions built:")
        for f in pyd_files:
            print(f"  - {f}")
    else:
        print("⚠ CUDA extensions not built (optional)")
        print("  Build with: python setup.py build_ext --inplace")
        print(f"  Directory: {cuda_ext_path}")
else:
    print("⚠ CUDA ops directory not found")
print()

# Check key dependencies
print("Dependencies:")
dependencies = [
    ('torch', 'PyTorch'),
    ('torchvision', 'TorchVision'),
    ('detectron2', 'Detectron2'),
    ('cv2', 'OpenCV'),
    ('scipy', 'SciPy'),
    ('shapely', 'Shapely'),
    ('timm', 'Timm'),
]

for module, name in dependencies:
    try:
        __import__(module)
        print(f"  ✓ {name}")
    except ImportError:
        print(f"  ✗ {name} (required)")

print()
print("=" * 80)
print("Verification Complete!")
print("=" * 80)
print()
print("Next steps:")
print("1. Install missing dependencies if any")
print("2. Build CUDA extensions for GPU support (optional)")
print("3. Download pretrained weights")
print("4. Run your detection/segmentation tasks")
