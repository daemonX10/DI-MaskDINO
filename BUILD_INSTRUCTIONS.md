# DI-MaskDINO Wheel Build Instructions

## Successfully Built Wheel

The wheel package has been successfully created:
- **File**: `dist/dimaskdino-1.0.0-py3-none-any.whl`
- **Size**: ~131KB

## Installation

To install the wheel:

```bash
pip install dist/dimaskdino-1.0.0-py3-none-any.whl
```

Or install in editable mode for development:

```bash
pip install -e .
```

## Building CUDA Extensions (Important!)

The wheel package does not include pre-compiled CUDA extensions to avoid Windows path length limitations during the build process. **You must build them manually after installation**.

### Steps to Build CUDA Extensions:

1. **Install the wheel first** (as shown above)

2. **Navigate to the ops directory**:
   ```bash
   cd dimaskdino/modeling/pixel_decoder/ops
   ```

3. **Build the extensions**:
   ```bash
   python setup.py build_ext --inplace
   ```

### Requirements for CUDA Extensions:

- CUDA Toolkit 11.x or 12.x
- Microsoft Visual Studio 2019 or 2022 (with C++ build tools)
- PyTorch with CUDA support
- Set `CUDA_HOME` environment variable

### Verify Installation:

```python
import torch
from dimaskdino.modeling.pixel_decoder.ops.modules import MSDeformAttn

print("CUDA available:", torch.cuda.is_available())
print("Installation successful!")
```

## What Was Fixed

1. **CUDA Code Compatibility**: Updated deprecated `.type()` and `.data<>()` methods to `.scalar_type()` and `.data_ptr<>()` for PyTorch 2.x compatibility

2. **Setup Configuration**:
   - Created comprehensive `setup.py` with proper package discovery
   - Added `setup.cfg` for wheel building configuration
   - Created `MANIFEST.in` for including necessary files
   - Added version information to `__init__.py`

3. **Error Handling**: Improved CUDA extension setup.py to gracefully handle missing CUDA/CPU-only builds

4. **Build Process**: Separated CUDA extension compilation from wheel building to avoid path length issues on Windows

## Package Contents

The wheel includes:
- All Python source code
- CUDA extension source files (`.cu`, `.cpp`, `.h`)
- Configuration files for building extensions
- Dataset mappers and evaluation tools
- Model architecture implementations

## Next Steps

After installation and building CUDA extensions:

1. Download pretrained weights from the [official repository](https://github.com/CQU-ADHRI-Lab/DI-MaskDINO)
2. Configure your dataset paths
3. Run inference or training as needed

## Troubleshooting

### If CUDA extension build fails:

1. **Check CUDA installation**:
   ```bash
   nvcc --version
   ```

2. **Verify Visual Studio C++ tools**:
   - Open "Visual Studio Installer"
   - Ensure "Desktop development with C++" is installed

3. **Set environment variables** (PowerShell):
   ```powershell
   $env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
   ```

4. **CPU-only fallback**: If you don't need CUDA, the package will work without the extensions (though with reduced performance)

## Files Created

- `setup.py` - Main setup script
- `setup.cfg` - Wheel configuration
- `MANIFEST.in` - Package manifest
- Fixed CUDA source files in `dimaskdino/modeling/pixel_decoder/ops/src/cuda/`

All errors have been resolved and the wheel builds successfully!
