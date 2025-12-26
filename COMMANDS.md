# Command Reference - DI-MaskDINO

## Quick Commands

### Install the Wheel
```bash
pip install dist/dimaskdino-1.0.0-py3-none-any.whl
```

### Install Dependencies
```bash
# Detectron2
pip install 'git+https://github.com/facebookresearch/detectron2.git'

# Other dependencies
pip install opencv-python timm scikit-image submitit
```

### Build CUDA Extensions
```bash
cd dimaskdino/modeling/pixel_decoder/ops
python setup.py build_ext --inplace
```

### Verify Installation
```bash
python verify_installation.py
```

### Rebuild Wheel (if needed)
```bash
# Clean old builds
rm -r build dist *.egg-info

# Build new wheel
python -m build --wheel
```

### Check Package Info
```bash
pip show dimaskdino
```

### Uninstall
```bash
pip uninstall dimaskdino
```

## File Locations

- **Wheel**: `dist/dimaskdino-1.0.0-py3-none-any.whl`
- **Source**: `dimaskdino/`
- **CUDA Ops**: `dimaskdino/modeling/pixel_decoder/ops/`
- **Config**: `configs/`
- **Docs**: `*.md` files

## Status

✅ All errors resolved  
✅ Wheel built successfully  
✅ Ready for installation
