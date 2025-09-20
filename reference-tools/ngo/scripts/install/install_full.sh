#!/bin/bash
# NGO Full Installation Script (with visualization)

echo "Installing NGO (Full Version with Visualization)..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.11.0"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Error: Python 3.11+ is required. Found: $python_version"
    exit 1
fi

# Install wheel package with visualization
if [ -f "dist/ngo-*.whl" ]; then
    echo "Installing from local wheel with visualization..."
    pip3 install "dist/ngo-*.whl[viz]"
else
    echo "Installing from PyPI with visualization..."
    pip3 install "ngo[viz]"
fi

# Verify installation
echo "Verifying installation..."
python3 -c "import ngo; print(f'NGO version: {ngo.__version__}')"

# Test visualization components
python3 -c "
try:
    from ngo.utils import GraphVisualizer
    print('Visualization components: OK')
except ImportError as e:
    print(f'Visualization warning: {e}')
"

echo "NGO full installation completed successfully!"
echo "Usage: python3 -c "import ngo; help(ngo)""
