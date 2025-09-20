#!/bin/bash
# NGO Standard Installation Script

echo "Installing NGO (Standard Version)..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.11.0"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Error: Python 3.11+ is required. Found: $python_version"
    exit 1
fi

# Install wheel package
if [ -f "dist/ngo-*.whl" ]; then
    echo "Installing from local wheel..."
    pip3 install dist/ngo-*.whl
else
    echo "Installing from PyPI..."
    pip3 install ngo
fi

# Verify installation
echo "Verifying installation..."
python3 -c "import ngo; print(f'NGO version: {ngo.__version__}')"

echo "NGO installation completed successfully!"
echo "Usage: python3 -c "import ngo; help(ngo)""
