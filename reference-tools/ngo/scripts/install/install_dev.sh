#!/bin/bash
# NGO Development Installation Script

echo "Installing NGO (Development Version)..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.11.0"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Error: Python 3.11+ is required. Found: $python_version"
    exit 1
fi

# Install development dependencies
if [ -f "dist/ngo-*.whl" ]; then
    echo "Installing from local wheel for development..."
    pip3 install "dist/ngo-*.whl[dev,test,docs]"
else
    echo "Installing from PyPI for development..."
    pip3 install "ngo[dev,test,docs]"
fi

# Verify installation
echo "Verifying installation..."
python3 -c "import ngo; print(f'NGO version: {ngo.__version__}')"

# Test development tools
echo "Testing development tools..."
python3 -c "
import pytest
import black
import flake8
import mypy
print('Development tools: OK')
"

echo "NGO development installation completed successfully!"
echo "To run tests: pytest"
echo "To format code: black src/"
echo "To check types: mypy src/"
