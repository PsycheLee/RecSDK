#!/usr/bin/env python3
"""
NGO Wheel Package Build Script

This script builds wheel packages for NGO with different configurations.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path


def run_command(cmd, description=""):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
        return False


def clean_build_artifacts():
    """Clean previous build artifacts."""
    print("Cleaning previous build artifacts...")

    dirs_to_clean = [
        "build",
        "dist",
        "ngo.egg-info",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
    ]

    for dir_name in dirs_to_clean:
        if os.path.exists(dir_name):
            print(f"Removing {dir_name}/")
            shutil.rmtree(dir_name)


def build_wheel(package_type="standard"):
    """Build wheel package with specified configuration."""
    print(f"\nBuilding {package_type} wheel package...")

    # Set environment variables for different build types
    env = os.environ.copy()

    if package_type == "minimal":
        env["NGO_BUILD_VIZ"] = "0"
        env["NGO_BUILD_DEV"] = "0"
    elif package_type == "full":
        env["NGO_BUILD_VIZ"] = "1"
        env["NGO_BUILD_DEV"] = "1"
    else:  # standard
        env["NGO_BUILD_VIZ"] = "0"
        env["NGO_BUILD_DEV"] = "0"

    # Build wheel
    cmd = [sys.executable, "-m", "build", "--wheel"]
    if not run_command(cmd, f"Building {package_type} wheel"):
        return False

    return True


def create_installation_script():
    """Create installation scripts for different use cases."""
    scripts_dir = Path("scripts/install")
    scripts_dir.mkdir(parents=True, exist_ok=True)

    # Standard installation script
    standard_script = scripts_dir / "install_standard.sh"
    standard_script.write_text("""#!/bin/bash
# NGO Standard Installation Script

echo "Installing NGO (Standard Version)..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.11.0"

if [ "$(printf '%s\\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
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
echo "Usage: python3 -c \"import ngo; help(ngo)\""
""")

    # Full installation script
    full_script = scripts_dir / "install_full.sh"
    full_script.write_text("""#!/bin/bash
# NGO Full Installation Script (with visualization)

echo "Installing NGO (Full Version with Visualization)..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.11.0"

if [ "$(printf '%s\\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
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
echo "Usage: python3 -c \"import ngo; help(ngo)\""
""")

    # Development installation script
    dev_script = scripts_dir / "install_dev.sh"
    dev_script.write_text("""#!/bin/bash
# NGO Development Installation Script

echo "Installing NGO (Development Version)..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.11.0"

if [ "$(printf '%s\\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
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
""")

    # Make scripts executable
    for script in [standard_script, full_script, dev_script]:
        script.chmod(0o755)


def main():
    """Main build function."""
    print("NGO Wheel Package Build Script")
    print("=" * 40)

    # Change to project root
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)

    # Clean previous builds
    clean_build_artifacts()

    # Build different wheel types
    build_types = ["minimal", "standard", "full"]

    for build_type in build_types:
        print(f"\n{'-'*60}")
        print(f"Building {build_type} package...")
        print('-'*60)

        if not build_wheel(build_type):
            print(f"Failed to build {build_type} wheel")
            sys.exit(1)

    # Create installation scripts
    create_installation_script()

    # List built packages
    print("\n" + "="*60)
    print("BUILD COMPLETED SUCCESSFULLY")
    print("="*60)

    dist_dir = Path("dist")
    if dist_dir.exists():
        print("\nBuilt packages:")
        for package in dist_dir.glob("*.whl"):
            print(f"  - {package.name}")
            print(f"    Size: {package.stat().st_size / 1024 / 1024:.2f} MB")

    print("\nInstallation scripts created:")
    print("  - scripts/install/install_standard.sh")
    print("  - scripts/install/install_full.sh")
    print("  - scripts/install/install_dev.sh")

    print("\nInstallation commands:")
    print("  Standard: pip install ngo-*.whl")
    print("  Full:     pip install 'ngo-*.whl[viz]'")
    print("  Dev:      pip install 'ngo-*.whl[dev,test,docs]'")


if __name__ == "__main__":
    main()