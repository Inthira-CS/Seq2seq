#!/usr/bin/env python3
"""
Diagnostic script to check Python environment and install missing packages
"""

import sys
import subprocess
import os

print("=" * 60)
print("PYTHON ENVIRONMENT DIAGNOSTICS")
print("=" * 60)

# Check Python version and path
print(f"\n1. Python executable: {sys.executable}")
print(f"2. Python version: {sys.version}")
print(f"3. Python path: {sys.path[0]}")

# Check if packages are installed
print("\n" + "=" * 60)
print("CHECKING INSTALLED PACKAGES")
print("=" * 60)

required_packages = [
    'torch',
    'statsmodels', 
    'prophet',
    'pandas',
    'numpy'
]

missing_packages = []

for package in required_packages:
    try:
        __import__(package)
        print(f"✓ {package} is installed")
    except ImportError:
        print(f"✗ {package} is NOT installed")
        missing_packages.append(package)

# Install missing packages
if missing_packages:
    print("\n" + "=" * 60)
    print("INSTALLING MISSING PACKAGES")
    print("=" * 60)
    
    for package in missing_packages:
        print(f"\nInstalling {package}...")
        try:
            subprocess.check_call([
                sys.executable, 
                "-m", 
                "pip", 
                "install", 
                package,
                "--user"  # Install in user directory
            ])
            print(f"✓ Successfully installed {package}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install {package}: {e}")

    print("\n" + "=" * 60)
    print("INSTALLATION COMPLETE")
    print("=" * 60)
    print("\nPlease restart VS Code or reload the window:")
    print("1. Press Ctrl+Shift+P (Cmd+Shift+P on Mac)")
    print("2. Type 'Developer: Reload Window'")
    print("3. Press Enter")
else:
    print("\n" + "=" * 60)
    print("ALL PACKAGES ARE INSTALLED!")
    print("=" * 60)
    print("\nIf you still see errors in VS Code:")
    print("1. Press Ctrl+Shift+P (Cmd+Shift+P on Mac)")
    print("2. Type 'Python: Select Interpreter'")
    print("3. Select this Python:", sys.executable)
    print("4. Reload the window: Developer: Reload Window")

print("\n" + "=" * 60)