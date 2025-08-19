#!/usr/bin/env python3
"""
Script to install ML dependencies on-demand after Railway deployment.
Run this manually if you need ML features.
"""

import subprocess
import sys

def install_ml_dependencies():
    """Install ML dependencies that were excluded from requirements.txt."""
    print("🔧 Installing ML dependencies on-demand...")
    
    ml_packages = [
        "sentence-transformers==2.5.1",
        "huggingface_hub>=0.34.0",
        "beautifulsoup4==4.12.3"
    ]
    
    for package in ml_packages:
        print(f"📦 Installing {package}...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", package
            ])
            print(f"✅ Successfully installed {package}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
            return False
    
    print("\n✅ All ML dependencies installed successfully!")
    print("💡 Restart your application to use ML features")
    return True

if __name__ == "__main__":
    install_ml_dependencies()
