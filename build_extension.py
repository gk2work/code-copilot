#!/usr/bin/env python3
"""
Build script for VS Code extension packaging.

This script builds the VS Code extension with esbuild/webpack and creates
a distributable .vsix package.

Usage:
    python build_extension.py
    python build_extension.py --dev  # Development build
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Build VS Code extension",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Development build (watch mode, source maps)"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean build artifacts before building"
    )
    parser.add_argument(
        "--package",
        action="store_true",
        help="Create .vsix package after building"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./dist",
        help="Output directory for built extension"
    )
    
    return parser.parse_args()


def check_dependencies():
    """Check that required tools are installed."""
    required_tools = ['node', 'npm']
    
    for tool in required_tools:
        try:
            result = subprocess.run(
                [tool, '--version'], 
                capture_output=True, 
                text=True, 
                check=True
            )
            logger.info(f"{tool} version: {result.stdout.strip()}")
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.error(f"Required tool not found: {tool}")
            logger.error("Please install Node.js and npm")
            sys.exit(1)
    
    # Check for vsce (VS Code Extension Manager)
    try:
        subprocess.run(['vsce', '--version'], capture_output=True, check=True)
        logger.info("vsce is available")
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("vsce not found - install with: npm install -g vsce")


def clean_build_artifacts(extension_dir: Path):
    """Clean previous build artifacts."""
    logger.info("Cleaning build artifacts...")
    
    artifacts = [
        extension_dir / "dist",
        extension_dir / "node_modules",
        extension_dir / "*.vsix"
    ]
    
    for artifact in artifacts:
        if artifact.exists():
            if artifact.is_dir():
                shutil.rmtree(artifact)
                logger.info(f"Removed directory: {artifact}")
            else:
                # Handle glob patterns
                for file in extension_dir.glob(artifact.name):
                    file.unlink()
                    logger.info(f"Removed file: {file}")


def install_dependencies(extension_dir: Path):
    """Install npm dependencies."""
    logger.info("Installing npm dependencies...")
    
    try:
        subprocess.run(
            ['npm', 'install'],
            cwd=extension_dir,
            check=True,
            capture_output=True,
            text=True
        )
        logger.info("Dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install dependencies: {e}")
        logger.error(f"stdout: {e.stdout}")
        logger.error(f"stderr: {e.stderr}")
        sys.exit(1)


def build_extension(extension_dir: Path, dev_mode: bool = False):
    """Build the extension using webpack."""
    logger.info(f"Building extension (dev_mode={dev_mode})...")
    
    if dev_mode:
        # Development build with watch mode
        cmd = ['npm', 'run', 'watch']
        logger.info("Starting development build with watch mode...")
        logger.info("Press Ctrl+C to stop watching")
        
        try:
            subprocess.run(cmd, cwd=extension_dir, check=True)
        except KeyboardInterrupt:
            logger.info("Watch mode stopped by user")
        except subprocess.CalledProcessError as e:
            logger.error(f"Development build failed: {e}")
            sys.exit(1)
    else:
        # Production build
        cmd = ['npm', 'run', 'package']
        
        try:
            result = subprocess.run(
                cmd,
                cwd=extension_dir,
                check=True,
                capture_output=True,
                text=True
            )
            logger.info("Extension built successfully")
            if result.stdout:
                logger.info(f"Build output: {result.stdout}")
        except subprocess.CalledProcessError as e:
            logger.error(f"Build failed: {e}")
            logger.error(f"stdout: {e.stdout}")
            logger.error(f"stderr: {e.stderr}")
            sys.exit(1)


def validate_build(extension_dir: Path):
    """Validate that the build was successful."""
    dist_dir = extension_dir / "dist"
    main_file = dist_dir / "extension.js"
    
    if not dist_dir.exists():
        logger.error("Build failed: dist directory not found")
        sys.exit(1)
    
    if not main_file.exists():
        logger.error("Build failed: extension.js not found")
        sys.exit(1)
    
    # Check file size (should be reasonable)
    file_size = main_file.stat().st_size
    logger.info(f"Built extension size: {file_size / 1024:.1f}KB")
    
    if file_size < 1000:  # Less than 1KB is suspicious
        logger.warning("Extension file is very small, build may have failed")
    
    logger.info("Build validation passed")


def create_vsix_package(extension_dir: Path):
    """Create .vsix package using vsce."""
    logger.info("Creating .vsix package...")
    
    try:
        # Check if vsce is available
        subprocess.run(['vsce', '--version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.error("vsce not found. Install with: npm install -g vsce")
        return
    
    try:
        result = subprocess.run(
            ['vsce', 'package'],
            cwd=extension_dir,
            check=True,
            capture_output=True,
            text=True
        )
        
        # Find the created .vsix file
        vsix_files = list(extension_dir.glob("*.vsix"))
        if vsix_files:
            vsix_file = vsix_files[0]
            logger.info(f"Created package: {vsix_file}")
            logger.info(f"Package size: {vsix_file.stat().st_size / 1024:.1f}KB")
        else:
            logger.warning("Package created but .vsix file not found")
            
    except subprocess.CalledProcessError as e:
        logger.error(f"Package creation failed: {e}")
        logger.error(f"stdout: {e.stdout}")
        logger.error(f"stderr: {e.stderr}")


def main():
    """Main build process."""
    logger.info("Starting VS Code extension build")
    
    # Parse arguments
    args = parse_arguments()
    
    # Find extension directory
    extension_dir = Path("ide_extension")
    if not extension_dir.exists():
        logger.error(f"Extension directory not found: {extension_dir}")
        sys.exit(1)
    
    # Check dependencies
    check_dependencies()
    
    try:
        # Clean if requested
        if args.clean:
            clean_build_artifacts(extension_dir)
        
        # Install dependencies
        install_dependencies(extension_dir)
        
        # Build extension
        build_extension(extension_dir, args.dev)
        
        # Skip validation and packaging in dev mode (watch mode)
        if not args.dev:
            # Validate build
            validate_build(extension_dir)
            
            # Create package if requested
            if args.package:
                create_vsix_package(extension_dir)
            
            logger.info("Extension build completed successfully!")
            logger.info("To install the extension:")
            logger.info("  1. Open VS Code")
            logger.info("  2. Go to Extensions view (Ctrl+Shift+X)")
            logger.info("  3. Click '...' menu and select 'Install from VSIX...'")
            logger.info(f"  4. Select the .vsix file from {extension_dir}")
        
    except KeyboardInterrupt:
        logger.info("Build interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Build failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()