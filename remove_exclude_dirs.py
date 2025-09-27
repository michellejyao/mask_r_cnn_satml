#!/usr/bin/env python3
"""
Script to remove directories listed in exclude_dirs from the bbox_model_config.yaml
This helps balance the dataset by removing satellite images without methane plumes.
"""

import os
import shutil
import yaml
from pathlib import Path
import argparse

def load_config(config_path):
    """Load the YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def remove_directories(data_dir, exclude_dirs, dry_run=True):
    """
    Remove directories listed in exclude_dirs from data_dir.
    
    Args:
        data_dir (str): Path to the data directory
        exclude_dirs (list): List of directory names to remove
        dry_run (bool): If True, only show what would be removed without actually removing
    
    Returns:
        tuple: (removed_count, not_found_count, total_size_removed)
    """
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"❌ Error: Data directory does not exist: {data_dir}")
        return 0, 0, 0
    
    removed_count = 0
    not_found_count = 0
    total_size_removed = 0
    
    print(f"🔍 Processing {len(exclude_dirs)} directories to remove...")
    print(f"📂 Data directory: {data_path.absolute()}")
    print(f"🔄 Mode: {'DRY RUN (simulation)' if dry_run else 'ACTUAL REMOVAL'}")
    print("-" * 60)
    
    for i, dir_name in enumerate(exclude_dirs, 1):
        dir_path = data_path / dir_name
        
        if dir_path.exists() and dir_path.is_dir():
            # Calculate directory size
            dir_size = get_directory_size(dir_path)
            size_mb = dir_size / (1024 * 1024)
            
            print(f"[{i:3d}/{len(exclude_dirs)}] {'🗑️  WOULD REMOVE' if dry_run else '❌ REMOVING'}: {dir_name} ({size_mb:.1f} MB)")
            
            if not dry_run:
                try:
                    shutil.rmtree(dir_path)
                    removed_count += 1
                    total_size_removed += dir_size
                except Exception as e:
                    print(f"    ⚠️  Error removing {dir_name}: {e}")
            else:
                removed_count += 1
                total_size_removed += dir_size
                
        else:
            print(f"[{i:3d}/{len(exclude_dirs)}] ⚠️  NOT FOUND: {dir_name}")
            not_found_count += 1
    
    print("-" * 60)
    print(f"📊 SUMMARY:")
    print(f"   • {'Would remove' if dry_run else 'Removed'}: {removed_count} directories")
    print(f"   • Not found: {not_found_count} directories")
    print(f"   • Total size {'would be' if dry_run else ''} freed: {total_size_removed / (1024**3):.2f} GB")
    
    return removed_count, not_found_count, total_size_removed

def get_directory_size(path):
    """Calculate the total size of a directory."""
    total_size = 0
    try:
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
    except Exception as e:
        print(f"Warning: Could not calculate size for {path}: {e}")
    return total_size

def main():
    parser = argparse.ArgumentParser(description="Remove directories listed in exclude_dirs from dataset")
    parser.add_argument("--config", 
                       default="./config/bbox_model_config.yaml",
                       help="Path to the config YAML file (default: ./config/bbox_model_config.yaml)")
    parser.add_argument("--data-dir", 
                       default="./data/data/raw_data",
                       help="Path to the data directory (default: ./data/data/raw_data)")
    parser.add_argument("--dry-run", 
                       action="store_true", 
                       default=True,
                       help="Perform a dry run (show what would be removed without actually removing)")
    parser.add_argument("--execute", 
                       action="store_true",
                       help="Actually remove the directories (overrides --dry-run)")
    
    args = parser.parse_args()
    
    # If --execute is specified, turn off dry_run
    if args.execute:
        args.dry_run = False
    
    # Load configuration
    try:
        config = load_config(args.config)
        exclude_dirs = config.get('exclude_dirs', [])
    except Exception as e:
        print(f"❌ Error loading config file {args.config}: {e}")
        return 1
    
    if not exclude_dirs:
        print("⚠️  No directories found in exclude_dirs. Nothing to remove.")
        return 0
    
    # Show warning for actual removal
    if not args.dry_run:
        print("🚨 WARNING: This will PERMANENTLY DELETE directories!")
        print("🚨 Make sure you have backups if needed!")
        response = input("Are you sure you want to continue? (yes/no): ").lower().strip()
        if response != 'yes':
            print("❌ Operation cancelled.")
            return 0
    
    # Remove directories
    removed, not_found, total_size = remove_directories(
        args.data_dir, 
        exclude_dirs, 
        dry_run=args.dry_run
    )
    
    if args.dry_run:
        print("\n💡 To actually remove the directories, run with --execute flag:")
        print(f"   python {os.path.basename(__file__)} --execute")
    
    return 0

if __name__ == "__main__":
    exit(main())

