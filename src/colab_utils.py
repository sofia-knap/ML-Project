"""
Google Colab Utility Functions

Helper functions for common Colab operations like backup, restore, and monitoring.
Import this in your notebook for easier management.
"""

import os
import shutil
import json
from pathlib import Path
from datetime import datetime


class ColabBackupManager:
    """Manage backups to Google Drive"""

    def __init__(self, backup_dir='/content/drive/MyDrive/gan_vs_diffusion_backup'):
        self.backup_dir = Path(backup_dir)
        self.results_dir = Path('results')

    def mount_drive(self):
        """Mount Google Drive"""
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            print(f"✓ Google Drive mounted!")
            print(f"✓ Backup directory: {self.backup_dir}")
            return True
        except Exception as e:
            print(f"⚠️ Failed to mount Drive: {e}")
            return False

    def list_backups(self):
        """List available backups"""
        if not self.backup_dir.exists():
            print(f"⚠️ Backup directory not found: {self.backup_dir}")
            return []

        backups = sorted([d for d in self.backup_dir.iterdir() if d.is_dir() and d.name.startswith('results_')])

        if not backups:
            print("⚠️ No backups found")
            return []

        print(f"{'='*70}")
        print(f"Available Backups ({len(backups)} found)")
        print(f"{'='*70}")

        for i, backup in enumerate(backups[-10:]):  # Show last 10
            # Count images
            image_count = sum(1 for _ in backup.rglob("*.png"))
            size = sum(f.stat().st_size for f in backup.rglob("*") if f.is_file())

            timestamp = backup.name.replace('results_', '')
            print(f"  {i}: {timestamp}")
            print(f"     Images: {image_count}, Size: {size/(1024**2):.1f} MB")

        print(f"{'='*70}\n")
        return backups

    def create_backup(self, name=None):
        """Create a new backup"""
        if not self.results_dir.exists():
            print("⚠️ No results/ directory found. Nothing to backup.")
            return False

        # Count images before backup
        image_count = sum(1 for _ in self.results_dir.rglob("*.png"))

        if image_count == 0:
            print("⚠️ No images found. Nothing to backup.")
            return False

        if name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            name = f"results_{timestamp}"

        dest = self.backup_dir / name

        print(f"{'='*70}")
        print(f"Creating Backup")
        print(f"{'='*70}")
        print(f"Images to backup: {image_count}")
        print(f"Destination: {dest}")

        try:
            shutil.copytree(self.results_dir, dest, dirs_exist_ok=True)

            # Verify backup
            backed_up_count = sum(1 for _ in dest.rglob("*.png"))
            size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())

            print(f"✓ Backup created successfully!")
            print(f"  Images: {backed_up_count}")
            print(f"  Size: {size/(1024**2):.1f} MB")
            print(f"{'='*70}\n")
            return True

        except Exception as e:
            print(f"⚠️ Backup failed: {e}")
            return False

    def restore_backup(self, index=-1):
        """Restore a backup by index (-1 = latest)"""
        backups = sorted([d for d in self.backup_dir.iterdir() if d.is_dir() and d.name.startswith('results_')])

        if not backups:
            print("⚠️ No backups available to restore")
            return False

        if abs(index) > len(backups):
            print(f"⚠️ Invalid index {index}. Only {len(backups)} backups available.")
            return False

        source = backups[index]

        print(f"{'='*70}")
        print(f"Restoring Backup")
        print(f"{'='*70}")
        print(f"Source: {source.name}")

        try:
            # Count images in backup
            backup_count = sum(1 for _ in source.rglob("*.png"))
            print(f"Images to restore: {backup_count}")

            # Restore
            shutil.copytree(source, self.results_dir, dirs_exist_ok=True)

            # Verify
            restored_count = sum(1 for _ in self.results_dir.rglob("*.png"))

            print(f"✓ Restore completed!")
            print(f"  Images restored: {restored_count}")
            print(f"✓ Ready to continue generation")
            print(f"{'='*70}\n")
            return True

        except Exception as e:
            print(f"⚠️ Restore failed: {e}")
            return False


def quick_status():
    """Quick status check"""
    results_dir = Path('results')

    if not results_dir.exists():
        print("⚠️ No results/ directory found")
        return

    print(f"\n{'='*70}")
    print(f"QUICK STATUS")
    print(f"{'='*70}\n")

    total_images = 0

    for exp_dir in sorted(results_dir.glob("*")):
        if not exp_dir.is_dir():
            continue

        samples_dir = exp_dir / "samples"
        if not samples_dir.exists():
            continue

        images = list(samples_dir.glob("*.png"))
        image_count = len(images)
        total_images += image_count

        # Check progress
        progress_file = exp_dir / "progress.json"
        status = "✅ COMPLETE"

        if progress_file.exists():
            try:
                with open(progress_file) as f:
                    prog = json.load(f)
                percent = prog.get("percent", "?")
                status = f"🔄 IN PROGRESS ({percent})"
            except:
                pass

        print(f"📁 {exp_dir.name}")
        print(f"   {image_count} images - {status}")

    print(f"\n📊 Total: {total_images} images")
    print(f"{'='*70}\n")


def show_progress():
    """Show detailed progress"""
    results_dir = Path('results')

    for exp_dir in sorted(results_dir.glob("*")):
        progress_file = exp_dir / "progress.json"

        if progress_file.exists():
            try:
                with open(progress_file) as f:
                    prog = json.load(f)

                print(f"\n📊 {exp_dir.name}")
                print(f"   Progress: {prog.get('produced')}/{prog.get('target')} ({prog.get('percent')})")

                elapsed = prog.get('elapsed_seconds')
                remaining = prog.get('estimated_remaining_seconds')

                if elapsed:
                    hours, rem = divmod(int(elapsed), 3600)
                    minutes, seconds = divmod(rem, 60)
                    print(f"   Elapsed: {hours}h {minutes}m {seconds}s")

                if remaining:
                    hours, rem = divmod(int(remaining), 3600)
                    minutes, seconds = divmod(rem, 60)
                    print(f"   Remaining: {hours}h {minutes}m {seconds}s")

            except Exception as e:
                print(f"⚠️ Error reading {progress_file}: {e}")


# Convenience functions for notebook
def backup():
    """Quick backup"""
    mgr = ColabBackupManager()
    return mgr.create_backup()


def restore():
    """Quick restore (latest)"""
    mgr = ColabBackupManager()
    return mgr.restore_backup(-1)


def status():
    """Quick status"""
    quick_status()


def progress():
    """Show progress"""
    show_progress()


# Example usage in notebook:
"""
# In Colab notebook:
from src.colab_utils import ColabBackupManager, backup, restore, status, progress

# Mount and setup
mgr = ColabBackupManager()
mgr.mount_drive()

# Quick operations
status()          # Check current status
progress()        # Show detailed progress
backup()          # Create backup
restore()         # Restore latest backup

# Advanced operations
mgr.list_backups()       # List all backups
mgr.restore_backup(-2)   # Restore second-latest backup
"""
