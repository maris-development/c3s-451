"""Copy 00_BASE_DATA to the home directory.

The notebook templates read the base data from ~/00_BASE_DATA.
This script puts the folder there. It never overwrites an existing file.
"""

import shutil
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "00_BASE_DATA"
TARGET = Path.home() / "00_BASE_DATA"


def main() -> int:
    if not SOURCE.is_dir():
        print(f"ERROR: source folder not found: {SOURCE}")
        print("Run this script from the project folder.")
        return 1

    TARGET.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0
    for item in SOURCE.iterdir():
        if not item.is_file():
            continue
        destination = TARGET / item.name
        if destination.exists():
            skipped += 1
            continue
        shutil.copy2(item, destination)
        copied += 1

    print(f"Base data folder: {TARGET}")
    print(f"Files copied: {copied}. Files already present: {skipped}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
