"""Download the UCI Online Retail II dataset."""

import sys
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
DATASET_PATH = RAW_DIR / "online_retail_II.xlsx"

# UCI ML Repository direct download URL
DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if DATASET_PATH.exists():
        print(f"Dataset already exists at {DATASET_PATH}")
        return

    zip_path = RAW_DIR / "online_retail_ii.zip"

    print("Downloading dataset from UCI ML Repository...")
    urllib.request.urlretrieve(DATASET_URL, zip_path)
    print(f"Downloaded to {zip_path}")

    import zipfile

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Find the xlsx file inside
        xlsx_files = [f for f in zf.namelist() if f.endswith(".xlsx")]
        if not xlsx_files:
            print("ERROR: No .xlsx file found in zip archive")
            print(f"Archive contents: {zf.namelist()}")
            sys.exit(1)

        # Extract the xlsx file
        source_name = xlsx_files[0]
        print(f"Extracting {source_name}...")
        zf.extract(source_name, RAW_DIR)

        # Rename to our expected filename if different
        extracted_path = RAW_DIR / source_name
        if extracted_path != DATASET_PATH:
            extracted_path.rename(DATASET_PATH)

    # Clean up zip
    zip_path.unlink()
    print(f"Dataset ready at {DATASET_PATH}")


if __name__ == "__main__":
    main()
