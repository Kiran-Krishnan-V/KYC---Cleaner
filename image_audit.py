import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
import shutil

from cleanvision import Imagelab

# ---------------- CONFIG ----------------
INPUT_DIR = Path("bck/profiles-notclear")
TEMP_DIR = Path("temp_cleanvision_images")

MAX_WIDTH = 800
# ---------------------------------------


def decode_raw_file_to_image(file_path):
    """
    Decode ANY file (even without extension) into a PIL Image.
    Returns PIL Image or None.
    """
    try:
        file_bytes = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = ImageOps.exif_transpose(img)

        if img.width > MAX_WIDTH:
            ratio = MAX_WIDTH / img.width
            img = img.resize(
                (MAX_WIDTH, int(img.height * ratio)),
                Image.LANCZOS
            )

        return img

    except Exception:
        return None


def prepare_temp_directory():
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)


def create_temp_images():
    """
    Convert raw files to temporary JPG images.
    Returns mapping: temp_filename -> original_filename
    """
    mapping = {}

    for file in INPUT_DIR.iterdir():
        if not file.is_file():
            continue

        img = decode_raw_file_to_image(file)
        if img is None:
            continue

        temp_name = f"{file.name}.jpg"
        temp_path = TEMP_DIR / temp_name

        img.save(temp_path, format="JPEG", quality=95)
        mapping[temp_name] = file.name

    return mapping


def run_cleanvision():
    imagelab = Imagelab(data_path=str(TEMP_DIR))
    imagelab.find_issues()
    return imagelab.issues, imagelab


def main():
    print("🔧 Preparing temporary images for CleanVision...")
    prepare_temp_directory()
    name_mapping = create_temp_images()

    print("🔍 Running CleanVision...")
    issues_df, imagelab = run_cleanvision()

    # 🔹 Dataset-level summary (recommended)
    print("\n📄 CleanVision Dataset Report:\n")
    imagelab.report()

    # 🔹 Only REAL issue columns (ignore *_score)
    ISSUE_COLUMNS = [
        col for col in issues_df.columns
        if col.startswith("is_")
    ]

    print("\n📊 CleanVision Results (mapped to original files):\n")

    for temp_name, row in issues_df.iterrows():
        original_name = name_mapping.get(temp_name, temp_name)

        issues = [
            col for col in ISSUE_COLUMNS
            if row[col] is True
        ]

        print(
            f"{original_name} → Issues: {issues if issues else ['NONE']}"
        )

    # Cleanup
    shutil.rmtree(TEMP_DIR)
    print("\n🧹 Temporary files cleaned up.")


if __name__ == "__main__":
    main()
