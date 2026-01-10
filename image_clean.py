import cv2
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path

INPUT_DIR = Path("bck/test-images")
OUTPUT_FILE = "blur_results.txt"
BLUR_THRESHOLD = 80
MAX_WIDTH = 800


def load_and_preprocess_image(file_path, max_width=MAX_WIDTH):
    """
    Load image from ANY file (even without extension),
    fix orientation, resize, convert to grayscale.
    """
    try:
        # Read raw bytes
        file_bytes = np.fromfile(file_path, dtype=np.uint8)

        # Decode image (format auto-detected)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Not a valid image")

        # Convert BGR -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Use PIL for EXIF orientation
        img = Image.fromarray(img)
        img = ImageOps.exif_transpose(img)

        # Resize while keeping aspect ratio
        if img.width > max_width:
            ratio = max_width / float(img.width)
            new_height = int(img.height * ratio)
            img = img.resize((max_width, new_height), Image.LANCZOS)

        # Convert back to OpenCV grayscale
        img = np.array(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        return gray

    except Exception as e:
        print(f"[ERROR] Failed to load {file_path.name}: {e}")
        return None



def is_image_blurred(file_path, threshold=BLUR_THRESHOLD, debug=False):
    """
    Returns:
        True  -> BLURRED
        False -> CLEAR
    """
    gray = load_and_preprocess_image(file_path)
    if gray is None:
        return True, 0.0  # treat invalid files as blurred

    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    if debug:
        print(f"{file_path.name} → Blur score: {laplacian_var:.2f}")

    return laplacian_var < threshold, laplacian_var

def process_folder():
    results = []

    for file in INPUT_DIR.iterdir():
        if not file.is_file():
            continue

        is_blur, score = is_image_blurred(file, debug=True)
        status = "BLURRED" if is_blur else "CLEAR"

        results.append((file.name, status, round(score, 2)))
        print(f"{file.name} → {status}")

    return results

def save_results(results):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("filename\tresult\tblur_score\n")
        for name, status, score in results:
            f.write(f"{name}\t{status}\t{score}\n")


if __name__ == "__main__":
    results = process_folder()
    save_results(results)

    print("\nProcessing complete.")
    print("Results saved to:", OUTPUT_FILE)