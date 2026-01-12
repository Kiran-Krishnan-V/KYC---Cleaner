import cv2
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path

# -------- CONFIG --------
INPUT_DIR = Path("bck/profiles-notclear")
OUTPUT_FILE = "blur_results.txt"

BLUR_THRESHOLD = 80
MAX_WIDTH = 800

FACE_OVEREXPOSE_THRESHOLD = 200  # face mean brightness


# Load face detector
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def load_and_preprocess_image(file_path, max_width=MAX_WIDTH):
    """
    Load image from ANY file (even without extension),
    fix orientation, resize, convert to grayscale.
    """
    try:
        file_bytes = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Not a valid image")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = Image.fromarray(img)
        img = ImageOps.exif_transpose(img)

        if img.width > max_width:
            ratio = max_width / float(img.width)
            img = img.resize(
                (max_width, int(img.height * ratio)),
                Image.LANCZOS,
            )

        img = np.array(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        return gray

    except Exception as e:
        print(f"[ERROR] Failed to load {file_path.name}: {e}")
        return None


def is_image_blurred(file_path, threshold=BLUR_THRESHOLD, debug=False):
    gray = load_and_preprocess_image(file_path)
    if gray is None:
        return True, 0.0, None, None

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    is_blur = blur_score < threshold

    # ---- FACE DETECTION ----
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    face_visible = len(faces) > 0
    face_overexposed = None

    if face_visible:
        x, y, w, h = faces[0]  # largest / first face
        face_roi = gray[y : y + h, x : x + w]
        face_brightness = np.mean(face_roi)
        face_overexposed = face_brightness > FACE_OVEREXPOSE_THRESHOLD

        if debug:
            print(
                f"{file_path.name} → Face brightness: {face_brightness:.2f}"
            )

    if debug:
        print(
            f"{file_path.name} → Blur score: {blur_score:.2f}, "
            f"Face detected: {face_visible}, "
            f"Overexposed: {face_overexposed}"
        )

    return is_blur, blur_score, face_visible, face_overexposed


def process_folder():
    results = []

    for file in INPUT_DIR.iterdir():
        if not file.is_file():
            continue

        is_blur, blur_score, face_ok, overexposed = is_image_blurred(
            file, debug=True
        )

        blur_status = "BLURRED" if is_blur else "CLEAR"
        face_status = "YES" if face_ok else "NO"
        exposure_status = (
            "OVEREXPOSED" if overexposed else "OK"
            if overexposed is not None
            else "N/A"
        )

        print(
            f"{file.name} → {blur_status}, "
            f"Face: {face_status}, Exposure: {exposure_status}"
        )

        results.append(
            (
                file.name,
                blur_status,
                round(blur_score, 2),
                face_status,
                exposure_status,
            )
        )

    return results


def save_results(results):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(
            "filename\tblur_result\tblur_score\tface_detected\texposure_status\n"
        )
        for row in results:
            f.write("\t".join(map(str, row)) + "\n")


if __name__ == "__main__":
    results = process_folder()
    save_results(results)

    print("\nProcessing complete.")
    print("Results saved to:", OUTPUT_FILE)
