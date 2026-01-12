import cv2
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path

INPUT_DIR = Path("bck/profiles-notclear")
OUTPUT_FILE = "profile_quality_results.txt"

MAX_WIDTH = 800

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def load_gray_image(file_path):
    try:
        file_bytes = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return None, None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = ImageOps.exif_transpose(img)

        if img.width > MAX_WIDTH:
            ratio = MAX_WIDTH / img.width
            img = img.resize(
                (MAX_WIDTH, int(img.height * ratio)),
                Image.LANCZOS,
            )

        img = np.array(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return gray, img.shape

    except Exception:
        return None, None


def laplacian_score(img):
    return cv2.Laplacian(img, cv2.CV_64F).var()


def compute_profile_score(file_path):
    gray, shape = load_gray_image(file_path)
    if gray is None:
        return 0, "INVALID"

    h, w = gray.shape
    img_area = h * w

    total_score = 0

    # ---- Global Blur ----
    global_blur = laplacian_score(gray)
    if global_blur >= 120:
        total_score += 15
    elif global_blur >= 80:
        total_score += 10
    elif global_blur >= 40:
        total_score += 5

    # ---- Face Detection ----
    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return total_score, "NO_FACE"

    total_score += 35
    x, y, fw, fh = faces[0]
    face_roi = gray[y:y+fh, x:x+fw]

    # ---- Face Clarity ----
    face_blur = laplacian_score(face_roi)
    if face_blur >= 100:
        total_score += 30
    elif face_blur >= 60:
        total_score += 20
    elif face_blur >= 30:
        total_score += 10

    # ---- Face Exposure ----
    face_brightness = np.mean(face_roi)
    if 70 <= face_brightness <= 180:
        total_score += 10
    elif 50 <= face_brightness < 70 or 180 < face_brightness <= 210:
        total_score += 5

    # ---- Face Size ----
    face_area_ratio = (fw * fh) / img_area * 100
    if 10 <= face_area_ratio <= 40:
        total_score += 10
    elif face_area_ratio >= 5:
        total_score += 5

    status = "CLEAR" if total_score >= 70 else "NOT_CLEAR"
    return total_score, status


def process_folder():
    results = []

    for file in INPUT_DIR.iterdir():
        if not file.is_file():
            continue

        score, status = compute_profile_score(file)
        results.append((file.name, score, status))
        print(f"{file.name} → Score: {score}, Status: {status}")

    return results


def save_results(results):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("filename\ttotal_score\tstatus\n")
        for r in results:
            f.write("\t".join(map(str, r)) + "\n")


if __name__ == "__main__":
    results = process_folder()
    save_results(results)
    print("\nResults saved to:", OUTPUT_FILE)
