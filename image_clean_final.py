from multiprocessing.util import debug
import cv2
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path

# ================= CONFIG =================
INPUT_DIR = Path("bck/profiles-mixed")
OUTPUT_FILE = "profile_quality_results.txt"

MAX_WIDTH = 800

FINAL_THRESHOLD = 70

# Gating thresholds
MIN_FACE_BLUR = 40
FACE_BRIGHT_MIN = 50
FACE_BRIGHT_MAX = 200

# Face detector
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================================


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
                (MAX_WIDTH, int(img.height * ratio)), Image.LANCZOS
            )

        img = np.array(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return gray, img.shape

    except Exception as e:
        print(f"[ERROR] {file_path.name}: {e}")
        return None, None


def laplacian_score(img):
    return cv2.Laplacian(img, cv2.CV_64F).var()


def compute_profile_score(file_path, debug=True):
    gray, shape = load_gray_image(file_path)
    if gray is None:
        return 0, "INVALID"

    h, w = gray.shape
    img_area = h * w
    total_score = 0
    caps = []

    if debug:
        print(f"\n📸 Processing: {file_path.name}")

    # ---------- GLOBAL BLUR ----------
    global_blur = laplacian_score(gray)
    if global_blur >= 120:
        total_score += 10
    elif global_blur >= 80:
        total_score += 5

    if debug:
        print(f"  Global blur score: {global_blur:.2f}")

    # ---------- FACE DETECTION ----------
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    if len(faces) == 0:
        if debug:
            print("  ❌ No face detected → HARD FAIL")
        return 30, "NOT_CLEAR"

    total_score += 30
    x, y, fw, fh = faces[0]
    face_roi = gray[y:y + fh, x:x + fw]

    if debug:
        print("  ✅ Face detected")

    # ---------- FACE CLARITY (GATE) ----------
    # ---------- FACE CLARITY (HARD GATE) ----------
    face_blur = laplacian_score(face_roi)
    if debug:
        print(f"  Face blur score: {face_blur:.2f}")

    if face_blur < 100:
        if debug:
            print("  ❌ Face too blurry → HARD FAIL")
        return 0, "NOT_CLEAR"
    else:
        total_score += 30


    # ---------- FACE EXPOSURE (GATE) ----------
    face_brightness = np.mean(face_roi)
    if debug:
        print(f"  Face brightness: {face_brightness:.2f}")

    if face_brightness < FACE_BRIGHT_MIN or face_brightness > FACE_BRIGHT_MAX:
        if debug:
            print("  ❌ Face over/under exposed → SCORE CAPPED at 40")
        caps.append(40)
    else:
        if 70 <= face_brightness <= 170:
            total_score += 20
        else:
            total_score += 10

    # ---------- FACE SIZE ------
    face_ratio = (fw * fh) / img_area * 100
    if debug:
        print(f"  Face size: {face_ratio:.2f}% of image")

    if 10 <= face_ratio <= 40:
        total_score += 10
    elif face_ratio >= 5:
        total_score += 5

    # ---------- APPLY CAPS ----------
    if caps:
        cap_value = min(caps)
        if debug:
            print(f"  ⚠ Applying score cap: {cap_value}")
        total_score = min(total_score, cap_value)

    status = "CLEAR" if total_score >= FINAL_THRESHOLD else "NOT_CLEAR"

    if debug:
        print(f"  🎯 FINAL SCORE: {total_score} → {status}")

    return total_score, status


def process_folder():
    results = []

    for file in INPUT_DIR.iterdir():
        if not file.is_file():
            continue

        score, status = compute_profile_score(file, debug=True)
        results.append((file.name, score, status))

    return results


def save_results(results):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("filename\ttotal_score\tstatus\n")
        for row in results:
            f.write("\t".join(map(str, row)) + "\n")


if __name__ == "__main__":
    results = process_folder()
    save_results(results)

    print("\n✅ Processing complete")
    print("📄 Results saved to:", OUTPUT_FILE)
