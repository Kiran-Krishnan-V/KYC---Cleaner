import cv2
import numpy as np
from pathlib import Path
import pytesseract

# If VSCode still can't find tesseract, uncomment:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------- CONFIG ----------------
INPUT_DIR = Path("bck/idproof-front-back")
OUTPUT_FILE = "id_ocr_blur_results.txt"

MAX_WIDTH = 1600

BLUR_THRESHOLD = 80
MIN_OCR_CONF = 55
MIN_TEXT_CHARS = 50

OCR_CONFIG = "--oem 3 --psm 6"
# ---------------------------------------


def load_gray_from_any_file(path):
    try:
        file_bytes = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return None

        if img.shape[1] > MAX_WIDTH:
            ratio = MAX_WIDTH / img.shape[1]
            img = cv2.resize(img, (MAX_WIDTH, int(img.shape[0] * ratio)))

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

        return gray
    except:
        return None


def blur_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def rotate(gray, angle):
    if angle == 90:
        return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(gray, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return gray


def ocr_metrics(gray):
    data = pytesseract.image_to_data(
        gray,
        config=OCR_CONFIG,
        output_type=pytesseract.Output.DICT
    )

    confidences = []
    text_chars = 0

    for txt, conf in zip(data["text"], data["conf"]):
        if conf != "-1" and txt.strip() != "":
            c = float(conf)
            if c > 0:
                confidences.append(c)
                text_chars += len(txt.strip())

    if not confidences:
        return 0, 0

    avg_conf = sum(confidences) / len(confidences)
    return avg_conf, text_chars


def analyze_id(path):
    gray = load_gray_from_any_file(path)
    if gray is None:
        return 0, 0, 0, "NOT_CLEAR (INVALID_FILE)"

    blur = blur_score(gray)
    if blur < BLUR_THRESHOLD:
        return round(blur,1), 0, 0, "NOT_CLEAR (BLUR)"

    # Try multiple rotations
    best_conf = 0
    best_chars = 0

    for angle in [0, 90, 180, 270]:
        rotated = rotate(gray, angle)
        conf, chars = ocr_metrics(rotated)

        if conf > best_conf:
            best_conf = conf
            best_chars = chars

    if best_conf >= MIN_OCR_CONF and best_chars >= MIN_TEXT_CHARS:
        status = "CLEAR"
    else:
        status = "NOT_CLEAR"

    return round(blur,1), round(best_conf,2), best_chars, status


def main():
    print("\n🔍 ID Card Quality (OCR + Blur + Rotation)\n")

    results = []

    for file in INPUT_DIR.iterdir():
        if not file.is_file():
            continue

        blur, conf, chars, status = analyze_id(file)
        results.append((file.name, blur, conf, chars, status))

        print(
            f"{file.name} → {status} | "
            f"Blur={blur} | OCR={conf}% | chars={chars}"
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("filename\tblur\tocr_confidence\ttext_chars\tstatus\n")
        for r in results:
            f.write("\t".join(map(str, r)) + "\n")

    print("\n📄 Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
