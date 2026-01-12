import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps

# ---------------- CONFIG ----------------
INPUT_DIR = Path("bck/idproof-front-back")   # folder with ID front/back images
OUTPUT_FILE = "id_quality_results.txt"

MAX_WIDTH = 1200
QUALITY_THRESHOLD = 70
# ---------------------------------------


def load_gray(path):
    try:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)

        if img.width > MAX_WIDTH:
            ratio = MAX_WIDTH / img.width
            img = img.resize((MAX_WIDTH, int(img.height * ratio)), Image.LANCZOS)

        img = np.array(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return gray
    except:
        return None


def compute_id_quality(gray):
    h, w = gray.shape
    area = h * w

    # ---------- Edge density (text sharpness) ----------
    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.sum() / (255 * area)

    if edge_density > 0.12:
        edge_score = 40
    elif edge_density > 0.08:
        edge_score = 30
    elif edge_density > 0.05:
        edge_score = 15
    else:
        edge_score = 0

    # ---------- Blur ----------
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()

    if blur > 150:
        blur_score = 30
    elif blur > 100:
        blur_score = 20
    elif blur > 60:
        blur_score = 10
    else:
        blur_score = 0

    # ---------- Brightness ----------
    brightness = np.mean(gray)

    if 70 <= brightness <= 180:
        exposure_score = 20
    elif 50 <= brightness < 70 or 180 < brightness <= 210:
        exposure_score = 10
    else:
        exposure_score = 0

    # ---------- Glare ----------
    white_ratio = (gray > 240).sum() / area

    if white_ratio < 0.05:
        glare_score = 10
    elif white_ratio < 0.10:
        glare_score = 5
    else:
        glare_score = 0

    total = edge_score + blur_score + exposure_score + glare_score

    return {
        "edge_density": round(edge_density, 3),
        "blur": round(blur, 1),
        "brightness": round(brightness, 1),
        "glare_ratio": round(white_ratio, 3),
        "score": total,
        "status": "CLEAR" if total >= QUALITY_THRESHOLD else "NOT_CLEAR"
    }


def process_folder():
    results = []

    for file in INPUT_DIR.iterdir():
        if not file.is_file():
            continue

        gray = load_gray(file)
        if gray is None:
            print(f"{file.name} → Not an image")
            continue

        r = compute_id_quality(gray)
        results.append((file.name, r))

        print(
            f"{file.name} → {r['status']} | "
            f"Score={r['score']} | "
            f"Edge={r['edge_density']} | "
            f"Blur={r['blur']} | "
            f"Brightness={r['brightness']} | "
            f"Glare={r['glare_ratio']}"
        )

    return results


def save_results(results):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("filename\tscore\tstatus\tedge_density\tblur\tbrightness\tglare\n")

        for name, r in results:
            f.write(
                f"{name}\t{r['score']}\t{r['status']}\t"
                f"{r['edge_density']}\t{r['blur']}\t"
                f"{r['brightness']}\t{r['glare_ratio']}\n"
            )


if __name__ == "__main__":
    print("🔍 Testing ID card quality...\n")
    results = process_folder()
    save_results(results)
    print("\n📄 Results saved to:", OUTPUT_FILE)
