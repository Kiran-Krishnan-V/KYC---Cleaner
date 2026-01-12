import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
import pytesseract
import mysql.connector

# ============ DB CONFIG ============
DB = {
    "host": "localhost",
    "user": "root",
    "password": "kiran",
    "database": "avms"
}

BATCH_SIZE = 100

# ============ FILE PATHS ============
BASE = Path(r"C:\Users\91918\AVMS\src\main\webapp\resources")
PROFILE_DIR = BASE / "profiles"
ID_FRONT_DIR = BASE / "idproof-front"
ID_BACK_DIR = BASE / "idproof-back"

# ============ PROFILE CONFIG ============
MAX_PROFILE_WIDTH = 800
FACE_BRIGHT_MIN = 50
FACE_BRIGHT_MAX = 200

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ============ ID CONFIG ============
MAX_ID_WIDTH = 1600
BLUR_THRESHOLD = 80
MIN_OCR_CONF = 55
MIN_TEXT_CHARS = 50
OCR_CONFIG = "--oem 3 --psm 6"


# ============ UTIL ============

def find_image(folder, user_id):
    p = folder / str(user_id)
    if p.exists() and p.is_file():
        return p
    return None



def lap(img):
    return cv2.Laplacian(img, cv2.CV_64F).var()


# ================= PROFILE =================

def load_profile_gray(path):
    try:
        file_bytes = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = ImageOps.exif_transpose(img)

        if img.width > MAX_PROFILE_WIDTH:
            r = MAX_PROFILE_WIDTH / img.width
            img = img.resize((MAX_PROFILE_WIDTH, int(img.height * r)), Image.LANCZOS)

        img = np.array(img)
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    except:
        return None


def is_profile_clear(path):
    gray = load_profile_gray(path)
    if gray is None:
        return False

    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return False

    x, y, w, h = faces[0]
    face = gray[y:y+h, x:x+w]

    if lap(face) < 100:
        return False

    bright = np.mean(face)
    if bright < FACE_BRIGHT_MIN or bright > FACE_BRIGHT_MAX:
        return False

    return True


# ================= ID =================

def load_id_gray(path):
    try:
        file_bytes = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return None

        if img.shape[1] > MAX_ID_WIDTH:
            r = MAX_ID_WIDTH / img.shape[1]
            img = cv2.resize(img, (MAX_ID_WIDTH, int(img.shape[0] * r)))

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    except:
        return None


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

    confs, chars = [], 0
    for t, c in zip(data["text"], data["conf"]):
        if c != "-1" and t.strip():
            v = float(c)
            if v > 0:
                confs.append(v)
                chars += len(t.strip())

    if not confs:
        return 0, 0

    return sum(confs) / len(confs), chars


def is_id_clear(path):
    gray = load_id_gray(path)
    if gray is None:
        return False

    if lap(gray) < BLUR_THRESHOLD:
        return False

    best_conf, best_chars = 0, 0
    for a in [0, 90, 180, 270]:
        r = rotate(gray, a)
        c, ch = ocr_metrics(r)
        if c > best_conf:
            best_conf, best_chars = c, ch

    return best_conf >= MIN_OCR_CONF and best_chars >= MIN_TEXT_CHARS


# ================= MAIN =================
def main():
    db = mysql.connector.connect(**DB)
    cur = db.cursor()

    cur.execute("""
        SELECT guest_id FROM miscellaneous
        WHERE images_checked = 0
        LIMIT %s
    """, (BATCH_SIZE,))

    users = cur.fetchall()
    changed_users = 0

    print("Processing", len(users), "users")

    for (uid,) in users:
        print("\nUser", uid)

        p = find_image(PROFILE_DIR, uid)
        f = find_image(ID_FRONT_DIR, uid)
        b = find_image(ID_BACK_DIR, uid)

        if not p:
            print("  ℹ No profile image uploaded")
        if not f:
            print("  ℹ No ID front uploaded")
        if not b:
            print("  ℹ No ID back uploaded")

        if p:
            profile_issue = 0 if is_profile_clear(p) else 1
        else:
            profile_issue = None

        if f:
            id_front_issue = 0 if is_id_clear(f) else 1
        else:
            id_front_issue = None

        if b:
            id_back_issue = 0 if is_id_clear(b) else 1
        else:
            id_back_issue = None

        # Fetch old values
        cur.execute("""
            SELECT profile_issue, id_front_issue, id_back_issue
            FROM miscellaneous
            WHERE guest_id = %s
        """, (uid,))

        old = cur.fetchone()
        old_profile, old_front, old_back = old if old else (None, None, None)

        changed = (
            old_profile != profile_issue or
            old_front != id_front_issue or
            old_back != id_back_issue
        )

        # Update row
        cur.execute("""
            UPDATE miscellaneous
            SET
                images_checked = 1,
                profile_issue = %s,
                id_front_issue = %s,
                id_back_issue = %s
            WHERE guest_id = %s
        """, (profile_issue, id_front_issue, id_back_issue, uid))

        if changed:
            changed_users += 1

        print(" profile_issue:", profile_issue,
              " front_issue:", id_front_issue,
              " back_issue:", id_back_issue)

    db.commit()
    cur.close()
    db.close()

    print("\nTotal users with image status changed:", changed_users)
    print("Done")



if __name__ == "__main__":
    main()
