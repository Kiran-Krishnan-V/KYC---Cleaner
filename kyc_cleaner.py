import cv2
import numpy as np
import mysql.connector
from pathlib import Path
from PIL import Image, ImageOps

# ---------------- CONFIG ----------------
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "kiran",
    "database": "people_db"
}

BASE_PATH = Path("C:\Users\91918\AVMS\src\main\webapp\resources")

PROFILE_DIR = BASE_PATH / "profiles"
ID_FRONT_DIR = BASE_PATH / "idproof-front"
ID_BACK_DIR = BASE_PATH / "idproof-back"

BATCH_SIZE = 100

BLUR_THRESHOLD_PROFILE = 80
BLUR_THRESHOLD_ID = 120

MAX_WIDTH = 800
# ---------------------------------------

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------------------------------

def find_image(folder, user_id):
    for ext in ["jpg", "jpeg", "png"]:
        path = folder / f"{user_id}.{ext}"
        if path.exists():
            return path
    return None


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


def blur_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


# ---------------- PROFILE CHECK ----------------
def is_profile_clear(path):
    gray = load_gray(path)
    if gray is None:
        return False

    # Face check
    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
    if len(faces) == 0:
        return False

    x, y, w, h = faces[0]
    face = gray[y:y+h, x:x+w]

    # Face blur
    if blur_score(face) < BLUR_THRESHOLD_PROFILE:
        return False

    # Face brightness
    brightness = np.mean(face)
    if brightness < 50 or brightness > 200:
        return False

    return True


# ---------------- ID CHECK ----------------
def is_id_clear(path):
    gray = load_gray(path)
    if gray is None:
        return False

    if blur_score(gray) < BLUR_THRESHOLD_ID:
        return False

    brightness = np.mean(gray)
    if brightness < 40 or brightness > 210:
        return False

    return True


# ---------------- MAIN WORKER ----------------
def main():
    db = mysql.connector.connect(**DB_CONFIG)
    cur = db.cursor()

    cur.execute("""
        SELECT id FROM people_details
        WHERE profile_checked = 0
        LIMIT %s
    """, (BATCH_SIZE,))

    users = cur.fetchall()

    print(f"Processing {len(users)} users")

    for (user_id,) in users:
        print(f"\nUser {user_id}")

        profile = find_image(PROFILE_DIR, user_id)
        id_front = find_image(ID_FRONT_DIR, user_id)
        id_back = find_image(ID_BACK_DIR, user_id)

        profile_clear = is_profile_clear(profile) if profile else False
        id_front_clear = is_id_clear(id_front) if id_front else False
        id_back_clear = is_id_clear(id_back) if id_back else False

        print("Profile:", profile_clear)
        print("ID Front:", id_front_clear)
        print("ID Back:", id_back_clear)

        cur.execute("""
            UPDATE people_details
            SET
                profile_clear = %s,
                id_front_clear = %s,
                id_back_clear = %s,
                profile_checked = 1
            WHERE id = %s
        """, (profile_clear, id_front_clear, id_back_clear, user_id))

    db.commit()
    cur.close()
    db.close()

    print("\nDone.")


if __name__ == "__main__":
    main()
