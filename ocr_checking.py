import cv2
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

img = cv2.imread("images.jpg")   # put your Best Summer Ever image here
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

config = "--oem 3 --psm 6"

text = pytesseract.image_to_string(gray, config=config)
data = pytesseract.image_to_data(gray, config=config)

print("TEXT:")
print(text)

print("\nRAW DATA:")
print(data)
