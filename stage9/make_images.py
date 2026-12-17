"""
Creates two sample IMAGES for lesson 3. The information in them exists ONLY in the images,
nowhere in the text knowledge base - like a scanned poster or a diagram in a manual.
Run: python stage9\\make_images.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "images"
OUT.mkdir(exist_ok=True)


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


# ---- 1. Wi-Fi poster (a table)
img = Image.new("RGB", (900, 420), "white")
d = ImageDraw.Draw(img)
d.text((30, 25), "ACME Office Wi-Fi Networks (2026)", fill="#1a3d7c", font=font(34))
rows = [("Floor", "Network", "For"),
        ("Ground", "ACME-Guest", "Visitors - password at reception"),
        ("1 - 2", "ACME-Corp", "Employees (laptop certificate)"),
        ("3", "ACME-Lab", "Developers and test devices"),
        ("4", "ACME-Corp", "Employees (laptop certificate)")]
y = 100
for i, (a, b, c) in enumerate(rows):
    if i == 0:
        d.rectangle([25, y - 8, 875, y + 40], fill="#dbe6f7")
    f = font(26 if i else 26)
    d.text((40, y), a, fill="black", font=f)
    d.text((200, y), b, fill="black", font=f)
    d.text((420, y), c, fill="black", font=f)
    d.line([25, y + 45, 875, y + 45], fill="#999999")
    y += 58
img.save(OUT / "wifi_poster.png")

# ---- 2. Printer status lights (a diagram)
img = Image.new("RGB", (900, 380), "white")
d = ImageDraw.Draw(img)
d.text((30, 25), "Printer status lights", fill="#1a3d7c", font=font(34))
lights = [("#2e9e44", "steady", "Ready"),
          ("#2e9e44", "blinking", "Printing / warming up"),
          ("#f08c00", "blinking", "Paper jam - see the code on the display"),
          ("#d62828", "steady", "Toner empty - call facilities"),
          ("#d62828", "blinking", "Hardware fault - log a ticket")]
y = 95
for color, mode, meaning in lights:
    d.ellipse([40, y, 80, y + 40], fill=color if mode == "steady" else "white", outline=color, width=6)
    d.text((100, y + 6), mode, fill="#444444", font=font(24))
    d.text((240, y + 6), meaning, fill="black", font=font(24))
    y += 55
img.save(OUT / "printer_lights.png")

print(f"Saved 2 images to {OUT}")
