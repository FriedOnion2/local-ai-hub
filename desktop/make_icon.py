from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).parent / "localai.ico"
size = 256
img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)

# Rounded dark gradient background
for y in range(size):
    t = y / (size - 1)
    r = int(18 + 30 * t)
    g = int(24 + 18 * t)
    b = int(46 + 44 * t)
    draw.line([(0, y), (size, y)], fill=(r, g, b, 255))

# Mask rounded square
mask = Image.new("L", (size, size), 0)
mdraw = ImageDraw.Draw(mask)
mdraw.rounded_rectangle([(8, 8), (size - 9, size - 9)], radius=52, fill=255)
img.putalpha(mask)

# Glowing cyan-purple border ring
draw = ImageDraw.Draw(img)
draw.rounded_rectangle([(12, 12), (size - 13, size - 13)], radius=48, outline=(139, 92, 246, 255), width=8)
draw.rounded_rectangle([(20, 20), (size - 21, size - 21)], radius=42, outline=(34, 211, 238, 220), width=4)

# Center "AI" bold letters
try:
    font = ImageFont.truetype("segoeuib.ttf", 112)
except Exception:
    font = ImageFont.load_default()

bbox = draw.textbbox((0, 0), "AI", font=font)
tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
tx = (size - tw) // 2 - bbox[0]
ty = (size - th) // 2 - bbox[1] - 4
draw.text((tx + 3, ty + 3), "AI", font=font, fill=(10, 14, 28, 190))
draw.text((tx, ty), "AI", font=font, fill=(232, 245, 255, 255))

img.save(str(out), format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
print(f"Icon saved to {out}")
