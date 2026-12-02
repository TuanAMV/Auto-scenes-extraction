"""A small original panel for the Studio example button."""
from PIL import Image, ImageDraw


def example_panel():
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((16, 16, 495, 495), outline="black", width=6)
    draw.polygon([(52, 489), (144, 277), (245, 215), (350, 298), (424, 489)], fill="#636363")
    draw.ellipse((160, 100, 330, 290), fill="#eeeeee", outline="black", width=4)
    draw.pieslice((151, 82, 340, 237), 175, 350, fill="#303030")
    for x in (210, 276):
        draw.ellipse((x, 193, x + 9, 207), fill="black")
    draw.arc((222, 218, 274, 256), 20, 154, fill="black", width=3)
    draw.ellipse((323, 43, 466, 154), fill="white", outline="black", width=3)
    draw.text((381, 87), "...", fill="black")
    return image
