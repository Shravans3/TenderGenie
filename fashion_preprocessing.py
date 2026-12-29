from PIL import Image, ImageOps


IMAGE_SIZE = 28
MAX_CONTENT_SIZE = 24
FOREGROUND_THRESHOLD = 16


def _border_brightness(image: Image.Image) -> float:
    width, height = image.size
    pixels = image.load()
    border_values = [pixels[x, 0] for x in range(width)]
    border_values.extend(pixels[x, height - 1] for x in range(width))
    border_values.extend(pixels[0, y] for y in range(1, height - 1))
    border_values.extend(pixels[width - 1, y] for y in range(1, height - 1))
    return sum(border_values) / len(border_values)


def preprocess_image(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)

    foreground = image.convert("RGBA")
    white_background = Image.new("RGBA", foreground.size, (255, 255, 255, 255))
    white_background.alpha_composite(foreground)
    grayscale = white_background.convert("L")

    if _border_brightness(grayscale) > 127:
        grayscale = ImageOps.invert(grayscale)

    mask = grayscale.point(
        lambda value: 255 if value > FOREGROUND_THRESHOLD else 0
    )
    bounds = mask.getbbox()
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)

    if bounds is None:
        return canvas

    content = grayscale.crop(bounds)
    content.thumbnail(
        (MAX_CONTENT_SIZE, MAX_CONTENT_SIZE),
        Image.Resampling.LANCZOS,
    )
    position = (
        (IMAGE_SIZE - content.width) // 2,
        (IMAGE_SIZE - content.height) // 2,
    )
    canvas.paste(content, position)
    return canvas
