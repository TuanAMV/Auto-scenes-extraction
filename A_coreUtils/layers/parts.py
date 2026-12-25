"""Character plans and full-canvas RGBA cuts shared by ASE Manga Studio and ASE Puppet."""

from PIL import Image, ImageChops, ImageDraw, ImageFilter

PAIRED = {
    "hair",
    "ribbons",
    "lock",
    "brows",
    "iris",
    "white",
    "lashes",
    "eyes",
    "ear",
    "arm",
    "elbow",
    "hand",
    "leg",
    "knee",
    "foot",
}
ROLES = PAIRED | {
    "part",
    "fringe",
    "ahoge",
    "tie",
    "mouth",
    "face",
    "nose",
    "body",
    "cheek",
    "skirt",
    "background",
}


def role_plan(lines):
    rows = [line.partition("|") for line in lines]
    if not any(sep and key.strip() in ROLES for key, sep, _ in rows):
        return []
    result = []
    for i, (key, sep, text) in enumerate(rows, 1):
        if not sep or key.strip() not in ROLES or not text.strip():
            raise ValueError(f"第 {i} 层请填写有效的「角色代码 | 描述」。")
        result.append((key.strip(), text.strip()))
    return result


def box_for(image):
    rect = image.getchannel("A").point(lambda a: 255 if a > 64 else 0).getbbox()
    if not rect:
        raise ValueError("图层没有有效透明主体，请检查明细或重新拆分")
    x, y, r, b = rect
    return [x, y, r - x, b - y]


def split_halves(image, center):
    """A pair must have solid pixels on both sides and a gap at the face axis."""
    w, h = image.size
    x = int(center)
    alpha = image.getchannel("A")
    if not 0 < x < w or alpha.crop((x - 1, 0, x + 1, h)).getextrema()[1] > 64:
        return None
    halves = []
    for rect in [(0, 0, x, h), (x, 0, w, h)]:
        tile = image.crop(rect)
        if tile.getchannel("A").getextrema()[1] <= 64:
            return None
        # Keep soft edges and all low-alpha pixels, even at the separator.
        part = Image.new("RGBA", image.size)
        part.paste(tile, rect[:2])
        halves.append(part)
    return halves


def split_ahoge(image):
    """Separate a detached falling bang from a hooked crown curl, never cut a stem."""
    alpha = image.getchannel("A").point(lambda a: 255 if a > 64 else 0)
    bounds = alpha.getbbox()
    if not bounds:
        return None
    mask = alpha.crop(bounds)
    w, h = mask.size
    if min(w, h) < 12 or w * h > 1024**2 or w > h:
        return None
    # The returning hook can extend below the bang's root, so a horizontal
    # cut or a split at an empty row would also cut off the tip of the hook.
    for y, label in ((0, 1), (h - 1, 2)):
        x = mask.crop((0, y, w, y + 1)).getbbox()[0]
        if mask.getpixel((x, y)) != 255:
            return None
        ImageDraw.floodfill(mask, (x, y), label)
    counts = mask.histogram()
    total = counts[1] + counts[2]
    if min(counts[1:3]) < max(16, total * 0.12) or counts[255] > total * 0.02:
        return None
    upper = mask.point(lambda p: 255 if p == 1 else 0)
    lower = mask.point(lambda p: 255 if p == 2 else 0)
    left, _, right, bottom = upper.getbbox()
    x, top, end, _ = lower.getbbox()
    if not (
        0.18 * h < bottom < 0.75 * h
        and abs(top - bottom) <= 0.18 * h
        and right - left >= 0.6 * bottom
        and end - x < h - top
        and max(left, x) < min(right, end)
    ):
        return None
    # Require two separated arms of an arch, not two stacked tufts.
    y = bottom // 2
    row = upper.crop((left, y, right, y + 1)).tobytes()
    if bytes(max(2, len(row) // 6)) not in row.strip(b"\0"):
        return None
    # Keep anti-aliased pixels with their own strand. Complementary masks
    # preserve every RGBA pixel exactly, including the faint outer fringe.
    seam = (top + bottom) // 2
    cut = Image.new("L", image.size)
    cut.paste(255, (0, 0, image.width, bounds[1] + seam))
    local = cut.crop(bounds)
    grow = ImageFilter.MaxFilter(5)
    local = ImageChops.lighter(local, upper.filter(grow))
    local = ImageChops.subtract(local, lower.filter(grow))
    cut.paste(ImageChops.lighter(local, upper), bounds)
    blank = Image.new("RGBA", image.size)
    return Image.composite(image, blank, cut), Image.composite(blank, image, cut)


def split_crown(parts):
    """Also accepts plates from older parts ZIPs. Keep existing IDs stable."""
    used = {layer["id"] for layer, _ in parts}
    for layer, image in parts:
        if layer["role"] == "ahoge" and len(used) < 96:
            key = "fringe" + layer["id"][5:]
            split = split_ahoge(image) if key not in used else None
            if split:
                upper, lower = split
                used.add(key)
                yield {**layer, "box": box_for(upper)}, upper
                yield {
                    "id": key,
                    "file": key + ".png",
                    "side": "",
                    "role": "fringe",
                    "box": box_for(lower),
                }, lower
                continue
        yield layer, image


def separate(items, *, empty=None):
    """Yield metadata and images front first. Studio reports empty model slots."""
    yield from split_crown(list(_plates(items, empty)))


def _plates(items, empty):
    size = items[0][1].size
    center = size[0] / 2
    for role, image in items:
        if image.size != size:
            raise ValueError("请使用相同画布尺寸的 RGBA 素材")
        if role not in ROLES:
            raise ValueError(f"未知部件角色：{role}")
        if role == "face" and image.getchannel("A").getextrema()[1] > 64:
            x, _, width, _ = box_for(image)
            center = x + width / 2
    for i, (role, image) in enumerate(items, 1):
        halves = split_halves(image, center) if role in PAIRED else None
        for side, part in zip(("L", "R") if halves else ("",), halves or [image]):
            key = f"{role}{i:02}{side}"
            try:
                box = box_for(part)
            except ValueError as exc:
                if empty is None:
                    raise ValueError(f"{key}: {exc}") from exc
                empty.append(key)
                continue
            yield (
                {
                    "id": key,
                    "file": key + ".png",
                    "side": side,
                    "role": role,
                    "box": box,
                },
                part,
            )
