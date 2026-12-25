"""Character plans and full-canvas RGBA cuts shared by ASE Manga Studio and ASE Puppet."""

from PIL import Image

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


def separate(items, *, empty=None):
    """Yield metadata and images front first. Studio reports empty model slots."""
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
