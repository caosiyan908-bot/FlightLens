"""Make a bounded browser preview. Preserve one-scan baseline JPEG samples when safe."""

from PIL import Image
import io, base64, re
from core import digest
from review import prepare_photo

# A simple baseline scan has only stuffed bytes and restart markers before EOI.
MARKER = re.compile(rb"\xff[^\x00\xd0-\xd7]")


def strip_baseline(buf):
    if not buf.startswith(b"\xff\xd8"):
        return None
    parts = [buf[:2]]
    i = 2
    frame = False
    while i + 4 <= len(buf):
        if buf[i] != 255:
            return None
        code = buf[i + 1]
        size = int.from_bytes(buf[i + 2 : i + 4], "big")
        end = i + 2 + size
        if size < 2 or end > len(buf):
            return None
        if code == 0xDA:
            # Unsupported scan layouts take the normal decode/re-encode path.
            if not frame or size != 12:
                return None
            m = MARKER.search(buf, end)
            if not m or m.group()[1] != 0xD9:
                return None
            parts.append(buf[i : m.end()])
            return b"".join(parts)
        elif code in (0xC0, 0xC4, 0xDB, 0xDD):
            if code == 0xC0:
                if frame or size != 17 or buf[i + 9] != 3:
                    return None
                frame = True
            parts.append(buf[i:end])
        elif 0xE0 <= code <= 0xEF or code == 0xFE:
            # Do not preserve APPn data (EXIF, GPS, thumbnails) or comments.
            if code in (0xE2, 0xEE):
                return None
        else:
            return None
        i = end
    return None


def preview(path, wh):
    if (
        path.suffix.lower() in (".jpg", ".jpeg")
        and max(wh) <= 2400
        and path.stat().st_size <= 2500000
    ):
        raw = path.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            if list(im.size) != wh:
                raise ValueError("Changed dimensions")
            if im.mode == "RGB" and im.format == "JPEG":
                payload = strip_baseline(raw)
                if payload:
                    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")
    return prepare_photo(path, wh)


def packet_for(row, rank, path, boxes):
    return dict(
        rank=rank,
        name=path.name,
        sha=digest(path),
        risk=round(row["risk"], 2),
        wh=row["wh"],
        weak=sum(x[4] < 0.25 for x in row["views"][0]),
        boxes=boxes,
        thumbnail=preview(path, row["wh"]),
    )
