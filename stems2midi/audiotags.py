"""Artist / title / album / year and the embedded cover from an audio file's
own tags (ID3 in MP3s, Vorbis comments in FLAC/OGG, iTunes atoms in M4A).

* MP3: ID3v2.2–2.4 (TPE1/TIT2/TALB/TYER/TDRC/APIC) read here, ID3v1 as
  a fallback — no extra package needed.
* FLAC / OGG / WAV: through soundfile (libsndfile's metadata).
* M4A and anything else: mutagen, when it is installed.

``tag_meta`` merges the tags with what the file name says (``rsexport.guess_meta``):
"Artist - Title.mp3" keeps its artist and title; a name without an artist
("Meu_Deus.mp3", "Plutonio_Meu_Deus_Visualizer.mp3" from a video download)
takes the artist and title from the tags. Album and year come from the tags
when the name has none.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

FIELDS = ("artist", "title", "album", "year")

_ID3_FRAMES = {"TPE1": "artist", "TIT2": "title", "TALB": "album", "TYER": "year", "TDRC": "year",
               "TP1": "artist", "TT2": "title", "TAL": "album", "TYE": "year"}


def _text(data: bytes) -> str:
    """An ID3 text frame's value (encoding byte first)."""
    if not data:
        return ""
    enc, body = data[0], data[1:]
    try:
        if enc == 0:
            s = body.decode("latin-1")
        elif enc == 1:
            s = body.decode("utf-16")
        elif enc == 2:
            s = body.decode("utf-16-be")
        else:
            s = body.decode("utf-8")
    except UnicodeDecodeError:
        s = body.decode("latin-1", "replace")
    return s.replace("\x00", "/").strip("/ ").strip()


def _unsync(b: bytes) -> bytes:
    return b.replace(b"\xff\x00", b"\xff")


def _picture(data: bytes, v22: bool) -> tuple[bytes, str] | None:
    """(image bytes, "jpg"/"png") from an APIC / PIC frame."""
    try:
        enc = data[0]
        if v22:
            fmt = data[1:4].decode("latin-1", "replace").lower()
            i = 4
        else:
            end = data.index(b"\x00", 1)
            fmt = data[1:end].decode("latin-1", "replace").lower()
            i = end + 1
        i += 1                                           # picture type
        if enc in (1, 2):                                # UTF-16 description, 2-byte terminator
            while i + 1 < len(data) and data[i:i + 2] != b"\x00\x00":
                i += 2
            i += 2
        else:
            i = data.index(b"\x00", i) + 1
        img = data[i:]
    except (ValueError, IndexError):
        return None
    if img[:3] == b"\xff\xd8\xff":
        return img, "jpg"
    if img[:8] == b"\x89PNG\r\n\x1a\n":
        return img, "png"
    if "png" in fmt:
        return img, "png"
    return (img, "jpg") if img else None


def read_id3(path: str | Path) -> dict:
    """{"artist", "title", "album", "year", "cover": (bytes, ext)} from an MP3 (what it has)."""
    out: dict = {}
    try:
        with open(path, "rb") as f:
            head = f.read(10)
            if len(head) == 10 and head[:3] == b"ID3":
                major, flags = head[3], head[5]
                size = (head[6] << 21) | (head[7] << 14) | (head[8] << 7) | head[9]
                tag = f.read(size)
                if flags & 0x80 and major < 4:
                    tag = _unsync(tag)
                pos = 0
                if flags & 0x40 and major >= 3:                     # extended header
                    ext = struct.unpack(">I", tag[:4])[0]
                    pos = (((tag[0] << 21) | (tag[1] << 14) | (tag[2] << 7) | tag[3]) if major == 4 else ext + 4)
                v22 = major == 2
                hl = 6 if v22 else 10
                while pos + hl <= len(tag):
                    fid = tag[pos:pos + (3 if v22 else 4)]
                    if not fid.strip(b"\x00") or not re.fullmatch(rb"[A-Z0-9]{3,4}", fid):
                        break
                    if v22:
                        fsize = int.from_bytes(tag[pos + 3:pos + 6], "big")
                    elif major == 4:
                        b = tag[pos + 4:pos + 8]
                        fsize = (b[0] << 21) | (b[1] << 14) | (b[2] << 7) | b[3]
                    else:
                        fsize = struct.unpack(">I", tag[pos + 4:pos + 8])[0]
                    fflags = 0 if v22 else tag[pos + 9]
                    data = tag[pos + hl:pos + hl + fsize]
                    if major == 4 and fflags & 0x02:
                        data = _unsync(data)
                    if major == 4 and fflags & 0x01:            # data length indicator
                        data = data[4:]
                    key = fid.decode("latin-1")
                    if key in _ID3_FRAMES and not out.get(_ID3_FRAMES[key]):
                        out[_ID3_FRAMES[key]] = _text(data)
                    elif key in ("APIC", "PIC") and "cover" not in out:
                        pic = _picture(data, v22)
                        if pic:
                            out["cover"] = pic
                    pos += hl + fsize
            if not any(out.get(k) for k in FIELDS):           # ID3v1 at the end of the file
                f.seek(0, 2)
                if f.tell() >= 128:
                    f.seek(-128, 2)
                    v1 = f.read(128)
                    if v1[:3] == b"TAG":
                        def s(b):
                            return b.split(b"\x00")[0].decode("latin-1").strip()
                        out.update({k: v for k, v in (("title", s(v1[3:33])), ("artist", s(v1[33:63])),
                                                      ("album", s(v1[63:93])), ("year", s(v1[93:97]))) if v})
    except OSError:
        return {}
    if out.get("year"):
        m = re.search(r"\d{4}", out["year"])
        out["year"] = m.group(0) if m else ""
    return {k: v for k, v in out.items() if v}


def _read_soundfile(path: Path) -> dict:
    try:
        import soundfile as sf
        with sf.SoundFile(str(path)) as f:
            md = f.copy_metadata()
    except Exception:  # noqa: BLE001
        return {}
    out = {k: str(md.get(k) or "").strip() for k in ("artist", "title", "album")}
    m = re.search(r"\d{4}", str(md.get("date") or ""))
    out["year"] = m.group(0) if m else ""
    return {k: v for k, v in out.items() if v}


def _read_mutagen(path: Path) -> dict:
    try:
        import mutagen
        f = mutagen.File(str(path), easy=True)
    except Exception:  # noqa: BLE001
        return {}
    if not f or not f.tags:
        return {}
    out = {}
    for k, keys in (("artist", ("artist",)), ("title", ("title",)), ("album", ("album",)), ("year", ("date", "year"))):
        for kk in keys:
            v = f.tags.get(kk)
            if v:
                out[k] = str(v[0]).strip()
                break
    if out.get("year"):
        m = re.search(r"\d{4}", out["year"])
        out["year"] = m.group(0) if m else ""
    return {k: v for k, v in out.items() if v}


def read_tags(path: str | Path) -> dict:
    """The tags of an audio file ({} when it has none or can't be read)."""
    p = Path(path)
    if not p.is_file():
        return {}
    ext = p.suffix.lower()
    out = read_id3(p) if ext == ".mp3" else {}
    out.pop("cover", None)
    if not any(out.get(k) for k in FIELDS) and ext in (".flac", ".ogg", ".oga", ".wav", ".aiff", ".aif"):
        out.update(_read_soundfile(p))
    if not any(out.get(k) for k in FIELDS):
        out.update(_read_mutagen(p))
    return out


def save_cover(path: str | Path, folder: str | Path, name: str = "cover") -> str:
    """The picture embedded in an MP3 saved as ``cover.jpg``/``.png`` in
    ``folder`` (only when the folder has no cover yet). Returns the file name."""
    folder = Path(folder)
    if any((folder / f"{name}.{e}").is_file() for e in ("jpg", "jpeg", "png")):
        return ""
    if Path(path).suffix.lower() != ".mp3":
        return ""
    pic = read_id3(path).get("cover")
    if not pic or len(pic[0]) < 1000:
        return ""
    out = folder / f"{name}.{pic[1]}"
    try:
        out.write_bytes(pic[0])
    except OSError:
        return ""
    return out.name


def _clean(s: str) -> str:
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from rsexport import clean_name  # noqa: PLC0415 — sibling module
    return clean_name(s)


def tag_meta(path: str | Path, guess: dict | None = None) -> dict:
    """Artist/title/album/year: the file name (``guess``) first when it names
    the artist, the tags otherwise; album/year from the tags when missing.
    Adds "from_tags": [fields] when tags were used."""
    guess = dict(guess or {})
    tags = read_tags(path)
    if not tags:
        return guess
    used = []
    out = dict(guess)
    if not guess.get("artist") and tags.get("artist"):
        out["artist"] = re.sub(r"\s+", " ", tags["artist"].replace("_", " ")).strip()
        used.append("artist")
        if tags.get("title"):
            t = tags["title"]
            if " " not in t and "_" in t:
                t = t.replace("_", " ")
            t = _clean(t)
            pre = out["artist"].lower() + " - "                 # "Artist - Title" as the title
            if t.lower().startswith(pre):
                t = t[len(pre):]
            if t:
                out["title"] = t
                used.append("title")
    elif not guess.get("artist") and tags.get("title") and " - " in _clean(tags["title"]):
        a, _, t = _clean(tags["title"]).partition(" - ")
        if a and t:
            out["artist"], out["title"] = a, t
            used += ["artist", "title"]
    for k in ("album", "year"):
        if not guess.get(k) and tags.get(k):
            out[k] = tags[k]
            used.append(k)
    if used:
        out["from_tags"] = used
    return out
