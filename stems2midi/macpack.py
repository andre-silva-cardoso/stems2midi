#!/usr/bin/env python3
"""macpack — a Mac copy of your own CDLC: short file name and the App ID the Mac game wants.

DLC Builder builds ``…_m.psarc`` for the Mac; on the Mac, Rocksmith needs the
package's App ID to be one the player owns, and long / unusual file names give
trouble. This writes a copy with:

* the App ID set (``appid.appid`` inside the package): ``--appid`` or
  ``mac_appid`` in stems2midi.ini, default 221680;
* a short name — the artist and the title in up to 10 + 10 letters, no
  spaces, accents or signs: "Xutos & Pontapés – Circo de Feras Acústico" →
  ``XutosPonta-CirFerAcus_m.psarc`` (small words like "de", "the" left out
  when the title doesn't fit, each word cut to its share of the 10 letters).

Only the App ID changes inside the package; every other file is copied as it
is. For your own CDLC (made with DLC Builder): official packages are not
touched (the tool won't open them).

    macpack.bat "<song>_stems"                    every *_m.psarc in the folder
    macpack.bat song_m.psarc --appid 248750 --out "D:\\Mac CDLC"
"""

from __future__ import annotations

import argparse
import hashlib
import re
import struct
import sys
import unicodedata
import zlib
from pathlib import Path

DEFAULT_APPID = "221680"
NAME_LEN = 10
SMALL_WORDS = {"a", "an", "the", "of", "and", "de", "da", "do", "das", "dos", "e", "o", "os", "as", "la", "le",
               "les", "el", "los", "del", "di", "du", "y", "und", "der", "die", "das", "feat", "ft", "vs"}
BLOCK = 65536

# ── AES-256 (encryption only: CFB mode needs nothing else) ───────────────────
# The package's table of contents is AES-256-CFB encrypted with a key every
# Rocksmith tool knows; pure Python so nothing has to be installed.
_SBOX = bytes.fromhex(
    "637c777bf26b6fc53001672bfed7ab76ca82c97dfa5947f0add4a2af9ca472c0"
    "b7fd9326363ff7cc34a5e5f171d8311504c723c31896059a071280e2eb27b275"
    "09832c1a1b6e5aa0523bd6b329e32f8453d100ed20fcb15b6acbbe394a4c58cf"
    "d0efaafb434d338545f9027f503c9fa851a3408f929d38f5bcb6da2110fff3d2"
    "cd0c13ec5f974417c4a77e3d645d197360814fdc222a908846eeb814de5e0bdb"
    "e0323a0a4906245cc2d3ac629195e479e7c8376d8dd54ea96c56f4ea657aae08"
    "ba78252e1ca6b4c6e8dd741f4bbd8b8a703eb5664803f60e613557b986c11d9e"
    "e1f8981169d98e949b1e87e9ce5528df8ca1890dbfe6426841992d0fb054bb16")
_RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40]


def _xt(a: int) -> int:
    a <<= 1
    return (a ^ 0x11B) & 0xFF if a & 0x100 else a


def _expand(key: bytes) -> list[list[int]]:
    w = [list(key[i:i + 4]) for i in range(0, 32, 4)]
    for i in range(8, 60):
        t = list(w[i - 1])
        if i % 8 == 0:
            t = [_SBOX[b] for b in t[1:] + t[:1]]
            t[0] ^= _RCON[i // 8 - 1]
        elif i % 8 == 4:
            t = [_SBOX[b] for b in t]
        w.append([a ^ b for a, b in zip(w[i - 8], t)])
    return [sum(w[r * 4:r * 4 + 4], []) for r in range(15)]


def _encrypt_block(rk: list[list[int]], block: bytes) -> bytes:
    s = [b ^ k for b, k in zip(block, rk[0])]
    for r in range(1, 15):
        s = [_SBOX[b] for b in s]
        s = [s[(c * 4 + i + i * 4) % 16] for c in range(4) for i in range(4)]     # shift rows
        if r != 14:
            m = []
            for c in range(4):
                a = s[c * 4:c * 4 + 4]
                t = a[0] ^ a[1] ^ a[2] ^ a[3]
                m += [a[i] ^ t ^ _xt(a[i] ^ a[(i + 1) % 4]) for i in range(4)]
            s = m
        s = [b ^ k for b, k in zip(s, rk[r])]
    return bytes(s)


_TOC_KEY = bytes.fromhex("C53DB23870A1A2F71CAE64061FDD0E1157309DC85204D4C5BFDF25090DF2572C")


def _cfb(data: bytes, decrypt: bool) -> bytes:
    rk = _expand(_TOC_KEY)
    iv = bytes(16)
    out = bytearray()
    for i in range(0, len(data), 16):
        chunk = data[i:i + 16]
        ks = _encrypt_block(rk, iv)
        res = bytes(a ^ b for a, b in zip(chunk, ks))
        out += res
        iv = (chunk if decrypt else res).ljust(16, b"\0")
    return bytes(out)


# ── the package ───────────────────────────────────────────────────────────────

def read_psarc(path: str | Path) -> tuple[list[str], dict[str, bytes], dict]:
    """(file names in the package's order, {name: content}, header) of a .psarc."""
    raw = Path(path).read_bytes()
    if raw[:4] != b"PSAR":
        raise ValueError(f"{Path(path).name}: not a .psarc")
    _ver, comp, toc_len, entry_size, n, block, flags = struct.unpack(">I4sIIIII", raw[4:32])
    if comp != b"zlib" or entry_size != 30:
        raise ValueError(f"{Path(path).name}: unknown .psarc layout")
    toc = raw[32:toc_len]
    if flags & 4:
        toc = _cfb(toc, decrypt=True)
    entries = []
    for k in range(n):
        e = toc[k * 30:(k + 1) * 30]
        entries.append((e[:16], struct.unpack(">I", e[16:20])[0], int.from_bytes(e[20:25], "big"),
                        int.from_bytes(e[25:30], "big")))
    zl = struct.unpack(f">{(len(toc) - n * 30) // 2}H", toc[n * 30:n * 30 + ((len(toc) - n * 30) // 2) * 2])

    def content(entry) -> tuple[bytes, list]:
        _md5, zi, length, off = entry
        out = bytearray()
        stored = []
        pos = off
        while len(out) < length:
            z = zl[zi] or block
            chunk = raw[pos:pos + z]
            stored.append((zl[zi], chunk))
            pos += z
            zi += 1
            try:
                out += zlib.decompress(chunk) if chunk[:1] == b"\x78" else chunk
            except zlib.error:
                out += chunk
        return bytes(out[:length]), stored
    names = content(entries[0])[0].decode("utf-8").split("\n")
    files, blocks = {}, {}
    for nm, e in zip(names, entries[1:]):
        files[nm], blocks[nm] = content(e)
    for nm, e in zip(names, entries[1:]):                   # the table must match its names
        if e[0] != hashlib.md5(nm.encode()).digest():
            raise ValueError(f"{Path(path).name}: table of contents doesn't match ({nm})")
    return names, files, {"block": block, "flags": flags, "version": _ver, "blocks": blocks}


def write_psarc(path: str | Path, names: list[str], files: dict[str, bytes], block: int = BLOCK,
                stored: dict | None = None) -> None:
    """A .psarc (encrypted table of contents, zlib blocks) with ``names`` in that order. ``stored``:
    {name: [(zlength, bytes), …]} of files to copy exactly as they were stored."""
    manifest = "\n".join(names).encode("utf-8")
    contents = [("", manifest)] + [(nm, files[nm]) for nm in names]
    md5s = [bytes(16)] + [hashlib.md5(nm.encode()).digest() for nm in names]
    zlens: list[int] = []
    data = bytearray()
    entries = []
    stored = stored or {}
    for nm, body in contents:
        zi, off = len(zlens), len(data)
        if nm in stored:
            for z, chunk in stored[nm]:
                data += chunk
                zlens.append(z)
            entries.append((zi, len(body), off))
            continue
        for i in range(0, max(1, len(body)), block):
            part = body[i:i + block]
            comp = zlib.compress(part, 9)
            if len(comp) < len(part):
                data += comp
                zlens.append(len(comp))
            else:
                data += part
                zlens.append(len(part) % block)
        entries.append((zi, len(body), off))
    toc_len = 32 + 30 * len(contents) + 2 * len(zlens)
    toc = bytearray()
    for md5, (zi, length, off) in zip(md5s, entries):
        toc += md5 + struct.pack(">I", zi) + length.to_bytes(5, "big") + (off + toc_len).to_bytes(5, "big")
    toc += struct.pack(f">{len(zlens)}H", *zlens)
    header = b"PSAR" + struct.pack(">I4sIIIII", 0x00010004, b"zlib", toc_len, 30, len(contents), block, 4)
    Path(path).write_bytes(header + _cfb(bytes(toc), decrypt=False) + bytes(data))


# ── names ─────────────────────────────────────────────────────────────────────

def _words(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return [w for w in re.split(r"[^A-Za-z0-9]+", t) if w]


def short(text: str, n: int = NAME_LEN) -> str:
    """Up to ``n`` letters: the words joined (each capitalised) if they fit, else without small words,
    each cut to its share — "Xutos & Pontapés" → XutosPonta, "Circo de Feras Acústico" → CirFerAcus."""
    words = [w[:1].upper() + w[1:] for w in _words(text)]
    if not words:
        return ""
    if len("".join(words)) <= n:
        return "".join(words)
    big = [w for w in words if w.lower() not in SMALL_WORDS] or words
    if len("".join(big)) <= n:
        return "".join(big)
    big = big[:n]
    share = [n // len(big)] * len(big)
    for k in range(n - sum(share)):                       # what is left to the last words
        share[-1 - k % len(big)] += 1
    out, spare = "", 0
    for w, s in zip(big, share):
        s += spare
        out += w[:s]
        spare = s - len(w[:s])                          # a short word leaves its letters to the next
    return out[:n]


def mac_name(artist: str, title: str) -> str:
    return f"{short(artist) or 'Artist'}-{short(title) or 'Title'}_m.psarc"


def _meta_from(names: list[str], files: dict[str, bytes], path: Path) -> tuple[str, str]:
    """Artist and title from the package's manifest (any arrangement's .json), else from the file name."""
    import json
    for nm in names:
        if nm.startswith("manifests/") and nm.endswith(".json"):
            try:
                attrs = next(iter(json.loads(files[nm])["Entries"].values()))["Attributes"]
                if attrs.get("ArtistName") and attrs.get("SongName"):
                    return attrs["ArtistName"], attrs["SongName"]
            except (ValueError, KeyError, StopIteration, TypeError):
                continue
    stem = re.sub(r"(_v[\d_]+)?_[pm]$", "", path.stem)
    a, _, t = stem.partition("_")
    return a.replace("-", " "), t.replace("-", " ")


def arrangement_ids(names: list[str], files: dict[str, bytes]) -> dict[str, str]:
    """{arrangement name (Bass, Rhythm, …, numbered when repeated): PersistentID} from the manifests."""
    import json
    out: dict[str, str] = {}
    for nm in sorted(names):
        if nm.startswith("manifests/") and nm.endswith(".json"):
            try:
                attrs = next(iter(json.loads(files[nm])["Entries"].values()))["Attributes"]
            except (ValueError, KeyError, StopIteration, TypeError):
                continue
            key = str(attrs.get("ArrangementName") or nm)
            while key in out:
                key += "+"
            out[key] = str(attrs.get("PersistentID") or "")
    return out


def convert(src: str | Path, out_dir: str | Path | None = None, appid: str = DEFAULT_APPID,
            name: str | None = None) -> tuple[Path, dict]:
    """Write the Mac copy of ``src`` (a DLC Builder ``…_m.psarc``); returns (path, report)."""
    src = Path(src)
    if not src.stem.endswith("_m"):
        raise ValueError(f"{src.name}: give the Mac package DLC Builder built (…_m.psarc) — a PC package "
                         "(_p) has PC data inside")
    names, files, hdr = read_psarc(src)
    app = next((nm for nm in names if nm.lower().endswith("appid.appid")), None)
    if app is None:
        raise ValueError(f"{src.name}: no appid.appid inside — not a song package")
    if not re.fullmatch(r"\d{5,8}", str(appid)):
        raise ValueError(f"App ID {appid!r}: digits, e.g. 221680")
    old = files[app].decode("ascii", "ignore").strip()
    files[app] = str(appid).encode("ascii")
    artist, title = _meta_from(names, files, src)
    dest = Path(out_dir) if out_dir else src.parent
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / (name or mac_name(artist, title))
    if out.resolve() == src.resolve():
        raise ValueError(f"{out.name}: would overwrite the package itself — use --out")
    changed = []
    if out.is_file():           # the copy before: Rocksmith keeps scores under each arrangement's PersistentID
        try:
            on, of, _oh = read_psarc(out)
            before, now = arrangement_ids(on, of), arrangement_ids(names, files)
            changed = sorted(k for k in before if k in now and before[k] != now[k])
        except (ValueError, OSError):
            changed = []
    write_psarc(out, names, files, hdr["block"], {nm: b for nm, b in hdr["blocks"].items() if nm != app})
    check_names, check, _h = read_psarc(out)                # read back: same files, new App ID
    if check_names != names or any(check[nm] != files[nm] for nm in names):
        out.unlink(missing_ok=True)
        raise ValueError(f"{out.name}: the copy didn't read back the same — not written")
    return out, {"artist": artist, "title": title, "appid_old": old, "appid": str(appid), "files": len(names),
                 "ids_changed": changed}


def _config(key: str, default: str = "") -> str:
    """``key`` from stems2midi.ini (any section)."""
    try:
        import s2m_config
        cp = s2m_config.load()
        for sec in cp.sections():
            v = cp.get(sec, key, fallback="").strip().strip('"')
            if v:
                return v
    except Exception:  # noqa: BLE001
        pass
    return default


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", help="…_m.psarc files or folders (every *_m.psarc in them)")
    ap.add_argument("--appid", default=None, help=f"App ID of a song you own (default: mac_appid in stems2midi.ini, "
                                                  f"else {DEFAULT_APPID})")
    ap.add_argument("--out", help="folder for the copies (default: mac_out in stems2midi.ini, else next to each "
                                  "package)")
    a = ap.parse_args(argv)
    appid = a.appid or _config("mac_appid", DEFAULT_APPID)
    a.out = a.out or _config("mac_out") or None
    todo = []
    for x in a.inputs:
        p = Path(x)
        if p.is_dir():
            todo += [q for q in sorted(p.glob("*_m.psarc")) if not re.fullmatch(r"[A-Za-z0-9]{1,10}-[A-Za-z0-9]{1,10}_m",
                                                                                 q.stem)]
        else:
            todo.append(p)
    if not todo:
        print("No …_m.psarc found (build the Mac package in DLC Builder first).")
        return 1
    bad = 0
    for p in todo:
        try:
            out, r = convert(p, a.out, appid)
            print(f"{p.name} → {out.name}  (App ID {r['appid_old']} → {r['appid']}; {r['artist']} – {r['title']})")
            if r.get("ids_changed"):
                print(f"  warning: {', '.join(r['ids_changed'])} got new IDs since the copy before — Rocksmith "
                      "keeps scores per arrangement ID, so those start again (the DLC Builder project was made "
                      "anew?)")
        except (ValueError, OSError) as e:
            print(f"{p.name}: {e}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
