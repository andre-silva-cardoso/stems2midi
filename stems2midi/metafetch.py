"""Album art and lyrics from free web services, saved in the song's folder.

* cover  — the song's **original** album: MusicBrainz (the earliest official
  album / EP / single with the song, compilations, live albums, soundtracks
  and remixes left out) + its Cover Art Archive front cover; else iTunes
  Search (artwork up to 1000×1000; among equally good matches, not a
  compilation / live / remaster / deluxe, and the earliest). Saved as
  ``cover.jpg`` (DLC Builder converts it).
* lyrics — LRCLIB (lrclib.net, open lyrics database, often with line
  timings). Saved as ``lyrics.txt`` (plain, one sung line per line — what
  ``--lyrics`` takes) and ``lyrics.lrc`` when timed lines exist.
* album / year — from that match when not given.

Genius has no lyrics API and its terms don't allow fetching its pages, so it
isn't used. Files already in the folder are never overwritten. Nothing here
can fail a run: no network, no match → a note and the run goes on. Standard
library only.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "stems2midi/{ver} (FeedBack plugin; https://github.com/andre-silva-cardoso/stems2midi)"
TIMEOUT = 15
COVER_NAME = "cover.jpg"
LYRICS_NAME = "lyrics.txt"
LRC_NAME = "lyrics.lrc"
COVER_SIZE = 1000            # iTunes artwork size asked for (px)
MIN_SCORE = 0.75             # artist and title must both match about this well

_version = "1.8.12"


def set_version(v: str) -> None:
    global _version
    _version = v


# ── network (patched in tests) ──────────────────────────────────────────

def _request(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT.format(ver=_version),
                                               "Accept": "application/json, image/*;q=0.9, */*;q=0.5"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:     # noqa: S310 — fixed https hosts
        return r.read()


def get_json(url: str):
    try:
        return json.loads(_request(url).decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def get_bytes(url: str) -> bytes:
    return _request(url)


# ── matching ────────────────────────────────────────────────────────────

def norm(s: str) -> str:
    """Lower case, no accents, no "(Remastered)"/"[Live]"/"- 2005 Remaster"
    tails, letters and digits only."""
    s = unicodedata.normalize("NFKD", str(s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\s*[(\[].*?[)\]]", " ", s)
    s = re.sub(r"\s+-\s+.*(remaster|version|live|edit|mix|mono|stereo).*$", " ", s)
    s = re.sub(r"^\d+\s*[-.]?\s+", "", s)           # "1 Lugar ao Sol" / "05 - Song"
    s = s.replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", "", s)


def similarity(a: str, b: str) -> float:
    """0..1: 1 for equal names, high when one contains the other."""
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.75 + 0.25 * min(len(a), len(b)) / max(len(a), len(b))
    # common prefix / bigram overlap
    grams = lambda s: {s[i:i + 2] for i in range(len(s) - 1)} or {s}     # noqa: E731
    ga, gb = grams(a), grams(b)
    return 2 * len(ga & gb) / (len(ga) + len(gb))


def score(artist: str, title: str, cand_artist: str, cand_title: str) -> float:
    sa = similarity(artist, cand_artist) if artist else 0.8
    st = similarity(title, cand_title)
    return min(sa, st)


# ── cover ───────────────────────────────────────────────────────────────

# albums that aren't the original release of a song
_NOT_ORIGINAL = re.compile(
    r"greatest|best of|\bthe best\b|o melhor|essential|collection|cole[cç][aã]o|antolog|anthology|\bhits\b|"
    r"[eê]xitos|singles|ao vivo|\blive\b|en vivo|unplugged|ac[uú]stico|acoustic|remaster|deluxe|edition|"
    r"edi[cç][aã]o|expanded|anniversary|anivers[aá]rio|karaoke|tribute|tributo|playlist|now that|"
    r"\banos \d0|\d0s hits|[0-9]{2,} (?:anos|years)|box set|integral|the very|definitive|gold\b|ouro\b", re.I)
SKIP_TYPES = {"compilation", "live", "remix", "soundtrack", "dj-mix", "mixtape/street", "demo", "interview",
              "spokenword", "audiobook", "audio drama", "field recording"}
TIE = 0.03                   # matches this close to the best are equally good: the original wins


def not_original(album: str, album_artist: str = "") -> bool:
    """A compilation / live / reissue album name (or a various-artists one)."""
    return bool(_NOT_ORIGINAL.search(album or "")) or "various" in (album_artist or "").lower() \
        or "vários" in (album_artist or "").lower()


def itunes_search(artist: str, title: str, album: str = "") -> dict | None:
    """iTunes song match: {"artist", "title", "album", "year", "art"} — among
    the best matches, the original album (not a compilation / live /
    remaster) and then the earliest release."""
    term = " ".join(x for x in (artist, title) if x)
    url = "https://itunes.apple.com/search?" + urllib.parse.urlencode(
        {"term": term, "entity": "song", "limit": 50, "media": "music"})
    data = get_json(url) or {}
    scored = []
    for r in data.get("results") or []:
        s = score(artist, title, r.get("artistName", ""), r.get("trackName", ""))
        if album and similarity(album, r.get("collectionName", "")) >= 0.8:
            s += 0.05
        scored.append((s, r))
    if not scored:
        return None
    best_s = max(s for s, _r in scored)
    if best_s < MIN_SCORE:
        return None
    pick = [r for s, r in scored if s >= best_s - TIE]
    if not album:
        pick.sort(key=lambda r: (not_original(r.get("collectionName", ""), r.get("collectionArtistName", "")),
                                 str(r.get("releaseDate") or "9999")))
    else:
        pick.sort(key=lambda r: -similarity(album, r.get("collectionName", "")))
    best = pick[0]
    art = best.get("artworkUrl100") or best.get("artworkUrl60") or ""
    art = re.sub(r"/\d+x\d+(bb)?\.(jpg|png)$", f"/{COVER_SIZE}x{COVER_SIZE}bb.jpg", art)
    return {"artist": best.get("artistName", ""), "title": best.get("trackName", ""),
            "album": best.get("collectionName", ""), "year": str(best.get("releaseDate", ""))[:4],
            "art": art, "source": "iTunes"}


_KIND = {"album": 0, "ep": 1, "single": 2}


def musicbrainz_cover(artist: str, title: str, album: str = "") -> dict | None:
    """The song's original release on MusicBrainz: the earliest official
    album (else EP, else single) with it — compilations, live albums,
    soundtracks and remixes left out — and its front cover on the Cover Art
    Archive (that release's, else its release group's)."""
    q = f'recording:"{title}"' + (f' AND artist:"{artist}"' if artist else "")
    if album:
        q += f' AND release:"{album}"'
    data = get_json("https://musicbrainz.org/ws/2/recording?" + urllib.parse.urlencode(
        {"query": q, "fmt": "json", "limit": 25})) or {}
    cands = []
    for rec in data.get("recordings") or []:
        credit = " ".join(c.get("name", "") + c.get("joinphrase", "") for c in rec.get("artist-credit") or [])
        if score(artist, title, credit, rec.get("title", "")) < MIN_SCORE:
            continue
        for rel in rec.get("releases") or []:
            rid = rel.get("id")
            rg = rel.get("release-group") or {}
            kind = str(rg.get("primary-type") or "").lower()
            sec = {str(x).lower() for x in rg.get("secondary-types") or []}
            if not rid or (rel.get("status") and rel.get("status") != "Official"):
                continue
            if album:
                rank = (0 if similarity(album, rel.get("title", "")) >= 0.8 else 1,)
            else:
                if sec & SKIP_TYPES or kind not in _KIND:
                    continue
                rank = ()
            date = str(rel.get("date") or "")
            cands.append((rank + (date[:4] if date else "9999", _KIND.get(kind, 3), date or "9999"),
                          credit.strip(), rec.get("title", ""), rel, rg))
    if not cands:
        return None
    _r, credit, rtitle, rel, rg = min(cands, key=lambda c: c[0])
    arts = [f"https://coverartarchive.org/release/{rel['id']}/front-500"]
    if rg.get("id"):
        arts.append(f"https://coverartarchive.org/release-group/{rg['id']}/front-500")
    return {"artist": credit, "title": rtitle, "album": rel.get("title", ""),
            "year": str(rel.get("date", ""))[:4], "art": arts[0], "arts": arts,
            "source": "MusicBrainz / Cover Art Archive"}


# ── lyrics ──────────────────────────────────────────────────────────────

def lrclib(artist: str, title: str, album: str = "", duration: float = 0.0) -> dict | None:
    """{"plain", "synced", "artist", "title"} from LRCLIB, or None."""
    params = {"artist_name": artist, "track_name": title}
    if album:
        params["album_name"] = album
    if duration:
        params["duration"] = int(round(duration))
    hit = None
    if artist:
        try:
            hit = get_json("https://lrclib.net/api/get?" + urllib.parse.urlencode(params))
        except urllib.error.HTTPError:
            hit = None
        if hit and score(artist, title, hit.get("artistName", ""), hit.get("trackName", "")) < MIN_SCORE:
            hit = None
    if not hit:
        found = get_json("https://lrclib.net/api/search?" + urllib.parse.urlencode(
            {"track_name": title, **({"artist_name": artist} if artist else {})})) or []
        ranked = []
        for r in found:
            if r.get("instrumental") or not (r.get("plainLyrics") or r.get("syncedLyrics")):
                continue
            s = score(artist, title, r.get("artistName", ""), r.get("trackName", ""))
            if s < MIN_SCORE:
                continue
            closeness = -abs(float(r.get("duration") or 0) - duration) if duration else 0.0
            ranked.append((s, bool(r.get("syncedLyrics")), closeness, r))
        if ranked:
            hit = max(ranked, key=lambda x: x[:3])[3]
    if not hit or hit.get("instrumental"):
        return None
    plain = (hit.get("plainLyrics") or "").strip()
    synced = (hit.get("syncedLyrics") or "").strip()
    if not plain and synced:
        plain = lrc_to_text(synced)
    if not plain:
        return None
    return {"plain": plain, "synced": synced, "artist": hit.get("artistName", ""),
            "title": hit.get("trackName", ""), "source": "LRCLIB"}


_LRC_TAG = re.compile(r"\[\d+:\d+(?:[.:]\d+)?\]")


def lrc_to_text(lrc: str) -> str:
    """Timed LRC → plain lines (empty timed lines dropped)."""
    out = []
    for line in lrc.replace("\r", "").split("\n"):
        if re.match(r"^\[[a-z]+:", line, re.I):          # [ar:…] [ti:…] headers
            continue
        text = _LRC_TAG.sub("", line).strip()
        if text:
            out.append(text)
    return "\n".join(out)


def clean_lyrics(text: str) -> str:
    """One sung line per line: section headers ([Refrão], Chorus:) and blank
    runs out, the rest as given."""
    out = []
    for line in str(text).replace("\r", "").split("\n"):
        s = line.strip()
        if re.fullmatch(r"[\[(].*[\])]", s) or re.fullmatch(r"(?i)(chorus|refr[aã]o|verse|verso|bridge|ponte)"
                                                             r"\s*\d*\s*:?", s):
            continue
        out.append(s)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return text + "\n" if text else ""


# ── all together ────────────────────────────────────────────────────────

def fetch(folder: str | Path, artist: str, title: str, album: str = "", duration: float = 0.0,
          cover: bool = True, lyrics: bool = True, log=print) -> dict:
    """Fetch what's missing in ``folder``. Returns {"cover": file|"", "lyrics":
    file|"", "lrc": file|"", "album", "year", "notes": [str]}; never raises."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    res = {"cover": "", "lyrics": "", "lrc": "", "album": "", "year": "", "notes": []}
    if not title:
        res["notes"].append("cover/lyrics not looked up: no song title (name the file 'Artist - Title.mp3' "
                            "or give --title)")
        return res
    who = f"{artist} – {title}" if artist else title

    have_cover = any((folder / n).is_file() for n in ("cover.jpg", "cover.jpeg", "cover.png", "cover.dds"))
    if cover or not album:
        # the original album first (MusicBrainz knows release types and dates), then iTunes
        matches = []
        for finder in (musicbrainz_cover, itunes_search):
            try:
                m = finder(artist, title, album)
            except Exception as e:  # noqa: BLE001 — network / service trouble
                res["notes"].append(f"{finder.__name__.split('_')[0]}: {_why(e)}")
                m = None
            if m:
                matches.append(m)
            if m and (have_cover or not cover):
                break                      # album / year are enough
        if matches:
            first = matches[0]
            res["album"], res["year"] = first.get("album", ""), first.get("year", "")
            if cover and have_cover:
                res["notes"].append("cover: the folder already has one (kept)")
            elif cover:
                errs = []
                for m in matches:
                    for url in m.get("arts") or ([m["art"]] if m.get("art") else []):
                        try:
                            data = get_bytes(url)
                        except Exception as e:  # noqa: BLE001
                            errs.append(f"{m['source']}: {_why(e)}")
                            continue
                        if len(data) > 1000 and data[:3] in (b"\xff\xd8\xff", b"\x89PN"):
                            name = COVER_NAME if data[:3] == b"\xff\xd8\xff" else "cover.png"
                            (folder / name).write_bytes(data)
                            res["cover"] = name
                            log(f"Album art: {m['album'] or who}" + (f" ({m['year']})" if m.get("year") else "")
                                + f" ({m['source']}) → {name}")
                            break
                        errs.append(f"{m['source']}: the image wasn't a JPEG/PNG")
                    if res["cover"]:
                        break
                if not res["cover"]:
                    res["notes"].append("cover: " + ("; ".join(errs) if errs else f"no image for {who}"))
        elif cover and not have_cover:
            res["notes"].append(f"cover: nothing found for {who}")

    if lyrics:
        if (folder / LYRICS_NAME).is_file():
            res["lyrics"] = LYRICS_NAME
            res["notes"].append(f"lyrics: {LYRICS_NAME} already in the folder (kept)")
        else:
            try:
                hit = lrclib(artist, title, album or res["album"], duration)
            except Exception as e:  # noqa: BLE001
                hit = None
                res["notes"].append(f"lyrics: LRCLIB {_why(e)}")
            if hit:
                text = clean_lyrics(hit["plain"])
                if text:
                    (folder / LYRICS_NAME).write_text(text, encoding="utf-8")
                    res["lyrics"] = LYRICS_NAME
                    if hit["synced"] and not (folder / LRC_NAME).is_file():
                        (folder / LRC_NAME).write_text(hit["synced"] + "\n", encoding="utf-8")
                        res["lrc"] = LRC_NAME
                    log(f"Lyrics: {hit['artist']} – {hit['title']} (LRCLIB) → {LYRICS_NAME}"
                        + (f" + {LRC_NAME}" if res["lrc"] else ""))
            elif not any(n.startswith("lyrics:") for n in res["notes"]):
                res["notes"].append(f"lyrics: nothing found for {who} on LRCLIB")
    return res


def _why(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP {e.code}"
    if isinstance(e, urllib.error.URLError):
        return f"no connection ({e.reason})"
    return f"{type(e).__name__}: {e}"
