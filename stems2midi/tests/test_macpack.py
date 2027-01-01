"""macpack.py — the Mac copy of your own CDLC: App ID and a short name."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import macpack as mp  # noqa: E402


def test_aes_256_known_answer():
    rk = mp._expand(bytes(range(32)))                                       # FIPS-197 C.3
    assert mp._encrypt_block(rk, bytes.fromhex("00112233445566778899aabbccddeeff")).hex() == \
        "8ea2b7ca516745bfeafc49904b496089"
    data = bytes(range(200))
    assert mp._cfb(mp._cfb(data, False), True) == data


def test_short_names():
    assert mp.short("Xutos & Pontapés") == "XutosPonta"
    assert mp.short("Circo de Feras Acústico") == "CirFerAcus"
    assert mp.short("AC/DC") == "ACDC" and mp.short("Muse") == "Muse"
    assert mp.short("The Beatles") == "TheBeatles"
    assert len(mp.short("Red Hot Chili Peppers")) == 10
    assert mp.mac_name("Xutos & Pontapés", "Circo de Feras Acústico") == "XutosPonta-CirFerAcus_m.psarc"


def _package(path, appid=b"248750"):
    manifest = {"Entries": {"x": {"Attributes": {"ArtistName": "Xutos & Pontapés", "SongName": "Circo de Feras"}}}}
    names = ["songs/bin/macos/x_bass.sng", "manifests/songs_dlc_x/x_bass.json", "audio/mac/1.wem", "appid.appid"]
    files = {names[0]: bytes(range(256)) * 300, names[1]: json.dumps(manifest).encode(),
             names[2]: bytes(70000), names[3]: appid}
    mp.write_psarc(path, names, files)
    return names, files


def test_convert_sets_the_app_id_and_keeps_the_rest(tmp_path):
    src = tmp_path / "Xutos-Pontapes_Circo-de-Feras-ALSRC_v1_0_m.psarc"
    names, files = _package(src)
    out, rep = mp.convert(src, tmp_path / "mac", "221680")
    assert out.name == "XutosPonta-CircoFeras_m.psarc"
    n2, f2, hdr = mp.read_psarc(out)
    assert n2 == names and f2["appid.appid"] == b"221680" and rep["appid_old"] == "248750"
    assert all(f2[nm] == files[nm] for nm in names if nm != "appid.appid")
    with pytest.raises(ValueError, match="_p"):
        mp.convert(tmp_path / "x_p.psarc", tmp_path)
    with pytest.raises(ValueError, match="digits"):
        mp.convert(src, tmp_path / "mac2", "12ab")


def test_folder_run(tmp_path, capsys):
    _package(tmp_path / "Band_Song_v1_0_m.psarc")
    assert mp.main([str(tmp_path), "--appid", "221680"]) == 0
    assert "App ID 248750 → 221680" in capsys.readouterr().out
    assert (tmp_path / "XutosPonta-CircoFeras_m.psarc").is_file()
    assert mp.main([str(tmp_path), "--appid", "221680"]) == 0    # the short copies are not converted again


def test_new_ids_are_reported(tmp_path, capsys):
    def pkg(path, pid):
        man = {"Entries": {"x": {"Attributes": {"ArtistName": "Band", "SongName": "Song", "ArrangementName": "Bass",
                                               "PersistentID": pid}}}}
        names = ["manifests/songs_dlc_x/x_bass.json", "appid.appid"]
        mp.write_psarc(path, names, {names[0]: json.dumps(man).encode(), names[1]: b"248750"})
    pkg(tmp_path / "Band_Song_v1_0_m.psarc", "AAA")
    mp.convert(tmp_path / "Band_Song_v1_0_m.psarc", tmp_path / "mac")
    pkg(tmp_path / "Band_Song_v1_1_m.psarc", "BBB")
    _out, rep = mp.convert(tmp_path / "Band_Song_v1_1_m.psarc", tmp_path / "mac")
    assert rep["ids_changed"] == ["Bass"]
