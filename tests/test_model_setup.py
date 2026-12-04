import hashlib
import io
import json
from pathlib import Path

import pytest

from viewbeyond import bigscreen_files as drivers, model_setup as setup


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_driver_update_falls_back_to_verified_pair(tmp_path, monkeypatch):
    steam = tmp_path/'steam/bin'
    steam.mkdir(parents=True)
    exe = steam/'BeyondHID.exe'
    exe.write_bytes(b'known driver')
    name = 'et-generic-v6-cpu.model'
    (steam/name).write_bytes(b'cpu')
    (steam/'et-generic-v6-dml.model').write_bytes(b'incomplete Steam update')
    monkeypatch.setattr(drivers, 'DRIVER_SHA256', digest(b'known driver'))
    monkeypatch.setattr(drivers, 'MODELS', {'et-generic-v6-dml.model': digest(b'dml'), name: digest(b'cpu')})
    monkeypatch.setattr(drivers, 'steam_candidates', lambda: [steam])
    assert drivers.find_driver(root=tmp_path, remember=True) == steam
    cache = tmp_path/'data/bigscreen-runtime'/Path(name).stem
    assert {p.name for p in cache.iterdir()} == {'BeyondHID.exe', name}
    exe.write_bytes(b'changed executable')
    assert drivers.find_driver(root=tmp_path) == cache
    with pytest.raises(ValueError, match='unverified'):
        drivers.find_driver(steam, root=tmp_path)
    (cache/name).write_bytes(b'broken')
    with pytest.raises(ValueError, match='No verified'):
        drivers.find_driver(root=tmp_path)


def test_stock_repair_preserves_existing_file_on_bad_download(tmp_path, monkeypatch):
    folder = tmp_path/setup.FACE_FOLDER
    folder.mkdir(parents=True)
    stock, personal = folder/setup.STOCK_NAME, folder/'personal.onnx'
    stock.write_bytes(b'old'); personal.write_bytes(b'personal')
    monkeypatch.setattr(setup, 'STOCK_SHA256', digest(b'new'))
    monkeypatch.setattr(setup, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'bad'))
    with pytest.raises(ValueError, match='checksum'):
        setup.restore_stock(tmp_path)
    assert stock.read_bytes() == b'old'
    monkeypatch.setattr(setup, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'new'))
    setup.restore_stock(tmp_path)
    assert stock.read_bytes() == b'new'
    assert personal.read_bytes() == b'personal'
    assert set(folder.iterdir()) == {stock, personal}


def test_report_lists_independent_missing_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(drivers, 'steam_candidates', lambda: [])
    (tmp_path/'SHARE-PACKAGE.json').write_text(json.dumps({'files': {}}))
    status = setup.inspect_models(tmp_path)
    assert not status.can_start and not status.stock_ok and status.driver is None
    assert 'Beyond Utility' in status.text()
    assert 'Stock mouth model' in status.text()
    assert 'Mouth profile' in status.text()
    assert 'candidate.json' in status.text()
