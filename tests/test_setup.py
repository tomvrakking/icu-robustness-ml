"""Config profiles, the demo download (no network: the fetch is replaced) and the Python
check of the Jed scripts."""
import gzip
import hashlib
import subprocess
import sys

import pytest
import yaml

from src import config
from src.data import get_demo


def test_profile_overrides_only_what_it_names():
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    assert config.deep_merge(base, {"b": {"c": 9}}) == {"a": 1, "b": {"c": 9, "d": 3}}
    assert base == {"a": 1, "b": {"c": 2, "d": 3}}  # not changed in place
    assert config.with_profile(base, None, "models") == base


def test_every_profile_names_only_known_sections_and_keys():
    known = {"data": yaml.safe_load(config.DEFAULT_DATA_CONFIG.read_text()),
             "models": yaml.safe_load((config.REPO_ROOT / "configs" / "models.yaml").read_text()),
             "tuning": yaml.safe_load((config.REPO_ROOT / "configs" / "tuning.yaml").read_text())}

    def check(over, base, where):
        for k, v in over.items():
            assert k in base, f"{where}.{k} is not in the base config (typo?)"
            if isinstance(v, dict) and isinstance(base[k], dict):
                check(v, base[k], f"{where}.{k}")

    assert "demo" in config.profiles()
    for name in config.profiles():
        prof = config.load_profile(name)
        assert set(prof) <= set(known), name
        for section, over in prof.items():
            check(over, known[section], f"{name}.{section}")
    with pytest.raises(SystemExit, match="demo"):  # the message lists what exists
        config.load_profile("no_such_profile")


def test_data_config_with_profile_is_checked():
    cfg = config.load_data_config(profile="demo")
    assert cfg.raw == config.with_profile(config.load_data_config().raw, "demo", "data")


def _gz(text: str) -> bytes:
    return gzip.compress(text.encode())


@pytest.fixture
def fake_physionet(monkeypatch):
    files = {f: _gz("col\n1\n") for f in get_demo.table_files()}
    files["LICENSE.txt"] = b"ODbL"
    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {f}\n" for f, b in files.items()
                   if f != "LICENSE.txt")
    files["SHA256SUMS.txt"] = sums.encode()
    calls = []

    def fetch(url, path):
        name = url[len(get_demo.BASE_URL):]
        calls.append(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[name])
    monkeypatch.setattr(get_demo, "fetch", fetch)
    return files, calls


def test_demo_download_checks_and_skips_good_files(fake_physionet, tmp_path):
    files, calls = fake_physionet
    get_demo.download(tmp_path)
    assert set(calls) == set(files)
    assert (tmp_path / "icu" / "chartevents.csv.gz").read_bytes() == files["icu/chartevents.csv.gz"]
    calls.clear()
    (tmp_path / "hosp" / "patients.csv.gz").write_bytes(b"broken")
    get_demo.download(tmp_path)  # only the damaged file again
    assert calls == ["hosp/patients.csv.gz"]
    calls.clear()
    get_demo.download(tmp_path)  # everything there and intact: no network at all
    assert calls == []


def test_demo_download_refuses_a_wrong_checksum(fake_physionet, tmp_path):
    files, _ = fake_physionet
    files["icu/icustays.csv.gz"] = _gz("tampered\n")
    with pytest.raises(SystemExit, match="icu/icustays"):
        get_demo.download(tmp_path)
    assert not (tmp_path / "icu" / "icustays.csv.gz").exists()  # nothing half-checked is kept


def test_model_and_tuning_configs_load_with_profile_and_quick():
    base = yaml.safe_load(config.DEFAULT_MODEL_CONFIG.read_text())
    assert config.load_model_config() == base
    assert config.load_model_config(profile="demo") == config.with_profile(base, "demo", "models")
    t = yaml.safe_load(config.DEFAULT_TUNING_CONFIG.read_text())
    quick = t.pop("quick")
    assert config.load_tuning_config() == t  # the quick budgets only with quick=True
    assert config.load_tuning_config(quick=True) == config.deep_merge(t, quick)
    assert config.load_tuning_config(profile="demo")["n_bootstrap"] == 50


def test_fetch_retries_server_errors_only(tmp_path, monkeypatch):
    import io
    import urllib.error

    calls = []

    def urlopen(req, timeout):
        calls.append(req.full_url)
        code = codes.pop(0)
        if code != 200:
            raise urllib.error.HTTPError(req.full_url, code, "error", {}, None)
        return io.BytesIO(b"data")

    monkeypatch.setattr(get_demo.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(get_demo.time, "sleep", lambda s: None)
    codes = [502, 503, 200]
    get_demo.fetch("https://x/a", tmp_path / "a")
    assert (tmp_path / "a").read_bytes() == b"data" and len(calls) == 3

    calls.clear()
    codes = [404]
    with pytest.raises(urllib.error.HTTPError):
        get_demo.fetch("https://x/b", tmp_path / "b")
    assert len(calls) == 1


def test_jed_scripts_stop_on_a_python_older_than_pyproject_asks(tmp_path):
    script = config.REPO_ROOT / "slurm" / "check_python.sh"
    ok = subprocess.run(["bash", str(script), sys.executable], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    newer = tmp_path / "pyproject.toml"
    newer.write_text('[project]\nrequires-python = ">=99.0"\n')
    old = subprocess.run(["bash", str(script), sys.executable, str(newer)],
                         capture_output=True, text=True)
    assert old.returncode == 1
    assert "needs Python 99.0 or newer" in old.stderr and "docs/cluster.md" in old.stderr
    missing = subprocess.run(["bash", str(script), str(tmp_path / "no_python")],
                             capture_output=True, text=True)
    assert missing.returncode == 1 and "docs/cluster.md" in missing.stderr
