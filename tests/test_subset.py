"""make_subset keeps whole patients and builds like the full folder. Invented data only."""
import gzip
import sys

import pandas as pd

from src.data import make_subset

from tests.fake_mimic import write_fake_mimic


def _run(src, out, n, seed=0, monkeypatch=None):
    monkeypatch.setattr(sys, "argv", ["make_subset", "--mimic-dir", str(src), "--out", str(out),
                                      "--patients", str(n), "--seed", str(seed)])
    make_subset.main()


def test_subset_keeps_whole_patients(tmp_path, monkeypatch):
    src = write_fake_mimic(tmp_path / "full")
    _run(src, tmp_path / "sub", 1, monkeypatch=monkeypatch)
    stays = pd.read_csv(tmp_path / "sub/icu/icustays.csv.gz")
    assert len(stays) == 1
    sid, subj = stays.stay_id.iloc[0], stays.subject_id.iloc[0]
    for t in ["chartevents", "inputevents", "outputevents"]:
        df = pd.read_csv(tmp_path / f"sub/icu/{t}.csv.gz")
        full = pd.read_csv(src / f"icu/{t}.csv.gz")
        assert set(df.stay_id) <= {sid} and len(df) == (full.stay_id == sid).sum()
    for t in ["patients", "admissions", "labevents"]:
        df = pd.read_csv(tmp_path / f"sub/hosp/{t}.csv.gz")
        full = pd.read_csv(src / f"hosp/{t}.csv.gz")
        assert len(df) == (full.subject_id == subj).sum()
    assert (tmp_path / "sub/icu/d_items.csv.gz").exists()


def test_all_patients_gives_identical_rows(tmp_path, monkeypatch):
    src = write_fake_mimic(tmp_path / "full")
    _run(src, tmp_path / "sub", 10, monkeypatch=monkeypatch)
    for t in ["icu/chartevents", "hosp/labevents", "icu/icustays"]:
        a = pd.read_csv(src / f"{t}.csv.gz")
        b = pd.read_csv(tmp_path / f"sub/{t}.csv.gz")
        pd.testing.assert_frame_equal(a, b)


def test_quoted_newlines_are_kept_intact(tmp_path):
    src, dst = tmp_path / "t.csv.gz", tmp_path / "o.csv.gz"
    with gzip.open(src, "wt", newline="") as f:
        f.write('labevent_id,subject_id,comments\n'
                '1,7,"line one\nline two, with comma"\n'
                '2,8,plain\n'
                '3,7,"say ""hi"""\n')
    n_in, n_out = make_subset.filter_table(src, dst, "subject_id", {b"7"})
    assert (n_in, n_out) == (3, 2)
    df = pd.read_csv(dst)
    assert df.comments.tolist() == ["line one\nline two, with comma", 'say "hi"']
