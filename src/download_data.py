"""Download the 12 C-MAPSS text files into data/raw/ (NASA's site is not always reachable).

The files come from a public GitHub copy of NASA's data. Checks: the expected number of engines per file
(Table 1 of the paper). In this project the copy was also compared byte-for-byte with a second GitHub copy.
Run:  python src/download_data.py
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

URL = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/{}.txt"
EXPECTED_ENGINES = {"FD001": (100, 100), "FD002": (260, 259), "FD003": (100, 100), "FD004": (249, 248)}

config.RAW_DIR.mkdir(parents=True, exist_ok=True)
for fd in EXPECTED_ENGINES:
    for kind in ["train", "test", "RUL"]:
        name = f"{kind}_{fd}"
        target = config.RAW_DIR / f"{name}.txt"
        if not target.exists():
            urllib.request.urlretrieve(URL.format(name), target)
            print("downloaded", name)

import data_prep  # noqa: E402  (after the files exist)
for fd, (n_train, n_test) in EXPECTED_ENGINES.items():
    assert data_prep.load_raw(fd, "train")["unit"].nunique() == n_train, fd
    assert data_prep.load_raw(fd, "test")["unit"].nunique() == n_test, fd
print("All files present; engine counts match Table 1 of the paper.")
