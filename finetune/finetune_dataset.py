import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .ecg_preprocess import normalize_wfdb_units_to_mV, stageb_input_calibrate

ROOT = Path(os.environ["ECG_DATA_ROOT"]).expanduser()
SPLITS = Path(__file__).resolve().parent / "data_split"
CPSC = ROOT / "cpsc2018/classification-of-12-lead-ecgs-the-physionetcomputing-in-cardiology-challenge-2020-1.0.2/training/cpsc_2018"
TASKS = {"super": "super_class", "sub": "sub_class", "form": "form", "rhythm": "rhythm"}


@lru_cache(maxsize=1)
def _cpsc_records():
    records = {}
    for path in CPSC.rglob("*.hea"):
        if path.stem in records:
            raise ValueError(f"Duplicate CPSC2018 record {path.stem}")
        records[path.stem] = path.with_suffix("")
    return records


def _read_csn(record):
    header = wfdb.rdheader(str(record))
    digital = loadmat(record.with_suffix(".mat"))["val"].astype(np.float32)
    if digital.ndim == 2 and digital.shape[0] != 12:
        digital = digital.T
    if digital.ndim != 2 or digital.shape[0] != 12 or not np.isfinite(digital).all():
        raise ValueError(f"Invalid 12-lead signal in {record}")

    gains = np.asarray(header.adc_gain, dtype=np.float64).reshape(-1, 1)
    baselines = np.asarray(header.baseline, dtype=np.float64).reshape(-1, 1)
    if (gains.size not in (1, 12) or baselines.size not in (1, 12)
            or not np.isfinite(gains).all() or (gains == 0).any()
            or not np.isfinite(baselines).all()):
        raise ValueError(f"Invalid gain or baseline in {record}")
    physical = (digital.astype(np.float64) - baselines) / gains
    return normalize_wfdb_units_to_mV(physical.astype(np.float32), header.units)


class ECGDataset(Dataset):
    def __init__(self, args, split, classes=None):
        self.dataset = args.dataset
        if self.dataset == "ptbxl":
            task = TASKS[args.task]
            folder, name = SPLITS / "ptbxl" / task, f"ptbxl_{task}"
            column, start = "filename_hr", 6
        elif self.dataset == "csn":
            folder, name = SPLITS / "CSN", "CSN"
            column, start = "ecg_path", 3
        else:
            folder, name = SPLITS / "CPSC2018", "CPSC2018"
            column, start = "filename", 7

        if split == "train":
            directory = {"ptbxl": ROOT / "ptbxl", "csn": ROOT / "downstream" / "chapman",
                         "cpsc2018": CPSC}[self.dataset]
            if not directory.is_dir():
                raise SystemExit(f"Data directory not found: {directory}. Check ECG_DATA_ROOT.")

        path = folder / f"{name}_{split}.csv"
        if path.resolve() != path:
            raise ValueError(f"Expected original split CSV, got a symlink: {path}")
        frame = pd.read_csv(path)
        if split == "train":
            if args.ratio != 100:
                frame, _ = train_test_split(frame, train_size=args.ratio / 100, random_state=42)
            if self.dataset == "csn":
                before = len(frame)
                bad = frame[column].str.rsplit("/", n=1).str[-1].isin(["JS01052.mat", "JS01052"])
                frame = frame.loc[~bad]
                print(f"[CSN] sampled={before} removed_JS01052={before-len(frame)} train={len(frame)}",
                      flush=True)

        names = list(frame.columns[start:])
        if split == "train":
            self.classes = names
        else:
            if classes is None or sorted(names) != sorted(classes):
                raise ValueError(f"Label mismatch in {path}: expected {classes}, found {names}")
            self.classes = classes
        self.labels = frame.loc[:, self.classes].to_numpy()
        self.paths = frame[column].astype(str).tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        raw = self.paths[idx]
        if self.dataset == "csn":
            record = (ROOT / "downstream" / raw.lstrip("/")).with_suffix("")
            ecg = _read_csn(record)
        else:
            if self.dataset == "ptbxl":
                record = ROOT / "ptbxl" / raw
            else:
                record = _cpsc_records()[Path(raw).name]
            signal, fields = wfdb.rdsamp(str(record))
            ecg = normalize_wfdb_units_to_mV(signal.T.astype(np.float32), fields["units"])

        if not np.isfinite(ecg).all():
            raise ValueError(f"Non-finite ECG in {record}")
        valid = min(ecg.shape[1], 5000)
        mask = torch.zeros(5000, dtype=torch.float32)
        mask[:valid] = 1
        x = torch.from_numpy(stageb_input_calibrate(ecg))
        x[[4, 5]] = x[[5, 4]]
        return x, mask, torch.from_numpy(self.labels[idx]).float()
