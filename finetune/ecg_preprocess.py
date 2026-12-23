import numpy as np


_UNIT_SCALE_TO_MV = {
    "mv": 1.0,
    "milliv": 1.0,
    "millivolt": 1.0,
    "millivolts": 1.0,
    "uv": 1.0 / 1000.0,
    "microv": 1.0 / 1000.0,
    "microvolt": 1.0 / 1000.0,
    "microvolts": 1.0 / 1000.0,
    "v": 1000.0,
    "volt": 1000.0,
    "volts": 1000.0,
}


def _normalize_unit_str(unit):
    if unit is None:
        return ""
    s = str(unit).strip().lower()
    s = s.replace("\u03bc", "u").replace("\u00b5", "u")
    s = s.replace(" ", "")
    while s and s[-1] in ".,;":
        s = s[:-1]
    return s


def _to_units_list(units):
    if units is None:
        return None
    if isinstance(units, np.ndarray):
        return units.tolist()
    if isinstance(units, (list, tuple)):
        return list(units)
    return [units]


def normalize_wfdb_units_to_mV(record_T, units):
    if not isinstance(record_T, np.ndarray) or record_T.ndim != 2:
        raise ValueError("record_T must be a 2D numpy array shaped (12, N).")

    n_leads = record_T.shape[0]
    units_list = _to_units_list(units)
    if units_list is None or len(units_list) == 0:
        raise ValueError("WFDB units missing.")
    if len(units_list) == 1 and n_leads > 1:
        units_list = units_list * n_leads
    if len(units_list) != n_leads:
        raise ValueError(
            f"WFDB units length mismatch: got {len(units_list)} for {n_leads} leads."
        )

    normalized_units = [_normalize_unit_str(u) for u in units_list]
    if any(u == "" for u in normalized_units):
        raise ValueError("WFDB units missing or empty.")
    if len(set(normalized_units)) != 1:
        raise ValueError(f"WFDB units mixed across leads: {units_list}")

    unit_key = normalized_units[0]
    scale = _UNIT_SCALE_TO_MV.get(unit_key)
    if scale is None:
        raise ValueError(f"Unsupported WFDB unit: {unit_key}")

    record = record_T.astype(np.float32, copy=False)
    if scale != 1.0:
        record = record * float(scale)
    return record.astype(np.float32, copy=False)


def stageb_input_calibrate(ecg):
    if ecg.ndim != 2 or ecg.shape[0] != 12:
        raise ValueError(f"Expected 12 leads, got {ecg.shape}")
    ecg = ecg[:, :5000]
    if ecg.shape[1] < 5000:
        ecg = np.pad(ecg, ((0, 0), (0, 5000 - ecg.shape[1])))
    return np.clip(ecg, -10.0, 10.0).astype(np.float32, copy=False)
