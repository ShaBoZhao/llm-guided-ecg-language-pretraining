"""Single-GPU linear evaluation of the frozen ECG encoder."""
import argparse
import os
import subprocess
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", required=True, choices=("ptbxl", "csn", "cpsc2018"))
    parser.add_argument("--task", choices=("super", "sub", "form", "rhythm"))
    parser.add_argument("--ratio", required=True, type=int, choices=(1, 10, 100))
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index from nvidia-smi")
    args = parser.parse_args()
    if args.dataset == "ptbxl" and args.task is None:
        parser.error("--dataset ptbxl requires --task")
    if args.dataset != "ptbxl" and args.task is not None:
        parser.error("--task is only valid for ptbxl")
    if args.gpu < 0:
        parser.error("--gpu must be a non-negative physical GPU index")
    return args


def validate_paths():
    variables = ("ECG_DATA_ROOT", "WAVLM_CHECKPOINT")
    missing = [key for key in variables if not os.environ.get(key, "").strip()]
    if missing:
        raise SystemExit("Set the following environment variables before running: " + ", ".join(missing))

    for key in variables:
        try:
            path = Path(os.environ[key]).expanduser()
        except RuntimeError as exc:
            raise SystemExit(f"Cannot expand {key}: {os.environ[key]}") from exc
        if key == "ECG_DATA_ROOT" and not path.is_dir():
            raise SystemExit(f"ECG_DATA_ROOT must point to an existing data directory: {path}")
        if key == "WAVLM_CHECKPOINT" and not path.is_file():
            raise SystemExit(f"WAVLM_CHECKPOINT must point to an existing backbone file: {path}")


def select_gpu(index):
    try:
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Cannot query physical GPU {index} with nvidia-smi: {exc}") from exc

    for line in devices.splitlines():
        number, _, uuid = line.partition(",")
        if number.strip() == str(index) and uuid.strip().startswith("GPU-"):
            os.environ["CUDA_VISIBLE_DEVICES"] = uuid.strip()
            return
    raise SystemExit(f"Physical GPU {index} not found in nvidia-smi")


def main():
    args = parse_args()
    validate_paths()
    select_gpu(args.gpu)

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit(f"Physical GPU {args.gpu} is unavailable to CUDA")
    torch.cuda.set_device(0)
    print(f"GPU {args.gpu} ({os.environ['CUDA_VISIBLE_DEVICES']}): {torch.cuda.get_device_name(0)}",
          flush=True)

    from finetune.cached_probe import run_probe

    run_probe(args)


if __name__ == "__main__":
    main()
