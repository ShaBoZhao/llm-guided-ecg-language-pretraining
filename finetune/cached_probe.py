import json
import math
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .encoder import CHECKPOINT, load_encoder
from .finetune_dataset import ECGDataset, ROOT
from .wavlm import DIM

OUTPUT = Path(__file__).resolve().parent / "ckpt"
LR = 0.001
WEIGHT_DECAY = 1e-4
EPOCHS = 100
BATCH = 16
FEATURE_BATCH = 32
WORKERS = 8


@torch.no_grad()
def extract(encoder, dataset, split):
    device = next(encoder.parameters()).device
    loader = DataLoader(dataset, batch_size=FEATURE_BATCH, num_workers=WORKERS, pin_memory=True)
    features = torch.empty(len(dataset), DIM, device=device)
    labels = torch.empty(len(dataset), len(dataset.classes), device=device)
    offset = 0
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast("cuda", dtype=dtype):
        for x, mask, y in tqdm(loader, desc=f"encode {split}", mininterval=5):
            z = encoder(x.to(device, non_blocking=True), mask.to(device, non_blocking=True))
            end = offset + len(y)
            features[offset:end].copy_(z)
            labels[offset:end].copy_(y, non_blocking=True)
            offset = end
    if not offset or offset != len(dataset):
        raise ValueError(f"Incomplete {split} cache")
    if not torch.isfinite(features).all() or not torch.isfinite(labels).all():
        raise ValueError(f"Non-finite {split} data")
    return features, labels


def auc_scores(labels, logits):
    scores = logits.float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite logits")
    values = [float(roc_auc_score(y, p)) if y.min() != y.max() else None
              for y, p in zip(labels.T, scores.T)]
    valid = [v for v in values if v is not None]
    if not valid:
        raise ValueError("No class has both positive and negative samples")
    return float(np.mean(valid)), values


def cosine_schedule(optimizer, total_steps):
    def factor(step):
        return 0.5 * (1.0 + math.cos(math.pi * (step / total_steps)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def fit(head, train_cache, val_cache, path):
    x, y = train_cache
    vx, vy = val_cache
    vy = vy.cpu().numpy()
    opt = torch.optim.AdamW([
        {"params": [head.weight], "weight_decay": WEIGHT_DECAY},
        {"params": [head.bias], "weight_decay": 0.0},
    ], lr=LR)
    steps = (len(x) + BATCH - 1) // BATCH
    schedule = cosine_schedule(opt, EPOCHS * steps)
    loss = torch.nn.BCEWithLogitsLoss()
    best = -float("inf")
    for epoch in range(1, EPOCHS + 1):
        head.train()
        order = torch.randperm(len(x), device=x.device)
        batches = x.index_select(0, order).split(BATCH)
        targets = y.index_select(0, order).split(BATCH)
        for xb, yb in zip(batches, targets):
            opt.zero_grad(set_to_none=True)
            loss(head(xb), yb).backward()
            opt.step()
            schedule.step()

        head.eval()
        with torch.no_grad():
            auc, per_class = auc_scores(vy, head(vx))
        if auc > best:
            best = auc
            state = dict(epoch=epoch, val_auc=auc, val_per_class=per_class, linear=head.state_dict())
            pending = path.with_suffix(".tmp")
            torch.save(state, pending)
            pending.replace(path)
        print(f"epoch={epoch} val_auc={auc:.6f} best_val_auc={best:.6f}", flush=True)


def run_probe(args):
    torch.manual_seed(42)
    random.seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = True

    if not CHECKPOINT.is_file():
        raise SystemExit(f"Checkpoint not found: {CHECKPOINT}. Check WAVLM_CHECKPOINT.")
    train = ECGDataset(args, "train")
    name = f"{args.dataset}_{args.task}" if args.task else args.dataset
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=OUTPUT, prefix=f"{name}_r{args.ratio}_"))
    print(f"[OUTPUT] {out}", flush=True)
    print(f"[BACKBONE] {CHECKPOINT}", flush=True)
    classes = train.classes
    encoder = load_encoder().cuda()
    head = torch.nn.Linear(DIM, len(classes)).cuda()
    val = ECGDataset(args, "val", classes)
    path = out / "best_val.pt"
    fit(head, extract(encoder, train, "train"), extract(encoder, val, "val"), path)

    result = torch.load(path, map_location="cpu", weights_only=True)
    head.load_state_dict(result.pop("linear"))
    head.eval()
    print(f"[BEST VAL] epoch={result['epoch']} auc={result['val_auc']:.6f}", flush=True)
    test = ECGDataset(args, "test", classes)
    tx, ty = extract(encoder, test, "test")
    with torch.no_grad():
        result["test_auc"], result["test_per_class"] = auc_scores(ty.cpu().numpy(), head(tx))
    result["classes"] = classes
    result["args"] = dict(vars(args), data_root=str(ROOT), pretrain_path=str(CHECKPOINT),
                          learning_rate=LR,
                          weight_decay=WEIGHT_DECAY, batch_size=BATCH, test_batch_size=FEATURE_BATCH,
                          workers=WORKERS, epochs=EPOCHS)
    result["samples"] = dict(train=len(train), val=len(val), test=len(test))
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
    print(f"[FINAL TEST] auc={result['test_auc']:.6f}", flush=True)
