#!/usr/bin/env python
"""Train baseline or quality-augmentation ResNet-18; test split is never used here."""
import argparse, json, random, time, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score
from tqdm import tqdm
import torchvision

from galaxylens.data import Galaxy10H5Dataset
from galaxylens.labels import CLASS_NAMES
from galaxylens.model import build_model, choose_device
from galaxylens.transforms import build_transform

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/raw/Galaxy10_DECals.h5")
p.add_argument("--splits", default="data/splits/split_seed42.json")
p.add_argument("--out", default="artifacts/checkpoints/baseline_best.pt")
p.add_argument("--reports", default="reports/baseline")
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--workers", type=int, default=2)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--weight-decay", type=float, default=1e-4)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--device", default="auto")
p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--quality-augmentation", action="store_true")
p.add_argument("--disturbed-sampling-weight", type=float, default=1.0)
p.add_argument("--patience", type=int, default=4)
p.add_argument("--class-balanced-loss", action="store_true")
args = p.parse_args()

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
device = choose_device(args.device)
splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
train_ds = Galaxy10H5Dataset(args.data, splits["indices"]["train"],
    build_transform(training=True, quality_augmentation=args.quality_augmentation))
val_ds = Galaxy10H5Dataset(args.data, splits["indices"]["validation"], build_transform(training=False))
generator = torch.Generator().manual_seed(args.seed)

if args.disturbed_sampling_weight < 1.0:
    raise ValueError("Disturbed sampling weight must be >= 1.0.")

if args.disturbed_sampling_weight > 1.0:
    disturbed_idx = CLASS_NAMES.index("Disturbed Galaxies")
    sample_weights = torch.ones(len(train_ds), dtype=torch.double)
    sample_weights[torch.as_tensor(np.asarray(train_ds.labels) == disturbed_idx)] = (
        args.disturbed_sampling_weight
    )
    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_ds),
        replacement=True,
        generator=generator,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=train_sampler,
        num_workers=args.workers, pin_memory=(device.type == "cuda")
    )
    print(
        f"Weighted sampling enabled: Disturbed Galaxies weight="
        f"{args.disturbed_sampling_weight}"
    )
else:
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        generator=generator
    )

val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=(device.type == "cuda"))
model = build_model(pretrained=args.pretrained).to(device)
if args.class_balanced_loss:
    train_labels = np.asarray(train_ds.labels, dtype=np.int64)
    class_counts = np.bincount(train_labels, minlength=len(CLASS_NAMES))

    class_weights = np.sqrt(
        len(train_labels) / (len(CLASS_NAMES) * class_counts)
    )

    class_weights = class_weights / class_weights.mean()
    class_weights = torch.tensor(
        class_weights, dtype=torch.float32, device=device
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    print("Class-balanced loss enabled")
    for name, count, weight in zip(CLASS_NAMES, class_counts, class_weights.cpu().tolist()):
        print(f"{name:40s} count={count:5d} weight={weight:.4f}")
else:
    criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
report_dir = Path(args.reports); report_dir.mkdir(parents=True, exist_ok=True)
best_f1, best_epoch, stale = -1.0, 0, 0
history = []
start = time.time()

def evaluate(loader):
    model.eval(); truths=[]; preds=[]; loss_sum=0.0; count=0
    with torch.no_grad():
        for x,y in loader:
            x=x.to(device); y=y.to(device)
            logits=model(x); loss=criterion(logits,y)
            loss_sum += loss.item()*len(y); count += len(y)
            truths.extend(y.cpu().tolist()); preds.extend(logits.argmax(1).cpu().tolist())
    return loss_sum/max(count,1), float(f1_score(truths,preds,average="macro",zero_division=0))

for epoch in range(1, args.epochs+1):
    model.train(); running=0.0; seen=0
    loop=tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
    for x,y in loop:
        x=x.to(device, non_blocking=True); y=y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits=model(x); loss=criterion(logits,y); loss.backward(); optimizer.step()
        running += loss.item()*len(y); seen += len(y)
        loop.set_postfix(train_loss=f"{running/max(seen,1):.4f}")
    val_loss,val_f1=evaluate(val_loader)
    row={"epoch":epoch,"train_loss":running/max(seen,1),"val_loss":val_loss,"val_macro_f1":val_f1}
    history.append(row); print(row)
    if val_f1 > best_f1:
        best_f1=val_f1; best_epoch=epoch; stale=0
        torch.save({
            "model_state_dict":model.state_dict(),
            "class_names":list(CLASS_NAMES),
            "num_classes":len(CLASS_NAMES),
            "architecture":"torchvision_resnet18",
            "image_size":224,
            "normalization":{"mean":[0.485,0.456,0.406],"std":[0.229,0.224,0.225]},
            "training_config":vars(args),
            "quality_augmentation":bool(args.quality_augmentation),
            "best_epoch":epoch,
            "best_validation_macro_f1":best_f1,
            "split_manifest":args.splits,
            "dataset_path":args.data,
            "environment":{"python":platform.python_version(),"torch":str(torch.__version__),"torchvision":str(torchvision.__version__)},
        },out_path)
    else:
        stale += 1
    if stale >= args.patience:
        print(f"Early stopping after {args.patience} epochs without validation macro-F1 improvement.")
        break

(report_dir/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
summary={"checkpoint":str(out_path),"best_epoch":best_epoch,"best_validation_macro_f1":best_f1,
         "epochs_completed":len(history),"elapsed_seconds":round(time.time()-start,2),
         "device":str(device),"test_set_used_for_selection":False,"history_path":str(report_dir/"history.json")}
(report_dir/"training_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2))
