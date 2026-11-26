"""finetune DistilBERT (Sanh et al., 2019) for 3-class review sentiment
run after sentiment.py as it reuses the exact same train/val/test splits from results/splits
usage:
    python distilbert.py                     #defaults
    python distilbert.py --max-train 60000 --epochs 3 --max-len 256
best epoch is chosen by validation macro-F1 and test predictions are added to predictions.csv as the "distilbert" column
"""
import argparse
import json
import os
import random
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup)
from sentiment import RESULTS, SPLITS, evaluate_all, log

class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.enc=tok(list(texts), truncation=True, max_length=max_len)
        self.labels=list(labels)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        item={k: v[i] for k, v in self.enc.items()}
        item["labels"]=int(self.labels[i])
        return item

def make_loader(ds, tok, batch, shuffle):
    def collate(batch_items):
        labels=torch.tensor([b.pop("labels") for b in batch_items])
        out=tok.pad(batch_items, return_tensors="pt")
        out["labels"]=labels
        return out
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, collate_fn=collate)

@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    preds=[]
    for batch in loader:
        batch={k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, enabled=amp):
            logits=model(**{k: v for k, v in batch.items() if k != "labels"}).logits
        preds.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--max-train", type=int, default=30000, help="balanced subsample of the training split (0=all)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp=device.type=="cuda"
    log(f"DistilBERT args: {vars(args)} | device={device}")
    if device.type=="cpu":
        log("WARNING: no GPU found, this will be very slow. Use Colab or a GPU.")
    train=pd.read_csv(os.path.join(SPLITS, "train.csv"), keep_default_na=False)
    val=pd.read_csv(os.path.join(SPLITS, "val.csv"), keep_default_na=False)
    test=pd.read_csv(os.path.join(SPLITS, "test.csv"), keep_default_na=False)
    if args.max_train and args.max_train < len(train):
        per=args.max_train // 3
        train=(train.groupby("label", group_keys=False)
                 .sample(n=per, random_state=args.seed))
    log(f"DistilBERT training on {len(train)} reviews; val={len(val)}, test={len(test)}")
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3,
        id2label={0: "negative", 1: "neutral", 2: "positive"},
        label2id={"negative": 0, "neutral": 1, "positive": 2}).to(device)
    tr_loader=make_loader(ReviewDataset(train["text"], train["label"], tok, args.max_len), tok, args.batch, True)
    va_loader=make_loader(ReviewDataset(val["text"], val["label"], tok, args.max_len), tok, args.batch * 2, False)
    te_loader=make_loader(ReviewDataset(test["text"], test["label"], tok, args.max_len), tok, args.batch * 2, False)
    no_decay=["bias", "LayerNorm.weight"]
    groups=[
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt=torch.optim.AdamW(groups, lr=args.lr)
    total=len(tr_loader) * args.epochs
    sched=get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    scaler=torch.amp.GradScaler("cuda", enabled=amp)
    best_f1, best_state, history=-1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t, running=time.time(), 0.0
        for step, batch in enumerate(tr_loader, 1):
            batch={k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=amp):
                loss=model(**batch).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running+=loss.item()
            if step % 200==0:
                log(f"  epoch {epoch} step {step}/{len(tr_loader)} loss={running / step:.4f}")
        val_f1=f1_score(val["label"].values, predict(model, va_loader, device, amp), average="macro")
        history.append({"epoch": epoch, "train_loss": running / len(tr_loader), "val_macro_f1": val_f1, "seconds": time.time() - t})
        log(f"Epoch {epoch}: train loss={running / len(tr_loader):.4f}, "
            f"val macro-F1={val_f1:.4f} ({time.time() - t:.0f}s)")
        if val_f1 > best_f1:
            best_f1=val_f1
            best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_pred=predict(model, te_loader, device, amp)
    pred_path=os.path.join(RESULTS, "predictions.csv")
    preds=pd.read_csv(pred_path)
    assert (preds["y_true"].values==test["label"].values).all(), \
        "Test split mismatch: rerun sentiment_pipeline.py first"
    preds["distilbert"]=test_pred
    preds.to_csv(pred_path, index=False)
    params_path=os.path.join(RESULTS, "best_params.json")
    params=json.load(open(params_path)) if os.path.exists(params_path) else {}
    params["distilbert"]={**vars(args), "best_val_macro_f1": best_f1, "train_size": len(train), "history": history}
    json.dump(params, open(params_path, "w"), indent=2)
    pd.DataFrame(history).to_csv(os.path.join(RESULTS, "distilbert_history.csv"), index=False)
    evaluate_all(pred_path)

if __name__=="__main__":
    main()
