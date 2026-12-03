import json
import math
import random
from pathlib import Path

import lance
import pytorch_lightning as pl
from pytorch_lightning.callbacks import RichProgressBar
import torch
from torch.utils.data import DataLoader, Dataset

from model import LLaVA

VISION   = "openai/clip-vit-base-patch32"
LANGUAGE = "Qwen/Qwen2.5-0.5B-Instruct"

TRAIN_JSON = Path("data/train.json")
VAL_JSON   = Path("data/val.json")
CKPT_DIR   = Path("checkpoints")
CKPT_DIR.mkdir(parents=True, exist_ok=True)

NEUTRAL_SYSTEM = "You are a helpful multimodal assistant."

N1, N2           = 3, 3                
LR_STAGE1        = 1e-3                
LR_STAGE2        = 1e-4                
BATCH_SIZE       = 8
NUM_WORKERS      = 2
SYSTEM_P_TRAIN   = 0.5                 
#DEVICE           = "cuda" if torch.cuda.is_available() else "cpu" 

CAPTION_PROMPTS = [
    "Describe this image in detail.",
    "What is shown in this image?",
    "Describe what you see.",
]

def _conv_to_qa(conv: list[dict]):
    history, q, a = [], None, None
    i = 0
    while i + 1 < len(conv):
        human, gpt = conv[i], conv[i + 1]
        if i + 2 < len(conv):
            history += [{"role": "user",      "content": human["value"]},
                        {"role": "assistant", "content": gpt["value"]}]
        else:
            q, a = human["value"], gpt["value"]
        i += 2
    return history, q, a


class CocoLlavaDataset(Dataset):
    def __init__(self, json_path: Path, stage: int, preload_features: bool = True):
        with open(json_path, encoding="utf-8") as f:
            self.records = json.load(f)

        self.features = self._load_features() if preload_features else None
        self._uri_by_id = {
            rec["img_id"]: rec["_feature_cache"]["lance_uri"]
            for rec in self.records
            if rec.get("_feature_cache")
        }
        self._lance_cache: dict[str, lance.LanceDataset] = {}

        self.samples: list[dict] = []
        if stage == 1:
            self._build_captions()
        elif stage == 2:
            self._build_instructions()
        else:
            raise ValueError(stage)

    def _load_features(self) -> dict[int, torch.Tensor]:
        uris = {rec["_feature_cache"]["lance_uri"]
                for rec in self.records if rec.get("_feature_cache")}
        feats: dict[int, torch.Tensor] = {}
        for uri in uris:
            ds = lance.dataset(uri)
            tbl = ds.to_table(columns=["img_id", "features"])
            ids  = tbl["img_id"].to_pylist()
            vals = tbl["features"].to_pylist()
            for img_id, arr in zip(ids, vals):
                feats[img_id] = torch.tensor(arr, dtype=torch.float32).view(49, 768)
        return feats

    def _lazy_feature(self, img_id: int) -> torch.Tensor:
        uri = self._uri_by_id[img_id]
        if uri not in self._lance_cache:
            self._lance_cache[uri] = lance.dataset(uri)
        ds = self._lance_cache[uri]
        tbl = ds.to_table(columns=["img_id", "features"],
                          filter=f"img_id = {img_id}")
        arr = tbl["features"][0].as_py()
        return torch.tensor(arr, dtype=torch.float32).view(49, 768)

    def _build_captions(self):
        for rec in self.records:
            for cap in rec.get("captions", []):
                if not cap or not isinstance(cap, str):
                    continue
                self.samples.append({
                    "img_id":   rec["img_id"],
                    "question": random.choice(CAPTION_PROMPTS),
                    "answer":   cap,
                    "history":  None,
                })

    def _build_instructions(self):
        for rec in self.records:
            for conv in rec.get("instructions", []):
                history, q, a = _conv_to_qa(conv)
                if not q or not a:
                    continue
                self.samples.append({
                    "img_id":   rec["img_id"],
                    "question": q,
                    "answer":   a,
                    "history":  history or None,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        feat = self.features[s["img_id"]] if self.features \
               else self._lazy_feature(s["img_id"])
        return {
            "img_id":   s["img_id"],
            "question": s["question"],
            "answer":   s["answer"],
            "history":  s["history"],
            "feature":  feat,
        }


def collate_fn(batch):
    return {
        "questions": [b["question"] for b in batch],
        "answers":   [b["answer"]   for b in batch],
        "features":  torch.stack([b["feature"] for b in batch]),
        "histories": [b["history"]  for b in batch],
    }

class LitLLaVA(pl.LightningModule):
    def __init__(
        self,
        visual: str,
        language: str,
        stage: int,
        lr: float,
        n_epochs: int,
        system_p: float = 0.0,
        weight_decay: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["visual", "language"])

        self.stage     = stage
        self.lr        = lr
        self.n_epochs  = n_epochs
        self.system_p  = system_p
        self.wd        = weight_decay

        self.llava = LLaVA(visual, language)
        if stage == 2:
            self.llava.add_lora()

    def _maybe_systems(self, n: int):
        if self.stage == 1 or self.system_p <= 0:
            return None
        return [NEUTRAL_SYSTEM if random.random() < self.system_p else None
                for _ in range(n)]

    def _step(self, batch):
        return self.llava(
            questions=batch["questions"],
            features=batch["features"],
            answers=batch["answers"],
            systems=self._maybe_systems(len(batch["questions"])),
            histories=batch["histories"],
        )

    def training_step(self, batch, batch_idx):
        out = self._step(batch)
        self.log("train_loss", out.loss, prog_bar=True,
                 on_step=True, on_epoch=True, batch_size=len(batch["questions"]))
        return out.loss

    def validation_step(self, batch, batch_idx):
        out = self.llava(
            questions=batch["questions"],
            features=batch["features"],
            answers=batch["answers"],
            systems=None,
            histories=batch["histories"],
        )
        self.log("val_loss", out.loss, prog_bar=True, on_epoch=True,
                 batch_size=len(batch["questions"]))
        return out.loss

    def configure_optimizers(self):
        params = self.llava.trainable_parameters()
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.wd)

        steps_per_epoch = self.trainer.estimated_stepping_batches // self.trainer.max_epochs
        warmup_steps    = max(1, steps_per_epoch // 2)
        total_steps     = self.trainer.estimated_stepping_batches
        cosine_steps    = max(1, total_steps - warmup_steps)

        warmup = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cosine_steps, eta_min=self.lr * 0.01
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            opt, schedulers=[warmup, cosine], milestones=[warmup_steps]
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def _make_loaders(stage: int, batch_size: int, num_workers: int):
    train_ds = CocoLlavaDataset(TRAIN_JSON, stage=stage, preload_features=True)
    val_ds   = CocoLlavaDataset(VAL_JSON,   stage=stage, preload_features=True)

    mp_context = 'spawn' if num_workers > 0 else None

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers,
        multiprocessing_context=mp_context,
        persistent_workers=False, 
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers,
        multiprocessing_context=mp_context,
        persistent_workers=False,
    )
    print(f"[stage {stage}] train={len(train_ds)} val={len(val_ds)}")
    return train_dl, val_dl


def _trainer(stage: int, n_epochs: int) -> pl.Trainer:
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return pl.Trainer(
        max_epochs=n_epochs,
        accelerator="gpu" if num_gpus > 0 else "cpu",
        devices=num_gpus if num_gpus > 0 else 1,
        strategy="ddp_notebook" if num_gpus > 1 else "auto", 
        precision="16-mixed" if num_gpus > 0 else 32,
        log_every_n_steps=5,
        gradient_clip_val=1.0,
        default_root_dir=str(CKPT_DIR / f"stage{stage}"),
        enable_checkpointing=False,   
        callbacks=[RichProgressBar(leave=True)], 
    )


def run_stage1():
    print("=" * 60)
    print("STAGE 1: projector on image-caption pairs")
    print("=" * 60)

    train_dl, val_dl = _make_loaders(1, BATCH_SIZE, NUM_WORKERS)
    model = LitLLaVA(VISION, LANGUAGE, stage=1, lr=LR_STAGE1, n_epochs=N1)

    _trainer(1, N1).fit(model, train_dl, val_dl)

    out = CKPT_DIR / "projector_stage1.pt"
    torch.save(model.llava.projector.state_dict(), out)
    print(f"Saved projector -> {out}")


def run_stage2():
    print("=" * 60)
    print("STAGE 2: projector + LoRA on instructions")
    print("=" * 60)

    train_dl, val_dl = _make_loaders(2, BATCH_SIZE, NUM_WORKERS)
    model = LitLLaVA(
        VISION, LANGUAGE, stage=2,
        lr=LR_STAGE2, n_epochs=N2,
        system_p=SYSTEM_P_TRAIN,
    )

    proj_ckpt = CKPT_DIR / "projector_stage1.pt"
    if proj_ckpt.exists():
        model.llava.projector.load_state_dict(
            torch.load(proj_ckpt, map_location="cpu")
        )
        print(f"Loaded projector from {proj_ckpt}")
    else:
        print(f"WARNING: {proj_ckpt} not found — projector случайный!")

    _trainer(2, N2).fit(model, train_dl, val_dl)

    out_dir = CKPT_DIR / "llava_stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.llava.language_model.language_model.save_pretrained(out_dir / "lora")
    torch.save(model.llava.projector.state_dict(), out_dir / "projector.pt")
    print(f"Saved stage-2 checkpoint -> {out_dir}")


if __name__ == "__main__":
    run_stage1()
    run_stage2()