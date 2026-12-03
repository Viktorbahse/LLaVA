import json
import random
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import torch
from PIL import Image
from tqdm import tqdm

from model import CLIP_Feature_Extractor

DATA_DIR = Path("data")
OUT_DIR = Path("data")

TRAIN_RATIO = 0.8

TRAIN_SIZE = 10000
VAL_SIZE = 1000

SEED = 42

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CACHE_DIR = OUT_DIR / "clip_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 


def load_coco_captions(captions_path: Path) -> tuple[dict[int, str], dict[int, list[str]]]:
    with open(captions_path, encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img["file_name"] for img in coco["images"]}
    captions_by_image: dict[int, list[str]] = {}
    for ann in coco["annotations"]:
        captions_by_image.setdefault(ann["image_id"], []).append(ann["caption"])

    return images, captions_by_image


def load_llava_instructions(path: Path) -> dict[int, list[list[dict]]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    result: dict[int, list[list[dict]]] = {}
    for sample in data:
        stem = Path(sample["image"]).stem
        try:
            img_id = int(stem.split("_")[-1])
        except ValueError:
            continue
        result.setdefault(img_id, []).append(sample["conversations"])

    return result


def make_record(
    img_id: int,
    file_name: str,
    captions: dict[int, list[str]],
    instructions: dict[int, list[list[dict]]],
) -> dict:
    return {
        "img_id": img_id,
        "path": f"train2014/{file_name}",
        "captions": captions.get(img_id, []),
        "instructions": instructions.get(img_id, []),
    }


def cache_features_to_lance(records, extractor, lance_uri, batch_size=256):
    if lance_uri.exists():
        import shutil
        shutil.rmtree(lance_uri, ignore_errors=True)

    for i in tqdm(range(0, len(records), batch_size), desc=f"Кэш {lance_uri.name}"):
        batch = records[i:i + batch_size]
        images, ids = [], []
        for rec in batch:
            p = DATA_DIR / rec["path"]
            if p.exists():
                images.append(Image.open(p).convert("RGB"))
                ids.append(rec["img_id"])
        if not images:
            continue

        feats = extractor.extract_features(images, DEVICE)   
        flat = np.concatenate([f.flatten().cpu().numpy() for f in feats]).astype(np.float32)

        table = pa.Table.from_arrays(
            [
                pa.array(ids, type=pa.int64()),
                pa.FixedSizeListArray.from_arrays(
                    pa.array(flat, type=pa.float32()),
                    list_size=49 * 768,
                ),
            ],
            ["img_id", "features"],
        )
        lance.write_dataset(
            table, str(lance_uri),
            mode="overwrite" if not lance_uri.exists() else "append",
        )


def main() -> None:
    images, captions = load_coco_captions(DATA_DIR / "annotations" / "captions_train2014.json")
    instructions = load_llava_instructions(DATA_DIR / "llava_instruct_150k.json")

    images = {i: fn for i, fn in images.items() if i in instructions}

    image_ids = sorted(images.keys())
    random.Random(SEED).shuffle(image_ids)

    n_train = int(len(image_ids) * TRAIN_RATIO)
    train_ids = image_ids[:n_train]
    val_ids = image_ids[n_train:]

    
    train_data = [make_record(i, images[i], captions, instructions) for i in train_ids][:TRAIN_SIZE] 
    val_data = [make_record(i, images[i], captions, instructions) for i in val_ids][:VAL_SIZE] 

    extractor = CLIP_Feature_Extractor(model_name=CLIP_MODEL_NAME)

    train_lance_uri = CACHE_DIR / "train.lance"
    val_lance_uri = CACHE_DIR / "val.lance"

    cache_features_to_lance(train_data, extractor, train_lance_uri)
    cache_features_to_lance(val_data, extractor, val_lance_uri)

    train_meta = extractor.get_metadata(train_lance_uri)
    val_meta = extractor.get_metadata(val_lance_uri)

    for rec in train_data:
        rec["_feature_cache"] = train_meta
    for rec in val_data:
        rec["_feature_cache"] = val_meta

    with open(OUT_DIR / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False)
    with open(OUT_DIR / "val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False)


if __name__ == "__main__":
    main()