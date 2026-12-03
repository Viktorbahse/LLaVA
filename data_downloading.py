import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    ("train2014", "train2014.zip", "http://images.cocodataset.org/zips/train2014.zip"),
    ("annotations", "annotations_trainval2014.zip", "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"),
    ("llava_instruct_150k.json", "llava_instruct_150k.json", "https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/main/llava_instruct_150k.json")
}


def download_file(url: str, dest_path: Path, chunk_size: int = 1024 * 1024) -> None:
    with requests.get(url, stream=True, timeout=30) as response:
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        with open(dest_path, "wb") as file, tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            desc=dest_path.name,
            leave=True,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    file.write(chunk)
                    pbar.update(len(chunk))


def unzip_file(zip_path: Path, extract_to: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)
    zip_path.unlink()


def main() -> None:
    for name, filename, url in URLS:
        item = DATA_DIR / name
        dest = DATA_DIR / filename
        if item.exists():
            continue
        download_file(url, dest)
        if name !='llava_instruct_150k.json':
            unzip_file(dest, DATA_DIR)


if __name__ == "__main__":
    main()