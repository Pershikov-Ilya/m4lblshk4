import argparse
import hashlib
import json
import os
import time
from urllib.request import Request, urlopen
from model_catalog import MODELS, REPOSITORIES


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def download_file(url, target, expected_size=None):
    if target.is_file() and expected_size and target.stat().st_size == expected_size:
        return
    partial = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "LocalOCR-UniversityProject/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urlopen(Request(url, headers=headers), timeout=45) as response:
                append = offset > 0 and response.status == 206
                with partial.open("ab" if append else "wb") as stream:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        stream.write(chunk)
            if expected_size and partial.stat().st_size != expected_size:
                raise OSError(f"Incomplete download: {target.name}")
            partial.replace(target)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def download_repository(repository, folder):
    api_url = f"https://huggingface.co/api/models/{repository}?blobs=true"
    with urlopen(Request(api_url, headers={"User-Agent": "LocalOCR-UniversityProject/1.0"}), timeout=45) as response:
        metadata = json.load(response)
    revision = metadata["sha"]
    extensions = (".json", ".yml", ".jinja", ".pdiparams", ".safetensors", ".model")
    for item in metadata["siblings"]:
        name = item["rfilename"]
        if "/" in name or not (name.endswith(extensions) or name == "LICENSE"):
            continue
        print(f"  {name}", flush=True)
        target = folder / name
        download_file(f"https://huggingface.co/{repository}/resolve/{revision}/{name}", target, item.get("size"))
        checksum = item.get("lfs", {}).get("sha256")
        if checksum and digest(target) != checksum:
            raise RuntimeError(f"SHA-256 mismatch: {target}")
    return revision


def prepare(engine):
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    MODELS.mkdir(parents=True, exist_ok=True)
    sources = {}
    if engine in ("all", "easyocr"):
        import easyocr
        print("Downloading EasyOCR models", flush=True)
        easyocr.Reader(["ru", "en"], gpu=False, model_storage_directory=str(MODELS),
                       user_network_directory=str(MODELS / "user_network"),
                       download_enabled=True, verbose=False)
    keys = []
    if engine in ("all", "ppocrv5", "paddleocrvl"):
        keys.extend(("detector", "recognizer"))
    if engine in ("all", "paddleocrvl"):
        keys.append("vl")
    if keys:
        for key in keys:
            repository, folder = REPOSITORIES[key]
            print(f"Downloading {repository}", flush=True)
            revision = download_repository(repository, folder)
            sources[key] = {"repository": repository, "revision": revision}
    target = MODELS / "manifest.json"
    previous = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    sources = {**previous.get("sources", {}), **sources}
    print("Calculating model checksums", flush=True)
    files = {path.relative_to(MODELS).as_posix(): {"bytes": path.stat().st_size, "sha256": digest(path)}
             for path in sorted(MODELS.rglob("*")) if path.is_file()
             and ".cache" not in path.parts and path.suffix in (".pth", ".safetensors", ".pdiparams", ".json", ".yml", ".model", ".jinja")
             and path != target}
    target.write_text(json.dumps({"sources": sources, "files": files}, indent=2), encoding="utf-8")
    print("Models ready for offline use", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Загрузка моделей для последующей работы без интернета")
    parser.add_argument("--engine", choices=["all", "easyocr", "ppocrv5", "paddleocrvl"], default="all")
    args = parser.parse_args()
    prepare(args.engine)


if __name__ == "__main__":
    main()
