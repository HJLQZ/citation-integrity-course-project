"""Download public, author-linked experiment assets with resumable transfers."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT
LOCK_FILE = ROOT / "configs" / "assets.lock.json"
LOCK = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
EXPECTED = {asset["url"]: asset for group in LOCK["assets"].values() for asset in group}


def fetch(url: str, destination: Path, retries: int = 6) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if destination.exists():
        return record(url, destination)
    for attempt in range(retries):
        size = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "CitationIntegrityCourseReproduction/1.0"}
        if size:
            headers["Range"] = f"bytes={size}-"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                append = size > 0 and response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
                    raise ValueError("Unexpected Content-Range for resumed transfer")
                if not append:
                    size = 0
                total = int(response.headers.get("Content-Length", 0)) + size
                content_type = response.headers.get("Content-Type", "")
                if "text/html" in content_type and destination.suffix not in {".html", ".txt"}:
                    raise RuntimeError(f"Unexpected HTML response from {url}")
                last_log = time.monotonic()
                with partial.open("ab" if append else "wb") as stream:
                    while block := response.read(8 * 1024 * 1024):
                        stream.write(block)
                        size += len(block)
                        if time.monotonic() - last_log > 30:
                            print(f"{destination.name}: {size:,}/{total:,} bytes", flush=True)
                            last_log = time.monotonic()
                if total and size != total:
                    raise IOError(f"Incomplete transfer {size}/{total}")
            result = record(url, partial)
            partial.replace(destination)
            result["path"] = str(destination)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return result
        except Exception as error:
            print(f"Download attempt {attempt + 1} failed for {destination.name}: {error}", flush=True)
            if attempt + 1 == retries:
                raise
            time.sleep(min(5 * (attempt + 1), 30))
    raise AssertionError("unreachable")


def record(url: str, path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    result = {"url": url, "path": str(path), "bytes": path.stat().st_size,
              "sha256": digest.hexdigest(), "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    expected = EXPECTED.get(url)
    if expected is None:
        raise ValueError(f"Asset URL is absent from the fixed lock file: {url}")
    if result["bytes"] != expected["bytes"] or result["sha256"] != expected["sha256"]:
        raise ValueError(f"Asset size or SHA256 differs from the fixed lock file: {path}")
    return result


def hf_model(repo: str, target: Path, weights: bool) -> list[dict]:
    revision = (LOCK["monot5_revision"] if repo == "castorini/monot5-base-med-msmarco"
                else LOCK["longformer_revision"])
    metadata = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}", timeout=60))
    target.mkdir(parents=True, exist_ok=True)
    (target / "source_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if metadata["sha"] != revision:
        raise ValueError("Hugging Face revision does not match the fixed lock file")
    names = {x["rfilename"] for x in metadata["siblings"]}
    wanted = {"config.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model",
              "tokenizer.json", "vocab.json", "merges.txt", "added_tokens.json", "generation_config.json"}
    if weights:
        wanted.add("model.safetensors" if "model.safetensors" in names else "pytorch_model.bin")
    results = []
    for name in sorted(wanted & names):
        results.append(fetch(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", target / name))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--asset", choices=["checkpoint", "monot5", "tokenizer", "all"], default="all")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.verify_only:
        groups = list(LOCK["assets"]) if args.asset == "all" else [args.asset]
        verified = {name: [record(asset["url"], args.cache / asset["relative_path"])
                           for asset in LOCK["assets"][name]] for name in groups}
        report = {"status": "verified", "assets": verified}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8", newline="")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    jobs = []
    if args.asset in {"checkpoint", "all"}:
        jobs.append(("checkpoint", lambda: [fetch(
            "https://drive.usercontent.google.com/download?id=1fnNiY_ECuOgDt561S6pmc8hzI4rnjn5Y&export=download&confirm=t",
            args.cache / "models" / "bestModel.ckpt")]))
    if args.asset in {"monot5", "all"}:
        jobs.append(("monot5", lambda: hf_model("castorini/monot5-base-med-msmarco", args.cache / "models" / "monot5", True)))
    if args.asset in {"tokenizer", "all"}:
        jobs.append(("tokenizer", lambda: hf_model("allenai/longformer-large-4096", args.cache / "models" / "longformer-tokenizer", False)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(job): name for name, job in jobs}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            result = future.result()
            (ROOT / "sources" / f"asset_manifest_{name}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="")


if __name__ == "__main__":
    main()
