"""Draw still pictures in one run: each model loads once, then draws all its requests. Runs on a
CUDA GPU (a Nebius Serverless AI Job).

usage: python batch.py <requests.json> <out_dir>
requests.json: [{"name", "model" ("sana" or "zimage"), "prompt", "negative", "width", "height",
                 "steps", "guidance", "seed"}, ...]
Writes <out_dir>/<name>.png for each request, and <out_dir>/report.json with the time to load each
model and the time each picture took. A picture already in <out_dir> is not drawn again.
"""

import gc
import json
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from diffusers import SanaPipeline, ZImagePipeline

MODELS = {
    "sana": (
        "Efficient-Large-Model/Sana_1600M_1024px_diffusers",  # pragma: allowlist secret
        "ac0da2ff55fbe434795be0dce883042e4d49e2fc",  # pragma: allowlist secret
    ),
    "zimage": (
        "Tongyi-MAI/Z-Image",
        "04cc4abb7c5069926f75c9bfde9ef43d49423021",  # pragma: allowlist secret
    ),
}


def load(name: str):
    model, revision = MODELS[name]
    if name == "zimage":
        return ZImagePipeline.from_pretrained(
            model, revision=revision, torch_dtype=torch.bfloat16
        ).to("cuda")
    pipe = SanaPipeline.from_pretrained(
        model, revision=revision, variant="fp16", torch_dtype=torch.float16
    ).to("cuda")
    pipe.text_encoder.to(torch.bfloat16)  # in fp16 these two give black pictures
    pipe.vae.to(torch.bfloat16)
    return pipe


@contextmanager
def staged(out: Path) -> Iterator[Path]:
    """Write to local disk first, then copy once: a mounted bucket takes no seeks or renames."""
    with tempfile.NamedTemporaryFile(suffix=out.suffix) as tmp:
        yield Path(tmp.name)
        shutil.copyfile(tmp.name, out)


def write_json(path: Path, data: dict) -> None:
    with staged(path) as local:
        local.write_text(json.dumps(data, indent=1))


def main() -> None:
    requests = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {"stills": {}}
    report.setdefault("models", {})
    report["gpu"] = torch.cuda.get_device_name(0)
    started = time.time()
    for name in sorted({request["model"] for request in requests}):
        todo = [
            r for r in requests if r["model"] == name and not (out / f"{r['name']}.png").is_file()
        ]
        if not todo:
            continue
        began = time.time()
        pipe = load(name)
        pipe.set_progress_bar_config(disable=True)
        model, revision = MODELS[name]
        report["models"][name] = {
            "model": model,
            "revision": revision,
            "load_s": round(time.time() - began, 1),
        }
        for request in todo:
            draw(pipe, request, out, report)
            write_json(report_path, report)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    report["total_s"] = round(time.time() - started, 1)
    write_json(report_path, report)
    print(json.dumps(report), flush=True)


def draw(pipe, request: dict, out: Path, report: dict) -> None:
    began = time.time()
    image = pipe(
        prompt=request["prompt"],
        negative_prompt=request["negative"],
        width=request["width"],
        height=request["height"],
        num_inference_steps=request["steps"],
        guidance_scale=request["guidance"],
        generator=torch.Generator(device="cuda").manual_seed(request["seed"]),
    ).images[0]
    with staged(out / f"{request['name']}.png") as local:
        image.save(local)
    took = round(time.time() - began, 2)
    report["stills"][request["name"]] = {"generate_s": took, "model": request["model"]}
    print(f"{request['name']}: {took} s", flush=True)


if __name__ == "__main__":
    main()
