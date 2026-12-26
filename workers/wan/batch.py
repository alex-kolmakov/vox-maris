"""Render several clips with Wan 2.2 TI2V-5B in one run: the model loads once, then each request
in the list becomes an mp4. Runs on a CUDA GPU (a Nebius Serverless AI Job) or on Apple silicon.

usage: python batch.py <requests.json> <out_dir>
requests.json: [{"name", "prompt", "negative", "width", "height", "frames", "steps", "seed",
                 "guidance", "fps", "image" (optional)}, ...]
`image` is a picture the clip starts from, as a path under /data (the bucket) or a full path.
Writes <out_dir>/<name>.mp4 for each request, and <out_dir>/report.json with the device, the
time to load the model and the time each clip took: what the cost per clip is made of.
A clip already in <out_dir> is not made again, so a run that was stopped carries on.
"""

import json
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
from diffusers.utils import export_to_video
from PIL import Image, ImageOps

MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
REVISION = "b8fff7315c768468a5333511427288870b2e9635"  # pragma: allowlist secret
BUCKET = Path("/data")


@contextmanager
def staged(out: Path) -> Iterator[Path]:
    """Write to local disk first, then copy once to `out`: a mounted bucket takes a file written
    from start to end, not one written by seeking back (an mp4's index) or renamed in place."""
    with tempfile.NamedTemporaryFile(suffix=out.suffix) as tmp:
        yield Path(tmp.name)
        shutil.copyfile(tmp.name, out)


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def first_frame(request: dict) -> Image.Image:
    """The picture a clip starts from, at the clip's own size."""
    with Image.open(BUCKET / request["image"]) as still:
        return ImageOps.fit(still.convert("RGB"), (request["width"], request["height"]))


def main() -> None:
    requests = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {"clips": {}}
    where = device()
    started = time.time()
    vae = AutoencoderKLWan.from_pretrained(
        MODEL, revision=REVISION, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanPipeline.from_pretrained(
        MODEL, revision=REVISION, vae=vae, torch_dtype=torch.bfloat16
    ).to(where)
    from_image = None
    if any(request.get("image") for request in requests):  # the same weights, not a second load
        from_image = WanImageToVideoPipeline(
            tokenizer=pipe.tokenizer,
            text_encoder=pipe.text_encoder,
            vae=pipe.vae,
            scheduler=pipe.scheduler,
            transformer=pipe.transformer,
            expand_timesteps=True,  # how this 5B model takes its first frame
        )
    if where != "cuda":
        pipe.vae.enable_tiling()  # decoding a whole 720p clip at once runs out of memory here
    report.update(
        model=MODEL,
        revision=REVISION,
        device=where,
        gpu=torch.cuda.get_device_name(0) if where == "cuda" else where,
        load_s=round(time.time() - started, 1),
    )
    for request in requests:
        target = out / f"{request['name']}.mp4"
        if target.is_file():
            print(f"{request['name']}: already made", flush=True)
            continue
        began = time.time()
        start = {"image": first_frame(request)} if request.get("image") else {}
        frames = (from_image if start else pipe)(
            **start,
            prompt=request["prompt"],
            negative_prompt=request["negative"],
            width=request["width"],
            height=request["height"],
            num_frames=request["frames"],
            num_inference_steps=request["steps"],
            guidance_scale=request["guidance"],
            generator=torch.Generator(device="cpu").manual_seed(request["seed"]),
        ).frames[0]
        with staged(target) as local:
            export_to_video(frames, str(local), fps=request["fps"])  # fps must be given: default 10
        report["clips"][request["name"]] = {
            "generate_s": round(time.time() - began, 1),
            "frames": len(frames),
            "size": [request["width"], request["height"]],
            "steps": request["steps"],
            "seed": request["seed"],
        }
        _write(report_path, report)
        print(f"{request['name']}: {report['clips'][request['name']]['generate_s']} s", flush=True)
    report["total_s"] = round(time.time() - started, 1)
    _write(report_path, report)
    print(json.dumps(report), flush=True)


def _write(path: Path, data: dict) -> None:
    with staged(path) as local:
        local.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
