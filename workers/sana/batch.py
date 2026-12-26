"""Draw still pictures with Sana in one run: the model loads once, then each request in the list
becomes a png. Runs on a CUDA GPU (a Nebius Serverless AI Job).

usage: python batch.py <requests.json> <out_dir>
requests.json: [{"name", "prompt", "negative", "width", "height", "steps", "guidance", "seed"}, ...]
Writes <out_dir>/<name>.png for each request, and <out_dir>/report.json with the time to load the
model and the time each picture took. A picture already in <out_dir> is not drawn again.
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
from diffusers import SanaPipeline

MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"  # pragma: allowlist secret
REVISION = "ac0da2ff55fbe434795be0dce883042e4d49e2fc"  # pragma: allowlist secret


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
    started = time.time()
    pipe = SanaPipeline.from_pretrained(
        MODEL, revision=REVISION, variant="fp16", torch_dtype=torch.float16
    ).to("cuda")
    pipe.text_encoder.to(torch.bfloat16)  # in fp16 these two give black pictures
    pipe.vae.to(torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    report.update(
        model=MODEL,
        revision=REVISION,
        gpu=torch.cuda.get_device_name(0),
        load_s=round(time.time() - started, 1),
    )
    for request in requests:
        target = out / f"{request['name']}.png"
        if target.is_file():
            print(f"{request['name']}: already drawn", flush=True)
            continue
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
        with staged(target) as local:
            image.save(local)
        report["stills"][request["name"]] = {"generate_s": round(time.time() - began, 2)}
        write_json(report_path, report)
        print(f"{request['name']}: {report['stills'][request['name']]['generate_s']} s", flush=True)
    report["total_s"] = round(time.time() - started, 1)
    write_json(report_path, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
