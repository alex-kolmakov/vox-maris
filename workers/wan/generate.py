"""Generate one short clip with Wan 2.2 TI2V-5B, from text and optionally a first frame.

STATUS: unfinished prototype for the AI dive prelude (moved from the old vox-maris-video folder on
2026-11-15). Not called by the pipeline or any test; the shipped prelude is
src/voxmaris/tools/prelude.py. generate.py needs a Wan environment (torch, diffusers) that is not
part of workers/requirements.lock. Do not use for shared videos until the prelude is decided.
Weights: Wan-AI/Wan2.2-TI2V-5B-Diffusers from Hugging Face. To keep them in the data folder run with
HF_HUB_CACHE=$VOXMARIS_DATA/models/huggingface (the weights are not downloaded at present).

usage: python -I generate.py <request.json>
request: prompt, negative, width, height, frames, steps, seed, guidance, out, [image]
Writes the clip as PNG frames into out/ and a report.json with timing.
"""

import json
import sys
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
from PIL import Image

MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def decode(pipe, latents):
    """The pipeline's own decode, in tiles, from saved latents."""
    vae = pipe.vae
    latents = latents.to("mps", dtype=vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(latents)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(latents)
    with torch.no_grad():
        video = vae.decode(latents / std + mean, return_dict=False)[0]
    return pipe.video_processor.postprocess_video(video, output_type="pil")[0]


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    out = Path(request["out"])
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
    kind = WanImageToVideoPipeline if request.get("image") else WanPipeline
    pipe = kind.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16).to("mps")
    pipe.vae.enable_tiling()  # decoding a whole 720p clip at once runs out of GPU memory
    loaded = time.time()
    extra = {}
    if request.get("image"):
        first = Image.open(request["image"]).convert("RGB")
        extra["image"] = first.resize(
            (request["width"], request["height"]), Image.Resampling.LANCZOS
        )
    latents = pipe(
        prompt=request["prompt"],
        negative_prompt=request["negative"],
        width=request["width"],
        height=request["height"],
        num_frames=request["frames"],
        num_inference_steps=request["steps"],
        guidance_scale=request["guidance"],
        generator=torch.Generator(device="cpu").manual_seed(request["seed"]),
        output_type="latent",
        **extra,
    ).frames
    torch.save(latents.cpu(), out / "latents.pt")  # keep the costly part if decoding fails
    frames = decode(pipe, latents)
    for index, frame in enumerate(frames):
        frame.save(out / f"frame_{index:04d}.png")
    report = {
        "model": MODEL,
        "load_s": round(loaded - started, 1),
        "generate_s": round(time.time() - loaded, 1),
        "frames": len(frames),
        "size": [request["width"], request["height"]],
        "steps": request["steps"],
        "seed": request["seed"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
