"""Load a df11pack output in ComfyUI with ComfyUI-DFloat11-Extended's loader, on a GPU,
and generate with one Lumina-Image-2.0 text-to-image workflow, same seed: the BF16 model
(ComfyUI's UNETLoader), df11pack's DF11 file (Extended's DFloat11ModelLoader), then each
again, and the BF16 model with another seed. The images are compared pixel for pixel.
DFloat11 decodes the exact BF16 weights, so DF11 should equal BF16 wherever BF16 equals
itself. The repeat runs are a determinism control only if the server executes them:
start it with --cache-none (ComfyUI otherwise serves an identical prompt from its cache;
the 2026-09-29 run without it did). The other seed must give a different image, so the
comparison is shown to be able to fail.

A running ComfyUI server is driven through its HTTP API (POST /prompt, GET /history).

    python comfyui_load_test.py --url http://127.0.0.1:8188 --bf16 NAME --df11 NAME \
        --clip NAME --vae NAME --out results.json
"""
import argparse, hashlib, io, json, sys, time, urllib.parse, urllib.request

DEADLINE_S = 1800          # one prompt; a hung server fails the run instead of waiting forever

WORKFLOW = {
    "loader": {"class_type": None, "inputs": {}},
    "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": None, "type": "lumina2"}},
    "vae": {"class_type": "VAELoader", "inputs": {"vae_name": None}},
    "shift": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["loader", 0], "shift": 6.0}},
    "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text":
            "You are an assistant designed to generate superior images with the superior degree of "
            "image-text alignment based on textual prompts or user prompts. <Prompt Start> "
            "a red fox sitting in fresh snow at dawn, detailed fur, soft light"}},
    "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text":
            "You are an assistant designed to generate superior images with the superior degree of "
            "image-text alignment based on textual prompts or user prompts. <Prompt Start> blurry"}},
    "latent": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 768, "height": 768, "batch_size": 1}},
    "sample": {"class_type": "KSampler", "inputs": {
        "model": ["shift", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": 20260929, "steps": 20, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple",
        "denoise": 1.0}},
    "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
    "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": None}},
}


def call(url, path, data=None):
    req = urllib.request.Request(url + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def run(url, loader, clip, vae, prefix, seed=None):
    wf = json.loads(json.dumps(WORKFLOW))
    wf["loader"] = loader
    wf["clip"]["inputs"]["clip_name"] = clip
    wf["vae"]["inputs"]["vae_name"] = vae
    wf["save"]["inputs"]["filename_prefix"] = prefix
    if seed is not None:
        wf["sample"]["inputs"]["seed"] = seed
    t0 = time.time()
    pid = call(url, "/prompt", {"prompt": wf})["prompt_id"]
    while True:
        h = call(url, f"/history/{pid}")
        if pid in h:
            break
        if time.time() - t0 > DEADLINE_S:
            return {"ok": False, "status": f"no result after {DEADLINE_S} s", "seconds": round(time.time() - t0, 1)}
        time.sleep(2)
    entry = h[pid]
    status = entry.get("status", {})
    if status.get("status_str") != "success":
        return {"ok": False, "status": status, "seconds": round(time.time() - t0, 1)}
    # ComfyUI reports which nodes it served from its cache; the sampler must have run.
    cached = [n for kind, data in status.get("messages", []) if kind == "execution_cached"
              for n in data.get("nodes", [])]
    img = entry["outputs"]["save"]["images"][0]
    q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
    png = urllib.request.urlopen(f"{url}/view?{q}", timeout=60).read()
    from PIL import Image
    import numpy as np
    px = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return {"ok": True, "sampler_executed": "sample" not in cached, "cached_nodes": cached,
            "file": img["filename"], "seconds": round(time.time() - t0, 1),
            "pixels_sha256": hashlib.sha256(px.tobytes()).hexdigest(), "shape": list(px.shape),
            "mean": float(px.mean()), "_px": px}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--bf16", required=True, help="BF16 model in models/diffusion_models")
    ap.add_argument("--df11", required=True, help="df11pack output in models/diffusion_models")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bf16 = {"class_type": "UNETLoader", "inputs": {"unet_name": a.bf16, "weight_dtype": "default"}}
    df11 = {"class_type": "DFloat11ModelLoader", "inputs": {"dfloat11_model_name": a.df11}}
    runs = {"bf16": run(a.url, bf16, a.clip, a.vae, "bf16"),
            "df11": run(a.url, df11, a.clip, a.vae, "df11"),
            "bf16_again": run(a.url, bf16, a.clip, a.vae, "bf16_again"),
            "df11_again": run(a.url, df11, a.clip, a.vae, "df11_again"),
            "bf16_other_seed": run(a.url, bf16, a.clip, a.vae, "bf16_seed2", seed=20260930)}
    res = {"runs": {k: {x: y for x, y in v.items() if x != "_px"} for k, v in runs.items()}}
    if all(v["ok"] for v in runs.values()):
        px = {k: v["_px"].astype(int) for k, v in runs.items()}

        def cmp(x, y):
            return {"pixels_differing": int((px[x] != px[y]).any(-1).sum()),
                    "max_abs_diff": int(abs(px[x] - px[y]).max()),
                    "same_sha256": runs[x]["pixels_sha256"] == runs[y]["pixels_sha256"]}
        res["compare"] = {f"{x} vs {y}": cmp(x, y) for x, y in (
            ("bf16", "df11"), ("bf16", "bf16_again"), ("df11", "df11_again"),
            ("bf16", "bf16_other_seed"))}
        res["identical"] = res["compare"]["bf16 vs df11"]["same_sha256"]
        # The comparison can fail: another seed must differ.
        res["other_seed_differs"] = not res["compare"]["bf16 vs bf16_other_seed"]["same_sha256"]
        res["all_executed"] = all(v["sampler_executed"] for v in runs.values())
    ok = (all(v["ok"] for v in runs.values()) and res.get("identical") and res.get("other_seed_differs")
          and res.get("all_executed") and res["compare"]["bf16 vs bf16_again"]["same_sha256"]
          and res["compare"]["df11 vs df11_again"]["same_sha256"])
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
