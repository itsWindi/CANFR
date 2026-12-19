"""Stage 2 for real data: CLIP embeddings + anchors + scalers -> cached features.

Usage: python scripts/extract_features.py --data_dir data --out_dir features --model openai/clip-vit-base-patch32
Requires `transformers` and `pillow` (and internet access to fetch the CLIP weights the first time).
NOTE: this CLIP path could not be executed in the authoring sandbox (no access to the model hub);
      everything downstream of it is tested on the synthetic benchmark.
"""
import _path, argparse, json, os
import numpy as np, torch
from PIL import Image
from dnft.data import featurize, save_scalers, save_split
ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data"); ap.add_argument("--out_dir", default="features")
ap.add_argument("--model", default="openai/clip-vit-base-patch32"); ap.add_argument("--batch", type=int, default=128)
a = ap.parse_args()
from transformers import CLIPModel, CLIPProcessor
dev = "cuda" if torch.cuda.is_available() else "cpu"
clip = CLIPModel.from_pretrained(a.model).to(dev).eval(); proc = CLIPProcessor.from_pretrained(a.model)
if dev == "cuda": clip = clip.half()
dim = clip.config.projection_dim

@torch.no_grad()
def embed(recs):
    T = np.zeros((len(recs), dim), np.float32); I = np.zeros((len(recs), dim), np.float32); has = np.zeros(len(recs), bool)
    for s in range(0, len(recs), a.batch):
        chunk = recs[s:s + a.batch]
        tin = proc.tokenizer([r["title"] for r in chunk], padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
        T[s:s + len(chunk)] = clip.get_text_features(**tin).float().cpu().numpy()
        ims, ix = [], []
        for k, r in enumerate(chunk):
            p = os.path.join(a.data_dir, "images", f"{r['id']}.jpg")
            if r.get("image_ok") and os.path.exists(p):
                try: ims.append(Image.open(p).convert("RGB")); ix.append(k)
                except Exception: pass
        if ims:
            px = proc.image_processor(ims, return_tensors="pt")["pixel_values"].to(dev)
            px = px.half() if dev == "cuda" else px
            e = clip.get_image_features(pixel_values=px).float().cpu().numpy()
            for k, v in zip(ix, e): I[s + k] = v; has[s + k] = True
        print(f"\r{s + len(chunk)}/{len(recs)}", end="", flush=True)
    print(); return T, I, has

scalers = None
for split in ("train", "val", "test"):          # train first: scalers are fitted on train only
    recs = [json.loads(l) for l in open(os.path.join(a.data_dir, f"{split}_records.jsonl"))]
    T, I, has = embed(recs)
    feats, scalers = featurize(recs, T, I, has, scalers)
    save_split(a.out_dir, split, feats, [r["title"] for r in recs])
save_scalers(a.out_dir, scalers); print("features written to", a.out_dir)
