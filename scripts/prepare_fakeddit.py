"""Stage 1 for real data: read Fakeddit TSVs, optionally subsample, download images, write JSONL records.

Usage:
  python scripts/prepare_fakeddit.py --tsv_dir /path/to/fakeddit --out_dir data --max_train 100000 --workers 32

Expected TSV names: multimodal_train.tsv, multimodal_validate.tsv, multimodal_test_public.tsv (tab separated).
Columns used: id, title (or clean_title), image_url, score, num_comments, upvote_ratio, created_utc, domain, 6_way_label
(and 2_way_label / 3_way_label if present). VERIFY the label convention on a few rows: the code assumes
6_way_label == 0 means 'True' (not fake). subreddit / author are intentionally NOT kept (leakage).
"""
import _path, argparse, concurrent.futures as cf, json, os, socket, urllib.request
import pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--tsv_dir", required=True); ap.add_argument("--out_dir", default="data")
ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--max_eval", type=int, default=0)
ap.add_argument("--workers", type=int, default=16); ap.add_argument("--timeout", type=float, default=8.0)
ap.add_argument("--no_download", action="store_true"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
FILES = {"train": "multimodal_train.tsv", "val": "multimodal_validate.tsv", "test": "multimodal_test_public.tsv"}
os.makedirs(os.path.join(a.out_dir, "images"), exist_ok=True); socket.setdefaulttimeout(a.timeout)

def fetch(row):
    path = os.path.join(a.out_dir, "images", f"{row['id']}.jpg")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    try:
        req = urllib.request.Request(row["image_url"], headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=a.timeout).read()
        if len(data) < 500: return False
        open(path, "wb").write(data); return True
    except Exception:
        return False

for split, fn in FILES.items():
    df = pd.read_csv(os.path.join(a.tsv_dir, fn), sep="\t")
    lim = a.max_train if split == "train" else a.max_eval
    if lim and len(df) > lim:
        df = df.sample(lim, random_state=a.seed).reset_index(drop=True)
    title_col = "title" if "title" in df.columns else "clean_title"
    rows = [dict(id=str(r["id"]), title=str(r[title_col]), image_url=str(r.get("image_url", "")), score=float(r.get("score", 0) or 0),
                 num_comments=float(r.get("num_comments", 0) or 0), upvote_ratio=float(r.get("upvote_ratio", 0.5) or 0.5),
                 created_utc=float(r.get("created_utc", 0) or 0), domain=str(r.get("domain", "")),
                 label6=int(r["6_way_label"]), label2=int(r["6_way_label"] != 0),
                 label3=int(min(r["6_way_label"], 2)) if "3_way_label" not in r else int(r["3_way_label"]))
            for _, r in df.iterrows()]
    if not a.no_download:
        with cf.ThreadPoolExecutor(a.workers) as ex:
            ok = list(ex.map(fetch, rows))
    else:
        ok = [os.path.exists(os.path.join(a.out_dir, "images", f"{r['id']}.jpg")) for r in rows]
    for r, o in zip(rows, ok): r["image_ok"] = bool(o)
    with open(os.path.join(a.out_dir, f"{split}_records.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"{split}: {len(rows)} rows, {sum(ok)} images available")
