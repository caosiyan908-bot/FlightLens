"""Build standalone review pages from a directory of aerial images."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from predict import CACHE, ROOT, WEIGHTS, setup, infer

sys.path.insert(0, str(ROOT / "v2/tools"))
from scheduler import images_at
from review import prepare_photo, PAGE

WEB = ROOT / "v2/web"


def sha(content):
    return hashlib.sha256(content).hexdigest()


def classify(boxes, cut):
    selected = [box + [0] for box in boxes if box[4] >= cut[int(box[5])]]
    return selected, len(boxes) - len(selected)


def page(items, size, config):
    # Reuse the offline editor; v4 does not use the v2 risk regressor.
    html = (WEB / "index.html").read_text(encoding="utf8")
    code = (WEB / "ui.js").read_text(encoding="utf8")
    if 'value="risk"' not in html or '初筛预估错漏' not in code:
        raise ValueError("Unexpected editor version")
    html = html.replace('<option value="risk">模型风险 ↓', '<option value="empty">无框优先')
    code = "\n".join('  $("explain").textContent=data.hint+" · 弱候选 "+r.weak+" 个";'
                     if "初筛预估错漏" in line else line for line in code.splitlines())
    code = code.replace("if(items.length)openItem(0);", "if(items.length)openItem(visible()[0]);")
    label = "标准" if config["profile"] == "standard" else "低误报"
    p, v = config["cut"]
    data = dict(items=items, demo=False, size=size, policy=sha(json.dumps(config).encode()),
                hint=f'{label} · 输入 {config["size"]} · 人 ≥ {p} / 车 ≥ {v} · 弱候选为 0.05 起且低于各自阈值')
    data["batch"] = sha(json.dumps(data, sort_keys=True).encode())
    html = html.replace("{{STYLE}}", (WEB / "ui.css").read_text(encoding="utf8"))
    return html.replace("{{CODE}}", code).replace("{{DATA}}", json.dumps(data).replace("<", r"\u003c"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", type=Path)
    ap.add_argument("--profile", choices=["standard", "precise"], default="standard")
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("Use --batch >= 1")
    paths = sorted(images_at(args.images).values())
    CACHE.mkdir(parents=True, exist_ok=True)
    policy = CACHE / "policy.json"
    if not policy.exists():
        policy = ROOT / "v4/results/policy.json"
    plan = json.loads(policy.read_text())
    if sha(WEIGHTS.read_bytes()) != plan["checkpoint"]:
        raise ValueError("Calibrate your weights on val before generating a review batch")
    cfg = dict(checkpoint=plan["checkpoint"], profile=args.profile, size=plan["size"],
               cut=plan["profiles"][args.profile], device=args.device)
    net = setup(WEIGHTS, args.device)
    import tempfile
    out = Path(tempfile.mkdtemp(dir=CACHE, prefix="review-"))
    (out / "settings.json").write_text(json.dumps(cfg, indent=2))
    for start in range(0, len(paths), PAGE):
        rows = []
        for k in range(start, min(len(paths), start + PAGE), args.batch):
            group = paths[k:min(k + args.batch, start + PAGE)]
            raw = [p.read_bytes() for p in group]
            predictions = infer(net, raw, cfg["size"], args.device)
            for path, data, (wh, boxes) in zip(group, raw, predictions, strict=True):
                keep, weak = classify(boxes, cfg["cut"])
                rows.append(dict(name=path.name, wh=wh, sha=sha(data), rank=start+len(rows)+1,
                                 boxes=keep, weak=weak, empty=int(not keep),
                                 thumbnail=prepare_photo(path, wh)))
        dest = out / f"review-{start//PAGE+1:03}.html"
        dest.write_text(page(rows, len(paths), cfg), encoding="utf8")
        print(dest, flush=True)


if __name__ == "__main__":
    main()
