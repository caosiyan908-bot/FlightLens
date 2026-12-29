"""Regenerate the offline report and the GitHub preview from the published counts."""
import json
from check import ROOT, load, main as audit

V = ROOT / "v4"


def render():
    evidence = {k: load(k) for k in ("test", "reserve", "timing")}
    template = (V / "web/report.html").read_text(encoding="utf8")
    body = json.dumps(evidence, separators=(",", ":")).replace("<", r"\u003c")
    (V / "FlightLens.html").write_text(template.replace("__DATA__", body), encoding="utf8")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="288" viewBox="0 0 960 288">',
             '<rect width="960" height="288" rx="14" fill="#10293c"/>',
             '<g font-family="Arial,sans-serif" fill="#e8f2f5">',
             '<text x="32" y="43" font-size="24" font-weight="bold">FlightLens</text>',
             '<text x="925" y="42" text-anchor="end" font-size="16">VisDrone test-dev  /  1,610 images  /  IoU 0.50</text>']
    for x, metric, title in [(32, "small_recall", "Small object recall"),
                             (345, "precision", "Precision"), (660, "f1", "F1 score")]:
        parts.append(f'<text x="{x}" y="92" font-size="19" font-weight="bold">{title}</text>')
        for index, (profile, label, color) in enumerate([
            ("base", "640", "#91a4b9"), ("standard", "1600", "#5cdec7"),
            ("precise", "1600 HC", "#8dbafa")
        ]):
            v = evidence["test"]["profiles"][profile][metric]
            y = 132 + index * 39
            parts.extend([f'<text x="{x}" y="{y}" font-size="15">{label}</text>',
                          f'<rect x="{x+72}" y="{y-12}" width="132" height="12" rx="4" fill="#254056"/>',
                          f'<rect x="{x+72}" y="{y-12}" width="{1.32*v:.3f}" height="12" rx="4" fill="{color}"/>',
                          f'<text x="{x+271}" y="{y}" text-anchor="end" font-size="16">{v:.2f}%</text>'])
    parts.append('<text x="32" y="260" fill="#b3c9d6" font-size="15">Same YOLO11n checkpoint   /   640 and 1600 at 0.25   /   HC = higher cutoffs for person (0.56) and vehicle (0.52)</text></g></svg>')
    (V / "results/compare.svg").write_text("\n".join(parts) + "\n", encoding="utf8")


if __name__ == "__main__":
    audit()
    render()
