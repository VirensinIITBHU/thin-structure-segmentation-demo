"""Build public/data.json and images from the local demo assets (not needed to serve the site).
Usage: python tools/build_site.py /path/to/solar-filament-demo"""
import json, shutil, sys
from pathlib import Path

import cv2
import numpy as np

src, out = Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "public"
sys.path.insert(0, str(src))
import app, diagrams                      # noqa: E402
from app_core import stats                # noqa: E402

images = []
for i, m in enumerate(app.meta):
    ex = m["id"]
    img = cv2.imread(str(src / f"examples/{ex}.jpg"), 0)
    shutil.copy(src / f"examples/{ex}.jpg", out / f"img/{ex}.jpg")
    shutil.copy(src / f"examples/{ex}_thumb.jpg", out / f"img/{ex}_thumb.jpg")
    masks = {k: cv2.imread(str(src / f"examples/{ex}_{k}.png"), 0) > 0 for k in ("gt", "native", "resized")}
    for k, v in masks.items():
        cv2.imwrite(str(out / f"img/{ex}_{k}.png"), v.astype(np.uint8) * 255, [cv2.IMWRITE_PNG_BILEVEL, 1])
    scores, fil = {}, {}
    for k in ("native", "resized"):
        p, g = masks[k], masks["gt"]
        tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
        scores[k] = [tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)]
        fil[k] = [r[1:] for r in stats(masks[k].astype(np.uint8))]
    # zoom targets: annotated filaments, largest first
    n, _, st, cen = cv2.connectedComponentsWithStats(masks["gt"].astype(np.uint8), 8)
    order = sorted(range(1, n), key=lambda j: -st[j, cv2.CC_STAT_AREA])
    images.append({"id": ex, "source": m["source"], "scores": scores, "filaments": fil,
                   "targets": [[int(cen[j][0]), int(cen[j][1])] for j in order]})


def table(head, rows):
    return ("<div class=scroll><table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")


def md(text):
    """The small Markdown subset used in the app's text: headings, bullets, bold, pipe tables."""
    import re
    html, lines, i = [], text.strip().split("\n"), 0
    bold = lambda s: re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    while i < len(lines):
        l = lines[i]
        if l.startswith("## "):
            html.append(f"<h3>{l[3:]}</h3>"); i += 1
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([bold(c.strip()) for c in lines[i].strip("|").split("|")]); i += 1
            html.append(table(rows[0], rows[2:]))
        elif l.startswith("- "):
            items = []
            while i < len(lines) and (lines[i].startswith("- ") or lines[i].startswith("  ")):
                if lines[i].startswith("- "): items.append(lines[i][2:])
                else: items[-1] += " " + lines[i].strip()
                i += 1
            html.append("<ul>" + "".join(f"<li>{bold(x)}</li>" for x in items) + "</ul>")
        elif not l.strip():
            i += 1
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("## ", "|", "- ")):
                para.append(lines[i]); i += 1
            html.append(f"<p>{bold(' '.join(para))}</p>")
    return "".join(html)


res, fmt = app.res, app.fmt
results = md(app.how_we_compare()) + "<p><b>Preliminary:</b> one random seed per model, except one FIVES model with two. Test-set values at threshold 0.5. ★ = shown in the demo.</p>"
for ds in ["MAGFiLO (solar filaments)", "FIVES (retinal vessels)"]:
    live = ("ours", "ours_resized")
    runs = sorted((r for r in res["runs"] if r["dataset"] == ds),
                  key=lambda r: live.index(r["model"]) if r["model"] in live else 9)
    results += f"<h3>{ds}</h3>" + table(["Model", "Seed"] + [c for _, c in app.COLS],
        [[app.NAMES[r["model"]] + (" ★" if ds.startswith("MAG") and r["model"] in live else ""), r["seed"]]
         + [fmt(r.get(k)) for k, _ in app.COLS] for r in runs])
names = {"pixel_recall_thin": "Thin-pixel recall", "boundary_f1": "Boundary F1", "global_iou": "IoU"}
results += "<h3>FIVES: native minus 512 px, at matched mask width</h3><p>95% bootstrap interval over test images, not over training seeds.</p>"
results += table(["Comparison", "Metric", "Operating point", "Difference (points)", "95% CI"],
    [[r["comparison"], names[r["metric"]], r["mode"], f"{100*float(r['diff']):+.1f}",
      f"[{100*float(r['ci_low']):.1f}, {100*float(r['ci_high']):.1f}]"] for r in res["matched"] if r["diff"] not in ("", "nan")])
results += "<h3>Thickening the ground truth barely changes clDice</h3><p>Ground-truth masks dilated by k pixels and scored against themselves (training images).</p>"
results += table(["Dataset", "k", "IoU", "Boundary F1", "clDice", "Recall 0-2 px"],
    [[d, r["k"], fmt(r["global_iou"]), fmt(r["boundary_f1"]), fmt(r["cldice"]), fmt(r["width_recall_0-2px"])]
     for d, rows in res["dilation"].items() for r in rows])
results += "<h3>Resolution ceiling: ground truth downsampled and upsampled back</h3>"
results += table(["Dataset", "Size (px)", "Best possible IoU", "Best possible recall 0-2 px"],
    [[d, r["k"], fmt(r["global_iou"]), fmt(r["width_recall_0-2px"])] for d, rows in res["oracle"].items() for r in rows])

about = md(app.ABOUT.replace("## What is deployed here", "## What this demo shows")
           .replace("- Inference on CPU without test-time augmentation; regions under 64 px are removed.",
                    "- Predictions shown here were computed ahead of time without test-time augmentation; regions under 64 px are removed."))
models = "<p>Seven training setups on five architectures. The demo shows the two ResNet34-UNet models.</p>" + diagrams.HTML.replace("the two live models", "the two demo models")
json.dump({"images": images, "results": results, "about": about, "models": models},
          open(out / "data.json", "w"))
print(len(images), "images")
