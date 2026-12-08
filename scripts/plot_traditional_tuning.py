"""Generate the traditional-model validation tuning figure from saved metrics.

Run: python scripts/plot_traditional_tuning.py
Requires only Python's standard library; writes a vector SVG.
"""
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / "results/metrics" / path).read_text())


def main():
    lr, svm, rf = (load(p) for p in (
        "logistic_regression.json", "svm/tuning.json", "random_forest_tuning.json"))
    winner = next(t["trial"] for t in rf["validation_trials"]
                  if t["hyperparameters"] == rf["selected_hyperparameters"])
    panels = [
        ("(a) Logistic regression", [(t["C"], t["validation_f1"]) for t in lr["training"]["trials"]], lr["training"]["selected_C"], True),
        ("(b) Linear SVM", [(t["c"], t["f1"]) for t in svm["validation_trials"]], svm["selected_c"], True),
        ("(c) Random forest", [(t["trial"], t["validation_f1"]) for t in rf["validation_trials"]], winner, False),
    ]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="350" viewBox="0 0 1080 350">',
           '<rect width="1080" height="350" fill="white"/>',
           '<g font-family="Arial, sans-serif" font-size="14" fill="#202124">']

    def line(x1, y1, x2, y2, color="#202124"):
        out.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}"/>')

    def label(x, y, value, anchor="middle"):
        out.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}">{escape(str(value))}</text>')

    for i, (title, trials, selected, log_scale) in enumerate(panels):
        trials = sorted(trials)
        xs, ys = zip(*trials)
        assert len(set(xs)) == len(xs) and selected in xs
        assert all(0 <= y <= 1 for y in ys)
        assert math.isclose(dict(trials)[selected], max(ys))
        left, right, top, bottom = 70 + i * 335, 370 + i * 335, 52, 270
        transform = math.log10 if log_scale else float
        xmin, xmax = transform(min(xs)), transform(max(xs))
        x = lambda v: left + 12 + (right-left-24)*(transform(v)-xmin)/(xmax-xmin)
        y = lambda v: bottom - (bottom-top)*(v-.62)/.06
        label((left+right)/2, 27, title)
        for tick in (.62, .63, .64, .65, .66, .67, .68):
            line(left, y(tick), right, y(tick), "#dddddd")
            if i == 0:
                label(left-8, y(tick)+5, f"{tick*100:.0f}", "end")
        line(left, top, left, bottom)
        line(left, bottom, right, bottom)
        for v in xs:
            line(x(v), bottom, x(v), bottom+4)
            label(x(v), bottom+20, f"{v:g}")
        if log_scale:
            points = " ".join(f"{x(a):.2f},{y(b):.2f}" for a,b in trials)
            out.append(f'<polyline points="{points}" fill="none" stroke="#2166ac" stroke-width="2"/>')
        for a,b in trials:
            color = "#c44e16" if a == selected else "#2166ac"
            if log_scale:
                out.append(f'<circle cx="{x(a):.2f}" cy="{y(b):.2f}" r="{6 if a==selected else 4}" fill="{color}"/>')
            else:
                out.append(f'<rect x="{x(a)-9:.2f}" y="{y(b):.2f}" width="18" height="{bottom-y(b):.2f}" fill="{color}"/>')
        label((left+right)/2, 316, "Regularisation C (log scale)" if log_scale else "Randomised-search trial")
    out.append('<text x="17" y="161" transform="rotate(-90 17 161)" text-anchor="middle">Validation F1 (%)</text>')
    out.append('<circle cx="445" cy="337" r="5" fill="#c44e16"/><text x="457" y="342">Selected configuration</text></g></svg>')
    output = ROOT / "results/figures/traditional_hyperparameter_tuning.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(out) + "\n")
    print(output)


if __name__ == "__main__":
    main()
