"""Show what remains after choosing a route, using the locked reader results."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def chart(report):
    rates = report["metrics"]["strict"]["accuracy"]
    if report["primary"]["puzzles"] != 16384:
        raise ValueError("use the complete 16,384-layout comparison")
    timings = report["timing_ms"]
    rows = (("early", "Energy", "available_42"), ("short", "Individual reader", "available_42"),
            ("archive", "Energy", "available"), ("private", "Individual reader", "available"))
    ink, gray = "#13344a", "#496574"
    absent, missed, grid = "#106f68", "#ad4e27", "#d5e0e5"
    output = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="546" viewBox="0 0 1060 546" role="img">',
              '<title>Why does the solver still get mazes wrong?</title>',
              '<desc>Errors per 1,000 decisions on generated mazes, grouped by the absence of a shortest route or failure to pick an available one. Same eight attempts for every policy.</desc>',
              '<rect width="1060" height="546" fill="white"/>',
              '<g font-family="Helvetica,Arial,sans-serif">']

    def label(x, y, value, size=17, color=ink, align="start", bold=400):
        output.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{align}" fill="{color}" '
                      f'font-size="{size}" font-weight="{bold}">{value}</text>')

    def bar(x, y, w, h, color):
        output.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')

    label(35, 40, "Why does the solver still get mazes wrong?", 28, bold=700)
    label(35, 69, "Errors per 1,000 decisions on 16,384 unseen mazes. Each policy uses the same eight attempts.", 17, gray)
    for x, color, reason in [(35, absent, "No shortest route among the guesses"),
                             (419, missed, "A shortest route was available but passed over")]:
        bar(x, 94, 17, 17, color)
        label(x + 25, 109, reason, 16, color, bold=600)
    left = 243
    width = 568
    upper = 10 * math.ceil(max((100 - rates[name]["pct"]) for name, _, _ in rows))
    scale = width / upper
    for v in range(0, upper + 1, 10):
        pos = left + scale * v
        bar(pos, 147, 1, 282, grid)
        label(pos, 141, v, 14, gray, "middle")
    label(904, 141, "Errors", 15, gray, "end", 600)
    label(1022, 141, "Solved", 15, gray, "end", 600)
    for k, (name, title, pool) in enumerate(rows):
        y = 197 + 51 * k + 50 * (k // 2)
        if k % 2 == 0:
            label(35, y - 25, "42 steps · 8 answers" if k == 0 else "168 steps · 24 answers", 17, ink, bold=700)
        pct = rates[name]["pct"]
        none = 10 * (100 - rates[pool]["pct"])
        wrong = 10 * (rates[pool]["pct"] - pct)
        if min(none, wrong) < 0:
            raise ValueError("accuracy exceeds availability")
        label(35, y + 14, title, 17)
        bar(left, y - 9, none * scale, 32, absent)
        bar(left + none * scale, y - 9, wrong * scale, 32, missed)
        for start, n, color in [(0, none, absent), (none, wrong, missed)]:
            wide = n * scale > 51
            x = left + (start + (0.5 if wide else 1) * n) * scale
            label(x if wide else x + 7, y + 13, f"{n:.1f}", 16,
                  "white" if wide else color, "middle" if wide else "start", 600)
        label(904, y + 14, f"{none + wrong:.1f}", 17, ink, "end", 600)
        label(1022, y + 14, f"{pct:.2f}%", 18, ink, "end", 600)
    bar(35, 451, 990, 1, grid)
    short, full = [mean(x[key] for x in timings) for key in ("short", "archive")]
    label(35, 481, f"Time per maze was {short:.1f} ms for the 42-step reader and {full:.1f} ms for 168-step energy selection.", 17, ink, bold=600)
    label(35, 511, "One GH200, batch 16. Mean over fixed fits, with one reader per deployment. Values rounded separately.", 16, gray)
    output.append("</g></svg>")
    return "\n".join(output) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.write_text(chart(json.loads(args.source.read_text())))
