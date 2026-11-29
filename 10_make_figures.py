"""Figures (PNG + PDF) and LaTeX tables for the report, from whatever results exist.

    python 10_make_figures.py            -> results/figures/*.png|pdf, results/figures/tables.tex
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from accel.model import LAYER_TYPES
from accel.utils import base_parser, load_json

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.markersize": 4, "savefig.dpi": 300, "savefig.bbox": "tight",
})
COL = (3.5, 2.3)   # one IEEE column


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}")


def fig_e1(rdir, out):
    r = load_json(rdir / "e1_precision.json")["variants"]
    fig, ax = plt.subplots(figsize=COL)
    for i, (name, v) in enumerate(r.items()):
        bss = sorted(int(b) for b in v["latency"])
        ax.plot(bss, [v["latency"][str(b)]["median_ms"] for b in bss], marker="o", color=SERIES[i], label=name)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(bss, [str(b) for b in bss])
    ax.set_xlabel("Batch size (128-token sequences)")
    ax.set_ylabel("Median latency (ms)")
    ax.legend(frameon=False)
    save(fig, out, "e1_latency")


def fig_stage2(rdir, out):
    s2 = load_json(rdir / "stage2_sensitivity.json")
    layers = [l["name"] for l in s2["layers"]]
    shorts = [l["short"] for l in s2["layers"]]
    types = [s.split(".")[1] for s in shorts]
    if "fp16_24" in s2["results"]:            # E3 bar chart
        dl = [s2["results"]["fp16_24"][n]["delta_loss"] for n in layers]
        fig, ax = plt.subplots(figsize=(7.16, 2.2))
        x = np.arange(len(layers))
        for ti, t in enumerate(LAYER_TYPES):
            idx = [i for i, tt in enumerate(types) if tt == t]
            ax.bar(x[idx], [dl[i] for i in idx], width=0.8, color=SERIES[ti], label=t, linewidth=0)
        blocks = sorted({int(s.split(".")[0][1:]) for s in shorts})
        ax.set_xticks([i * 6 + 2.5 for i in range(len(blocks))], [f"Block {b}" for b in blocks])
        ax.set_ylabel(r"$\Delta L$ (nats/sentence)")
        ax.axhline(0, color=TEXT2, linewidth=0.6)
        ax.legend(ncol=6, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
        save(fig, out, "e3_sensitivity_2of4")
    opts = [o for o in ("fp16_24", "int8", "int8_24") if o in s2["results"]]
    if len(opts) > 1:                          # Stage 2 heatmap (single-hue sequential)
        m = np.array([[max(0.0, s2["results"][o][n]["delta_loss"]) for n in layers] for o in opts])
        fig, ax = plt.subplots(figsize=(7.16, 1.4))
        im = ax.imshow(m, aspect="auto", cmap="Blues", interpolation="nearest")
        ax.set_yticks(range(len(opts)), opts)
        ax.set_xticks([i * 6 + 2.5 for i in range(len(layers) // 6)], [f"B{i}" for i in range(len(layers) // 6)])
        ax.grid(False)
        fig.colorbar(im, ax=ax, label=r"$\Delta L$", pad=0.01)
        save(fig, out, "stage2_heatmap")


def fig_e4(rdir, out):
    runs = [r for r in load_json(rdir / "e4_sparse_gemm.json")["runs"] if "speedup" in r]
    if not runs:
        return
    backends = sorted({r["backend"] for r in runs})
    shapes = list(dict.fromkeys(r["shape"] for r in runs))
    fig, axes = plt.subplots(1, len(backends), figsize=(3.5 * len(backends), 2.3), squeeze=False, sharey=True)
    for ax, be in zip(axes[0], backends):
        for si, sh in enumerate(shapes):
            pts = sorted((r["batch_size"], r["speedup"]) for r in runs if r["backend"] == be and r["shape"] == sh)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=SERIES[si], label=sh)
        ax.axhline(1.0, color=TEXT2, linewidth=0.8, linestyle="--")
        ax.set_xscale("log", base=2)
        bss = sorted({r["batch_size"] for r in runs})
        ax.set_xticks(bss, [str(b) for b in bss])
        ax.set_xlabel("Batch size")
        ax.set_title(f"backend: {be}", loc="left", color=TEXT, pad=2)
    axes[0][0].set_ylabel("Speedup of 2:4 over dense")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(shapes), frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    save(fig, out, "e4_sparse_speedup")


def fig_stage3(rdir, out):
    s3 = load_json(rdir / "stage3_assign.json")
    fig, ax = plt.subplots(figsize=COL)
    for passed, color, marker, label in [(True, SERIES[0], "o", "passes both criteria"),
                                         (False, SERIES[1], "x", "fails a criterion")]:
        pts = [e for e in s3["sweep"] if e["passed"] == passed]
        ax.scatter([e["storage_mb"] for e in pts], [e["measured_delta_loss"] for e in pts],
                   color=color, marker=marker, s=28, label=label)
        groups = {}   # several eps_L values can give the same assignment: label them together
        for e in pts:
            groups.setdefault((round(e["storage_mb"], 4), round(e["measured_delta_loss"], 6)), []).append(e["eps_L"])
        for (x, y), eps in groups.items():
            ax.annotate("$\\varepsilon_L$=" + ", ".join(str(v) for v in eps), (x, y),
                        textcoords="offset points", xytext=(4, 3), fontsize=6, color=TEXT2)
    ax.set_xlabel("Theoretical storage of target layers (MB)")
    ax.set_ylabel(r"Measured $\Delta L$ (nats/sentence)")
    ax.legend(frameon=False)
    save(fig, out, "stage3_sweep")


def fig_final(rdir, out):
    r = load_json(rdir / "final_benchmark.json")["models"]
    names = list(r)
    panels = [("Validation accuracy (%)", [100 * r[n]["validation"]["accuracy"] for n in names]),
              ("Target-layer storage (MB)", [r[n]["target_storage_mb"] for n in names])]
    lat = [r[n]["latency"].get("32", {}).get("median_ms") if isinstance(r[n]["latency"], dict) else None
           for n in names]
    if any(v is not None for v in lat):
        panels.append(("Latency, batch 32 (ms)", [v if v is not None else 0 for v in lat]))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 2.0))
    for ax, (title, vals) in zip(axes, panels):
        ax.bar(range(len(names)), vals, color=SERIES[0], width=0.6)
        ax.set_xticks(range(len(names)), [n.replace("uniform_", "u_") for n in names], rotation=30, ha="right")
        ax.set_title(title, loc="left", color=TEXT)
        if title.startswith("Validation"):
            ax.set_ylim(max(0, min(vals) - 5), 100)
        for i, v in enumerate(vals):
            if title.startswith("Latency") and lat[i] is None:
                ax.text(i, 0, "n/a", ha="center", va="bottom", fontsize=6, color=TEXT2)
    save(fig, out, "final_comparison")


def tables(rdir, out):
    lines = ["% generated by 10_make_figures.py", ""]
    p = rdir / "e1_precision.json"
    if p.exists():
        r = load_json(p)["variants"]
        bss = sorted(int(b) for b in next(iter(r.values()))["latency"])
        lines += [r"\begin{tabular}{@{}l" + "c" * (2 + len(bss)) + "@{}}", r"\toprule",
                  "Variant & Val.\\ acc.\\ (\\%) & Alloc.\\ (MB) & " +
                  " & ".join(f"bs {b} (ms)" for b in bss) + r" \\", r"\midrule"]
        for n, v in r.items():
            mem = v["memory"]["allocated_mb"]
            lines.append(f"{n.replace('_', ' ')} & {100 * v['validation']['accuracy']:.2f} & "
                         f"{'-' if mem is None else f'{mem:.0f}'} & " +
                         " & ".join(f"{v['latency'][str(b)]['median_ms']:.2f}" for b in bss) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
    p = rdir / "e4_sparse_gemm.json"
    if p.exists():
        runs = [x for x in load_json(p)["runs"] if "speedup" in x]
        if runs:
            lines += [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
                      r"Backend & Shape & Batch & Dense (ms) & 2:4 (ms) & Speedup \\", r"\midrule"]
            for x in runs:
                lines.append(f"{x['backend']} & {x['shape'].replace('->', '$\\to$')} & {x['batch_size']} & "
                             f"{x['dense_ms']:.3f} & {x['sparse_ms']:.3f} & {x['speedup']:.2f}$\\times$ \\\\")
            lines += [r"\bottomrule", r"\end{tabular}", ""]
    p = rdir / "final_benchmark.json"
    if p.exists():
        r = load_json(p)["models"]
        lines += [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
                  r"Model & Val.\ acc.\ (\%) & Storage (MB) & Alloc.\ (MB) & bs 32 (ms) \\", r"\midrule"]
        for n, v in r.items():
            lat = v["latency"].get("32", {}).get("median_ms") if isinstance(v["latency"], dict) else None
            mem = v["memory"]["allocated_mb"]
            lines.append(f"{n.replace('_', ' ')} & {100 * v['validation']['accuracy']:.2f} & "
                         f"{v['target_storage_mb']:.1f} & {'-' if mem is None else f'{mem:.0f}'} & "
                         f"{'n/a' if lat is None else f'{lat:.2f}'} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
    (out / "tables.tex").write_text("\n".join(lines))
    print("  tables.tex")


def main():
    args = base_parser(__doc__).parse_args()
    rdir = Path(args.results)
    out = rdir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for fn, needed in [(fig_e1, "e1_precision.json"), (fig_stage2, "stage2_sensitivity.json"),
                       (fig_e4, "e4_sparse_gemm.json"), (fig_stage3, "stage3_assign.json"),
                       (fig_final, "final_benchmark.json")]:
        if (rdir / needed).exists():
            fn(rdir, out)
        else:
            print(f"  (skipping {fn.__name__}: {needed} not found)")
    tables(rdir, out)


if __name__ == "__main__":
    main()
