import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score

from scripts.reporting import arm, NAMES, select

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "figure.constrained_layout.use": True})


def render(profile, records):
    dest = Path("figures")/profile
    dest.mkdir(parents=True, exist_ok=True)
    catalog = {}
    def save(fig, name):
        for ext in ("pdf", "svg", "png"):
            fig.savefig(dest/f"{name}.{ext}", dpi=320, bbox_inches="tight")
        plt.close(fig)
        catalog[name] = "generated"

    def diagram(name, title, nodes):
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.set_title(title, pad=12)
        for j, text in enumerate(nodes):
            y, i = divmod(j, 3)
            x = [0.16, 0.50, 0.84][i if not y else 2-i]
            h = .77-y*.5
            ax.text(x, h, text, transform=ax.transAxes, ha="center", va="center",
                    color="white", bbox=dict(boxstyle="round,pad=0.8", fc="#145466" if not y else "#35416d", ec="none"))
            if j:
                dx = 0 if i == 0 else (0.12 if not y else -0.12)
                dy = -.14 if not i else 0
                ax.annotate("", (x-dx,h-dy), (old[0]+dx,old[1]+dy), xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#d26939"))
            old = (x,h)
        save(fig, name)

    by = {arm(r["config"]): r for r in records if r["config"]["seed"] == 42}
    focus = by.get("B10")
    if focus:
        c = focus["config"]
        diagram("01_architecture", "Selective recurrence over observed history",
                [f'{c["history"]} s mono audio\n+ visual cues', "Modality projections\n+ availability masks",
                 "Reliability weighting\n+ motion features", f'Top {100*c["budget"]:.0f}% in time order\n+ auxiliary loss in training',
                 "Bidirectional GRU\nsequence embedding", f'Four sigmoid heads\n{c["horizon"]} ms horizon'])
    stats = records[0]["stats"]
    diagram("02_pipeline", "Naturalistic interaction processing",
            [f'{sum(r["conversations"] for r in stats)} paired clips\nlocal processing', "Group split\nbefore windows",
             "Mono mixing\n+ waveform corruption", "Audio and visual frames\ntrain-only normalization",
             "VAD targets held apart\nfrom model input", "Validation thresholds\npaired evaluation"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for i,row in enumerate(stats):
        ax.bar(np.arange(4)+(i-1)*.25, [100*row[k]/row["windows"] for k in NAMES],
               width=.24, label=row["split"])
    ax.set(xticks=np.arange(4), xticklabels=["Hold","Shift","Overlap onset","Short listener"],
           title="Natural positive-window frequencies", ylabel="Positive windows (%)")
    ax.legend(frameon=False)
    save(fig, "03_prevalence")

    for name, metric, names in [("04_macro_f1","macro_f1",["B0","B1","B2","B3","B7","B10"]),
                                ("05_rare","rare_ap",["B0","B1","B2","B3","B7","B10"]),
                                ("11_modalities","rare_ap",["B10","B10 modality=audio","B10 modality=visual"])]:
        if name.startswith("11") and not all(k in by for k in names):
            continue
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        for k in names:
            if k in by:
                m = by[k]["metrics"]
                order = sorted(m, key=lambda s: 100 if s=="clean" else float(s))
                ax.plot(order, [m[s][metric] for s in order], "o-", label=k)
        ax.set(title="Matched histories across acoustic conditions · seed 42",
               ylabel=metric.replace("_"," ").upper(), xlabel="SNR (dB) and clean reference")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
        save(fig, name)

    for name, field, label in [("06_privacy","epsilon","Generator epsilon"),
                                ("07_budget","budget","Selected frames (%)"),
                                ("08_latency","median_ms","Batch-one median (ms)")]:
        points = []
        for k,r in by.items():
            if "0" not in r["metrics"]:
                continue
            if field == "median_ms" and k not in ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B10"):
                continue
            if field == "budget" and k not in ("B3", "B7", "B10") and not k.startswith("B7 "):
                continue
            if field == "epsilon":
                if r["config"].get("variance", "learned") != "learned":
                    continue
                x = r["generator"].get("epsilon")
            elif field == "budget":
                x = r["metrics"]["0"].get("update_rate")
                x = x*100 if x is not None else None
            else:
                x = r["efficiency"][field]
            if x is not None:
                points.append((x, r["metrics"]["0"]["rare_ap"], k))
        if len({v[0] for v in points}) < 2:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for x,y,k in points:
            if field == "budget":
                continue
            ax.scatter(x,y, s=35, color="#147366" if field=="epsilon" else None)
            if field != "epsilon":
                ax.annotate(k, (x,y), xytext=(4,3), textcoords="offset points", fontsize=8)
        ax.margins(.12)
        if field == "budget":
            # Several policies can share both a budget and nearly the same AP.
            # Group the B7 sweep and reserve space outside the data for labels.
            groups = {}
            for x, y, k in points:
                key = k.split(" budget=")[0].replace("gate=", "")
                groups.setdefault(key, []).append((x, y))
            for i, (key, xy) in enumerate(sorted(groups.items())):
                ax.scatter(*zip(*xy), s=46, marker="os^DXvP<>"[i % 9], label=key, zorder=3)
            ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False, fontsize=9)
            best, curve = -1, []
            for x,y,k in sorted(points, key=lambda z:(z[0],-z[1])):
                if y > best:
                    best = y
                    curve.append((x,y))
            ax.plot(*zip(*curve), "--", color="#277867")
        ax.set(xlabel=label, ylabel="Rare-event mean AP", title="0 dB mono · seed 42")
        save(fig, name)

    if focus:
        with np.load(Path(focus["folder"])/"0.npz") as d:
            y,p,mask = d["y"], d["p"], d["mask"]
            ix = np.flatnonzero(y[:, 2:].any(1))
            if len(ix):
                i = ix[0]
                same = np.flatnonzero(d["ids"] == d["ids"][i])
                idx = same[(same >= i-5) & (same <= i+5)]
                hz = len(mask[i])/c["history"]
                time = (d["times"][idx] - d["times"][i])/hz
                fig, (top, ax) = plt.subplots(2,1,figsize=(7.5,4.4))
                top.imshow(mask[idx], aspect="auto", interpolation="nearest", cmap="Blues",
                           extent=(-c["history"],0,time[-1]+.25,time[0]-.25))
                top.set(title="B10 selected frames near a positive window · 0 dB",
                        xlabel="Seconds before each forecast", ylabel="Cut offset (s)")
                for j in (2,3):
                    ax.plot(time, p[idx,j], "o-", label=NAMES[j])
                    sel = y[idx,j] > 0
                    ax.scatter(time[sel], np.zeros(sum(sel)), marker="x", s=64, color=f"C{j-2}")
                ax.set(xlabel="Forecast cut offset (s) · crosses mark positive horizons", ylabel="Probability")
                ax.legend(frameon=False)
                save(fig, "09_gates")
            fig, axes = plt.subplots(1, 4, figsize=(9,2.5))
            fig2, (a,b) = plt.subplots(1, 2, figsize=(8,3.5))
            for j, (ax,k) in enumerate(zip(axes, NAMES)):
                info = focus["metrics"]["0"]["labels"][k]
                mat = np.array(info["confusion"])
                ax.imshow(mat, cmap="Blues")
                for (i,l), v in np.ndenumerate(mat):
                    ax.text(l,i,str(v),ha="center",va="center",color="white" if v>mat.max()/2 else "black")
                ax.set(xticks=[0,1], yticks=[0,1], xlabel="Prediction", title=k)
                pr,re,_ = precision_recall_curve(y[:,j],p[:,j])
                a.plot(re, pr, label=k)
                _,confidence,frequency = np.array(info["calibration"]).T
                b.plot(confidence,frequency,"o-")
            axes[0].set_ylabel("Observed")
            a.set(xlabel="Recall",ylabel="Precision", title="B10 at 0 dB")
            a.legend(fontsize=8, frameon=False)
            b.plot([0,1],[0,1],"k--")
            b.set(xlabel="Mean probability",ylabel="Fraction positive", title="Reliability")
            save(fig, "10_confusions")
            save(fig2, "13_calibration")
            groups = np.unique(d["units"])
            if len(groups)>=3 and all(k in by for k in ("B3","B7","B10")):
                fig, ax = plt.subplots(figsize=(8, 3.6))
                for j, k in enumerate(("B3","B7","B10")):
                    with np.load(Path(by[k]["folder"])/"0.npz") as other:
                        values = []
                        for group in groups:
                            sel = other["units"] == group
                            yt, est = other["y"][sel,2:], other["p"][sel,2:]
                            values.append(average_precision_score(yt, est) if yt.sum(0).min()>0 else np.nan)
                        ax.scatter(np.arange(1,len(groups)+1)+(j-1)*.15, values, label=k, s=20)
                ax.set(title="Generalization across unseen groups · 0 dB · seed 42",
                       ylabel="Rare-event mean AP", xlabel="Anonymous evaluation group (missing if either target absent)")
                ax.legend(frameon=False)
                save(fig, "12_groups")
    for n, reason in [(6,"multiple privacy budgets"),(11,"matched modalities"),(12,"independent transfer comparison")]:
        if not any(k.startswith(f"{n:02d}") for k in catalog):
            catalog[str(n)] = "pending "+reason
    (dest/"index.json").write_text(json.dumps(catalog,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="pilot")
    profile = parser.parse_args().profile
    render(profile, select(profile))
