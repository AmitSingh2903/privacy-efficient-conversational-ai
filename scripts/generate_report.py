import argparse
from pathlib import Path
from scripts.reporting import select, tables, errors, arm, destination
from scripts.generate_figures import render


def report(profile):
    rows = select(profile)
    stats = tables(profile, rows)
    errors(profile, rows)
    render(profile, rows)
    lines = ["# Conversational forecasting results for " + profile, "", "Exploratory estimates on naturalistic training-pool groups.",
             "No independent semantic annotation. AP is averaged over overlap and short listener speech.", "",
             "| Arm | Seed | Clean AP | 0 dB AP | Median ms |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        m = r["metrics"]
        def fmt(s):
            value = m.get(s, {}).get("rare_ap")
            return f"{value:.5f}" if value is not None else "unavailable"
        lines.append(f'| {arm(r["config"])} | {r["config"]["seed"]} | {fmt("clean")} | {fmt("0")} | {r["efficiency"]["median_ms"]:.3f} |')
    lines.extend(["", "Paired analysis status is " + stats["status"] + ". See statistics.json for contrasts.",
                  "Only aggregate results are included. Per-window predictions and training diagnostics stay local."])
    (destination(profile)/"report.md").write_text("\n".join(lines), encoding="utf8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="pilot")
    report(parser.parse_args().profile)
