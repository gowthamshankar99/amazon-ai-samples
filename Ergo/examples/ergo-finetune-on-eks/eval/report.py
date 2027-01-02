#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Chart the scoring runs side by side, and the training loss, in one report.

  # 1. right after the merge job, before `finetune.sh stop merge`: keep its log and report, locally and in S3
  report.py merge --train-run banking77 --out runs/training-banking77

  # 2. copy the training run's loss logs (and the merge files, if step 1 saved them) from Amazon S3
  report.py collect --train-run banking77 --out runs/training-banking77

  # 3. build the report from any number of run_eval.py folders
  report.py build --runs runs/original runs/original-no-thinking runs/fine-tuned \
      --before runs/original --after runs/fine-tuned --training runs/training-banking77 --out runs/report

`merge` reads the merge job's log with kubectl. When the job is already removed, it reads merge_report.json from
the vLLM pod that serves the merged weights instead, which has no log. It writes merge.log and merge_report.json
to --out and to s3://<bucket>/<prefix>checkpoints/<train-run>/, next to the loss logs, because the merged weights
and their report are on the node's disk and go when the node goes.

`build` writes report.html (every chart on one page, nothing to install to view it), one PNG per chart and
summary.md (a table to paste into a pull request) to --out. The task, intent labels or function calling, is read
from each run's summary.json. --before and --after add the row-by-row comparison: how many answers the second
model fixed and broke, and, for labels, which labels changed most. The numbers are the ones compare.py and
score_function_calling.py print. A --training folder that holds merge_report.json adds the merge's numbers.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402
import score_function_calling  # noqa: E402
from score import normalize  # noqa: E402

COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D"]
SAMPLE_ROOT = Path(__file__).resolve().parent.parent
MERGE_FILES = ("merge_report.json", "merge.log")
_ADAPTER = re.compile(r"^adapter: (\S+)", re.M)


# ---------- the merge job ----------

def parse_merge_log(text: str) -> dict:
    """The report merge_adapter.py prints last, as JSON, plus the adapter path the job prints first."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == "{"]
    for start in reversed(starts):  # the report is the last JSON object in the log
        try:
            report = json.loads("\n".join(lines[start:]).strip())
            break
        except ValueError:
            continue
    else:
        raise ValueError("the log has no merge report; did the merge finish? (look for 'merged_tensors')")
    adapter = _ADAPTER.search(text)
    if adapter:
        report["adapter"] = adapter.group(1)
    return report


def adapter_run(adapter: str) -> str | None:
    """The TRAIN_RUN in an adapter path such as /work/checkpoints/banking77/epoch_3_step_1799/model."""
    match = re.search(r"/checkpoints/([^/]+)/", adapter)
    return match.group(1) if match else None


def _kubectl(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    default = SAMPLE_ROOT.parent / "ergo-on-eks" / ".kubeconfig"  # as config.env sets it
    if "KUBECONFIG" not in env and default.exists():
        env["KUBECONFIG"] = str(default)
    return subprocess.run(["kubectl", *args], capture_output=True, text=True, env=env)


def read_merge(namespace: str) -> tuple[dict, str | None, str]:
    """The merge report, the merge log if the job still exists, and where the report came from."""
    job = _kubectl("-n", namespace, "logs", "job/ergo-ft-merge")
    if job.returncode == 0 and job.stdout.strip():
        return parse_merge_log(job.stdout), job.stdout, "the log of job ergo-ft-merge"
    served = _kubectl("-n", namespace, "exec", "deploy/ergo-ft-serve-llm", "-c", "server", "--",
                      "cat", "/models/merge_report.json")
    if served.returncode == 0 and served.stdout.strip().startswith("{"):
        return json.loads(served.stdout), None, "merge_report.json in the merged weights that vLLM serves"
    sys.exit("Found no merge report. Run this before `finetune.sh stop merge`, or while `serve-merged` is running.\n"
             f"kubectl said: {(job.stderr or served.stderr).strip()[:300]}")


def _s3():
    import boto3

    return boto3.client("s3", region_name=os.environ.get("AWS_REGION"))


def _bucket(args) -> str:
    return args.bucket or os.environ.get("ERGO_WEIGHTS_BUCKET") or sys.exit("Set ERGO_WEIGHTS_BUCKET or pass --bucket.")


def _run_prefix(args) -> str:
    return f"{args.prefix.rstrip('/')}/checkpoints/{args.train_run}/"


def save_merge(args) -> None:
    report, log, source = read_merge(args.namespace)
    run = adapter_run(report.get("adapter", ""))
    if run and run != args.train_run:
        sys.exit(f"The merge used the adapter of run {run!r} ({report['adapter']}), not {args.train_run!r}. "
                 f"Pass --train-run {run}.")
    report.update(captured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), source=source)
    args.out.mkdir(parents=True, exist_ok=True)
    files = {"merge_report.json": json.dumps(report, indent=2) + "\n"}
    if log is not None:
        files["merge.log"] = log
    for name, body in files.items():
        (args.out / name).write_text(body, encoding="utf-8")
        print(f"wrote {args.out / name}")
    if not args.no_upload:
        bucket, prefix, s3 = _bucket(args), _run_prefix(args), _s3()
        for name, body in files.items():
            s3.put_object(Bucket=bucket, Key=prefix + name, Body=body.encode("utf-8"))
            print(f"uploaded s3://{bucket}/{prefix}{name}")
    print(f"from {source}: merged_tensors {report.get('merged_tensors')}, "
          f"update lost to rounding {report.get('update_lost_to_rounding_mean', 0):.3f} mean, "
          f"{report.get('update_lost_to_rounding_max', 0):.3f} max")
    if log is None:
        print("note: the merge job is gone, so there is no merge.log and the report doesn't name the adapter")


# ---------- numbers ----------

def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence range of a share, as percentages (Wilson score interval)."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, center - half), 100 * min(1.0, center + half)


def task_of(folder: Path) -> str:
    """'labels' or 'function-calling', from summary.json, else from the fields of the answers."""
    summary = folder / "summary.json"
    if summary.exists():
        task = json.loads(summary.read_text(encoding="utf-8")).get("task")
        if task:
            return task
    first = (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    return "function-calling" if "strict" in json.loads(first) else "labels"


def load_run(folder: Path, task: str) -> dict[str, dict]:
    """The answered rows of one run, by row ID, each with a 0/1 `ok` field and a 0/1 `valid` field."""
    if task == "function-calling":
        rows = score_function_calling.load(folder)
        for r in rows.values():
            r["ok"], r["valid"] = r["strict"], int(r["category"] != "not a JSON list of calls")
        return rows
    rows = compare.load(folder)
    labels = {normalize(r["reference"]) for r in rows.values()}  # as compare.describe counts them
    for r in rows.values():
        r["ok"], r["valid"] = r["exact"], int(normalize(r["prediction"]) in labels)
    return rows


def run_stats(name: str, folder: Path, rows: dict[str, dict], task: str) -> dict:
    """The numbers one run contributes to the charts and the table."""
    values = list(rows.values())
    n, correct = len(values), sum(r["ok"] for r in values)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8")) if (folder / "summary.json").exists() else {}
    stats = {
        "name": name, "task": task, "rows": n, "correct": correct,
        "pct": round(100 * correct / n, 1) if n else 0.0, "ci": wilson(correct, n),
        "thinking": summary.get("thinking"), "errors": summary.get("errors", 0),
        "invalid": sum(1 - r["valid"] for r in values),
        "cut_off": sum(1 for r in values if r.get("finish_reason") == "length"),
        "tokens": [r["output_tokens"] for r in values], "seconds": [r["seconds"] for r in values],
    }
    stats["median_tokens"] = statistics.median(stats["tokens"]) if n else 0
    stats["median_seconds"] = statistics.median(stats["seconds"]) if n else 0
    if task == "function-calling":
        lenient = sum(r["lenient"] for r in values)
        stats["lenient_pct"] = round(100 * lenient / n, 1) if n else 0.0
        stats["categories"] = Counter(r["category"] for r in values)
    return stats


def pair_stats(before: dict[str, dict], after: dict[str, dict]) -> dict:
    """Row-by-row comparison on the rows both runs answered."""
    ids = sorted(set(before) & set(after))
    b, a = [before[i]["ok"] for i in ids], [after[i]["ok"] for i in ids]
    result = compare.paired(b, a)
    changed = result["fixed"] + result["broken"]
    z = (result["fixed"] - result["broken"]) / math.sqrt(changed) if changed else 0.0
    result.update(rows=len(ids), both_right=sum(1 for x, y in zip(b, a) if x and y),
                  both_wrong=sum(1 for x, y in zip(b, a) if not x and not y), p=math.erfc(abs(z) / math.sqrt(2)))
    return result


def label_changes(before: dict[str, dict], after: dict[str, dict]) -> list[dict]:
    """Accuracy of each label before and after, on the rows both runs answered, largest change first."""
    by_label = defaultdict(lambda: [0, 0, 0])  # rows, correct before, correct after
    for i in set(before) & set(after):
        entry = by_label[normalize(before[i]["reference"])]
        entry[0] += 1
        entry[1] += before[i]["ok"]
        entry[2] += after[i]["ok"]
    changes = [{"label": label, "rows": n, "before": 100 * cb / n, "after": 100 * ca / n, "change": 100 * (ca - cb) / n}
               for label, (n, cb, ca) in by_label.items()]
    return sorted(changes, key=lambda c: (-abs(c["change"]), c["label"]))


# ---------- charts ----------

def _plt():
    try:
        import matplotlib
    except ImportError:
        sys.exit("report.py needs matplotlib: pip install -r requirements.txt")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def chart_accuracy(plt, runs: list[dict]):
    fig, ax = plt.subplots(figsize=(7, 1.1 + 0.6 * len(runs)))
    names = [r["name"] for r in runs]
    pcts = [r["pct"] for r in runs]
    errs = [[r["pct"] - r["ci"][0] for r in runs], [r["ci"][1] - r["pct"] for r in runs]]
    bars = ax.barh(names, pcts, xerr=errs, color=COLORS[: len(runs)], capsize=4)
    calls = runs[0]["task"] == "function-calling"
    ax.bar_label(bars, labels=[f"{r['pct']:.1f}%" + (f"  (lenient {r['lenient_pct']:.1f}%)" if calls else "") for r in runs],
                 padding=22)
    if calls:
        ax.scatter([r["lenient_pct"] for r in runs], names, marker="D", s=30, color="black", zorder=3)
    ax.set(xlim=(0, 140 if calls else 110), xticks=range(0, 101, 20), xlabel="correct answers (%), with 95% range",
           title="Accuracy" + (" (strict bar; lenient diamond)" if calls else ""))
    ax.invert_yaxis()
    return fig


def chart_paired(plt, pair: dict, before: str, after: str):
    fig, ax = plt.subplots(figsize=(7, 2.4))
    parts = [("both right", pair["both_right"], "#A0C4A0"), ("fixed", pair["fixed"], "#2E7D32"),
             ("broken", pair["broken"], "#C62828"), ("both wrong", pair["both_wrong"], "#BDBDBD")]
    left = 0
    for label, n, color in parts:
        ax.barh([0], [n], left=left, color=color, label=f"{label}: {n}")
        left += n
    verdict = "larger than chance" if abs(pair["z"]) >= 2 else "within chance"
    ax.set(yticks=[], xlim=(0, pair["rows"]), xlabel=f"answers ({pair['rows']} rows both runs answered)",
           title=f"{before} -> {after}: fixed {pair['fixed']}, broken {pair['broken']}, z = {pair['z']} ({verdict})")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.45), frameon=False)
    fig.tight_layout()
    return fig


def chart_labels(plt, changes: list[dict], top: int):
    # the largest gains and the largest losses, so that the labels that got worse are always in view
    gains = [c for c in changes if c["change"] > 0][: max(1, top // 2)]
    losses = [c for c in changes if c["change"] < 0][: max(1, top - len(gains))]
    shown = sorted(gains + losses, key=lambda c: -c["change"])
    fig, ax = plt.subplots(figsize=(7, 0.8 + 0.3 * max(1, len(shown))))
    if not shown:
        ax.text(0.5, 0.5, "no label changed", ha="center", va="center")
        ax.set_axis_off()
        return fig
    ax.barh([c["label"] for c in shown], [c["change"] for c in shown],
            color=["#2E7D32" if c["change"] > 0 else "#C62828" for c in shown])
    for i, c in enumerate(shown):
        ax.annotate(f"{c['before']:.0f}% -> {c['after']:.0f}% (n={c['rows']})", (c["change"], i),
                    xytext=(4 if c["change"] > 0 else -4, 0), textcoords="offset points",
                    ha="left" if c["change"] > 0 else "right", va="center", fontsize=7)
    low, high = min(0, min(c["change"] for c in shown)), max(0, max(c["change"] for c in shown))
    pad = (high - low) * 0.6 or 10
    ax.set(xlim=(low - (pad if low < 0 else 0), high + (pad if high > 0 else 0)),
           xlabel="change in accuracy (percentage points)",
           title=f"Largest gains ({len(gains)}) and losses ({len(losses)}) of {len(changes)} labels")
    ax.axvline(0, color="black", lw=0.8)
    ax.tick_params(axis="y", labelsize=7)
    ax.invert_yaxis()
    return fig


def chart_categories(plt, runs: list[dict]):
    categories = sorted({c for r in runs for c in r["categories"]}, key=lambda c: (c != "correct", c))
    fig, ax = plt.subplots(figsize=(7, 0.8 + 0.45 * len(categories) * max(1, len(runs)) / 2))
    height = 0.8 / len(runs)
    for k, r in enumerate(runs):
        ys = [i + k * height for i in range(len(categories))]
        bars = ax.barh(ys, [r["categories"].get(c, 0) for c in categories], height=height, color=COLORS[k], label=r["name"])
        ax.bar_label(bars, fontsize=7, padding=2)
    ax.set(yticks=[i + 0.4 - height / 2 for i in range(len(categories))], yticklabels=categories,
           xlabel="answers", title="What kind of answer each run gave")
    ax.invert_yaxis()
    ax.legend()
    return fig


def chart_spread(plt, runs: list[dict], key: str, label: str, log: bool):
    fig, ax = plt.subplots(figsize=(7, 0.9 + 0.55 * len(runs)))
    data = [r[key] or [0] for r in runs]
    try:
        box = ax.boxplot(data, orientation="horizontal", patch_artist=True, showfliers=False)
    except TypeError:  # matplotlib before 3.10
        box = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], COLORS):
        patch.set_facecolor(color)
    ax.set_yticks(range(1, len(runs) + 1), [r["name"] for r in runs])
    medians = [statistics.median(r[key]) if r[key] else 0 for r in runs]
    for i, m in enumerate(medians, 1):
        ax.annotate(f"median {m:g}", (m, i), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=8)
    if log:
        ax.set_xscale("log")
    ax.set(xlabel=label + (" (log scale)" if log else ""), title=f"{label.capitalize()} per answer")
    ax.invert_yaxis()
    return fig


def chart_quality(plt, runs: list[dict]):
    invalid = "not a JSON list of calls" if runs[0]["task"] == "function-calling" else "not one of the labels"
    fig, ax = plt.subplots(figsize=(7, 0.9 + 0.55 * len(runs)))
    ys = range(len(runs))
    for offset, (key, label, color) in enumerate([("invalid", invalid, "#E45756"), ("cut_off", "cut off by the output limit", "#F58518")]):
        bars = ax.barh([y + offset * 0.4 for y in ys], [r[key] for r in runs], height=0.4, color=color, label=label)
        ax.bar_label(bars, fontsize=8, padding=2)
    ax.set(yticks=[y + 0.2 for y in ys], yticklabels=[r["name"] for r in runs], xlabel="answers",
           title="Answers that can't be used")
    ax.invert_yaxis()
    ax.legend()
    return fig


def chart_loss(plt, folder: Path):
    read = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    train, val = read(folder / "training.jsonl"), read(folder / "validation.jsonl")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    steps, losses = [r["step"] for r in train], [r["loss"] for r in train]
    ax.plot(steps, losses, lw=0.6, alpha=0.3, label="training loss (one step)")
    window = max(1, len(losses) // 60)  # a running average, so the trend shows through the noise of single steps
    if window > 1:
        smooth = [statistics.fmean(losses[max(0, i - window + 1): i + 1]) for i in range(len(losses))]
        ax.plot(steps, smooth, lw=1.6, label=f"training loss (average of {window} steps)")
    ax.plot([r["step"] for r in val], [r["val_loss"] for r in val], "o-", label="validation loss")
    ax.set(xlabel="step", ylabel="loss (log scale)", yscale="log", title=f"Training loss: {folder.name}")
    ax.legend()
    return fig


# ---------- report ----------

def build(args) -> None:
    folders = list(dict.fromkeys([*(args.runs or []), *filter(None, [args.before, args.after])]))
    if not folders:
        sys.exit("Give --runs, or --before and --after.")
    tasks = {f: task_of(f) for f in folders}
    if len(set(tasks.values())) > 1:
        sys.exit(f"The runs are for different tasks: {tasks}. Build one report per task.")
    task = tasks[folders[0]]
    loaded = {f: load_run(f, task) for f in folders}
    runs = [run_stats(f.name, f, loaded[f], task) for f in folders]

    plt = _plt()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    charts: list[tuple[str, str]] = []

    def save(fig, file: str, caption: str):
        fig.tight_layout()
        fig.savefig(out / file, dpi=130)
        plt.close(fig)
        charts.append((file, caption))

    save(chart_accuracy(plt, runs), "accuracy.png", "Share of correct answers, with the range chance alone allows (95%).")
    pair = None
    if args.before and args.after:
        pair = pair_stats(loaded[args.before], loaded[args.after])
        save(chart_paired(plt, pair, args.before.name, args.after.name), "fixed-and-broken.png",
             "The same rows, answered by both models. |z| of 2 or more is a real difference, not chance.")
        if task == "labels":
            save(chart_labels(plt, label_changes(loaded[args.before], loaded[args.after]), args.top), "labels.png",
                 "Accuracy of each label before and after. Labels with few rows move in large steps.")
    if task == "function-calling":
        save(chart_categories(plt, runs), "answer-kinds.png", "Each answer sorted into one kind, as score_function_calling.py does.")
    save(chart_spread(plt, runs, "tokens", "output tokens", log=True), "output-tokens.png",
         "Tokens the model wrote, thinking included; they drive time and cost. Box: the middle half of the answers; whiskers: up to 1.5 box widths beyond it.")
    save(chart_spread(plt, runs, "seconds", "seconds", log=False), "seconds.png",
         "Time from request to answer, at each run's own concurrency. Box and whiskers as above.")
    save(chart_quality(plt, runs), "unusable.png", "Answers that are not a valid answer at all, or stopped at the output limit.")
    if args.training and (args.training / "training.jsonl").exists():
        save(chart_loss(plt, args.training), "loss.png", "Loss during fine-tuning. Decide with the score, not the loss.")

    table = ["| Run | Thinking | Rows | Correct | 95% range | Median output tokens | Median seconds | Not valid | Cut off |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        thinking = {True: "on", False: "off"}.get(r["thinking"], "?")
        correct = f"{r['pct']:.1f}%" + (f" (lenient {r['lenient_pct']:.1f}%)" if task == "function-calling" else "")
        table.append(f"| {r['name']} | {thinking} | {r['rows']} | {correct} | {r['ci'][0]:.1f}-{r['ci'][1]:.1f}% | "
                     f"{r['median_tokens']:g} | {r['median_seconds']:g} | {r['invalid']} | {r['cut_off']} |")
    merge_lines = []
    merge_file = args.training / "merge_report.json" if args.training else None
    if merge_file and merge_file.exists():
        m = json.loads(merge_file.read_text(encoding="utf-8"))
        merge_lines = ["| Merge | Value |", "|---|---|",
                       *[f"| {label} | {value} |" for label, value in (
                           ("adapter", m.get("adapter", "not recorded")),
                           ("tensors merged", m.get("merged_tensors")),
                           ("scale (alpha / r)", m.get("scale")),
                           ("weight files rewritten / unchanged", f"{len(m.get('files_rewritten', []))} / {m.get('files_unchanged')}"),
                           ("update lost to rounding, mean", f"{m.get('update_lost_to_rounding_mean', 0):.3f}"),
                           ("update lost to rounding, max", f"{m.get('update_lost_to_rounding_max', 0):.3f}"),
                       )]]
    headline = ""
    if pair:
        b, a = next(r for r in runs if r["name"] == args.before.name), next(r for r in runs if r["name"] == args.after.name)
        headline = (f"**{args.after.name}** vs **{args.before.name}**: {b['pct']:.1f}% -> {a['pct']:.1f}% correct "
                    f"({a['pct'] - b['pct']:+.1f} points). On the {pair['rows']} rows both answered it fixed {pair['fixed']} "
                    f"and broke {pair['broken']} (z = {pair['z']}, p = {pair['p']:.2g}).")
    summary = "\n".join(["# Scoring report", "", headline, "", *table, "", *(merge_lines + [""] if merge_lines else []),
                         *[f"![{caption}]({file})" for file, caption in charts], ""])
    (out / "summary.md").write_text(summary, encoding="utf-8")

    figures = "\n".join(
        f"<figure><img alt='{html.escape(caption)}' src='data:image/png;base64,"
        f"{base64.b64encode((out / file).read_bytes()).decode()}'><figcaption>{html.escape(caption)}</figcaption></figure>"
        for file, caption in charts)
    def table_html(lines: list[str]) -> str:
        if not lines:
            return ""
        cells = lambda line, tag: "".join(f"<{tag}>{html.escape(c.strip())}</{tag}>" for c in line.strip("|").split("|"))
        return "<table><tr>" + cells(lines[0], "th") + "</tr>" + "".join(f"<tr>{cells(l, 'td')}</tr>" for l in lines[2:]) + "</table>"
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>Scoring report</title><style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#222}} table{{border-collapse:collapse;margin:12px 0}}
td,th{{border:1px solid #ccc;padding:4px 8px;font-size:13px;text-align:left}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:16px}}
figure{{margin:0;border:1px solid #eee;padding:8px}} img{{width:100%}} figcaption{{font-size:12px;color:#555}}
</style></head><body><h1>Scoring report</h1><p>{html.escape(headline).replace('**', '')}</p>
{table_html(table)}{table_html(merge_lines)}<div class='grid'>{figures}</div></body></html>"""
    (out / "report.html").write_text(page, encoding="utf-8")
    print(f"wrote {out / 'report.html'}, {out / 'summary.md'} and {len(charts)} charts")
    if headline:
        print(headline.replace("**", ""))


def collect(args) -> None:
    from botocore.exceptions import ClientError

    bucket, prefix, s3 = _bucket(args), _run_prefix(args), _s3()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("training.jsonl", "validation.jsonl", *MERGE_FILES):
        try:
            s3.download_file(bucket, prefix + name, str(args.out / name))
        except ClientError as error:
            if name in MERGE_FILES and error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
                continue  # `report.py merge` has not saved this run's merge yet
            raise
        print(f"s3://{bucket}/{prefix}{name} -> {args.out / name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("merge", help="save the merge job's log and report, in --out and in Amazon S3")
    c = commands.add_parser("collect", help="copy a training run's loss logs, and its saved merge files, from Amazon S3")
    for sub in (m, c):
        sub.add_argument("--train-run", required=True, help="TRAIN_RUN of the training job, for example banking77 or xlam")
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--bucket", help="default: $ERGO_WEIGHTS_BUCKET")
        sub.add_argument("--prefix", default=os.environ.get("FINETUNE_PREFIX", "ergo-finetune/"))
    m.add_argument("--namespace", default=os.environ.get("NAMESPACE", "ergo-demo"))
    m.add_argument("--no-upload", action="store_true", help="write the files to --out only")
    b = commands.add_parser("build", help="write the charts and the report")
    b.add_argument("--runs", nargs="+", type=Path, help="run_eval.py folders, in the order to show them")
    b.add_argument("--before", type=Path, help="run folder of the model before fine-tuning")
    b.add_argument("--after", type=Path, help="run folder of the model after fine-tuning")
    b.add_argument("--training", type=Path, help="folder from `collect` or `merge`, for the loss chart and the merge table")
    b.add_argument("--top", type=int, default=25, help="how many labels to show in the label chart")
    b.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    {"merge": save_merge, "collect": collect, "build": build}[args.command](args)


if __name__ == "__main__":
    main()
