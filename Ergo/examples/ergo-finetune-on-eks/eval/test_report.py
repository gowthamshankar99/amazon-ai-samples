# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Tests for report.py. Run: python -m pytest eval/test_report.py"""

import json

import pytest

import report
from report import adapter_run, label_changes, load_run, main, pair_stats, parse_merge_log, task_of, wilson

MERGE_REPORT = {"merged_tensors": 256, "scale": 2.0, "files_rewritten": ["model-00002-of-00065.safetensors"],
                "files_unchanged": 1, "update_lost_to_rounding_mean": 0.0437, "update_lost_to_rounding_max": 0.0999}
# what the merge job prints: the adapter, the disk, one line per rewritten file, then merge_adapter.py's report
MERGE_LOG = ("adapter: /work/checkpoints/banking77/epoch_3_step_1799/model\n"
             "/dev/nvme0n1p1  2.0T  640G  1.4T  32% /work\n"
             "merged    4 tensors in model-00002-of-00065.safetensors\n"
             + json.dumps(MERGE_REPORT, indent=2) + "\n")


def write_run(folder, task, records):
    folder.mkdir(parents=True)
    (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (folder / "summary.json").write_text(json.dumps({"task": task, "thinking": False, "errors": 0}))
    return folder


def label_row(i, reference, prediction, tokens=6, seconds=1.0):
    return {"id": f"r{i}", "prediction": prediction, "reference": reference, "exact": int(prediction == reference),
            "finish_reason": "stop", "output_tokens": tokens, "seconds": seconds}


@pytest.fixture
def label_runs(tmp_path):
    # before: 2 of 4 right; after: 3 of 4 right, fixing r1 and r2 and breaking r3
    before = [label_row(0, "a", "a"), label_row(1, "a", "b"), label_row(2, "b", "a"), label_row(3, "b", "b")]
    after = [label_row(0, "a", "a"), label_row(1, "a", "a"), label_row(2, "b", "b"), label_row(3, "b", "not a label")]
    return write_run(tmp_path / "original", "labels", before), write_run(tmp_path / "fine-tuned", "labels", after)


def test_wilson_range_holds_the_share():
    assert wilson(83, 100) == pytest.approx((74.5, 89.1), abs=0.05)
    assert wilson(0, 0) == (0.0, 0.0)


def test_pair_stats_match_compare(label_runs):
    before, after = (load_run(f, "labels") for f in label_runs)
    pair = pair_stats(before, after)
    assert (pair["fixed"], pair["broken"], pair["both_right"], pair["both_wrong"], pair["rows"]) == (2, 1, 1, 0, 4)
    assert pair["z"] == 0.6


def test_label_changes_per_label(label_runs):
    before, after = (load_run(f, "labels") for f in label_runs)
    changes = {c["label"]: c for c in label_changes(before, after)}
    assert changes["a"]["before"] == 50 and changes["a"]["after"] == 100 and changes["a"]["change"] == 50
    assert changes["b"]["change"] == 0


def test_answers_that_are_not_a_label_are_counted(label_runs):
    after = load_run(label_runs[1], "labels")
    assert sum(1 - r["valid"] for r in after.values()) == 1


def test_task_is_read_from_the_summary(label_runs, tmp_path):
    assert task_of(label_runs[0]) == "labels"
    calls = json.dumps([{"name": "f", "arguments": {}}])
    folder = write_run(tmp_path / "xlam", "function-calling",
                       [{"id": "x", "prediction": calls, "reference": calls, "output_tokens": 9, "seconds": 2.0}])
    assert task_of(folder) == "function-calling"
    assert load_run(folder, "function-calling")["x"]["ok"] == 1


def test_build_writes_the_report(label_runs, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    training = tmp_path / "training-banking77"
    training.mkdir()
    (training / "training.jsonl").write_text("".join(json.dumps({"step": s, "loss": 3 / (s + 1)}) + "\n" for s in range(10)))
    (training / "validation.jsonl").write_text(json.dumps({"step": 9, "val_loss": 0.4}) + "\n")
    out = tmp_path / "report"
    before, after = label_runs
    monkeypatch.setattr("sys.argv", ["report.py", "build", "--runs", str(before), str(after), "--before", str(before),
                                     "--after", str(after), "--training", str(training), "--out", str(out)])
    main()
    for name in ("report.html", "summary.md", "accuracy.png", "fixed-and-broken.png", "labels.png", "output-tokens.png",
                 "seconds.png", "unusable.png", "loss.png"):
        assert (out / name).stat().st_size > 0, name
    summary = (out / "summary.md").read_text()
    assert "50.0% -> 75.0% correct (+25.0 points)" in summary and "fixed 2 and broke 1" in summary


def test_build_refuses_runs_of_two_tasks(label_runs, tmp_path, monkeypatch):
    calls = json.dumps([{"name": "f", "arguments": {}}])
    xlam = write_run(tmp_path / "xlam", "function-calling",
                     [{"id": "x", "prediction": calls, "reference": calls, "output_tokens": 9, "seconds": 2.0}])
    monkeypatch.setattr("sys.argv", ["report.py", "build", "--runs", str(label_runs[0]), str(xlam), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="different tasks"):
        main()


def test_merge_log_is_parsed():
    parsed = parse_merge_log(MERGE_LOG)
    assert parsed["merged_tensors"] == 256 and parsed["update_lost_to_rounding_max"] == 0.0999
    assert parsed["adapter"] == "/work/checkpoints/banking77/epoch_3_step_1799/model"
    assert adapter_run(parsed["adapter"]) == "banking77"


def test_merge_log_without_a_report_is_refused():
    with pytest.raises(ValueError, match="no merge report"):
        parse_merge_log("adapter: /work/checkpoints/banking77/LATEST/model\nTraceback (most recent call last):\n")


def run_merge(monkeypatch, out, train_run, found):
    monkeypatch.setattr(report, "read_merge", lambda namespace: found)
    monkeypatch.setattr("sys.argv", ["report.py", "merge", "--train-run", train_run, "--out", str(out), "--no-upload"])
    main()


def test_merge_saves_the_log_and_the_report(tmp_path, monkeypatch):
    out = tmp_path / "training-banking77"
    run_merge(monkeypatch, out, "banking77", (parse_merge_log(MERGE_LOG), MERGE_LOG, "the log of job ergo-ft-merge"))
    assert (out / "merge.log").read_text() == MERGE_LOG
    saved = json.loads((out / "merge_report.json").read_text())
    assert saved["merged_tensors"] == 256 and saved["source"] == "the log of job ergo-ft-merge" and "captured_at" in saved


def test_merge_refuses_the_adapter_of_another_run(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="Pass --train-run banking77"):
        run_merge(monkeypatch, tmp_path / "x", "xlam", (parse_merge_log(MERGE_LOG), MERGE_LOG, "log"))


def test_merge_from_the_served_weights_has_no_log(tmp_path, monkeypatch):
    out = tmp_path / "training-banking77"
    run_merge(monkeypatch, out, "banking77", (dict(MERGE_REPORT), None, "merge_report.json in the merged weights"))
    assert (out / "merge_report.json").exists() and not (out / "merge.log").exists()


def test_build_shows_the_merge(label_runs, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    training = tmp_path / "training-banking77"
    training.mkdir()
    (training / "merge_report.json").write_text(json.dumps(parse_merge_log(MERGE_LOG)))
    before, after = label_runs
    monkeypatch.setattr("sys.argv", ["report.py", "build", "--before", str(before), "--after", str(after),
                                     "--training", str(training), "--out", str(tmp_path / "report")])
    main()
    summary = (tmp_path / "report" / "summary.md").read_text()
    assert "| tensors merged | 256 |" in summary and "| update lost to rounding, max | 0.100 |" in summary
    assert not (tmp_path / "report" / "loss.png").exists()  # no training.jsonl in the folder
