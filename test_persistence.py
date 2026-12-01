"""Regression checks for acquisition curation and local resumable analysis."""

import json
import shutil

import pandas as pd
import pytest

from acquisition_metadata import link_proposals
from analyze import batch, calibration_row
from checkpoints import Checkpoints
from eeg import sample_clock, scan
from test_workflow import quick_config, synthetic


def test_import_acquisition_catalog_preserves_curated_cycle_and_comments(tmp_path):
    root = tmp_path / "input"
    project = root / "Projeto Italia"
    project.mkdir(parents=True)
    layout = [
        ("em", "EM_treino", "1", "", ""),
        ("im_original", "IM_treino", "1", "1", ""),
        ("im_repeat", "IM_treino", "1", "2", ""),
        ("online_1", "online_sem_feedback", "1", "", "im_repeat"),
        ("online_2", "online_com_feedback", "1", "", "im_repeat"),
        ("im_next", "IM_treino", "2", "1", ""),
        ("online_3", "online_com_feedback", "2", "", "im_next"),
        ("online_4", "online_sem_feedback", "2", "", "im_next"),
    ]
    rows = []
    for i, (rid, kind, cycle, repetition, training) in enumerate(layout, 1):
        block = project / "AB01" / "S1" / kind
        block.mkdir(parents=True, exist_ok=True)
        stamp = f"20260101_1200{i:02d}_000001"
        signal = block / f"AB01_S1_{kind}_signal_{stamp}.csv"
        markers = signal.with_name(signal.name.replace("_signal_", "_markers_"))
        signal.touch()
        markers.touch()
        rows.append(dict(run_id=rid, subject="AB01", session="S1", block=kind, block_type=kind,
                         stamp=stamp, order=i, signal_path=signal.relative_to(project),
                         marker_path=markers.relative_to(project), cycle=cycle, repetition=repetition,
                         include=rid != "im_original", train_run_id=training, comment="original",
                         comment_updated_at="2026-01-01", status="complete", custom_field="preserved"))
        signal.with_suffix(".json").write_text(json.dumps({
            "comment": f"nota {rid}", "comment_updated_at": "2026-01-02", "complete": rid != "im_original",
        }))
    pd.DataFrame(rows).to_csv(project / "dataset_index.csv", index=False)
    control = root / "dataset_index.csv"
    first = scan(root, control)
    assert first.custom_field.eq("preserved").all()
    assert list(first.cycle) == ["1"] * 5 + ["2"] * 3
    assert first.loc[first.block_type.str.startswith("online"), "feedback_condition"].tolist() == [
        "sem_feedback", "com_feedback", "com_feedback", "sem_feedback"]
    assert first.loc[first.run_id == "Italia_im_repeat", "comment"].item() == "nota im_repeat"
    links = first[first.train_run_id.ne("")]
    for row in links.itertuples(index=False):
        series = first[first.run_id.eq(row.run_id)].iloc[0]
        assert calibration_row(series, first).run_id == row.train_run_id
    target = first.run_id == "Italia_online_3"
    first.loc[target, ["comment", "bad_channels", "exclude_trials", "reason"]] = [
        "revisado à mão", "C3", "0,7", "anotação local"]
    first["reviewer_field"] = "local"
    first.to_csv(control, index=False)
    refreshed = scan(root, control)
    assert refreshed.loc[target, "comment"].item() == "revisado à mão"
    assert refreshed.loc[target, "exclude_trials"].item() == "0,7"
    assert refreshed.loc[target, "reviewer_field"].item() == "local"

    crossed = refreshed.loc[target].iloc[0].copy()
    crossed["train_run_id"] = "Italia_im_repeat"
    with pytest.raises(ValueError, match="mesma sessão e ciclo"):
        calibration_row(crossed, refreshed)
    repeat = first[first.run_id.eq("Italia_im_original")].iloc[0].copy()
    first.loc[first.run_id.eq(repeat.run_id), "include"] = True
    first.loc[first.run_id.eq("Italia_online_1"), "train_run_id"] = ""
    assert "Ambíguo" in link_proposals(first).loc[first.run_id.eq("Italia_online_1"), "link_status"].item()
    proposed = first.copy()
    proposed["cycle"] = ""
    assert link_proposals(proposed).loc[first.run_id.eq("Italia_im_next"), "cycle_proposal"].item() == "2 · revisar"


def test_reuse_and_invalidate_stage_checkpoints(tmp_path, monkeypatch):
    import analysis_cache
    import decoding_report

    root = tmp_path / "data"
    control = synthetic(root, n=12)
    cfg = quick_config()
    calls = {"load": 0, "cv": 0}
    original_load = analysis_cache.load_run
    original_cv = decoding_report.evaluate

    def load(*args, **kwargs):
        calls["load"] += 1
        return original_load(*args, **kwargs)

    def evaluate(*args, **kwargs):
        calls["cv"] += 1
        return original_cv(*args, **kwargs)

    monkeypatch.setattr(analysis_cache, "load_run", load)
    monkeypatch.setattr(decoding_report, "evaluate", evaluate)

    def generate(label, config=cfg, force=False):
        output = tmp_path / label
        results = batch(root, control, output, config, mode="classification", protocols=["left_right"],
                        force=force)
        assert results[0]["classification"][0]["status"] == "ok"
        return output / results[0]["run_id"]

    first = generate("first")
    assert calls == {"load": 1, "cv": 1}
    frame = pd.read_csv(control, keep_default_na=False, dtype=str)
    frame["comment"] = "<revisado>"
    frame.to_csv(control, index=False)
    again = generate("again")
    assert calls == {"load": 1, "cv": 1}
    assert "&lt;revisado&gt;" in (again / "report.html").read_text()
    assert json.loads((first / "parameters_qc.json").read_text())["checkpoints"] == json.loads(
        (again / "parameters_qc.json").read_text())["checkpoints"]

    frame["exclude_trials"] = "0,1"
    frame.to_csv(control, index=False)
    generate("excluded")
    assert calls == {"load": 1, "cv": 2}
    generate("model", {**cfg, "svm_c": [.1]})
    assert calls == {"load": 1, "cv": 3}
    signal = next(root.rglob("*_signal_*.csv"))
    with signal.open("a") as stream:
        stream.write("\n")
    generate("changed")
    assert calls == {"load": 2, "cv": 4}
    generate("forced", force=True)
    assert calls == {"load": 3, "cv": 5}


def test_incomplete_checkpoint_is_ignored_and_completed_stage_survives(tmp_path):
    path = tmp_path / "checkpoints"
    first = Checkpoints(path)
    assert first.get("quality", "done", lambda _: "quality") == "quality"

    def interrupted(artifacts):
        (artifacts / "partial.txt").write_text("unfinished")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        first.get("decoding", "attempt", interrupted)
    assert not (path / "decoding" / "attempt").exists()
    orphan = path / "decoding" / ".pending-killed"
    orphan.mkdir()
    (orphan / "result.pkl").write_bytes(b"partial write")
    resumed = Checkpoints(path)
    assert resumed.get("quality", "done", interrupted) == "quality"
    assert resumed.get("decoding", "attempt", lambda _: "complete") == "complete"


def test_missing_class_preserves_electrophysiology_and_group_catalog(tmp_path, monkeypatch):
    import analyze

    original = analyze.analyze_run
    interrupted = False

    def stop_on_second(root, row, *args, **kwargs):
        nonlocal interrupted
        if row.subject == "CD02" and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        return original(root, row, *args, **kwargs)

    monkeypatch.setattr(analyze, "analyze_run", stop_on_second)
    control = synthetic(tmp_path, n=8)
    shutil.copytree(tmp_path / "AB01", tmp_path / "CD02")
    indexed = scan(tmp_path, control)
    indexed["include"] = True
    indexed.to_csv(control, index=False)
    output = tmp_path / "catalog"
    with pytest.raises(KeyboardInterrupt):
        batch(tmp_path, control, output, quick_config(), protocols=["left_right", "reststim_move"])
    assert not output.exists()
    assert len(list((tmp_path / ".checkpoints" / "classification").glob("*/result.pkl"))) == 1
    results = batch(tmp_path, control, output, quick_config(), protocols=["left_right", "reststim_move"])
    for row in results:
        report = output / row["run_id"]
        assert (report / "psd_welch.png").is_file()
        assert (report / "baseline_audit.csv").is_file()
        assert row["classification"][0]["status"] == "ok"
        assert row["classification"][1]["status"] == "Indisponível: REST_STIM ausente"
    group = pd.read_csv(output / "group_subject_scores.csv")
    assert set(group.subject) == {"AB01", "CD02"}
    assert group.registros.tolist() == [1, 1]
    assert (output / "group.html").is_file()


def test_acquisition_gap_does_not_get_interpolated():
    import numpy as np

    times = np.arange(1024, dtype=float) / 128
    times[500:] += 3 / 128
    with pytest.raises(ValueError, match="Lacuna de aquisição"):
        sample_clock(times, quick_config())
