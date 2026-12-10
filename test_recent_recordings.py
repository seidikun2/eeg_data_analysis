"""Regression cases for interrupted sessions and recent resting recordings."""

import numpy as np
import pandas as pd

from analyze import batch
from eeg import scan, trials_from_markers
from resting import eye_intervals
from test_workflow import quick_config, synthetic


def test_partial_boundary_preserves_only_supported_attempts():
    markers = pd.DataFrame({
        "label": ["LEFT_MI_STIM", "ATTEMPT", "REST", "ATTENTION", "REST_STIM", "ATTEMPT"],
        "lsl_time_s": [3., 4., 7.75, 12., 13., 14.],
    })
    trials = trials_from_markers(markers, 16., 3.75)
    assert trials.valid.tolist() == [True, False]
    assert trials.trial_class.tolist() == ["LEFT", "REST_STIM"]
    assert pd.isna(trials.attention_start.iloc[0])
    assert "truncado" in trials.marker_issue.iloc[1]
    assert trials_from_markers(markers.iloc[0:0], 16., 3.75).empty


def test_eyes_phase_interrupted_with_no_end_between_conditions_is_ambiguous():
    markers = pd.DataFrame({"label": ["EYES_OPEN", "EYES_CLOSED", "EYES_CLOSED_END"],
                            "lsl_time_s": [1., 15., 25.]})
    intervals = eye_intervals(markers, 0., 26.)
    assert intervals["EYES_OPEN"]["observed_end_s"] is None
    assert intervals["EYES_CLOSED"]["status"] == "completo"
    assert eye_intervals(markers.iloc[:1], 0., 6.)["EYES_OPEN"]["status"] == "parcial"


def test_dashboard_links_partial_rest_check_and_eyes_open_baseline(tmp_path):
    control = synthetic(tmp_path, n=8)
    folder = tmp_path / "AB01" / "S1" / "Repouso_olhos"
    folder.mkdir()
    t = np.arange(20 * 128) / 128
    data = np.random.default_rng(42).normal(0, 2, (len(t), 15))
    data[t >= 11, 3] += 5 * np.sin(2 * np.pi * 10 * t[t >= 11])
    resting = pd.DataFrame(data, columns=[f"ch{i}" for i in range(1, 16)])
    resting.insert(0, "lsl_time_s", t + 500)
    resting.to_csv(folder / "AB01_S1_Repouso_olhos_resting_signal_20260101_110000.csv", index=False)
    pd.DataFrame({"label": ["EYES_OPEN", "EYES_OPEN_END", "EYES_CLOSED"],
                  "lsl_time_s": [501., 509., 511.]}).to_csv(
        folder / "AB01_S1_Repouso_olhos_resting_markers_20260101_110000.csv", index=False)
    index = scan(tmp_path, control)
    index["include"] = True
    index.to_csv(control, index=False)
    output = tmp_path / "dash"
    eyes, task = batch(tmp_path, control, output, quick_config(), mode="ephys")
    assert eyes["block_type"] == "repouso_olhos" and eyes["total_epochs"] == 0
    assert "fim" in eyes["marker_status"]
    eye_audit = pd.read_csv(output / eyes["run_id"] / "eyes_audit.csv")
    assert eye_audit.status.tolist() == ["completo", "parcial"]
    assert (output / eyes["run_id"] / "eyes_psd.png").is_file()
    baseline = pd.read_csv(output / task["run_id"] / "open_baseline_trials.csv")
    assert baseline.baseline_run.eq(eyes["run_id"]).all()
    assert baseline.janelas_baseline.min() >= 2
    assert baseline.variacao_pct.notna().all()
    for name in ("index.html", "subject_Brasil_AB01.html", "session_Brasil_AB01_S1.html", "group.html"):
        assert (output / name).is_file()
    report = (output / task["run_id"] / "report.html").read_text()
    assert '../index.html' in report and '../session_Brasil_AB01_S1.html' in report
    assert "Olhos abertos" in report or "olhos abertos" in report


def test_modality_in_filenames_links_only_compatible_training(tmp_path):
    from analyze import calibration_row

    session = tmp_path / "AB01" / "S1"
    session.mkdir(parents=True)
    for name in (
        "AB01_S1_IM_treino_uma_perna_train_20260101_120000",
        "AB01_S1_IM_treino_duas_pernas_train_20260101_130000",
        "AB01_S1_IM_online_duas_pernas_com_feedback_20260101_140000",
    ):
        title, stamp = name.rsplit("_2026", 1)
        for kind in ("signal", "markers"):
            (session / f"{title}_{kind}_2026{stamp}.csv").touch()
    frame = scan(tmp_path, tmp_path / "dataset_index.csv")
    frame["include"] = True
    assert frame.stage.tolist() == ["single_target", "two_legs", "two_legs"]
    online = frame.iloc[-1]
    assert calibration_row(online, frame).run_id == frame.iloc[1].run_id


def test_group_root_separates_same_subject_and_preserves_curated_groups(tmp_path):
    from acquisition_metadata import training_link
    from eeg import read_control
    from reporting import batch_comparison, report_filename

    for group in ("CTRL", "TEST"):
        session = tmp_path / group / "S123" / "S1"
        for kind, stamp in (("IM_treino", "120000"), ("online_com_feedback", "130000")):
            block = session / kind
            block.mkdir(parents=True)
            for artifact in ("signal", "markers"):
                (block / f"eeg_{artifact}_20260101_{stamp}.csv").touch()
    control = tmp_path / "dataset_index.csv"
    frame = scan(tmp_path, control)
    assert frame.group.tolist() == ["CTRL", "CTRL", "TEST", "TEST"]
    assert frame.subject.eq("S123").all() and frame.session.eq("S1").all()
    assert frame.run_id.nunique() == 4
    frame["include"] = True
    frame["cycle"] = "1"
    frame.loc[frame.group.eq("TEST"), "group"] = "UNASSIGNED"
    frame.to_csv(control, index=False)
    read = read_control(control)
    assert read.group.tolist() == ["CTRL", "CTRL", "TEST", "TEST"]
    online = read[(read.group == "TEST") & read.block_type.str.startswith("online_")].iloc[0].copy()
    ctrl_im = read[(read.group == "CTRL") & read.block_type.eq("IM_treino")].iloc[0]
    source, _ = training_link(online, read)
    assert source.group == "TEST"
    online["train_run_id"] = ctrl_im.run_id
    assert training_link(online, read)[0] is None

    out = tmp_path / "cat"
    out.mkdir()
    batch_comparison(out, read.assign(status="ok").to_dict("records"))
    assert (out / report_filename("Brasil", "S123", "S1", cohort="CTRL")).is_file()
    assert (out / report_filename("Brasil", "S123", "S1", cohort="TEST")).is_file()

    frame.loc[frame.group.eq("CTRL"), "group"] = "Grupo revisado"
    frame.to_csv(control, index=False)
    assert set(scan(tmp_path, control).group) == {"Grupo revisado", "TEST"}


def test_index_resolves_colliding_ids_by_path_and_scopes_imported_training_links(tmp_path):
    import json
    from acquisition_metadata import training_link
    from eeg import read_control

    def recording(group, folder, kind, stamp, rid, train=""):
        path = tmp_path / group / "AR109" / "S1" / folder
        path.mkdir(parents=True, exist_ok=True)
        signal = path / f"test_signal_20260101_{stamp}.csv"
        signal.touch()
        path.joinpath(f"test_markers_20260101_{stamp}.csv").touch()
        signal.with_suffix(".json").write_text(json.dumps({"catalog": {
            "run_id": rid, "block_type": kind, "stage": "two_legs", "include": True,
            "train_run_id": train,
        }}))
        return signal.relative_to(tmp_path).as_posix()

    ctrl = recording("CTRL", "IM_treino_1", "IM_treino", "120000", "IM-acquisition")
    old_online = recording("CTRL", "online_sem_feedback", "online_sem_feedback", "123000",
                           "online-anterior", train="IM-acquisition")
    control = tmp_path / "dataset_index.csv"
    first = scan(tmp_path, control)
    first.loc[first.signal_path.eq(ctrl), "comment"] = "curadoria preservada"
    first.to_csv(control, index=False)

    test = recording("TEST", "IM_treino_1", "IM_treino", "120000", "IM-acquisition")
    recording("CTRL", "IM_treino_2", "IM_treino", "121000", "IM-acquisition")
    ctrl_online = recording("CTRL", "online_com_feedback", "online_com_feedback", "130000",
                            "online/acquisition", train="IM-acquisition")
    test_online = recording("TEST", "online_com_feedback", "online_com_feedback", "130000",
                            "online/acquisition", train="IM-acquisition")

    indexed = scan(tmp_path, control).set_index("signal_path")
    assert len(indexed) == 6 and indexed.run_id.is_unique
    assert indexed.loc[ctrl, "run_id"] == "IM-acquisition"
    assert indexed.loc[ctrl, "comment"] == "curadoria preservada"
    assert indexed.loc[test, "run_id"] != "IM-acquisition"
    assert indexed.loc[test, "source_run_id"] == "IM-acquisition"
    assert indexed.loc[test_online, "train_run_id"] == indexed.loc[test, "run_id"]
    assert indexed.loc[old_online, "train_run_id"] == indexed.loc[ctrl, "run_id"]
    assert indexed.loc[ctrl_online, "unresolved_train_run_id"] == "IM-acquisition"
    assert indexed.loc[ctrl_online, "train_run_id"] == ""
    source, status = training_link(indexed.loc[ctrl_online], indexed)
    assert source is None and "ambíguo" in status

    refreshed = scan(tmp_path, control).set_index("signal_path")
    assert refreshed.run_id.to_dict() == indexed.run_id.to_dict()
    assert refreshed.train_run_id.to_dict() == indexed.train_run_id.to_dict()
    assert len(read_control(control)) == 6


def test_index_follows_unique_moved_recording_but_keeps_ambiguous_paths(tmp_path):
    import shutil

    root = tmp_path / "dados"
    control = synthetic(root, n=4)
    indexed = pd.read_csv(control, keep_default_na=False, dtype=str)
    signal = root / indexed.signal_path.iloc[0]
    marker = root / indexed.marker_path.iloc[0]
    old = indexed.iloc[0]
    indexed["comment"] = "curadoria na origem"
    indexed.to_csv(control, index=False)

    first, second = signal.parent / "export_1", signal.parent / "export_2"
    first.mkdir()
    second.mkdir()
    for path in (signal, marker):
        path.rename(first / path.name)
        shutil.copyfile(first / path.name, second / path.name)

    ambiguous = scan(root, control)
    assert len(ambiguous) == 3
    assert not ambiguous.loc[ambiguous.run_id.eq(old.run_id), "available"].item()

    # Start from the old index with a single destination for the moved pair.
    shutil.rmtree(second)
    indexed.to_csv(control, index=False)
    moved = scan(root, control)
    assert len(moved) == 1
    assert moved.run_id.item() == old.run_id
    assert moved.previous_signal_path.item() == old.signal_path
    assert moved.comment.item() == "curadoria na origem"
    assert moved.available.item() and moved.include.item()
    assert moved.marker_path.item() == (first / marker.name).relative_to(root).as_posix()


def test_batch_reports_missing_signal_and_markers_without_processing(tmp_path, monkeypatch, capsys):
    import shutil
    import analyze

    root = tmp_path / "dados"
    control = synthetic(root, n=4)
    shutil.copytree(root / "AB01", root / "CD02")
    shutil.copytree(root / "AB01", root / "EF03")
    indexed = scan(root, control)
    indexed["include"] = True
    indexed.to_csv(control, index=False)
    (root / indexed.loc[indexed.subject.eq("AB01"), "signal_path"].item()).unlink()
    (root / indexed.loc[indexed.subject.eq("CD02"), "marker_path"].item()).unlink()
    calls = []

    def analyze_present(root, row, cfg, directory, mode, detailed, protocols, included, compare, cache):
        calls.append(row.subject)
        assert included.subject.tolist() == ["EF03"]
        return {"run_id": row.run_id, "project": row.project, "group": row.group, "subject": row.subject,
                "session": row.session, "block_type": row.block_type, "status": "ok"}

    monkeypatch.setattr(analyze, "analyze_run", analyze_present)
    output = tmp_path / "report"
    results = batch(root, control, output, quick_config(), mode="ephys")
    assert calls == ["EF03"]
    unavailable = pd.read_csv(output / "unavailable_control.csv", keep_default_na=False).set_index("subject")
    assert unavailable.loc["AB01", "missing_signal_path"]
    assert unavailable.loc["CD02", "missing_marker_path"]
    assert sorted(result["subject"] for result in results if result.get("missing_files")) == ["AB01", "CD02"]
    page = (output / "index.html").read_text()
    assert "unavailable_control.csv" in page and "Indisponível: arquivo ausente" in page
    captured = capsys.readouterr()
    assert "2 de 3 registros incluídos" in captured.out
    assert "Traceback" not in captured.err
    assert pd.read_csv(control).include.all()
