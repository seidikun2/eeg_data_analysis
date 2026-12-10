"""Leitura local, tabela de controle e reconstrução auditável das fases."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import mne
import numpy as np
import pandas as pd

CHANNEL_MAP = dict(zip(
    [f"ch{i}" for i in range(1, 16)],
    "FC3 FCz C5 C3 FC4 C1 CP3 Cz C2 C4 CP1 CPz CP4 CP2 C6".split(),
))
ITALIA_CHANNELS = "Fp1 Fpz Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 M1 T7 C3 Cz C4 T8 M2 CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 AF7 AF3 AF4 AF8 F5 F1 F2 F6 FC3 FCz FC4 C5 C1 C2 C6 CP3 CP4 P5 P1 P2 P6 FT7 FT8 TP7 TP8".split()


def project_name(path):
    parts = [p.casefold() for p in Path(path).parts]
    return "Italia" if any(p in {"projeto italia", "projeto itália"} for p in parts) else "Brasil"

COLORS      = {
    "LEFT": "#0072B2", "RIGHT": "#D55E00", "BOTH": "#332288",
    "REST": "#4D4D4D", "ATTENTION": "#009E73",
    "REST_STIM": "#CC79A7", "MOVE": "#E69F00",
}
BLOCKS      = ["repouso_olhos", "IM_treino", "EM_treino", "online_com_feedback", "online_sem_feedback"]
PROTOCOLS   = {
    "left_right": ["LEFT", "RIGHT"],
    "rest_move": ["REST", "MOVE"],
    "attention_move": ["ATTENTION", "MOVE"],
    "reststim_move": ["REST_STIM", "MOVE"],
    "rest_left_right": ["LEFT", "RIGHT", "REST"],
}


def settings(path=None):
    base = json.loads(Path(__file__).with_name("config.json").read_text())
    if path:
        supplied = json.loads(Path(path).read_text())
        unknown  = set(supplied) - set(base)
        if unknown:
            raise ValueError(f"Parâmetros desconhecidos: {sorted(unknown)}")
        base.update(supplied)
    if not 0 < base["l_freq"] < base["h_freq"]:
        raise ValueError("Exigir 0 < l_freq < h_freq.")
    for name in ["baseline", "active"]:
        lo, hi = base[name]
        if not base["epoch_tmin"] <= lo < hi <= base["epoch_tmax"]:
            raise ValueError(f"{name} precisa estar dentro da época.")
    if base["step"] <= 0 or min(base["windows"]) <= 0 or min(base["offsets"]) < 0:
        raise ValueError("Janelas/passo positivos; offsets não negativos.")
    if base["erd_baseline_mode"] not in {"preceding_pause", "fixed", "attention"}:
        raise ValueError("erd_baseline_mode deve ser preceding_pause ou fixed.")
    if base["curve_smoothing_s"] <= 0:
        raise ValueError("curve_smoothing_s deve ser positivo.")
    return base


def truth(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "sim"])


def save_table(frame, path):
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            frame.to_csv(handle, index=False)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def relocate_index_paths(root, by_path, signals):
    """Match moved recordings only when name and session identity are unambiguous."""
    from collections import defaultdict
    from acquisition_metadata import path_identity

    def identity(path):
        return project_name(path), *path_identity(path), Path(path).name

    live, missing = defaultdict(list), defaultdict(list)
    for signal in signals:
        relative = signal.relative_to(root).as_posix()
        live[identity(relative)].append(relative)
    for path in by_path:
        if not (root / path).is_file():
            missing[identity(path)].append(path)
    for key, previous_paths in missing.items():
        candidates = live.get(key, [])
        _, _, subject, session, _ = key
        if "UNKNOWN" in (subject, session) or len(previous_paths) != 1 or len(candidates) != 1:
            continue
        previous, current = previous_paths[0], candidates[0]
        if current in by_path:
            continue
        row = by_path.pop(previous)
        row.pop("marker_path", None)
        by_path[current] = {**row, "signal_path": current, "previous_signal_path": previous}


def scan(root, control):
    from acquisition_metadata import (
        EDITABLE, acquisition_rows, assign_run_ids, block_type, group_from_path, leg_stage,
        link_proposals, path_identity, recording_metadata,
    )

    root, control = Path(root).resolve(), Path(control)
    acquired = acquisition_rows(root, control)
    old = pd.read_csv(control, keep_default_na=False, dtype=str) if control.exists() else pd.DataFrame()
    by_path = {}
    for previous in old.to_dict("records"):
        path = Path(previous["signal_path"].replace(chr(92), "/"))
        if path.is_absolute() and path.is_relative_to(root):
            path = path.relative_to(root)
        key = path.as_posix()
        if key in by_path:
            raise ValueError(f"Arquivo repetido na tabela de controle: {key}")
        by_path[key] = {**previous, "signal_path": key}
    signals = sorted(path for path in root.rglob("*_signal_*.csv") if path.is_file())
    relocate_index_paths(root, by_path, signals)
    rows = []
    seen_old = set()
    for signal in signals:
        relative = signal.relative_to(root).as_posix()
        parts = signal.relative_to(root).parts
        project = project_name(relative)
        path_group, subject, session = path_identity(relative)
        block = next((part for part in parts[:-1] if block_type(part) != "UNKNOWN"), "UNKNOWN")
        stamp = signal.stem.rsplit("_signal_", 1)[-1]
        stage = "train" if "train" in [part.lower() for part in parts] or "_train_" in signal.stem.lower() else ""
        previous = by_path.get(relative, {})
        metadata = recording_metadata(signal, acquired.get(signal.resolve(), {}))
        marker = signal.with_name(signal.name.replace("_signal_", "_markers_"))
        marker_path = metadata.get("marker_path") or previous.get("marker_path")
        if marker_path:
            candidate = (root / str(marker_path).replace(chr(92), "/")).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                marker = candidate
        subject, session = metadata.get("subject") or subject, metadata.get("session") or session
        block = metadata.get("block") or block
        stamp = metadata.get("stamp") or stamp
        stage = metadata.get("stage") or stage
        kind = block_type(metadata.get("block_type") or block)
        if kind == "online_definir" and metadata.get("feedback_condition"):
            kind = block_type("online_" + str(metadata["feedback_condition"]))
        if kind in {"UNKNOWN", "online_definir"}:
            file_kind = block_type(signal.stem.split("_signal_", 1)[0])
            if file_kind in BLOCKS:
                kind = file_kind
        group = group_from_path(previous.get("group") or metadata.get("group", ""), relative)
        prefix = "Italia_" if project == "Italia" else ""
        group_prefix = f"{path_group}_" if path_group != "UNASSIGNED" else ""
        generated = f"{prefix}{group_prefix}{subject}_{session}_{block}_{stage}_{stamp}"
        source_id = str(metadata.get("run_id") or
                        previous.get("source_run_id", previous.get("run_id", "")))
        rid = previous.get("run_id") or (prefix + source_id if source_id else generated)
        row = dict(include=False, group=group, project=project, subject=subject, session=session,
                   block=block, block_type=kind, stage=stage, stamp=stamp)
        row.update({name: value for name, value in metadata.items()
                    if name not in {"run_id", "block_type", "signal_path", "marker_path", "status", "available"}
                    and value is not None and not isinstance(value, (list, dict))})
        row.update({k: v for k, v in previous.items() if k not in {"available", "train_proposal", "cycle_proposal", "link_status"}})
        if previous:
            seen_old.add(relative)
            row["block_type"] = block_type(row["block_type"])
        row["group"] = group
        row["stage"] = leg_stage(signal.stem, block) or row.get("stage", "")
        if row["block_type"] == "UNKNOWN" and kind in BLOCKS:
            row["block_type"] = kind
        row.update(run_id=rid, source_run_id=source_id, signal_path=relative,
                   marker_path=marker.relative_to(root).as_posix(),
                   available=marker.is_file(), acquisition_status=metadata.get("status")
                   or previous.get("acquisition_status") or previous.get("status", ""))
        if row["block_type"] in {"online_com_feedback", "online_sem_feedback"} and not row.get("feedback_condition"):
            row["feedback_condition"] = row["block_type"].removeprefix("online_")
        for field in EDITABLE:
            row.setdefault(field, "")
        rows.append(row)
    if not rows:
        raise ValueError(f"Nenhum *_signal_*.csv encontrado em {root}.")
    rows.extend({**r, "available": False} for key, r in by_path.items() if key not in seen_old)
    assign_run_ids(rows, by_path)
    current = pd.DataFrame(rows).fillna("")
    current["include"] = truth(current.include)
    current = link_proposals(current)
    control.parent.mkdir(parents=True, exist_ok=True)
    save_table(current, control)
    return current


def read_control(control):
    from acquisition_metadata import block_type, group_from_path, leg_stage, link_proposals, valid_run_id

    frame = pd.read_csv(control, keep_default_na=False, dtype=str)
    if frame.run_id.duplicated().any() or not frame.run_id.map(valid_run_id).all():
        raise ValueError("run_id inválido ou duplicado. Atualize o índice com analyze.py index.")
    if "project" not in frame:
        frame["project"] = frame.signal_path.map(project_name)
    groups = frame.get("group", pd.Series("", index=frame.index))
    frame["group"] = [group_from_path(group, path) for group, path in zip(groups, frame.signal_path)]
    frame["block_type"] = frame.block_type.map(block_type)
    inferred = frame.signal_path.map(lambda path: Path(path).stem.split("_signal_", 1)[0]).map(block_type)
    frame["block_type"] = frame.block_type.where(~frame.block_type.eq("UNKNOWN"), inferred)
    if "stage" not in frame:
        frame["stage"] = ""
    stages = frame.signal_path.map(lambda path: leg_stage(Path(path).stem, Path(path).parent.name))
    frame["stage"] = stages.where(stages.ne(""), frame.stage)
    frame = link_proposals(frame)
    return frame


def selection(control, subjects=None, sessions=None, blocks=None, runs=None, projects=None):
    from acquisition_metadata import chronological

    frame = read_control(control)
    frame = frame[truth(frame.include) & frame.block_type.isin([*BLOCKS, "online_definir"])].copy()
    for column, values in [("subject", subjects), ("session", sessions), ("block_type", blocks), ("run_id", runs), ("project", projects)]:
        if values:
            frame = frame[frame[column].isin(values)]
    return chronological(frame)


def trials_from_markers(markers, signal_end, duration):
    trials = []
    attention = stimulus = np.nan
    cls = "UNKNOWN"
    end = signal_end
    for row in markers.itertuples():
        label = str(row.label).strip().upper()
        time = float(row.lsl_time_s)
        if label == "BLOCK_END":
            end = min(end, time)
            break
        if label in {"BASELINE", "BLOCK_START", "ATTENTION"}:
            attention = time if label == "ATTENTION" else np.nan
            stimulus, cls = np.nan, "UNKNOWN"
        elif label in {"REST_STIM", "REST_MI_STIM"} or label.endswith("_MI_STIM"):
            cls = "REST_STIM" if label in {"REST_STIM", "REST_MI_STIM"} else label.removesuffix("_MI_STIM")
            stimulus = time
        elif label == "ATTEMPT":
            trials.append(dict(trial=len(trials), trial_class=cls, attention_start=attention,
                               stimulus_start=stimulus, attempt_start=time, pause_start=np.nan,
                               pause_source="inferred"))
            attention = stimulus = np.nan
            cls = "UNKNOWN"
        elif label in {"REST", "PAUSE", "PAUSA"}:
            if trials and np.isnan(trials[-1]["pause_start"]):
                trials[-1].update(pause_start=time, pause_source="marker")
            attention = stimulus = np.nan
            cls = "UNKNOWN"
    frame = pd.DataFrame(trials, columns=["trial", "trial_class", "attention_start", "stimulus_start",
                                         "attempt_start", "pause_start", "pause_source"])
    frame["attention_end"] = frame.stimulus_start
    frame["stimulus_end"] = frame.attempt_start
    frame["pause_start"] = frame.pause_start.fillna(frame.attempt_start + duration)
    frame["attempt_end"] = frame.pause_start
    known_start = frame.attention_start.fillna(frame.stimulus_start).fillna(frame.attempt_start)
    frame["pause_end"] = known_start.shift(-1).fillna(end).clip(upper=end)
    known_class = frame.trial_class.isin(["LEFT", "RIGHT", "BOTH", "REST_STIM"])
    stim_valid = frame.stimulus_start < frame.attempt_start
    attention_valid = frame.attention_start.isna() | (frame.attention_start < frame.stimulus_start)
    complete = (frame.attempt_start < frame.attempt_end) & (frame.attempt_end <= frame.pause_end)
    frame["valid"] = known_class & stim_valid & attention_valid & complete
    frame["marker_issue"] = np.select(
        [~known_class | ~stim_valid, ~attention_valid, ~complete, frame.attention_start.isna()],
        ["Estímulo de classe ausente ou fora de ordem", "ATTENTION fora de ordem",
         "ATTEMPT truncado ou fora dos limites", "Sem ATTENTION; fases marcadas preservadas"], default="")
    return frame


def sample_clock(times, cfg):
    """Preserva as linhas EEG; ajusta somente o relógio sob hipótese de aquisição uniforme."""
    delta = np.diff(times)
    positive = delta[delta > 0]
    if not len(positive):
        raise ValueError("Sem progressão temporal para estimar a taxa de amostragem.")
    dt = float(np.median(positive))
    if np.all(delta > 0):
        for edge in np.flatnonzero(delta > 1.75 * dt):
            if edge < 8 or edge + 9 >= len(delta):
                continue
            neighborhood = np.r_[delta[edge-8:edge], delta[edge+1:edge+9]]
            if np.all(np.abs(neighborhood - dt) < .25 * dt):
                raise ValueError(f"Lacuna de aquisição de {delta[edge]:.4f}s após amostra {edge}; "
                                 "separe o registro antes de filtrar ou inferir uma timeline.")
    jitter = float(np.quantile(np.abs(delta / dt - 1), 0.99))
    drift  = float(np.max(np.abs(times - (times[0] + np.arange(len(times)) * dt))))
    irregular = bool(np.any(delta <= 0) or jitter > cfg["jitter_tolerance"]
                     or np.max(delta) > 1.5 * dt or drift > 2 * dt)
    mode = cfg["timestamp_policy"]
    if mode not in {"sample_clock", "strict"}:
        raise ValueError("timestamp_policy deve ser sample_clock ou strict.")
    if irregular and mode == "strict":
        raise ValueError("Timestamps do sinal duplicados ou fora de ordem, ou amostragem irregular (modo strict).")
    corrected = times.copy()
    if irregular:
        # Ajuste centrado evita perda de precisão em timestamps LSL grandes.
        x = np.arange(len(times), dtype=float)
        y = times - times[0]
        keep = np.ones(len(times), dtype=bool)
        for _ in range(4):
            slope, intercept = np.polyfit(x[keep], y[keep], 1)
            residual = y - (intercept + slope * x)
            center = np.median(residual)
            mad = 1.4826 * np.median(np.abs(residual - center))
            keep = np.abs(residual - center) <= max(4 * mad, 2 * abs(slope))
            if keep.sum() < 10:
                raise ValueError("Suporte insuficiente para reconstruir relógio de amostragem.")
        corrected = times[0] + intercept + slope * x
        correction = float(np.max(np.abs(corrected - times)))
        if slope <= 0 or correction > cfg["max_timestamp_correction_s"]:
            raise ValueError(f"Relógio inconsistente: ajuste máximo {correction:.4f}s. "
                             "Conferir gaps, reinício do relógio ou ordem real das amostras; não reordenar EEG automaticamente.")
        dt = float(slope)
        warnings.warn(f"Relógio EEG reconstruído sem remover/reordenar amostras: "
                      f"{sum(delta == 0)} intervalos repetidos, {sum(delta < 0)} reversões; "
                      f"ajuste máximo {correction:.6f}s. Conferir timing no relatório.", RuntimeWarning)
    timing = dict(sfreq=1 / dt, policy=mode, reconstructed=irregular,
                  duplicate_intervals=int(sum(delta == 0)), reversed_intervals=int(sum(delta < 0)),
                  max_correction_s=float(np.max(np.abs(corrected - times))),
                  jitter_p99=jitter, timestamp_drift_s=drift,
                  assumption="Ordem das linhas representa ordem de aquisição; taxa uniforme; sem perda de amostras.")
    return corrected, timing


@dataclass
class Run:
    row: pd.Series
    raw: mne.io.BaseRaw
    clean: mne.io.BaseRaw
    times: np.ndarray
    trials: pd.DataFrame
    qc: dict


def signal_channels(signal, mapping, montage):
    """Resolve acquisition labels while retaining the legacy numbered channel map."""
    metadata = {"iso_time", "lsl_time_s", "local_recv_s", "source_lsl_time_s", "clock_correction_s"}
    columns = [name for name in signal if name not in metadata]
    triggers = [name for name in columns if name.strip().casefold() == "trigger"]
    electrodes = [name for name in columns if name not in triggers]
    if not electrodes or len(triggers) > 1:
        raise ValueError(f"Cabeçalho de sinal inválido: {columns!r}.")
    numbered = {}
    for name in electrodes:
        match = re.fullmatch(r"ch([1-9]\d*)(?:_car)?", name.strip(), re.I)
        if match:
            numbered[name] = int(match[1])
    if numbered:
        if len(numbered) != len(electrodes):
            raise ValueError(f"Cabeçalho mistura canais numerados e rótulos: {electrodes!r}.")
        electrodes = sorted(numbered, key=numbered.__getitem__)
        if sorted(numbered.values()) != list(range(1, len(electrodes) + 1)):
            raise ValueError("Canais numerados devem ser consecutivos a partir de ch1.")
        if len(electrodes) == len(mapping) + 1 and not triggers:
            triggers = [electrodes.pop()]
        if len(electrodes) > len(mapping):
            raise ValueError("Canais sem mapa: revise channel_names e o cabeçalho.")
        names = list(mapping[:len(electrodes)])
    else:
        canonical = {name.casefold(): name for name in mne.channels.make_standard_montage(montage).ch_names}
        unknown = [name for name in electrodes if name.strip().casefold() not in canonical]
        if unknown:
            raise ValueError(f"Colunas de sinal sem eletrodo reconhecido: {unknown!r}. Confira o cabeçalho de aquisição.")
        names = [canonical[name.strip().casefold()] for name in electrodes]
        if len(set(names)) != len(names):
            raise ValueError("Rótulos de eletrodos duplicados no sinal.")
    if triggers and not np.all(signal[triggers[0]].to_numpy(float) == 0):
        raise ValueError(f"Canais sem mapa: canal extra {triggers[0]!r}: só é ignorado se totalmente zerado (TRIGGER).")
    return electrodes, names, bool(triggers)


def load_run(root, row, cfg):
    signal  = pd.read_csv(Path(root) / row.signal_path)
    markers = pd.read_csv(Path(root) / row.marker_path)
    if not {"lsl_time_s", "label"}.issubset(markers):
        raise ValueError("Markers requer lsl_time_s e label.")
    if "lsl_time_s" not in signal:
        raise ValueError(f"Signal requer lsl_time_s; cabeçalho encontrado: {list(signal)!r}.")
    project = str(row.get("project", project_name(row.signal_path)))
    mapping = cfg.get("channel_names") or (ITALIA_CHANNELS if project == "Italia" else list(CHANNEL_MAP.values()))
    available = mne.channels.get_builtin_montages()
    montage = "colin27_1020" if "colin27_1020" in available else "standard_1020"
    cols, names, ignored_trigger = signal_channels(signal, mapping, montage)
    times = signal.lsl_time_s.to_numpy(float)
    data  = signal[cols].to_numpy(float).T * cfg["scale_to_volts"]
    if len(times) < 10 or not np.isfinite(data).all() or not np.isfinite(times).all():
        raise ValueError("Sinal curto ou valores NaN/Inf: corrigir o arquivo, sem imputação silenciosa.")
    times, timing = sample_clock(times, cfg)
    sfreq = timing["sfreq"]
    jitter = timing["jitter_p99"]
    drift  = timing["timestamp_drift_s"]
    if cfg["h_freq"] >= sfreq / 2:
        raise ValueError("h_freq precisa ser menor que Nyquist.")
    if not np.isfinite(markers.lsl_time_s.to_numpy(float)).all():
        raise ValueError("Timestamp de marcador inválido.")
    markers = markers.sort_values("lsl_time_s", kind="stable").reset_index(drop=True)
    markers["label"] = markers.label.astype(str).str.strip().str.upper()
    outside = (markers.lsl_time_s < times[0]) | (markers.lsl_time_s > times[-1])
    marker_bounds = dict(outside_count=int(outside.sum()),
                         before_s=float(max(0, times[0] - markers.lsl_time_s.min())),
                         after_s=float(max(0, markers.lsl_time_s.max() - times[-1])))
    overlaps = markers.lsl_time_s.between(times[0], times[-1]).any()
    if not overlaps:
        warnings.warn("Nenhum marcador sobrepõe o sinal; apenas qualidade do EEG disponível.", RuntimeWarning)
    elif outside.any():
        warnings.warn("Marcadores nas bordas/fora do sinal: registrados no QC, sem deslocar ou recortar timestamps.", RuntimeWarning)
    source_sfreq, source_samples = sfreq, len(times)
    source_peak_to_peak = dict(zip(names, np.ptp(data, axis=1) * 1e6))
    from scipy.signal import welch
    frequency,spectrum=welch(data,fs=sfreq,nperseg=min(len(times),round(4*sfreq)),axis=-1)
    total=spectrum[:,(frequency>=1)&(frequency<min(100,sfreq/2))].sum(axis=1)
    line=spectrum[:,(np.abs(frequency-50)<=1)|(np.abs(frequency-60)<=1)].sum(axis=1)/np.maximum(total,1e-30)*100
    # A full ±1 Hz band must fit below source Nyquist; unavailable is not zero.
    if sfreq/2 <= 61 or len(times)/sfreq < 2:
        line[:]=np.nan
    source_line_noise=dict(zip(names,[float(v) if np.isfinite(v) else None for v in line]))
    factor = cfg.get("analysis_decimation", "auto")
    factor = (2 if sfreq >= 250 else 1) if factor == "auto" else int(factor)
    if factor not in {1, 2}:
        raise ValueError("analysis_decimation deve ser auto, 1 ou 2.")
    if cfg["h_freq"] >= sfreq / factor / 2:
        raise ValueError("Decimação deixaria h_freq acima de Nyquist.")
    if factor > 1:
        # Causal antialiasing precedes simple stride; the same signal feeds train/test.
        data = mne.filter.filter_data(data, sfreq, None, min(cfg["h_freq"], sfreq / factor * .4),
                                    method="iir", phase="forward", iir_params=dict(order=8, ftype="butter"), verbose=False)[:, ::factor]
        times, sfreq = times[::factor], sfreq / factor

    raw   = mne.io.RawArray(data, mne.create_info(names, sfreq, "eeg"), verbose=False)
    raw.set_montage(montage, on_missing="raise", verbose=False)
    bads = [v.strip() for v in str(row.get("bad_channels", "")).split(",") if v.strip()]
    if set(bads) - set(names):
        raise ValueError(f"Canais ruins desconhecidos: {set(bads) - set(names)}")
    if len(names) - len(bads) < 3:
        raise ValueError("Exigir pelo menos três canais utilizáveis.")
    raw.info["bads"] = bads
    clean            = raw.copy()
    notch            = [float(f) for f in cfg["notch"] if float(f) < sfreq / 2]
    if notch:
        clean.notch_filter(notch, picks="eeg", verbose=False)
    clean.filter(cfg["l_freq"], cfg["h_freq"], picks="eeg", verbose=False)
    if cfg["reference"] == "average":
        clean.set_eeg_reference("average", projection=False, verbose=False)
    elif cfg["reference"] != "original":
        raise ValueError("reference deve ser average ou original.")
    from resting import eye_intervals
    eye_states = eye_intervals(markers, times[0], times[-1])
    is_rest = bool(eye_states)
    start_labels = {"EYES_OPEN", "EYES_CLOSED"} if is_rest else {"BASELINE", "BLOCK_START"}
    present_labels = set(markers.label)
    missing_edges = [name for name, present in (("início", bool(start_labels & present_labels)),
                                                 ("fim", "BLOCK_END" in present_labels)) if not present]
    marker_status = "Sem marcadores sobrepostos" if not overlaps else (
        "Sem marcador de " + " e ".join(missing_edges) if missing_edges else "Início e fim marcados")
    trials = trials_from_markers(markers, times[-1], cfg["attempt_duration"])
    supported = trials.attempt_start.between(times[0], times[-1])
    trials.loc[~supported, "marker_issue"] = "ATTEMPT fora da cobertura do EEG"
    trials["valid"] &= supported
    trials["manual_exclusion"] = False
    qc = dict(source_line_noise_percent=source_line_noise, source_peak_to_peak_uv=source_peak_to_peak, project=project, source_sfreq=source_sfreq, source_samples=source_samples, decimation=factor, ignored_zero_trigger=ignored_trigger, sfreq=sfreq, n_samples=len(times), duration_s=float(times[-1] - times[0]),
              jitter_p99=jitter, timestamp_drift_s=drift, timing=timing, montage=montage, signal_columns=cols, marker_bounds=marker_bounds, channels=names, bad_channels=bads,
              peak_to_peak_uv=dict(zip(names, np.ptp(data, axis=1) * 1e6)),
              std_uv=dict(zip(names, np.std(data, axis=1) * 1e6)),
              flat_step_fraction=dict(zip(names, np.mean(np.abs(np.diff(data, axis=1)) < 1e-12, axis=1))),
              n_trials=len(trials), invalid_or_excluded=int((~trials.valid).sum()),
              inferred_pauses=int((trials.pause_source == "inferred").sum()),
              marker_counts=markers.label.value_counts().to_dict(), marker_status=marker_status,
              eye_intervals=eye_states)
    return curate_trials(Run(row, raw, clean, times, trials, qc), row.get("exclude_trials", ""))


def curate_trials(run, value):
    from dataclasses import replace

    trials = run.trials.copy()
    excluded = {int(v.strip()) for v in str(value).split(",") if v.strip()}
    if excluded - set(trials.trial):
        raise ValueError("exclude_trials contém IDs inexistentes (IDs começam em zero).")
    trials["manual_exclusion"] = trials.trial.isin(excluded)
    trials["valid"] &= ~trials.manual_exclusion
    qc = {**run.qc, "invalid_or_excluded": int((~trials.valid).sum())}
    return replace(run, trials=trials, qc=qc)


def make_epochs(run, cfg):
    rows   = run.trials[run.trials.valid].copy()
    codes  = {name: i + 1 for i, name in enumerate(["LEFT", "RIGHT", "BOTH", "REST_STIM"])}
    events = np.array([[round((r.attempt_start - run.times[0]) * run.raw.info["sfreq"]),
                        0, codes[r.trial_class]] for r in rows.itertuples()], int)
    if not len(events):
        raise ValueError("Nenhum trial válido após controle de dados.")
    kwargs = dict(events=events, event_id={k: v for k, v in codes.items() if v in events[:, 2]},
                  tmin=cfg["epoch_tmin"], tmax=cfg["epoch_tmax"], baseline=None,
                  metadata=rows.reset_index(drop=True), preload=True, verbose=False)
    before = mne.Epochs(run.raw, **kwargs)
    after  = mne.Epochs(run.clean, **kwargs)
    after.drop_bad(reject={"eeg": cfg["reject_uv"] * 1e-6}, flat={"eeg": cfg["flat_uv"] * 1e-6}, verbose=False)
    after.event_id = {name: code for name, code in after.event_id.items() if code in after.events[:, 2]}
    accepted             = set(after.metadata.trial) if len(after) else set()
    audit                = rows[["trial", "trial_class"]].copy()
    audit["accepted"]    = audit.trial.isin(accepted)
    audit["drop_reason"] = [";".join(after.drop_log[i]) for i in range(len(rows))]
    return before, after, audit


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
