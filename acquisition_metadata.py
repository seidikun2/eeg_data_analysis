"""Import local new-real-time-bci catalog rows and per-recording JSON."""

from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


COLLECTION_GROUPS = {"CTRL", "TEST", "LM", "LION"}
SESSION_KEYS = ["project", "group", "subject", "session"]


def path_identity(path):
    parts = Path(str(path).replace(chr(92), "/")).parts
    sessions = [i for i, part in enumerate(parts[:-1]) if i > 0 and re.fullmatch(r"S\d+", part, re.I)]
    for i in sessions:
        if i >= 2 and parts[i - 2].upper() in COLLECTION_GROUPS:
            return parts[i - 2].upper(), parts[i - 1], parts[i].upper()
    if sessions:
        i = sessions[0]
        return "UNASSIGNED", parts[i - 1], parts[i].upper()
    return "UNASSIGNED", "UNKNOWN", "UNKNOWN"


def group_from_path(group, path):
    value = str(group).strip()
    return value if value and value.upper() != "UNASSIGNED" else path_identity(path)[0]


EDITABLE = (
    "include", "group", "block_type", "bad_channels", "exclude_trials", "reason",
    "train_run_id", "cycle", "repetition", "comment", "feedback_condition",
    "order", "interrupt_reason",
)
PRESENTATION = (
    "stamp", "order", "cycle", "repetition", "comment", "feedback_condition",
    "include", "reason", "train_run_id", "train_proposal", "link_status", "cycle_proposal",
    "started_at", "ended_at", "acquisition_status", "interrupt_reason", "group", "stage",
    "source_run_id", "unresolved_train_run_id", "previous_signal_path",
)
ACQUISITION_FIELDS = (
    *EDITABLE, "cap", "age", "sex", "laterality", "collection_date", "experimenter",
    "comment_updated_at", "started_at", "ended_at", "complete", "signal_bytes",
    "signal_mb", "marker_bytes", "report_path", "cv_status", "cv_accuracy",
    "cv_std", "cv_balanced_accuracy", "cv_trial_accuracy", "cv_splits",
    "evaluation_error", "subject", "session", "stage",
)


def valid_run_id(value):
    return value not in {"", ".", ".."} and not any(char in value for char in ("/", "\\", "\x00"))


def assign_run_ids(rows, previous):
    """Keep established IDs where unique and use stable path suffixes for collisions."""
    old_counts = Counter(row["run_id"] for row in previous.values())
    requested = Counter(row["run_id"] for row in rows)
    established = {path: row["run_id"] for path, row in previous.items()
                   if old_counts[row["run_id"]] == 1 and valid_run_id(row["run_id"])}
    reserved = set(established.values())
    pending = []
    for row in rows:
        path = row["signal_path"]
        run_id = row["run_id"]
        if path in established:
            row["run_id"] = established[path]
        elif requested[run_id] == 1 and valid_run_id(run_id) and run_id not in reserved:
            reserved.add(run_id)
        else:
            pending.append(row)
    for row in pending:
        path = row["signal_path"]
        label = re.sub(r"[^\w.-]+", "_", row["run_id"]).strip("._-")[:140] or "registro"
        digest = hashlib.sha256(path.encode("utf-8")).hexdigest()[:12]
        base = f"{label}_{digest}"
        run_id, sequence = base, 2
        while run_id in reserved:
            run_id = f"{base}_{sequence}"
            sequence += 1
        row["run_id"] = run_id
        reserved.add(run_id)

    def scope(row):
        return tuple(row.get(field, "") for field in SESSION_KEYS)

    aliases = defaultdict(set)
    for row in rows:
        if row.get("block_type") != "IM_treino":
            continue
        old_id = previous.get(row["signal_path"], {}).get("run_id")
        for alias in (old_id, row.get("source_run_id"), row["run_id"]):
            if alias:
                aliases[(*scope(row), alias)].add(row["run_id"])
    for row in rows:
        ref = row.get("train_run_id", "")
        if not ref:
            continue
        # A saved link referenced a concrete older ID. Interpret it in the
        # old index first, before considering aliases from newly found files.
        if row["signal_path"] in previous and old_counts[ref] == 1 and ref in reserved:
            continue
        matches = aliases.get((*scope(row), ref), set())
        if len(matches) == 1:
            row["train_run_id"] = next(iter(matches))
        elif len(matches) > 1:
            row["unresolved_train_run_id"] = ref
            row["train_run_id"] = ""


def acquisition_rows(root, control):
    rows = {}
    for catalog in sorted(root.rglob("dataset_index.csv")):
        if catalog.resolve() == control.resolve():
            continue
        frame = pd.read_csv(catalog, keep_default_na=False, dtype=str)
        for row in frame.to_dict("records"):
            if not row.get("signal_path"):
                continue
            signal = (catalog.parent / row["signal_path"].replace("\\", "/")).resolve()
            if signal.is_relative_to(root):
                marker = row.get("marker_path")
                if marker:
                    row["marker_path"] = str((catalog.parent / marker.replace(chr(92), "/")).resolve())
                if signal in rows and row != rows[signal]:
                    raise ValueError(f"Tabelas de aquisição conflitantes para {signal.relative_to(root)}.")
                rows[signal] = row
    return rows


def recording_metadata(signal, table):
    sidecar = signal.with_suffix(".json")
    data = json.loads(sidecar.read_text(encoding="utf-8-sig")) if sidecar.exists() else {}
    row = {**data.get("catalog", {}), **data.get("evaluation_summary", {}), **table}
    experiment = (data.get("effective_config") or data.get("config") or {}).get("experiment", {})
    identity = data.get("recording_identity") or {}
    session_dir = next((parent for parent in signal.parents if re.fullmatch(r"S\d+", parent.name, re.I)), None)
    registration_path = session_dir / "session.json" if session_dir is not None else None
    registration = json.loads(registration_path.read_text(encoding="utf-8-sig")) if registration_path and registration_path.exists() else {}
    for source in (data.get("participant_snapshot") or {}, experiment, identity, data, registration):
        for field in ACQUISITION_FIELDS:
            if source.get(field) not in (None, "") and not row.get(field):
                row[field] = source[field]
    for field in ("subject", "session"):
        if not row.get(field) and experiment.get(f"{field}_id"):
            row[field] = experiment[f"{field}_id"]
    if str(row.get("session", "")).isdigit():
        row["session"] = f"S{row['session']}"
    if "comment" in data and (
        "comment" not in table or str(data.get("comment_updated_at", "")) > str(table.get("comment_updated_at", ""))
    ):
        row.update(comment=data["comment"], comment_updated_at=data.get("comment_updated_at", ""))
    if data.get("complete") is False:
        row.setdefault("interrupt_reason", data.get("reason", ""))
        row.setdefault("status", "partial")
    elif data.get("complete") is True:
        row.setdefault("status", "complete")
    block = str(experiment.get("session_type") or identity.get("block") or row.get("block", ""))
    if not row.get("block_type") and block:
        row["block_type"] = block
    return row


def block_type(value):
    name = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if re.search(r"(^|_)(repouso_olhos|olhos_abertos|olhos_fechados|resting)(_|$)", name):
        return "repouso_olhos"
    if re.search(r"(^|_)im_treino(_|$)", name):
        return "IM_treino"
    if re.search(r"(^|_)em_treino(_|$)", name):
        return "EM_treino"
    if "sem_feedback" in name or "no_feedback" in name or "without_feedback" in name or "nofeedback" in name:
        return "online_sem_feedback"
    if "com_feedback" in name or "with_feedback" in name or re.search(r"(^|_)pca($|_)", name):
        return "online_com_feedback"
    return "online_definir" if re.search(r"(^|_)online(_|$)", name) else "UNKNOWN"


def leg_stage(*titles):
    """Infer an experimental modality only from explicit title tokens."""
    name = "_".join(str(title).lower().replace("-", "_").replace(" ", "_") for title in titles)
    matches = [stage for stage, tokens in {
        "single_target": r"single_target|uma_perna|1_perna|one_leg",
        "two_legs": r"two_legs|duas_pernas|2_pernas",
    }.items() if re.search(rf"(^|_)({tokens})(_|$)", name)]
    return matches[0] if len(matches) == 1 else ""


def chronological(frame):
    ordered = frame.copy()
    order = pd.to_numeric(ordered.get("order", pd.Series("", index=ordered.index)), errors="coerce")
    keys = [name for name in SESSION_KEYS if name in ordered]
    groups = [ordered[name] for name in keys]
    complete_order = order.notna().groupby(groups).transform("all")
    ordered["_explicit_order"] = order.where(complete_order, 0)
    return ordered.sort_values([*keys, "_explicit_order", "stamp"],
                               kind="stable").drop(columns="_explicit_order").reset_index(drop=True)


def link_proposals(frame):
    frame = chronological(frame)
    frame["cycle_proposal"] = ""
    frame["train_proposal"] = ""
    frame["link_status"] = ""
    keys = [name for name in SESSION_KEYS if name in frame]
    for _, session in frame.groupby(keys, sort=False):
        cycle, feedback_seen = 1, set()
        for index, row in session.iterrows():
            if row.block_type == "IM_treino" and feedback_seen:
                cycle += 1
                feedback_seen.clear()
            if row.block_type.startswith("online_"):
                feedback_seen.add(row.block_type)
                source, status = training_link(row, session)
                if source is not None and not str(row.get("train_run_id", "")).strip():
                    frame.at[index, "train_proposal"] = source.run_id
                frame.at[index, "link_status"] = status
            if not str(row.get("cycle", "")).strip():
                frame.at[index, "cycle_proposal"] = f"{cycle} · revisar"
    return frame


def training_link(row, frame):
    explicit = str(row.get("train_run_id", "")).strip()
    if not explicit and row.get("unresolved_train_run_id"):
        return None, "Vínculo de treino ambíguo: selecione train_run_id no índice"
    if frame is None or frame.empty:
        return None, "Sem IM incluído e anterior"
    same = frame[
        (frame.project == row.get("project", "Brasil")) & (frame.subject == row.subject)
        & (frame.session == row.session) & (frame.block_type == "IM_treino")
        & (frame.stamp.astype(str) < str(row.stamp))
    ]
    if "include" in same:
        same = same[same.include.astype(str).str.strip().str.lower().isin(("true", "1", "yes", "sim"))]
    cycle = str(row.get("cycle", "")).strip()
    if "cycle" in same and cycle:
        candidate_cycle = same.cycle.astype(str).str.strip()
        same = same[candidate_cycle.eq(cycle) | (candidate_cycle.eq("") & bool(explicit))]
    group = row.get("group") or "UNASSIGNED"
    if "group" in same:
        same = same[same.group.replace("", "UNASSIGNED").eq(group)]
    stage = row.get("stage", "")
    if stage in ("single_target", "two_legs") and "stage" in same:
        if explicit or cycle:
            same = same[~same.stage.isin(("single_target", "two_legs")) | same.stage.eq(stage)]
        else:
            same = same[same.stage.eq(stage)]
    if "available" in same:
        same = same[same.available.astype(str).str.strip().str.lower().isin(("true", "1", "yes", "sim"))]
    if explicit:
        selected = same[same.run_id == explicit]
        return (selected.iloc[0], "Vínculo explícito") if len(selected) == 1 else (None, "Vínculo inválido: exigir IM incluído e anterior da mesma sessão e ciclo")
    if len(same) == 1:
        if stage in ("single_target", "two_legs") and not cycle:
            return same.iloc[0], "IM anterior único da mesma modalidade"
        return same.iloc[0], "Proposta única; confirme train_run_id" if cycle else "Proposta única; ciclo desconhecido"
    if len(same) > 1:
        return None, "Ambíguo: múltiplos IM anteriores; defina ciclo e train_run_id"
    return None, "Sem IM incluído e anterior"
