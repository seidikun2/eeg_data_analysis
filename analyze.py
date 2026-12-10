"""CLI batch, figuras de publicação e relatórios HTML locais."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import html
import importlib.metadata
import json
import tempfile
from pathlib import Path
from threading import Event, Thread
import traceback
import warnings
import time
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from reporting import Report, timeline_plot, batch_comparison, report_navigation
from analysis_views import stacked_snapshot, epoch_panels, erp_baseline, tangent_pca, robust_limit, spectral_figures
from eeg import COLORS, PROTOCOLS, load_run, make_epochs, read_control, scan, selection, settings, truth
from acquisition_metadata import PRESENTATION, SESSION_KEYS, training_link
from analysis_cache import EPHYS, FIGURE_DEPS, MODEL_DEPS, config_part, prepared_run
from checkpoints import Checkpoints
from resting import baseline_figure, eye_spectra, eye_spectra_figure, relative_to_open, usable_channels

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
mne.set_log_level("WARNING")


@contextmanager
def running_stage(label):
    started = time.monotonic()
    stop = Event()

    def report_elapsed():
        while not stop.wait(30):
            print(f"  {label} · aguardando cálculo ou cache há {time.monotonic() - started:.0f} s", flush=True)

    print(f"  {label}…", flush=True)
    reporter = Thread(target=report_elapsed, daemon=True)
    reporter.start()
    try:
        yield
    finally:
        stop.set()
        reporter.join()
        print(f"  {label} · {time.monotonic() - started:.1f} s decorridos", flush=True)


def save_figure(fig, directory, name, cfg, report=None, title=None):
    fig.savefig(directory / f"{name}.png", dpi=cfg["dpi"])
    fig.savefig(directory / f"{name}.pdf")
    if report is not None:
        labels = {"raw_antes_depois": "Snapshot 20 s · canais em offset · cinza/vermelho", "sanity_checks": "Sanity checks · amplitude, ruído e rejeição",
                  "epocas_canais": "Épocas · mapa por canal", "pca_2d_3d": "PCA · 2D e 3D", "dashboard": "Dashboard · visão geral",
                  "tempo_frequencia": "Tempo–frequência · visão global", "topografias_mu_beta": "Topografias · mu e beta", "espectrograma": "Espectrograma · canais centrais"}
        report.add_figure(fig, title=title or labels.get(name, name.replace("_", " · ")), image_format="png")
    plt.close(fig)


def central_picks(info):
    return [i for i, name in enumerate(info["ch_names"]) if name in {"C3", "Cz", "C4"} and name not in info["bads"]]


def quality_checks(run, audit, cfg):
    from scipy.signal import welch
    before    = run.raw.get_data() * 1e6
    after     = run.clean.get_data() * 1e6
    std       = after.std(axis=1)
    amplitude = np.diff(np.quantile(before, [.25,.75], axis=1),axis=0)[0] * .7413
    spread = float(np.subtract(*np.quantile(amplitude,[.75,.25])) * .7413)
    robust_z = (amplitude-np.median(amplitude))/spread if spread > 1e-12 else np.full(len(amplitude),np.nan)
    near_constant = np.array([run.qc['source_peak_to_peak_uv'][name] for name in run.raw.ch_names]) < cfg['flat_uv']
    flags = ['quase constante' if flat else ('amplitude atípica; revisar' if np.isfinite(z) and abs(z)>5 else 'sem alerta relativo') for flat,z in zip(near_constant,robust_z)]
    ratio     = std / max(np.median(std), 1e-12)
    freq, psd = welch(before, fs=run.raw.info['sfreq'], nperseg=min(before.shape[-1], int(4 * run.raw.info['sfreq'])), axis=-1)
    total     = psd[:, (freq >= 1) & (freq < min(100, run.raw.info['sfreq'] / 2))].sum(axis=1)
    line      = psd[:, ((abs(freq - 50) <= 1) | (abs(freq - 60) <= 1))].sum(axis=1) / np.maximum(total, 1e-20) * 100
    if "source_line_noise_percent" in run.qc:
        line=np.array([run.qc["source_line_noise_percent"][name] for name in run.raw.ch_names],dtype=float)
    rejected  = [sum(name in str(reason).split(';') for reason in audit.drop_reason) for name in run.raw.ch_names]
    frame     = pd.DataFrame(dict(channel=run.raw.ch_names, raw_dc_uv=np.median(before, axis=1),
                              raw_std_uv=before.std(axis=1), clean_std_uv=std, relative_std=ratio,
                              raw_peak_to_peak_uv=np.ptp(before, axis=1), clean_peak_to_peak_uv=np.ptp(after, axis=1),
                              robust_amplitude_uv=amplitude, robust_deviation=robust_z, near_constant=near_constant,
                              line_noise_percent=line, rejected_epochs=rejected,
                              excluded=[c in run.raw.info['bads'] for c in run.raw.ch_names],
                              flag=flags))
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), layout='constrained')
    x         = np.arange(len(frame))
    axes[0].bar(x - .18, frame.raw_std_uv, .36, color='0.6', label='Antes')
    axes[0].bar(x + .18, frame.clean_std_uv, .36, color='#0072B2', label='Depois')
    axes[0].set(yscale='log', ylabel='Desvio-padrão (µV)', title='Variação por canal · escala logarítmica; offsets DC na tabela')
    axes[0].legend()
    axes[1].bar(x, line, color='0.45')
    source_rate = run.qc["source_sfreq"]
    upper = min(100, source_rate / 2)
    axes[1].set(ylabel=f"% da potência 1–{upper:g} Hz",
                title=f"Rede 50/60 Hz ±1 Hz · aquisição {source_rate:.0f} Hz · antes de antialias/low-pass")
    axes[2].bar(x, rejected, color=".45")
    axes[2].set(ylabel="Épocas rejeitadas", ylim=(0, max(1, max(rejected, default=0) * 1.15)),
                title=f"{int((~audit.accepted).sum())}/{len(audit)} épocas rejeitadas · contribuição por canal")
    axes[2].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for ax in axes:
        ax.set_xticks(x, frame.channel, rotation=30, ha='right')
    return frame, fig


def erd_metrics(power, cfg):
    rows = []
    if power is None:
        return pd.DataFrame(columns=['trial', 'class', 'channel', 'band', 'erd_percent'])
    active = (power.times >= cfg['active'][0]) & (power.times <= cfg['active'][1])
    for i, trial in enumerate(power.metadata.itertuples()):
        for band in ['mu', 'beta']:
            keep = (power.freqs >= cfg[band][0]) & (power.freqs < cfg[band][1])
            for ch in central_picks(power.info):
                rows.append(dict(trial=int(trial.trial), **{'class': trial.trial_class}, channel=power.ch_names[ch], band=band,
                                 erd_percent=float(power.data[i, ch, keep][:, active].mean() * 100)))
    return pd.DataFrame(rows)


def baseline_intervals(run, epochs, cfg):
    intervals = []
    for row in epochs.metadata.itertuples():
        previous = run.trials[run.trials.trial < row.trial]
        pause    = previous.iloc[-1].pause_start if len(previous) else np.nan
        if cfg["erd_baseline_mode"] == "attention":
            start, end = row.attention_start + .1, row.stimulus_start - .1
            valid = bool(np.isfinite(start) and start >= run.times[0] and end <= row.attempt_start and end-start >= .5)
            intervals.append((start-row.attempt_start,end-row.attempt_start) if valid else None)
            continue
        if cfg["erd_baseline_mode"] == "preceding_pause" and np.isfinite(pause):
            end   = row.attention_start - .25
            start = max(pause + .25, end - 1.5)
        else:
            start, end = np.asarray(cfg["baseline"]) + row.attempt_start
        valid = bool(np.isfinite(pause) and start >= max(pause, run.times[0]) and end <= row.attention_start and end - start >= .5)
        intervals.append((start - row.attempt_start, end - row.attempt_start) if valid else None)
    return intervals


def baseline_trials(run, epochs, cfg):
    intervals = baseline_intervals(run, epochs, cfg)
    valid     = np.array([v is not None for v in intervals])
    audit     = pd.DataFrame([dict(trial=int(row.trial), baseline_in_pause=ok and cfg["erd_baseline_mode"] != "attention", baseline_valid=ok, baseline_phase="ATTENTION" if cfg["erd_baseline_mode"] == "attention" else "PAUSA",
                              baseline_start_s=interval[0] if ok else np.nan,
                              baseline_end_s=interval[1] if ok else np.nan,
                              reason="" if ok else "Baseline ausente/curta/fora do EEG; ERD excluído.")
                          for row, ok, interval in zip(epochs.metadata.itertuples(), valid, intervals)])
    return valid, audit


def time_frequency(run, epochs, cfg):
    intervals    = baseline_intervals(run, epochs, cfg)
    valid, audit = baseline_trials(run, epochs, cfg)
    if not valid.any():
        return None, audit
    used      = epochs[np.flatnonzero(valid)]
    intervals = {int(row.trial): interval for row, interval in zip(epochs.metadata.itertuples(), intervals) if interval is not None}
    tmin      = min(cfg["epoch_tmin"], min(v[0] for v in intervals.values()) - .5)
    used      = mne.Epochs(run.clean, events=used.events, event_id=used.event_id, tmin=tmin, tmax=cfg["epoch_tmax"],
                      baseline=None, preload=True, metadata=used.metadata, verbose=False)
    accepted  = []
    for i, row in enumerate(used.metadata.itertuples()):
        start, end = intervals[int(row.trial)]
        data       = used.get_data(picks=mne.pick_types(used.info, eeg=True, exclude="bads"))[i]
        data       = data[:, (used.times >= start) & (used.times <= end)]
        if data.shape[-1] and np.all(np.ptp(data, axis=1) <= cfg["reject_uv"] * 1e-6) and np.all(np.ptp(data, axis=1) >= cfg["flat_uv"] * 1e-6):
            accepted.append(i)
    used = used[accepted]
    keep = set(used.metadata.trial)
    for i, row in audit.iterrows():
        if row.baseline_valid and row.trial not in keep:
            audit.loc[i, ["baseline_in_pause", "baseline_valid", "reason"]] = [False, False, "Contexto indisponível ou artefato na baseline."]
    if not len(used):
        return None, audit
    freqs = np.asarray(cfg["frequencies"], float)
    if freqs.max() > cfg["h_freq"] or freqs.min() < cfg["l_freq"]:
        raise ValueError("Frequências TFR fora do filtro eletrofisiológico.")
    power = used.compute_tfr(method="morlet", freqs=freqs, n_cycles=freqs / 2, return_itc=False,
                             average=False, picks=mne.pick_types(used.info, eeg=True, exclude="bads"), decim=max(1, round(used.info["sfreq"] / 64)), n_jobs=1, verbose=False)
    audit["baseline_min_power_v2"] = np.nan
    audit["baseline_min_to_epoch_median"] = np.nan
    audit["max_absolute_erd_percent"] = np.nan
    retained = []
    for i, row in enumerate(used.metadata.itertuples()):
        start, end = intervals[int(row.trial)]
        mask = (power.times >= start) & (power.times <= end)
        record = audit.trial.eq(row.trial)
        if not mask.any():
            audit.loc[record, ["baseline_valid", "reason"]] = [False, "Nenhuma amostra da baseline na grade TFR."]
            continue
        baseline = power.data[i][..., mask].mean(axis=-1)
        if not np.all(np.isfinite(baseline) & (baseline > 0)):
            audit.loc[record, ["baseline_valid", "reason"]] = [False, "Potência de baseline não positiva ou não finita; normalização indefinida."]
            continue
        relative = baseline / np.maximum(np.median(power.data[i], axis=-1), np.finfo(float).tiny)
        mne.baseline.rescale(power.data[i], power.times, (start, end), mode="percent", copy=False, verbose=False)
        audit.loc[record, "baseline_min_power_v2"] = baseline.min()
        audit.loc[record, "baseline_min_to_epoch_median"] = relative.min()
        maximum = float(np.max(np.abs(power.data[i])) * 100)
        audit.loc[record, "max_absolute_erd_percent"] = maximum
        if relative.min() < .01:
            audit.loc[record, "reason"] = "Alerta: potência de baseline abaixo de 1% da mediana da época em algum canal/frequência; valores mantidos."
        retained.append(i)
    if not retained:
        return None, audit
    power = power[retained]
    power.crop(cfg["epoch_tmin"], cfg["epoch_tmax"])
    return power, audit


def tfr_figures(power, cfg):
    if power is None:
        return []
    classes   = list(power.event_id)
    bands = ("mu", "beta")
    topo, axes = plt.subplots(4, len(classes), figsize=(3.0 * len(classes), 9),
                             squeeze=False, layout="constrained")
    active = (power.times >= cfg["active"][0]) & (power.times <= cfg["active"][1])
    maps = {}
    for band in bands:
        mask = (power.freqs >= cfg[band][0]) & (power.freqs < cfg[band][1])
        if not mask.any():
            raise ValueError(f"Grade TFR sem frequências na banda {band}.")
        for cls in classes:
            maps[band, cls] = power[cls].data[:, :, mask, :][..., active].mean(axis=(2, 3)) * 100
    mean_limit = max(1, max(np.abs(values.mean(axis=0)).max() for values in maps.values()))
    sd_limit = max(1, max((values.std(axis=0, ddof=1).max() for values in maps.values() if len(values) > 1), default=0))
    for bi, band in enumerate(bands):
        mean_image = sd_image = None
        for ci, cls in enumerate(classes):
            data = maps[band, cls]
            for offset, label, values, cmap, limits in (
                (0, "Média", data.mean(axis=0), "RdBu_r", (-mean_limit, mean_limit)),
                (1, "DP", data.std(axis=0, ddof=1) if len(data) > 1 else None, "magma", (0, sd_limit)),
            ):
                ax = axes[2 * bi + offset, ci]
                ax.set_title(f"{cls} · {band} · {label} (n={len(data)})", color=COLORS[cls])
                if values is None:
                    ax.text(.5, .5, "DP indisponível", ha="center", transform=ax.transAxes)
                    ax.set_axis_off()
                    continue
                image, _ = mne.viz.plot_topomap(values, power.info, axes=ax, show=False, cmap=cmap,
                                                vlim=limits, contours=0, image_interp="linear", extrapolate="local")
                if offset:
                    sd_image = image
                else:
                    mean_image = image
        topo.colorbar(mean_image, ax=list(axes[2 * bi]), label="Média (% ERD/ERS)")
        if sd_image is not None:
            topo.colorbar(sd_image, ax=list(axes[2 * bi + 1]), label="DP (pontos percentuais)")
    topo.suptitle(f"ATTEMPT {cfg['active']} s · mu {cfg['mu']} / beta {cfg['beta']} Hz\nBaseline {cfg['erd_baseline_mode']} · dispersão entre trials")
    return [("topografias_mu_beta", topo)]


def classifier_figure(summary, predictions, cfg):
    labels    = summary["labels"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    cm        = np.array(summary["confusion_matrix"])
    norm      = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    axes[0].imshow(norm, cmap="Greys", vmin=0, vmax=1)
    for i, j in np.ndindex(cm.shape):
        axes[0].text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black")
    axes[0].set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)), yticklabels=labels,
                   xlabel="Predito", ylabel="Real", title="Matriz por trial/fase · probabilidades médias")
    scores = [summary["balanced_accuracy"]] if summary["validation"] == "prior_calibration_proxy" else [f["balanced_accuracy"] for f in summary["folds"]]
    if len(scores)>1:
        axes[1].boxplot([scores],positions=[0],widths=.4,showfliers=False)
    axes[1].scatter((np.linspace(-.12, .12, len(scores)) if len(scores)>1 else [0]), scores, color="0.3")
    if len(scores)>1:
        axes[1].scatter([0],[np.mean(scores)],color='#0072B2',marker='D',label='Média dos folds · caixa = IQR')
        axes[1].legend()
    axes[1].set_xticks([0], ["Teste online único" if summary["validation"] == "prior_calibration_proxy" else "CV aninhada · folds dependentes"])
    axes[1].axhline(summary["chance"], color="0.5", ls="--")
    axes[1].set(ylim=(0, 1), xlabel="Dispersão dos folds · sem inferência independente", ylabel="Balanced accuracy", title=f"BA agrupada: {summary['balanced_accuracy']:.3f}")
    rest = summary.get("rest_reference", "")
    fig.suptitle(" · ".join(filter(None, (summary["protocol"], summary["validation"], rest))))
    return fig


def detailed_trials(run, before, directory):
    picks=central_picks(before.info) or list(mne.pick_types(before.info,eeg=True,exclude='bads')[:3])
    raw=before.get_data(picks=picks)*1e6
    cleaned=[]
    for i in range(len(before)):
        first=before.events[i,0]+round(before.times[0]*before.info['sfreq'])
        cleaned.append(run.clean.get_data(picks=picks,start=first,stop=first+len(before.times))*1e6)
    cleaned=np.stack(cleaned)
    limit=robust_limit(np.concatenate([raw.ravel(),cleaned.ravel()]),99)
    fig,axes=plt.subplots(len(picks),2,figsize=(14,3*len(picks)),squeeze=False,layout='constrained')
    for j,ch in enumerate(picks):
        for col,(values,label) in enumerate([(raw,'Antes'),(cleaned,'Depois')]):
            im=axes[j,col].imshow(values[:,j],origin='lower',aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit,
                extent=[before.times[0],before.times[-1],-.5,len(before)-.5])
            axes[j,col].set(title=f'{before.ch_names[ch]} · {label}',xlabel='ATTEMPT (s)',ylabel='Trial (ID original)')
            axes[j,col].set_yticks(range(len(before)),before.metadata.trial.astype(str))
    fig.colorbar(im,ax=axes.ravel().tolist(),label='µV · escala comum P99; inclui épocas rejeitadas')
    fig.savefig(Path(directory) / "epoch_audit.png", dpi=100)
    plt.close(fig)


def calibration_row(row, included):
    source, status = training_link(row, included)
    identified = str(row.get("cycle", "")).strip() or str(row.get("train_run_id", "")).strip()
    same_modality = source is not None and row.get("stage") in ("single_target", "two_legs") and source.get("stage") == row.get("stage")
    if source is None or not (identified or same_modality):
        raise ValueError(f"{status}. Confirme o ciclo e/ou train_run_id na tabela.")
    return source

def analyze_run(root, row, cfg, directory, mode="both", detailed=False, protocols=None, included=None, compare=False, cache=None):
    from decoding_report import classify_block
    directory.mkdir(parents=True, exist_ok=True)
    cache = cache or Checkpoints(directory.parent / ".checkpoints")
    with running_stage("Leitura, pré-processamento e épocas"):
        run, epochs_bundle, epochs_key, files = prepared_run(root, row, cfg, cache)
    before, epochs, audit = epochs_bundle
    accepted_count = len(epochs) if epochs is not None else 0
    stage_keys = {"epochs": epochs_key}
    metadata = {field: row.get(field, "") for field in PRESENTATION}
    classification_run, classification_epochs = run, epochs
    training, training_epochs, train_source, transfer_error, transfer_key = None, None, "", "", ""
    is_online = row.block_type.startswith("online_")
    is_rest = row.block_type == "repouso_olhos" or (bool(run.qc["eye_intervals"]) and run.trials.empty)
    transfer_source_key = ""
    if is_online and accepted_count:
        try:
            source = calibration_row(row, included)
            with running_stage("Leitura e épocas do IM vinculado"):
                train_run, (_, training_epochs, _), source_key, _ = prepared_run(root, source, cfg, cache)
            if training_epochs is None or not len(training_epochs):
                raise ValueError("IM vinculado sem épocas aceitas.")
            names = usable_channels(train_run)
            missing = set(names) - set(usable_channels(run))
            if missing:
                raise ValueError("Modelo do IM exige canais indisponíveis no online: " + ", ".join(sorted(missing)))
            transfer_key = cache.key("transfer-inputs", [epochs_key, source_key],
                                     ["analyze.py", "eeg.py"], MODEL_DEPS)

            def prepare_transfer(_):
                raw = run.raw.copy().pick(names)
                clean = raw.copy()
                notch = [f for f in cfg["notch"] if f < raw.info["sfreq"] / 2]
                if notch:
                    clean.notch_filter(notch, picks="eeg", verbose=False)
                clean.filter(cfg["l_freq"], cfg["h_freq"], picks="eeg", verbose=False)
                if cfg["reference"] == "average":
                    clean.set_eeg_reference("average", projection=False, verbose=False)
                target = replace(run, row=run.row.iloc[:0], raw=raw, clean=clean)
                _, kept, _ = make_epochs(target, cfg)
                return target, kept

            with running_stage("Preparação do online com os canais fixos do IM"):
                classification_run, classification_epochs = cache.get("transfer-inputs", transfer_key, prepare_transfer)
            classification_run = replace(classification_run, row=row)
            run.qc["transfer_channels"] = names
            run.qc["transfer_excluded_channels"] = [c for c in run.raw.ch_names if c not in names]
            training = (train_run, set(training_epochs.metadata.trial))
            transfer_source_key = source_key
            train_source = source.run_id
            stage_keys["transfer_inputs"] = transfer_key
        except (ValueError, OSError) as exc:
            training_epochs = None
            transfer_error = str(exc)
            (directory / "transfer_inputs_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    metadata["used_train_run_id"] = train_source
    audit.to_csv(directory / "epoch_audit.csv", index=False)
    run.trials.to_csv(directory / "trials.csv", index=False)
    project = row.get('project','Brasil')
    project_short = {"Brasil":"BR","Italia":"IT"}.get(project,project)
    block_title = {"repouso_olhos": "Olhos abertos e fechados", "EM_treino": "Execução motora",
                   "IM_treino": "Imagética motora", "online_com_feedback": "Online com feedback",
                   "online_sem_feedback": "Online sem feedback"}.get(row.block_type, row.block_type)
    modality = {"single_target": "Uma perna", "two_legs": "Duas pernas"}.get(row.get("stage"), "")
    cohort = row.get("group", "")
    group_label = cohort if cohort != "UNASSIGNED" else ""
    title = " · ".join(filter(None, (project_short, group_label, row.subject, row.session, block_title, modality)))
    navigation = report_navigation(project, row.subject, row.session, block=True, cohort=cohort)
    metadata["marker_status"] = run.qc["marker_status"]
    report = Report(title, navigation=navigation)
    provenance = dict(config=cfg, qc=run.qc, control=row.to_dict(), files_sha256=files,
                      versions=cache.versions, checkpoints=stage_keys)
    report.add_html(
        '<div class="cards">' + "".join(
            f'<div class="card"><strong>{value}</strong>{label}</div>'
            for label, value in (("Duração", f'{run.qc["duration_s"]:.1f} s'), ("Canais", len(usable_channels(run))),
                                 ("Trials detectados", len(run.trials)), ("Épocas aceitas", accepted_count))
        ) + f'</div><p>{html.escape(metadata["marker_status"])}. '
        f'{int((~audit.accepted).sum())} rejeitadas após elegibilidade; '
        f'{int(run.trials.manual_exclusion.sum())} exclusões manuais.</p>', "Resumo do bloco")
    acquisition = pd.DataFrame({**metadata, "registro": row.run_id}.items(), columns=["Aquisição", "Valor"])
    report.add_html(acquisition.to_html(index=False), "Metadados e curadoria", collapsible=True)
    processing = dict(Unidade=f"CSV × {cfg['scale_to_volts']} → V; exibição µV", Referência=cfg['reference'],
                      Amostragem=f"{run.qc['source_sfreq']:.2f} → {run.raw.info['sfreq']:.2f} Hz; decimação {run.qc['decimation']} (antialias causal antes de selecionar pontos)",
                      Filtros=f"Ephys FIR {cfg['l_freq']}–{cfg['h_freq']} Hz; notch {cfg['notch']}; classificação Butterworth causal ordem 4",
                      Timestamps=f"{run.qc['timing']['policy']}; correção máxima {run.qc['timing']['max_correction_s']:.6f} s",
                      Épocas=f"{cfg['epoch_tmin']} a {cfg['epoch_tmax']} s desde ATTEMPT", Baseline_ERP=('ATTENTION marcado, margem 100 ms; mínimo 500 ms' if cfg.get('erp_baseline_mode','attention')=='attention' else str(cfg['baseline'])),
                      Baseline_ERD=cfg['erd_baseline_mode'] + (' · ATTENTION até STIMULUS, margem 100 ms' if cfg['erd_baseline_mode']=='attention' else ' · PAUSA anterior auditada'), Ativo=str(cfg['active']),
                      Canais_transferência=str(run.qc.get('transfer_channels','mesmos canais do registro')),
                      Rejeição=f"pico a pico > {cfg['reject_uv']} µV / flat < {cfg['flat_uv']} µV")
    report.add_html(pd.DataFrame(processing.items(),columns=['Processamento','Valor']).to_html(index=False), 'Processamento', collapsible=True)
    def quality_stage(directory):
        report = Report("")
        quality,qfig=quality_checks(run,audit,cfg)
        quality.to_csv(directory/'channel_quality.csv',index=False)
        flagged=quality[quality.flag!='sem alerta relativo'].channel.tolist()
        report.add_html(f"<p>Alertas de variação relativa: {html.escape(', '.join(flagged) or 'nenhum')}. "
                        f"Motivos de rejeição: {html.escape(str(audit.loc[~audit.accepted,'drop_reason'].value_counts().to_dict()))}. "
                        'Não há exclusão automática de canais.</p>', '✅ Qualidade e alertas')
        report.add_html(quality[['channel','robust_amplitude_uv','robust_deviation','line_noise_percent','rejected_epochs','flag']].round(2).to_html(index=False,na_rep='não mensurável')+'<p>Amplitude robusta = IQR × 0,7413 (µV), desvio relativo em unidades IQR × 0,7413 entre canais; |desvio| > 5 é sinal de revisão inspirado em PREP, não diagnóstico. Quase constante: pico a pico de aquisição abaixo de flat_uv configurado. Rede: Welch 4 s; % da potência 1–min(100, Nyquist) Hz; indisponível sem suporte para ambas as bandas ±1 Hz de 50/60 Hz. Diferenças fisiológicas e referência influenciam amplitudes; alertas nunca excluem canais.</p>','Indicadores por canal', collapsible=True)
        start = len(report.items)
        save_figure(qfig,directory,'sanity_checks',cfg,report)
        save_figure(stacked_snapshot(run),directory,'raw_antes_depois',cfg,report)
        report.group_since(start, "Sinal e qualidade")
        return flagged, report.items

    quality_key = cache.key("quality", [epochs_key, cfg["flat_uv"], cfg["dpi"]],
                            ["analyze.py", "analysis_views.py", "reporting.py"], FIGURE_DEPS)
    stage_keys["quality"] = quality_key
    with running_stage("Qualidade do sinal e figuras"):
        flagged, quality_items = cache.get("quality", quality_key, quality_stage, directory)
    report.items.extend(quality_items)
    basic_items = list(report.items)
    metrics, failures = [], []
    ephys_status = spectra_status = erd_status = pca_status = "não solicitada"
    def erp_spectrum(directory):
        report = Report("")
        picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
        data = epochs.get_data(picks=picks) * 1e6
        erp_audit = [erp_baseline(data[i], epochs.times, epochs.info["sfreq"], trial, cfg)[1]
                     for i, trial in enumerate(epochs.metadata.itertuples())]
        pd.DataFrame(erp_audit).to_csv(directory / "erp_baseline_audit.csv", index=False)
        accepted_baselines = sum(item["valid"] for item in erp_audit)
        report.add_html(f"<p>ERP: {accepted_baselines}/{len(erp_audit)} baselines utilizáveis; "
                        "intervalos, suporte e artefatos em erp_baseline_audit.csv.</p>", "ERP · referência e suporte")
        if accepted_baselines:
            save_figure(epoch_panels(epochs, cfg), directory, "erp_canais_classes", cfg, report)
        return report.items, bool(accepted_baselines)

    def spectra_stage(directory):
        report = Report("")
        for name, fig in spectral_figures(epochs, cfg):
            save_figure(fig, directory, name, cfg, report)
        report.group_since(0, "Potência e espectrograma")
        return report.items

    def erd_stage(directory):
        report = Report("")
        power,baseline_audit=time_frequency(run,epochs,cfg)
        baseline_audit.to_csv(directory/'baseline_audit.csv',index=False)
        erd_metrics(power,cfg).to_csv(directory/'erd_metrics.csv',index=False)
        if power is not None:
            warnings_count = int(baseline_audit.reason.str.startswith("Alerta:").sum())
            report.add_html(f"<p>{len(power)}/{len(epochs)} trials com baseline utilizável; {warnings_count} "
                            "com potência de referência baixa. Os valores observados constam no CSV.</p>",
                            "ERD/ERS · qualidade da baseline")
            start = len(report.items)
            save_figure(epoch_panels(power,cfg,power=True),directory,'erd_central',cfg,report)
            for name,fig in tfr_figures(power,cfg):
                if name=='topografias_mu_beta':
                    save_figure(fig,directory,name,cfg,report)
                else:
                    plt.close(fig)
            report.group_since(start, "ERD/ERS e topografias")
        else:
            report.add_html('<p>Sem baseline utilizável após auditoria temporal e de artefatos. baseline_audit.csv registra o motivo por trial.</p>','ERD/ERS · indisponível')
        return report.items, power is not None

    def pca_stage(directory):
        report = Report("")
        if row.block_type.startswith('online_') and training_epochs is None:
            raise ValueError('PCA de teste indisponível: IM_treino anterior não disponível; não ajustar no online.')
        pfig,pdata=tangent_pca(classification_epochs,cfg,directory,training_epochs)
        report.add_plotly(pfig,'PCA · TGSP · centroides e dispersão em teste')
        report.add_html('<p>Pontos são janelas reais deslizantes de até 1 s, passo 250 ms; não são trials independentes. Cores distinguem classes; hover mostra trial e janela. Clique na legenda para isolar uma classe. Centroide e covariância atribuem peso total igual a cada trial. Elipse de 1 DP é dispersão descritiva, não intervalo de confiança; omitida com menos de três trials ou covariância singular. Referência tangente, scaler e PCA são ajustados somente no treino; IDs em pca_windows.csv.</p>','PCA · interpretação')
        fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
        for cls,part in pdata.groupby('cls'):
            ax.scatter(part.PC1,part.PC2,color=COLORS[cls],label=cls,alpha=.6)
        ax.set(title='TGSP → PCA · janelas de teste (dependentes)',xlabel='PC1',ylabel='PC2');ax.legend()
        save_figure(fig,directory,'pca_2d_3d',cfg)
        return report.items

    def add_ephys(stage, keys, fields, work, extra_deps=()):
        key = cache.key(stage, [keys, config_part(cfg, fields)],
                        ["analyze.py", "analysis_views.py", "reporting.py", "resting.py"], (*FIGURE_DEPS, *extra_deps))
        stage_keys[stage] = key
        try:
            with running_stage({"erp": "ERP", "spectra": "Espectro e espectrograma",
                                "erd": "ERD/ERS", "pca": "PCA", "eyes": "Repouso de olhos",
                                "open-reference": "Baseline de olhos abertos"}[stage]):
                value = cache.get(stage, key, work, directory)
        except Exception as exc:
            (directory / f"{stage}_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            report.add_html(f"<p>{html.escape(str(exc))}</p>", f"{stage} · indisponível")
            return str(exc) if isinstance(exc, ValueError) and stage in {"pca", "eyes", "open-reference"} else "erro; consultar auditoria"
        items, ready = value if stage in {"erp", "erd", "eyes"} else (value, True)
        report.items.extend(items)
        return "executada" if ready else ("sem janelas utilizáveis" if stage == "eyes" else "baseline indisponível")

    def eye_stage(directory):
        panel = Report("")
        spectra, audit = eye_spectra(run, cfg)
        audit.to_csv(directory / "eyes_audit.csv", index=False)
        panel.add_html(audit[["condição", "status", "duração observada (s)", "janelas aceitas"]].to_html(index=False),
                       "Cobertura dos olhos")
        if spectra:
            save_figure(eye_spectra_figure(run, spectra, cfg), directory, "eyes_psd", cfg, panel,
                        title="Potência por canal · olhos abertos e fechados")
        return panel.items, bool(spectra)

    eye_status = ""
    if mode in {"both", "ephys"}:
        if is_rest:
            eye_status = add_ephys("eyes", [epochs_key], ("l_freq", "h_freq", "reject_uv", "flat_uv", "dpi"), eye_stage)
        elif accepted_count < 2:
            ephys_status = spectra_status = erd_status = pca_status = "indisponível: menos de duas épocas aceitas"
        else:
            ephys_status = add_ephys("erp", [epochs_key], ("baseline", "dpi", "erp_baseline_mode"), erp_spectrum)
            spectra_status = add_ephys("spectra", [epochs_key], ("dpi", "l_freq", "h_freq"), spectra_stage)
            erd_status = add_ephys("erd", [epochs_key], EPHYS, erd_stage)
            pca_status = add_ephys("pca", [epochs_key, transfer_key, is_online], ("dpi", "seed", "active"), pca_stage,
                                   ("scikit-learn", "pyriemann"))
        if not is_rest and accepted_count and included is not None:
            candidates = included[
                included.block_type.eq("repouso_olhos") & included.project.eq(project)
                & included.subject.eq(row.subject) & included.session.eq(row.session)
                & included.group.eq(cohort) & included.stamp.astype(str).lt(str(row.stamp))
            ].sort_values("stamp", ascending=False)
            if not candidates.empty:
                def open_reference(directory):
                    panel = Report("")
                    scores = relative_to_open(run, epochs, eye_source, cfg)
                    scores.to_csv(directory / "open_baseline_trials.csv", index=False)
                    n_baseline = scores.janelas_baseline.iloc[0]
                    panel.add_html(f"<p>Referência espectral do bloco {html.escape(str(eye_source.row.run_id))} "
                                   f"({n_baseline} janelas de 2 s). Variação da potência na fase ativa por canal e banda.</p>",
                                   "Baseline de olhos abertos · proveniência")
                    save_figure(baseline_figure(scores), directory, "open_baseline", cfg, panel,
                                title="Potência ativa em relação a olhos abertos")
                    return panel.items

                eye_status = "sem referência utilizável"
                for _, baseline_row in candidates.iterrows():
                    try:
                        with running_stage("Leitura do repouso com olhos abertos"):
                            eye_source, _, eye_key, _ = prepared_run(root, baseline_row, cfg, cache)
                        if eye_source.qc["eye_intervals"].get("EYES_OPEN", {}).get("status") != "completo":
                            continue
                        eye_status = add_ephys("open-reference", [epochs_key, eye_key, baseline_row.run_id],
                                               ("active", "mu", "beta", "reject_uv", "flat_uv", "dpi"), open_reference)
                        if eye_status == "executada":
                            break
                    except (ValueError, OSError) as exc:
                        eye_status = str(exc)
    classification_status = "não solicitada"
    if is_rest:
        classification_status = "somente qualidade do sinal"
    elif mode in {"both", "classification"} and not accepted_count:
        classification_status = "indisponível: nenhuma época aceita"
    elif mode in {"both", "classification"}:
        metrics, failures = classify_block(
            run, epochs, classification_run, classification_epochs, training, train_source,
            transfer_error, cfg, directory, report, protocols, compare, cache, epochs_key, transfer_key,
            transfer_source_key, stage_keys,
        )
    if detailed and before is not None and len(before):
        detail_key = cache.key("epoch-audit-figure", [epochs_key], ["analyze.py"], FIGURE_DEPS)
        stage_keys["epoch_audit_figure"] = detail_key
        cache.get("epoch-audit-figure", detail_key, lambda folder: detailed_trials(run, before, folder), directory)
    (directory/'classification_failures.json').write_text(json.dumps(failures,indent=2,ensure_ascii=False))
    status = [
        dict(análise="ERP", resultado=ephys_status),
        dict(análise="Espectro e espectrograma", resultado=spectra_status),
        dict(análise="ERD/ERS", resultado=erd_status),
        dict(análise="PCA", resultado=pca_status),
        dict(análise="Classificação", resultado=f"{sum(m['status'] == 'ok' for m in metrics)}/{len(metrics)} disponíveis"
             if metrics else classification_status),
    ]
    if eye_status:
        status.append(dict(análise="Olhos abertos e fechados" if is_rest else "Baseline de olhos abertos",
                           resultado=eye_status))
    report.add_html(pd.DataFrame(status).to_html(index=False), "Disponibilidade das análises", collapsible=True)
    report.add_html('<p>Auditoria: parameters_qc.json, trials.csv, epoch_audit.csv, channel_quality.csv, baseline_audit.csv; *_fixed_cv.csv preserva cada fold e parametrização. Decisões e valores extremos não são removidos dos arquivos.</p>','Auditoria · arquivos')
    provenance['classification']=metrics
    (directory/'parameters_qc.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False))
    report.save(directory/'report.html')
    check=Report(f'Qualidade · {title}', navigation=navigation)
    check.items=basic_items
    check.add_html(pd.DataFrame(status).to_html(index=False),'Análises e disponibilidade')
    check.save(directory/'check.html')
    return dict(project=project,run_id=row.run_id,subject=row.subject,session=row.session,block_type=row.block_type,
                **metadata, status='ok',total_epochs=len(run.trials),eligible_epochs=len(audit),accepted_epochs=accepted_count,
                rejected_epochs=int((~audit.accepted).sum()),excluded_trials=int((~run.trials.valid).sum()),
                channel_layout=f"{run.qc['montage']} · {', '.join(run.raw.ch_names)}",
                bad_channels=run.qc['bad_channels'],quality_flags=flagged,analyses=status,classification=metrics)


def diagnose_run(root, row, cfg, protocols=None):
    """Pré-checagem sem treinar modelos; preserva todas as causas verificáveis por etapa."""
    checks = []
    result = dict(run_id=row.run_id, subject=row.subject, session=row.session,
                  block_type=row.block_type, config=cfg,
                  versions={p: importlib.metadata.version(p) for p in ["mne", "numpy", "scipy", "scikit-learn", "pyriemann"]},
                  checks=checks)

    def add(stage, status, message, action=""):
        checks.append(dict(stage=stage, status=status, message=message, action=action))

    for field, required in [("signal_path", {"lsl_time_s"}), ("marker_path", {"lsl_time_s", "label"})]:
        try:
            frame   = pd.read_csv(Path(root) / row[field])
            missing = required - set(frame)
            if missing:
                raise ValueError(f"Colunas ausentes: {sorted(missing)}")
            add(field, "ok", f"{len(frame)} linhas; {len(frame.columns)} colunas.")
            if field == "marker_path":
                result["marker_counts"] = frame.label.value_counts().to_dict()
        except Exception as exc:
            add(field, "error", f"{type(exc).__name__}: {exc}", "Conferir caminho, disponibilidade e cabeçalho do CSV.")
    run = None
    if not any(c["status"] == "error" for c in checks):
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                run = load_run(root, row, cfg)
            result["qc"] = run.qc
            add("preprocessing", "ok", f"{run.raw.n_times} amostras; {run.raw.info['sfreq']:.4f} Hz.")
            for warning in captured:
                add("preprocessing", "warning", str(warning.message), "Consultar qc/timing; não há deslocamento de marcadores.")
            invalid = run.trials[~run.trials.valid]
            if len(invalid):
                add("trials", "warning", f"{len(invalid)} trials inválidos/excluídos: {invalid.trial.tolist()}", "Conferir sequência dos marcadores e exclusões manuais.")
            durations                 = {phase: (run.trials[f"{phase}_end"] - run.trials[f"{phase}_start"]).describe().to_dict()
                         for phase in ["attention", "attempt", "pause"]}
            result["phase_durations"] = durations
        except Exception as exc:
            add("preprocessing", "error", f"{type(exc).__name__}: {exc}", "Conferir timestamps, unidades, canais e configuração; detalhes no traceback.")
            result["traceback"] = traceback.format_exc()
    if run is not None and (row.block_type == "repouso_olhos" or (run.trials.empty and run.qc["eye_intervals"])):
        try:
            spectra, audit = eye_spectra(run, cfg)
            result["eyes_audit"] = audit.astype(object).where(audit.notna(), None).to_dict("records")
            for condition in result["eyes_audit"]:
                ok = condition["status"] == "completo" and condition["janelas aceitas"] > 0
                add("eyes", "ok" if ok else "warning",
                    f'{condition["condição"]}: {condition["status"]}; {condition["janelas aceitas"]} janelas aceitas.')
        except ValueError as exc:
            add("eyes", "warning", str(exc))
    elif run is not None and not run.trials.valid.any():
        add("epochs", "warning", "Nenhuma tentativa válida no intervalo disponível; checagem de sinal preservada.")
    elif run is not None:
        try:
            _, epochs, audit          = make_epochs(run, cfg)
            result["epoch_audit"]     = audit.to_dict("records")
            result["total_epochs"] = len(run.trials)
            result["accepted_epochs"] = len(epochs)
            add("epochs", "ok" if len(epochs) >= 2 else "error",
                f"{len(epochs)}/{len(audit)} épocas aceitas; rejeições: {audit.loc[~audit.accepted, 'drop_reason'].value_counts().to_dict()}",
                "Revisar artefatos, unidades e canais; não aumentar limiar automaticamente." if len(epochs) < len(audit) else "")
            if len(epochs):
                valid, baseline          = baseline_trials(run, epochs, cfg)
                result["baseline_audit"] = baseline.to_dict("records")
                action                   = ""
                if not valid.any():
                    intervals = []
                    for trial in epochs.metadata.itertuples():
                        previous = run.trials[run.trials.trial < trial.trial]
                        if len(previous):
                            intervals.append((previous.iloc[-1].pause_start - trial.attempt_start + 0.25,
                                              trial.attention_start - trial.attempt_start - 0.25))
                    if intervals:
                        low  = max(v[0] for v in intervals)
                        high = min(v[1] for v in intervals)
                        if high - low >= 0.5:
                            suggestion                     = dict(baseline=[round(low, 3), round(high, 3)],
                                              epoch_tmin=round(min(cfg["epoch_tmin"], low - 0.5), 3))
                            result["suggested_erd_config"] = suggestion
                            action                         = f"PAUSA comum com margem de 250 ms: {suggestion}. Sugestão não aplicada; revisar e reexecutar check."
                    if not action:
                        action = "Sem PAUSA comum suficiente: revisar protocolo ou usar baseline por trial; não substituir por ATTENTION."
                add("erd_baseline", "ok" if valid.any() else "warning", f"{int(valid.sum())}/{len(epochs)} baselines válidas; referência {cfg['erd_baseline_mode']}.", action)
                from classify import prepare, trial_splits
                for protocol in protocols or list(PROTOCOLS):
                    try:
                        datasets, rejected = prepare(run, cfg, protocol, set(epochs.metadata.trial),
                                                     require_cv=True)
                        meta = datasets[0][2]
                        outer = trial_splits(meta, cfg["outer_folds"], cfg["seed"])
                        for train, _ in outer:
                            trial_splits(meta.iloc[train].reset_index(drop=True), cfg["inner_folds"], cfg["seed"])
                        add(protocol, "ok", f"{len(datasets)} candidatos de CV independente; {meta.trial.nunique()} "
                            f"trials; {len(outer)} folds externos viáveis.")
                        if rejected:
                            add(protocol, "warning", f"{len(rejected)} candidatos sem suporte temporal/classes.", "Revisar duração de janela e offset.")
                    except Exception as exc:
                        add(protocol, "warning", f"Indisponível: {type(exc).__name__}: {exc}", "Conferir classes, duração de fases e número de trials; não usar CV por janela.")
        except Exception as exc:
            add("epochs", "error", f"{type(exc).__name__}: {exc}", "Conferir parâmetros de época e sequência de eventos.")
            result["traceback"] = traceback.format_exc()
    result["status"] = "error" if any(c["status"] == "error" for c in checks) else (
        "warning" if any(c["status"] == "warning" for c in checks) else "ok")
    return result


def check_dataset(root, control, output, cfg, subjects=None, sessions=None, blocks=None, runs=None, protocols=None):
    selected = selection(control, subjects, sessions, blocks, runs)
    if selected.empty:
        raise ValueError("Nenhum registro incluído corresponde aos filtros.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for _, row in selected.iterrows():
        print(f"Check: {row.run_id}", flush=True)
        result = diagnose_run(root, row, cfg, protocols)
        if row.block_type.startswith("online_"):
            try:
                source = calibration_row(row, selection(control))
                result["checks"].append(dict(stage="online_training", status="ok", message=f"Calibração proxy anterior: {source.run_id}", action="Confirmar que corresponde à coleta; treino ainda não ajustado."))
            except ValueError as exc:
                result["checks"].append(dict(stage="online_training", status="warning", message=str(exc), action="Incluir calibração anterior na tabela ou definir train_run_id."))
                if result["status"] == "ok":
                    result["status"] = "warning"

        folder = output / row.run_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "diagnostics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(result)
        # Checkpoint por registro: diagnóstico parcial sobrevive a interrupções.
        (output / "diagnostics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    flat = [dict(run_id=r["run_id"], **c) for r in results for c in r["checks"]]
    pd.DataFrame(flat).to_csv(output / "diagnostics.csv", index=False)
    page = pd.DataFrame(flat).to_html(index=False, escape=True)
    (output / "diagnostics.html").write_text('<!doctype html><meta charset="utf-8"><title>Check EEG</title>'
        '<style>body{font:14px system-ui;margin:24px}td{padding:10px;max-width:650px;overflow-wrap:anywhere}table{border-collapse:collapse}</style>'
        '<h1>Diagnóstico por registro e etapa</h1><p>ok: etapa verificada; warning: limitação/ação recomendada; error: impedimento. Modelos não são treinados neste check.</p>' + page, encoding="utf-8")
    return results


def estimate_seconds(count,cfg,mode,protocols=None,compare=False):
    from classify import candidates
    variants=cfg["comparison_pipelines"] if compare else cfg["pipelines"]
    configs=sum(len(candidates({**cfg,"pipelines":[p],"classifiers":[c]})) for p in variants for c in cfg.get("classifiers",["svm_rbf"]))
    classification=0 if mode=='ephys' else configs*len(protocols or PROTOCOLS)*cfg['outer_folds']*(cfg['inner_folds']+1)*.4
    return count*(20 if mode!='classification' else 2)+count*classification


def missing_recording_files(root, row):
    missing = {}
    for column in ("signal_path", "marker_path"):
        path = str(row.get(column, ""))
        if not path.strip() or not (root / path).is_file():
            missing[column] = path
    return missing


def unavailable_result(row, missing):
    labels = {"signal_path": "sinal", "marker_path": "marcadores"}
    files = ", ".join(labels[column] for column in missing)
    return dict(project=row.project, run_id=row.run_id, subject=row.subject, session=row.session,
                block_type=row.block_type, **{field: row.get(field, "") for field in PRESENTATION},
                status=f"Indisponível: arquivo ausente ({files})", missing_files=missing)


def batch(root, control, output, cfg, subjects=None, sessions=None, blocks=None, runs=None,
          mode="both", detailed=False, protocols=None, compare=False, progress=None, projects=None, cache_dir=None, force=False):
    selected = selection(control, subjects, sessions, blocks, runs, projects)
    included = selection(control)
    if selected.empty:
        raise ValueError("Nenhum registro incluído corresponde aos filtros. Edite include e block_type na tabela.")
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Escolha uma nova pasta de execução: {destination}")
    root = Path(root)
    missing = {row.run_id: files for _, row in included.iterrows()
               if (files := missing_recording_files(root, row))}
    unavailable = [unavailable_result(row, missing[row.run_id]) for _, row in selected.iterrows()
                   if row.run_id in missing]
    selected = selected.assign(available=~selected.run_id.isin(missing))
    available = selected.loc[selected.available]
    included = included.loc[~included.run_id.isin(missing)].assign(available=True)
    if unavailable:
        print(f"{len(unavailable)} de {len(selected)} registros incluídos estão sem o par de arquivos. "
              f"Serão analisados os {len(available)} disponíveis. Consulte unavailable_control.csv no relatório.",
              flush=True)
    cache = Checkpoints(cache_dir or destination.parent / ".checkpoints", force)
    with tempfile.TemporaryDirectory(prefix=".pending-report-", dir=destination.parent) as temp:
        output = Path(temp) / "catalog"
        output.mkdir()
        table = read_control(control)
        excluded = table.loc[~truth(table.include)].merge(
            selected[SESSION_KEYS].drop_duplicates(), on=SESSION_KEYS, how="inner")
        selected.to_csv(output / "selected_control.csv", index=False)
        results = build_catalog(root, available, included, output,
                                cfg, mode, detailed, protocols, compare, progress, cache, excluded, unavailable)
        output.rename(destination)
    return results


def build_catalog(root, selected, included, output, cfg, mode, detailed, protocols, compare, progress, cache,
                  excluded, unavailable):
    results = []
    started=time.monotonic()
    print(f"Estimativa inicial: ~{estimate_seconds(len(selected),cfg,mode,protocols,compare)/60:.1f} min (heurística; duração e canais alteram o custo).",flush=True)
    for position, (_, row) in enumerate(selected.iterrows()):
        if progress:
            eta=(time.monotonic()-started)/position*(len(selected)-position) if position else estimate_seconds(len(selected),cfg,mode,protocols,compare)
            progress(position,len(selected),eta,row.run_id)
        block_started = time.monotonic()
        print(f"Analisando {row.run_id} · bloco {position + 1}/{len(selected)}", flush=True)
        try:
            results.append(analyze_run(root, row, cfg, output / row.run_id, mode, detailed, protocols, included, compare, cache))
        except Exception as exc:
            files = missing_recording_files(root, row) if isinstance(exc, FileNotFoundError) else {}
            if files:
                unavailable.append(unavailable_result(row, files))
                results.append(unavailable[-1])
            else:
                traceback.print_exc()
                folder = output / row.run_id
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "error_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
                results.append(dict(project=row.get("project","Brasil"), run_id=row.run_id, subject=row.subject, session=row.session,
                                    block_type=row.block_type, **{field: row.get(field, "") for field in PRESENTATION},
                                    status=f"{type(exc).__name__}: {exc}"))
        finally:
            plt.close("all")
        print(f"Bloco {position + 1}/{len(selected)} · {results[-1]['status']} · "
              f"{time.monotonic() - block_started:.1f} s", flush=True)
    if unavailable:
        returned = {row["run_id"] for row in results}
        results.extend(row for row in unavailable if row["run_id"] not in returned)
        pd.DataFrame([
            {**{field: row[field] for field in ("run_id", "project", "group", "subject", "session", "status")},
             "missing_signal_path": row["missing_files"].get("signal_path", ""),
             "missing_marker_path": row["missing_files"].get("marker_path", "")}
            for row in unavailable
        ]).to_csv(output / "unavailable_control.csv", index=False)
    with running_stage("Geração do catálogo e comparações"):
        batch_comparison(output, results, excluded.to_dict("records"))
    (output / "batch_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    flat = [{**{k: v for k, v in r.items() if k != "classification"}, **metric}
            for r in results for metric in (r.get("classification") or [dict(protocol="ephys")])]
    pd.DataFrame(flat).to_csv(output / "summary.csv", index=False)
    if progress:
        progress(len(selected),len(selected),0,"Concluído")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["index", "check", "batch", "report"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--quick", action="store_true",
                        help="Limita a busca a um candidato por combinação, até 3 folds externos e 2 internos.")
    parser.add_argument("--force", action="store_true", help="Recalcula os checkpoints necessários à seleção.")
    parser.add_argument("--cache-dir", type=Path, help="Diretório local confiável para checkpoints.")
    parser.add_argument("--output", type=Path, default=Path("analysis_outputs"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--sessions", nargs="+")
    parser.add_argument("--blocks", nargs="+")
    parser.add_argument("--runs", nargs="+")
    parser.add_argument("--protocols", nargs="+", choices=list(PROTOCOLS))
    parser.add_argument("--compare-pipelines", action="store_true", help="Compara pipelines separadamente, com busca aninhada em cada uma.")
    parser.add_argument("--mode", choices=["ephys", "classification", "both"], default="both")
    args    = parser.parse_args()
    control = args.control or args.root / "dataset_index.csv"
    if args.command == "index":
        frame = scan(args.root, control)
        print(f"{len(frame)} registros em {control}; novos registros começam excluídos.")
    else:
        cfg = settings(args.config)
        if args.quick:
            cfg.update(search_budget=1, outer_folds=min(cfg["outer_folds"], 3),
                       inner_folds=min(cfg["inner_folds"], 2))
            print("Modo rápido: até 1 candidato por combinação, 3 folds externos e 2 internos.", flush=True)
        # Subdiretório único evita confundir arquivos de execuções com parâmetros diferentes.
        output  = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        if args.command == "check":
            results = check_dataset(args.root, control, output, cfg, args.subjects, args.sessions,
                                    args.blocks, args.runs, args.protocols)
            print(f"Diagnóstico: {output.resolve()}")
            raise SystemExit(int(any(r["status"] == "error" for r in results)))
        results = batch(args.root, control, output, cfg, args.subjects, args.sessions,
                        args.blocks, args.runs, args.mode, args.command == "report", args.protocols, args.compare_pipelines,
                        cache_dir=args.cache_dir or args.output / ".checkpoints", force=args.force)
        print(f"Relatórios: {output.resolve()}")
        if not any(r["status"] == "ok" for r in results) or any(
            (r["status"] != "ok" and not r.get("missing_files"))
            or any(m["status"].startswith("Erro") for m in r.get("classification", []))
            or any(a["resultado"].startswith("erro") for a in r.get("analyses", []))
            for r in results
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
