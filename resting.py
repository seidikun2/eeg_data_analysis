"""Marked eyes-open/closed signal checks and a descriptive spectral reference."""

import numpy as np
import pandas as pd
from scipy.signal import welch


CONDITIONS = {"EYES_OPEN": "Olhos abertos", "EYES_CLOSED": "Olhos fechados"}


def eye_intervals(markers, first_sample, last_sample):
    records = {}
    for condition in CONDITIONS:
        starts = markers.loc[markers.label.eq(condition), "lsl_time_s"]
        ends = markers.loc[markers.label.eq(condition + "_END"), "lsl_time_s"]
        if starts.empty and ends.empty:
            continue
        record = {"start_s": None, "end_s": None, "observed_start_s": None, "observed_end_s": None,
                  "status": "início/fim ambíguo"}
        records[condition] = record
        if len(starts) != 1 or len(ends) > 1:
            continue
        start = record["start_s"] = float(starts.iloc[0])
        end = record["end_s"] = float(ends.iloc[0]) if len(ends) else None
        other = markers.loc[markers.label.isin([*CONDITIONS, "BLOCK_END"]) & markers.lsl_time_s.gt(start), "lsl_time_s"]
        next_boundary = float(other.min()) if len(other) else np.inf
        # The operator can wait between states. Only the matching end marker
        # establishes the duration of a completed condition.
        if (end is None and next_boundary < last_sample) or (end is not None and not start < end <= next_boundary):
            continue
        observed_start = max(start, first_sample)
        observed_end = min(end if end is not None else last_sample, last_sample)
        if observed_end <= observed_start:
            record["status"] = "fora do sinal"
            continue
        record.update(observed_start_s=observed_start, observed_end_s=observed_end)
        record["status"] = "completo" if start >= first_sample and end is not None and end <= last_sample else "parcial"
    return records


def usable_channels(run):
    return [name for name in run.clean.ch_names if name not in run.clean.info["bads"]]


def power_spectrum(volts, sfreq):
    """Hann/Welch on a common two-second window, linear power density."""
    size = int(round(2 * sfreq))
    if volts.shape[-1] < size:
        raise ValueError("Janela com menos de dois segundos.")
    return welch(volts * 1e6, fs=sfreq, nperseg=size, noverlap=size // 2, axis=-1)


def eye_spectra(run, cfg):
    """Independent 2 s segments within each observed condition."""
    spectra, records = {}, []
    sfreq = run.clean.info["sfreq"]
    size = int(round(2 * sfreq))
    names = usable_channels(run)
    for condition, title in CONDITIONS.items():
        interval = run.qc["eye_intervals"].get(condition, {})
        start, end = interval.get("observed_start_s"), interval.get("observed_end_s")
        audit = {"condição": title, "status": interval.get("status", "ausente"),
                 "início marcado (s LSL)": interval.get("start_s"), "fim marcado (s LSL)": interval.get("end_s"),
                 "duração observada (s)": round(end - start, 2) if start is not None else None,
                 "janelas aceitas": 0, "janelas descartadas": 0}
        records.append(audit)
        if start is None:
            continue
        first, stop = np.searchsorted(run.times, [start, end])
        windows = [run.clean.get_data(picks=names, start=i, stop=i + size)
                   for i in range(first, stop - size + 1, size)]
        if not windows:
            continue
        volts = np.stack(windows)
        amplitude = np.ptp(volts, axis=-1) * 1e6
        valid = ((amplitude <= cfg["reject_uv"]) & (amplitude >= cfg["flat_uv"])).all(axis=1)
        audit.update({"janelas aceitas": int(valid.sum()), "janelas descartadas": int((~valid).sum())})
        if valid.any():
            frequency, density = power_spectrum(volts[valid], sfreq)
            spectra[condition] = frequency, density
    return spectra, pd.DataFrame(records)


def band_power(frequency, density, band):
    use = (band[0] <= frequency) & (frequency < band[1])
    if not use.any():
        return np.full(density.shape[:-1], np.nan)
    return density[..., use].sum(axis=-1) * (frequency[1] - frequency[0])


def relative_to_open(run, epochs, source, cfg):
    channels = usable_channels(run)
    if set(channels) != set(usable_channels(source)) or not np.isclose(
        run.clean.info["sfreq"], source.clean.info["sfreq"], rtol=.01
    ):
        raise ValueError("Olhos abertos e tarefa têm canais utilizáveis ou taxas incompatíveis.")
    interval = source.qc["eye_intervals"].get("EYES_OPEN", {})
    if interval.get("status") != "completo":
        raise ValueError("Olhos abertos sem intervalo completo e coberto por EEG.")
    eyes, _ = eye_spectra(source, cfg)
    if "EYES_OPEN" not in eyes:
        raise ValueError("Olhos abertos sem janelas de referência aprovadas.")
    baseline_f, baseline_psd = eyes["EYES_OPEN"]
    picked = [name for name in ("C3", "Cz", "C4") if name in channels] or channels[:3]
    indices = [usable_channels(source).index(name) for name in picked]
    active = epochs.get_data(picks=picked)[..., (epochs.times >= cfg["active"][0]) & (epochs.times <= cfg["active"][1])]
    task_f, task_psd = power_spectrum(active, epochs.info["sfreq"])
    rows = []
    for band in ("mu", "beta"):
        baseline = band_power(baseline_f, baseline_psd[:, indices], cfg[band]).mean(axis=0)
        task = band_power(task_f, task_psd, cfg[band])
        percent = np.divide(task, baseline, where=baseline > 0, out=np.full_like(task, np.nan))
        for (trial, label), powers, changes in zip(epochs.metadata[["trial", "trial_class"]].itertuples(index=False, name=None), task, percent):
            for channel, reference, value, ratio in zip(picked, baseline, powers, changes):
                rows.append(dict(trial=int(trial), classe=label, canal=channel, banda=band,
                                 baseline_uv2=reference, tarefa_uv2=value, variacao_pct=100 * (ratio - 1),
                                 janelas_baseline=len(baseline_psd), baseline_run=source.row.run_id))
    return pd.DataFrame(rows)


def eye_spectra_figure(run, spectra, cfg):
    from matplotlib import pyplot as plt
    from eeg import COLORS

    names = usable_channels(run)
    picks = [name for name in ("O1", "Oz", "O2", "C3", "Cz", "C4") if name in names] or names[:3]
    fig, axes = plt.subplots(2, 3, squeeze=False, figsize=(11, 6), layout="constrained")
    for ax, name in zip(axes.flat, picks, strict=False):
        for (condition, (frequency, densities)), color in zip(spectra.items(), (COLORS["LEFT"], COLORS["RIGHT"])):
            data = densities[:, names.index(name)]
            mean = data.mean(axis=0)
            ax.semilogy(frequency, mean, color=color, label=f"{CONDITIONS[condition]} (n={len(data)})")
            if len(data) > 1:
                sd = data.std(axis=0, ddof=1)
                ax.fill_between(frequency, np.ma.masked_less_equal(mean - sd, 0), mean + sd, color=color, alpha=.18)
        ax.axvspan(8, 13, color="#b4b4b4", alpha=.13)
        ax.set(title=name, xlabel="Hz", ylabel="µV²/Hz", xlim=(cfg["l_freq"], cfg["h_freq"]))
    for ax in list(axes.flat)[len(picks):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.suptitle("Repouso · PSD média ± DP entre janelas de 2 s")
    return fig


def baseline_figure(frame):
    from matplotlib import pyplot as plt
    from eeg import COLORS

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (band, part) in zip(axes, frame.groupby("banda", sort=False)):
        channels = list(part.canal.unique())
        labels = list(part.classe.unique())
        ax.axhline(0, color=".5", ls=":")
        for i, label in enumerate(labels):
            sets = part[part.classe.eq(label)].groupby("canal")["variacao_pct"]
            x = np.arange(len(channels)) + .15 * (i - (len(labels) - 1) / 2)
            count = part.loc[part.classe.eq(label), "trial"].nunique()
            ax.scatter(x, sets.mean().reindex(channels), label=f"{label} (n={count})", color=COLORS[label])
            sd = sets.std().reindex(channels)
            if sd.notna().any():
                ax.errorbar(x[sd.notna()], sets.mean().reindex(channels)[sd.notna()], yerr=sd.dropna(),
                            fmt="none", color=COLORS[label], capsize=3)
        ax.set(title=band, xticks=range(len(channels)), xticklabels=channels, ylabel="Variação da potência (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=max(1, len(labels)))
    fig.suptitle("Tarefa em relação a olhos abertos · média ± DP entre trials")
    return fig
