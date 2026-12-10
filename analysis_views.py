"""Shared scales, trial-isolated tangent PCA and compact report panels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.signal import welch, spectrogram
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from eeg import COLORS


def robust_limit(values, percentile=99):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return max(1., float(np.percentile(np.abs(finite), percentile))) if len(finite) else 1.


def stacked_snapshot(run, seconds=20):
    picks = mne.pick_types(run.raw.info, eeg=True, exclude=[])
    width = min(run.raw.n_times, round(seconds * run.raw.info['sfreq']))
    start = (run.raw.n_times - width) // 2
    times = run.raw.times[start:start + width]
    arrays = [r.get_data(picks=picks, start=start, stop=start + width) * 1e6 for r in [run.raw, run.clean]]
    arrays = [a - np.median(a, axis=1, keepdims=True) for a in arrays]
    limit = robust_limit(arrays, 99.5)
    offset = np.arange(len(picks))[::-1] * 1.1 * limit
    fig, ax = plt.subplots(figsize=(16, max(6, .48 * len(picks))), layout='constrained')
    stride = max(1, len(times) // 3500)
    for data, color, label in zip(arrays, ['#777777', '#D62728'], ['Antes · cinza', 'Depois · vermelho']):
        for i, ch in enumerate(picks):
            # Only the display omits extremes; CSV/QC retain original amplitudes.
            trace = np.where(np.abs(data[i]) <= limit, data[i], np.nan)
            ax.plot(times[::stride], trace[::stride] + offset[i], color=color, lw=.7, label=label if i == 0 else None)
    names = [run.raw.ch_names[i] + (' [excluído]' if run.raw.ch_names[i] in run.raw.info['bads'] else '') for i in picks]
    ax.set(yticks=offset, yticklabels=names, ylim=(-limit, offset[0] + limit), xlabel='Tempo desde início do bloco (s)',
           title=f'Snapshot central · {width/run.raw.info["sfreq"]:.1f} s · escala comum ±{limit:.1f} µV por canal')
    ax.legend(loc='upper right')
    ax.text(0, -.12, f'Offsets entre canais: {1.1*limit:.1f} µV. Mediana removida só na exibição; extremos acima de P99,5 omitidos no desenho.', transform=ax.transAxes, fontsize=11)
    return fig


def erp_baseline(data_uv, times, sfreq, trial, cfg):
    """Report temporal support and amplitude checks for the exact ERP reference."""
    mode = cfg.get("erp_baseline_mode", "attention")
    if mode == "attention":
        start = trial.attention_start - trial.attempt_start + .1
        end = trial.stimulus_start - trial.attempt_start - .1
    else:
        start, end = cfg["baseline"]
    mask = (times >= start) & (times <= end)
    duration = int(mask.sum()) / sfreq
    reason = ""
    if not (times[0] <= start < end <= times[-1]) or duration < .5:
        reason = "Suporte temporal de baseline inferior a 500 ms ou intervalo fora da época."
    else:
        amplitudes = np.ptp(data_uv[:, mask], axis=1)
        if np.any(amplitudes > cfg["reject_uv"]) or np.any(amplitudes < cfg["flat_uv"]):
            reason = "Amplitude ou flatness fora dos critérios de baseline."
    return mask, dict(trial=int(trial.trial), baseline_start_s=start, baseline_end_s=end,
                      duration_s=duration, valid=not reason, mode=mode, reason=reason)


def _trial_mean_sd(values):
    """Descriptive sample SD between finite trials at each point."""
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    mean = np.divide(np.where(finite, values, 0).sum(axis=0), count,
                     out=np.full(count.shape, np.nan), where=count > 0)
    squared = np.where(finite, (values - mean) ** 2, 0).sum(axis=0)
    sd = np.sqrt(np.divide(squared, count - 1, out=np.full(count.shape, np.nan), where=count > 1))
    return mean, sd


def epoch_panels(epochs, cfg, power=False):
    """Class columns with descriptive trial dispersion on a common scale."""
    classes = list(epochs.event_id)
    central = [i for i, channel in enumerate(epochs.ch_names) if channel in {"C3", "Cz", "C4"}
               and channel not in epochs.info["bads"]]
    all_picks = list(mne.pick_types(epochs.info, eeg=True, exclude="bads"))
    picks = (central or all_picks[:3]) if power else all_picks
    bands = ["mu", "beta"] if power else [None]
    n_rows = len(bands) if power else 2
    mean_height = 3.2 if power else max(3.2, .19 * len(picks))
    fig, axes = plt.subplots(n_rows, len(classes), figsize=(max(8, 4.5 * len(classes)), mean_height + 3.2),
                             height_ratios=[mean_height, 3.2], squeeze=False, layout="constrained")
    for band_index, band in enumerate(bands):
        matrices, trial_ids = [], []
        for cls in classes:
            part = epochs[cls]
            if power:
                mask = (part.freqs >= cfg[band][0]) & (part.freqs < cfg[band][1])
                data = part.data[:, picks][:, :, mask].mean(axis=2) * 100
            else:
                data = part.get_data(picks=picks) * 1e6
                for i, trial in enumerate(part.metadata.itertuples()):
                    mask, audit = erp_baseline(data[i], part.times, part.info["sfreq"], trial, cfg)
                    if audit["valid"]:
                        data[i] -= data[i][:, mask].mean(axis=-1, keepdims=True)
                    else:
                        data[i] = np.nan
            matrices.append(data)
            trial_ids.append(part.metadata.trial.astype(str))
        summaries = [_trial_mean_sd(data) for data in matrices]
        extents = [np.abs(mean) + np.nan_to_num(sd) for mean, sd in summaries]
        limit = robust_limit(extents, 100)
        trial_limit = robust_limit(np.concatenate([data[:, 0].ravel() for data in matrices]), 99)
        offsets = np.arange(len(picks))[::-1] * limit * 2.15
        unit = "%" if power else "µV"
        channels = [epochs.ch_names[i] for i in picks]
        for col, (cls, data, (means, deviations)) in enumerate(zip(classes, matrices, summaries)):
            ax = axes[band_index, col]
            valid = np.isfinite(data).any(axis=(1, 2))
            for mean, sd, offset in zip(means, deviations, offsets):
                ax.axhline(offset, color=".7", lw=.65, ls=":")
                ax.fill_between(epochs.times, mean - sd + offset, mean + sd + offset,
                                where=np.isfinite(sd), color=COLORS[cls], alpha=.22, linewidth=0)
                ax.plot(epochs.times, mean + offset, color=COLORS[cls], lw=1.5)
            ax.axvline(0, color=".5", ls=":")
            ax.set(yticks=offsets, yticklabels=channels, ylim=(-limit, offsets[0] + limit),
                   title=f"{cls} · {band or 'ERP'} · n={int(valid.sum())}", xlabel="ATTEMPT (s)")
            if col == 0:
                ax.set_ylabel(f"Offset por canal · {unit}")
            if not power:
                heat = axes[1, col]
                im = heat.imshow(data[:, 0], origin="lower", aspect="auto", cmap="RdBu_r",
                                 vmin=-trial_limit, vmax=trial_limit,
                                 extent=[epochs.times[0], epochs.times[-1], -.5, len(data) - .5])
                heat.set(title=f"Trials individuais · {channels[0]}", xlabel="ATTEMPT (s)", ylabel="Trial")
                tick_rows = np.unique(np.linspace(0, len(data) - 1, min(len(data), 12), dtype=int))
                heat.set_yticks(tick_rows, trial_ids[col].iloc[tick_rows])
                fig.colorbar(im, ax=heat, label=unit)
    mode = cfg["erd_baseline_mode"] if power else cfg.get("erp_baseline_mode", "attention")
    title = "ERD/ERS" if power else "ERP"
    fig.suptitle(f"{title} · média ± 1 DP entre trials · referência {mode} · escala comum ±{limit:.1f} {unit}"
                 if len(bands) == 1 else f"{title} · média ± 1 DP entre trials · referência {mode} · escala comum por banda")
    return fig


def tangent_pca(epochs, cfg, directory, training_epochs=None):
    """Fit reference/scaler/PCA only on train trials, project real sliding test windows."""
    def windows(part):
        crop = part.copy().crop(*cfg['active'])
        picks = mne.pick_types(crop.info,eeg=True,exclude='bads')
        data = crop.get_data(picks=picks)
        size = min(data.shape[-1],max(2,round(part.info['sfreq'])))
        step = max(1,round(part.info['sfreq']*.25))
        chunks, rows = [], []
        for i,row in enumerate(part.metadata.itertuples()):
            for start in range(0,data.shape[-1]-size+1,step):
                chunks.append(data[i,:,start:start+size])
                rows.append(dict(trial=int(row.trial),cls=row.trial_class,window_start=cfg['active'][0]+start/part.info['sfreq']))
        return np.stack(chunks),pd.DataFrame(rows)
    X,meta=windows(epochs)
    if training_epochs is None:
        unique=meta[['trial','cls']].drop_duplicates()
        counts=unique.cls.value_counts()
        if len(unique)<4 or counts.min()<2:
            raise ValueError('PCA teste requer ao menos dois trials por classe para separar treino/teste.')
        train_ids,test_ids=train_test_split(unique.trial,test_size=max(len(counts),int(np.ceil(len(unique)*.33))),stratify=unique.cls,random_state=cfg['seed'])
        train_mask=meta.trial.isin(train_ids).to_numpy()
        train,test=X[train_mask],X[~train_mask]
        train_meta,test_meta=meta[train_mask].copy(),meta[~train_mask].copy()
        source='trials separados do mesmo registro (exploratório)'
    else:
        names=[c for c in epochs.ch_names if c not in epochs.info['bads'] and c in training_epochs.ch_names and c not in training_epochs.info['bads']]
        if len(names)<3:
            raise ValueError('PCA sem três canais comuns entre IM_treino e teste.')
        epochs=epochs.copy().pick(names)
        training_epochs=training_epochs.copy().pick(names)
        test,test_meta=windows(epochs)
        train,train_meta=windows(training_epochs)
        source='IM_treino anterior → bloco atual (conjuntos distintos)'
    cov=Covariances(estimator='oas')
    tangent=TangentSpace(metric='riemann').fit(cov.transform(train))
    scaler=StandardScaler().fit(tangent.transform(cov.transform(train)))
    ztrain=scaler.transform(tangent.transform(cov.transform(train)))
    pca=PCA(n_components=2).fit(ztrain)
    projected=pca.transform(scaler.transform(tangent.transform(cov.transform(test))))
    test_meta=test_meta.reset_index(drop=True).assign(PC1=projected[:,0],PC2=projected[:,1],role='test')
    train_meta=train_meta.assign(role='train')
    pd.concat([train_meta,test_meta],ignore_index=True).to_csv(Path(directory)/'pca_windows.csv',index=False)
    (Path(directory)/'pca_model.json').write_text(json.dumps(dict(
        source=source,representation='OAS covariance → TangentSpace(metric=riemann) → StandardScaler → PCA',
        fit_role='train_only',train_trials=sorted(train_meta.trial.unique().tolist()),test_trials=sorted(test_meta.trial.unique().tolist()),
        tangent_reference=tangent.reference_.tolist(),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
        pca_mean=pca.mean_.tolist(),pca_components=pca.components_.tolist(),explained_variance=pca.explained_variance_ratio_.tolist()),indent=2))
    fig=go.Figure()
    for cls,part in test_meta.groupby('cls'):
        color=COLORS.get(cls,'#444444')
        fig.add_trace(go.Scatter(x=part.PC1,y=part.PC2,mode='markers',name=f'{cls} · teste',legendgroup=cls,
            marker=dict(color=color,size=7),
            customdata=part[['trial','window_start']].to_numpy(),hovertemplate=f'{cls}<br>Trial %{{customdata[0]}}<br>Janela %{{customdata[1]:.2f}} s<extra>teste</extra>'))
        center, ellipse = trial_dispersion(part)
        fig.add_trace(go.Scatter(x=[center[0]],y=[center[1]],mode='markers',name=f'{cls} · centroide',
            marker=dict(color=color,size=16,symbol='x'),legendgroup=cls,showlegend=False))
        if ellipse is not None:
            fig.add_trace(go.Scatter(x=ellipse[:,0],y=ellipse[:,1],mode='lines',line=dict(color=color,width=2),
                name='Dispersão descritiva · 1 DP',legendgroup=cls,showlegend=False,hoverinfo='name'))
    fig.update_layout(height=650,title=('TGSP → PCA · teste online; ajuste no IM anterior' if training_epochs is not None else 'TGSP → PCA · teste por trials separados; ajuste no treino'),
                      xaxis_title=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} treino)',yaxis_title=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} treino)',
                      legend=dict(groupclick='togglegroup'))
    return fig,test_meta


def trial_dispersion(part):
    """Equal total weight per trial; one-SD descriptive ellipse, never a CI."""
    xy = part[['PC1','PC2']].to_numpy(float)
    weights = (1 / part.groupby('trial').trial.transform('size')).to_numpy(float)
    weights /= weights.sum()
    center = np.sum(xy * weights[:,None], axis=0)
    delta = xy - center
    cov = (delta * weights[:,None]).T @ delta
    if part.trial.nunique() < 3 or np.linalg.matrix_rank(cov) < 2:
        return center, None
    values, vectors = np.linalg.eigh(cov)
    angle = np.linspace(0, 2*np.pi, 101)
    ellipse = np.column_stack([np.cos(angle),np.sin(angle)]) @ (vectors * np.sqrt(values)).T + center
    return center, ellipse


def spectral_figures(epochs, cfg):
    """Mean linear PSD with IQR and companion dispersion time-frequency panels."""
    picks = [c for c in ["C3", "Cz", "C4"] if c in epochs.ch_names and c not in epochs.info["bads"]]
    if not picks:
        picks = [epochs.ch_names[i] for i in mne.pick_types(epochs.info, eeg=True, exclude="bads")[:3]]
    classes = list(epochs.event_id)
    sfreq = epochs.info["sfreq"]
    size = min(len(epochs.times), round(sfreq))
    psdfig, pa = plt.subplots(len(picks), len(classes), squeeze=False,
                             figsize=(4 * len(classes) + 1, 2.4 * len(picks)), layout="constrained")
    tffig, ta = plt.subplots(2 * len(picks), len(classes), squeeze=False,
                             figsize=(4 * len(classes) + 1, 2 * len(picks) * 2), layout="constrained")
    densities = []
    floor = np.finfo(float).tiny
    for ci, cls in enumerate(classes):
        data = epochs[cls].get_data(picks=picks) * 1e6
        f, density = welch(data, fs=sfreq, window="hann", nperseg=size, noverlap=size // 2, scaling="density", axis=-1)
        ft, t, tf = spectrogram(data, fs=sfreq, window="hann", nperseg=size, noverlap=3 * size // 4,
                                scaling="density", mode="psd", axis=-1)
        mask = (ft >= cfg["l_freq"]) & (ft <= cfg["h_freq"])
        db = 10 * np.log10(np.maximum(tf.mean(axis=0)[:, mask], floor))
        iqr = None
        if len(data) > 1:
            db_trials = 10 * np.log10(np.maximum(tf[:, :, mask], floor))
            q25, q75 = np.quantile(db_trials, [.25, .75], axis=0)
            iqr = q75 - q25
        densities.append((ft[mask], t + epochs.times[0], db, iqr, len(data)))
        mean_density = density.mean(axis=0)
        quartiles = np.quantile(density, [.25, .75], axis=0) if len(data) > 1 else None
        for pi, ch in enumerate(picks):
            ax = pa[pi, ci]
            ax.semilogy(f, mean_density[pi], color=COLORS[cls])
            if quartiles is not None:
                ax.fill_between(f, np.maximum(quartiles[0, pi], floor),
                                np.maximum(quartiles[1, pi], floor), color=COLORS[cls], alpha=.23)
            ax.set(xlim=(cfg["l_freq"], cfg["h_freq"]), xlabel="Hz", ylabel="µV²/Hz",
                   title=f"{ch} · {cls} · n={len(data)}")
    low, high = np.quantile(np.concatenate([item[2].ravel() for item in densities]), [.01, .99])
    grouped_spread = [item[3].ravel() for item in densities if item[3] is not None]
    spread_high = float(np.quantile(np.concatenate(grouped_spread), .99)) if grouped_spread else 1.0
    mean_plot = spread_plot = None
    for ci, (frequency, t, db, iqr, count) in enumerate(densities):
        for pi, ch in enumerate(picks):
            ax, spread = ta[2 * pi, ci], ta[2 * pi + 1, ci]
            mean_plot = ax.pcolormesh(t, frequency, db[pi], shading="auto", vmin=low, vmax=high, cmap="viridis")
            if iqr is not None:
                spread_plot = spread.pcolormesh(t, frequency, iqr[pi], shading="auto", vmin=0,
                                                vmax=max(spread_high, 1e-8), cmap="magma")
            else:
                spread.text(.5, .5, "IQR indisponível · n=1", transform=spread.transAxes, ha="center")
            ax.set(title=f"{ch} · {classes[ci]} · média · n={count}", ylabel="Hz")
            spread.set(title=f"{ch} · {classes[ci]} · IQR", xlabel="ATTEMPT (s)", ylabel="Hz",
                       xlim=ax.get_xlim(), ylim=ax.get_ylim())
            for panel in (ax, spread):
                panel.axvline(0, color=".85", ls=":", lw=.8)
    tffig.colorbar(mean_plot, ax=ta[::2].ravel().tolist(), label="Média · dB re 1 µV²/Hz")
    if spread_plot is not None:
        tffig.colorbar(spread_plot, ax=ta[1::2].ravel().tolist(), label="Q75 − Q25 · dB")
    psdfig.suptitle("PSD · Welch, Hann 1 s · média e Q25–Q75 entre trials")
    tffig.suptitle("Espectrograma · Hann 1 s · média linear em dB e IQR entre trials")
    return [("psd_welch", psdfig), ("espectrograma", tffig)]
