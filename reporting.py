"""Relatórios HTML autocontidos, figuras ampliáveis e gráficos com zoom nos eixos."""

import base64
import html
import json
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from PIL import Image

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from eeg import COLORS


def report_filename(project, subject, session=None, *, cohort=""):
    parts = [project, cohort if cohort != "UNASSIGNED" else "", subject, session]
    identity = "_".join(filter(None, parts))
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", identity)
    return f"{'subject' if session is None else 'session'}_{safe}.html"


def report_navigation(project=None, subject=None, session=None, *, block=False, group=False, cohort=""):
    """Use paths relative to the generated page so the whole catalog works offline."""
    prefix = "../" if block else ""
    links = [("Catálogo", prefix + "index.html"), ("Grupo", prefix + "group.html")]
    if subject is not None:
        links.append((f"Sujeito {subject}", prefix + report_filename(project, subject, cohort=cohort)))
    if session is not None:
        links.append((f"Sessão {session}", prefix + report_filename(project, subject, session, cohort=cohort)))
    if block:
        links.append(("Bloco", None))
    else:
        active = len(links) - 1 if group or subject is not None else 0
        links[active] = (links[active][0], None)
    return links


REPORT_STYLE = """
:root{color-scheme:light;--text:#142639;--muted:#46596b;--stroke:#dbe4ea;--accent:#075e74;--page:#eff4f7}
*{box-sizing:border-box}
body{font:15px/1.5 system-ui,sans-serif;color:var(--text);background:var(--page);margin:0}
main{max-width:1330px;margin:auto;padding:20px 24px 48px}
header{background:#122c41;color:#fff;padding:22px 24px;border-radius:12px;margin:0 0 16px}
h1{font-size:clamp(23px,3vw,34px);line-height:1.13;margin:0 0 12px;overflow-wrap:anywhere}
nav{display:flex;flex-wrap:wrap;gap:7px}
nav a,nav span{border:1px solid #6b8190;border-radius:6px;padding:3px 9px;color:#eef8fc;text-decoration:none}
nav a:hover,nav a:focus-visible{background:#25475c}
nav [aria-current]{background:#e5f3f5;border-color:#e5f3f5;color:#163d50;font-weight:650}
a{color:var(--accent);text-underline-offset:2px}
section{background:white;border:1px solid var(--stroke);border-radius:8px;margin:12px 0}
h2{font-size:1.07rem;line-height:1.35;margin:0;padding:12px 15px 3px}
h3{font-size:.96rem;line-height:1.3;margin:0 0 6px}
.content{padding:8px 15px 13px;overflow-x:auto}
.content>p:first-child{margin-top:0}.content>p:last-child{margin-bottom:0}
table{width:100%;border-collapse:collapse;font-size:.88rem}
th,td{padding:5px 8px;line-height:1.33;border-bottom:1px solid var(--stroke);text-align:left;vertical-align:top}
th{font-weight:650;color:#284457;background:#f1f6f9}
td{overflow-wrap:anywhere}tr:last-child td{border-bottom:0}
tbody tr:hover{background:#f6fafb}
summary{cursor:pointer;color:var(--accent);font-weight:620;padding:4px 0}
section>details{padding:10px 15px}section>details>.content{padding:8px 0 4px}
pre{white-space:pre-wrap;font-size:12px}
img{max-width:100%;height:auto}.enlarge{display:block;border:0;background:white;cursor:zoom-in;width:100%;padding:0}
.viewer{position:fixed;inset:0;background:#18202cfa;z-index:9999;display:none}
.toolbar{height:52px;display:flex;gap:10px;align-items:center;padding:0 16px;color:white}
.toolbar button{padding:7px 10px;cursor:pointer}
.viewport{height:calc(100% - 52px);overflow:auto;cursor:grab}.viewport img{max-width:none;display:block}
.pipeline-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:12px}
.pipeline-grid>div{min-width:0;border:1px solid var(--stroke);border-radius:6px;padding:9px}
.pipeline-grid .wide{grid-column:1/-1}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(138px,1fr));gap:10px}
.card{padding:12px 14px;background:#edf5f8;border-radius:6px;color:#284457}
.card strong{display:block;font-size:25px;line-height:1.2;color:var(--text)}
.record-table td:nth-child(1){min-width:6em}
@media(max-width:600px){main{padding:10px 12px 32px}header{padding:16px}th,td{padding:5px 6px}}
"""


class Report:
    def __init__(self, title, *, navigation=()):
        self.title = title
        self.navigation = navigation
        self.items = []

    def add_html(self, content, title, *, collapsible=False):
        self.items.append((title, content, "fold" if collapsible else False))

    def add_figure(self, fig, title, **kwargs):
        stream = BytesIO()
        fig.savefig(stream, format="png", dpi=135, bbox_inches="tight")
        compressed = BytesIO()
        preview = Image.open(stream).convert("RGB")
        preview.thumbnail((2200, 2400), Image.Resampling.LANCZOS)
        preview.save(compressed, format="WEBP", quality=88)
        data = base64.b64encode(compressed.getvalue()).decode()
        alt = html.escape(title, quote=True)
        self.items.append((title, f'<button type="button" class="enlarge" aria-label="Ampliar {alt}">'
                           f'<img loading="lazy" src="data:image/webp;base64,{data}" alt="{alt}"></button>', False))

    def add_plotly(self, fig, title):
        fig.update_layout(template="plotly_white", font=dict(size=14), margin=dict(l=60, r=20, t=55, b=55))
        self.items.append((title, fig.to_html(full_html=False, include_plotlyjs=False,
                          config=dict(scrollZoom=True, displaylogo=False, responsive=True)), True))

    def group_since(self, start, title, *, collapsible=False, wide=()):
        """Gather related figures in a responsive composite panel."""
        items = self.items[start:]
        if not items:
            return
        del self.items[start:]
        cells = []
        for name, content, state in items:
            full = state is True or any(term in name.casefold() for term in wide)
            subheading = f"<h3>{html.escape(name)}</h3>"
            if state == "fold":
                subheading = f"<details><summary>{html.escape(name)}</summary>{content}</details>"
                content = ""
            width = ' class="wide"' if full else ""
            cells.append(f"<div{width}>{subheading}{content}</div>")
        self.add_html('<div class="pipeline-grid">' + "".join(cells) + "</div>", title, collapsible=collapsible)

    def save(self, path, **kwargs):
        sections = []
        for index, (title, content, state) in enumerate(self.items):
            title = html.escape(title)
            body = f'<div class="content">{content}</div>'
            if state == "fold":
                body = f"<details><summary>{title}</summary>{body}</details>"
            else:
                body = f"<h2>{title}</h2>{body}"
            sections.append(f'<section id="section-{index}">{body}</section>')
        plotly = "<script>" + get_plotlyjs() + "</script>" if any("plotly-graph-div" in item[1] for item in self.items) else ""
        nav = []
        for label, href in self.navigation:
            label = html.escape(label)
            if href is None:
                nav.append(f'<span aria-current="page">{label}</span>')
            else:
                nav.append(f'<a href="{html.escape(href, quote=True)}">{label}</a>')
        navigation = '<nav aria-label="Níveis da análise">' + "".join(nav) + "</nav>" if nav else ""
        title = html.escape(self.title)
        page = f"""<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{REPORT_STYLE}</style>{plotly}
<main><header><h1>{title}</h1>{navigation}</header>{''.join(sections)}</main>
"""
        page += """
<div class="viewer" role="dialog" aria-label="Figura ampliada"><div class="toolbar"><button id="close">Fechar (Esc)</button><button id="fit">Ajustar à tela</button><button id="plus">+</button><button id="minus">−</button><span id="zoom"></span></div><div class="viewport"><img alt="Figura ampliada"></div></div>
<script>const viewer=document.querySelector('.viewer'),vp=document.querySelector('.viewport'),pic=vp.querySelector('img');let scale=1,drag=null,trigger=null;
function resize(){pic.style.width=(pic.naturalWidth*scale)+'px';document.querySelector('#zoom').textContent=Math.round(scale*100)+'%'}
function fit(){scale=Math.min(vp.clientWidth/pic.naturalWidth,vp.clientHeight/pic.naturalHeight);resize()}
document.querySelectorAll('.enlarge').forEach(b=>b.onclick=()=>{trigger=b;viewer.style.display='block';pic.onload=fit;pic.alt=b.querySelector('img').alt;pic.src=b.querySelector('img').src;document.querySelector('#close').focus()});
function close(){if(viewer.style.display!=='block')return;viewer.style.display='none';trigger?.focus()}document.querySelector('#close').onclick=close;document.addEventListener('keydown',e=>{if(e.key==='Escape')close()});document.querySelector('#fit').onclick=fit;document.querySelector('#plus').onclick=()=>{scale=Math.min(6,scale*1.3);resize()};document.querySelector('#minus').onclick=()=>{scale=Math.max(.1,scale/1.3);resize()};
vp.addEventListener('wheel',e=>{e.preventDefault();let x=(vp.scrollLeft+e.clientX)/scale,y=(vp.scrollTop+e.clientY-52)/scale;scale=Math.max(.1,Math.min(6,scale*Math.exp(-e.deltaY*.001)));resize();vp.scrollLeft=x*scale-e.clientX;vp.scrollTop=y*scale-e.clientY+52},{passive:false});
vp.onpointerdown=e=>{drag=[e.clientX,e.clientY,vp.scrollLeft,vp.scrollTop];vp.setPointerCapture(e.pointerId);e.preventDefault()};vp.onpointermove=e=>{if(drag){vp.scrollLeft=drag[2]+drag[0]-e.clientX;vp.scrollTop=drag[3]+drag[1]-e.clientY}};vp.onpointerup=()=>drag=null;
document.querySelectorAll('details').forEach(d=>d.addEventListener('toggle',()=>{if(d.open)d.querySelectorAll('.plotly-graph-div').forEach(g=>Plotly.Plots.resize(g))}));</script></html>"""
        Path(path).write_text(page, encoding="utf-8")


def metric_table(frame):
    if frame.empty:
        return "<p>Sem resultados disponíveis.</p>"
    labels = {"run_id": "Registro", "protocol": "Protocolo", "pipeline": "Pipeline",
              "classifier": "Classificador", "validation": "Avaliação", "rest_reference": "Repouso",
              "balanced_accuracy": "BACC", "n_trials": "Trials", "status": "Resultado"}
    frame = frame[[column for column in labels if column in frame]].copy()
    if "run_id" in frame:
        frame["run_id"] = frame.run_id.map(lambda rid: str(rid).rsplit("__", 1)[-1])
    if "validation" in frame:
        frame["validation"] = frame.validation.replace(VALIDATION_LABELS)
    display = frame.rename(columns=labels)
    return display.to_html(index=False, escape=True, na_rep="—", float_format=lambda x: f"{x:.3f}")


def combine_sections(report, first, title):
    def order(item):
        name = item[0].casefold()
        if "timeline" in name:
            return 3
        if "parâmetros" in name:
            return 2
        if "cv fixa" in name:
            return 1
        return 0
    report.items[first:] = sorted(report.items[first:], key=order)
    report.group_since(first, title, collapsible=True, wide=("timeline",))


def overlay_plot(before, after, times, names, title):
    # Centralização apenas visual, sem modificar o sinal usado nas análises.
    before = (before - np.median(before, axis=-1, keepdims=True)) * 1e6
    after  = (after - np.median(after, axis=-1, keepdims=True)) * 1e6
    stride = max(1, len(times) // 4000)
    fig    = make_subplots(rows=len(names), cols=1, shared_xaxes=True, vertical_spacing=0.006)
    for i, name in enumerate(names):
        limit = max(5, float(np.quantile(np.abs(np.r_[before[i], after[i]]), 0.995)) * 1.15)
        for values, color, label in [(before, "#777777", "Antes · cinza"), (after, "#0072B2", "Depois · azul")]:
            fig.add_trace(go.Scatter(x=times[::stride], y=values[i, ::stride], name=label,
                                    legendgroup=label, showlegend=i == 0, line=dict(color=color, width=1),
                                    hovertemplate=f"{name}<br>%{{x:.3f}} s<br>%{{y:.2f}} µV<extra>{label}</extra>"), row=i + 1, col=1)
        fig.update_yaxes(title_text=name, range=[-limit, limit], row=i + 1, col=1)
    fig.update_xaxes(title_text="Tempo (s)", row=len(names), col=1)
    fig.update_layout(height=max(500, 90 * len(names)), title=title + " · µV; mediana removida só para exibição", hovermode="x")
    return fig


def smoothed_timeline(timeline, seconds):
    if "prediction_role" in timeline:
        frame=timeline.sort_values("start_abs").copy()
        step=np.median(np.diff(frame.start_abs)) if len(frame)>1 else seconds
        width=max(1,round(seconds/max(step,1e-6)))
        cols=[c for c in frame if c.startswith('p_')]
        frame[cols]=frame[cols].rolling(width,min_periods=1).mean()
        return frame
    frame = timeline.sort_values(["trial", "time_end"]).copy()
    for _, indices in frame.groupby(["trial", "fold"]).groups.items():
        part  = frame.loc[indices].sort_values("time_end")
        step  = np.median(np.diff(part.time_end)) if len(part) > 1 else seconds
        width = max(1, int(round(seconds / max(step, 1e-6))))
        for col in [c for c in frame if c.startswith("p_")]:
            frame.loc[part.index, col] = part[col].rolling(width, min_periods=1).mean().to_numpy()
    return frame


def class_trials(values, cls):
    for trial, sub in values.groupby("trial"):
        condition = sub.trial_class.iloc[0]
        if cls in {"LEFT", "RIGHT", "REST_STIM"} and condition != cls:
            continue
        if cls == "MOVE" and condition not in {"LEFT", "RIGHT", "BOTH"}:
            continue
        yield trial, sub.sort_values("time_end")


def mean_curve(traces, cfg, *, with_spread=False):
    grid = np.arange(cfg["epoch_tmin"], cfg["epoch_tmax"] + cfg["step"] / 2, cfg["step"])
    aligned = []
    for trace in traces:
        times = trace.index.to_numpy(float)
        curve = np.interp(grid, times, trace.values, left=np.nan, right=np.nan)
        for start, stop in zip(times[:-1], times[1:]):
            if stop - start > 1.5 * cfg["step"]:
                curve[(grid > start) & (grid < stop)] = np.nan
        aligned.append(curve)
    table = pd.DataFrame(aligned)
    result = grid, table.mean(axis=0).to_numpy(), table.notna().sum(axis=0).to_numpy()
    return (*result, table.std(axis=0, ddof=1).to_numpy()) if with_spread else result


def timeline_plot(summary, timeline, cfg, trials=None):
    values = smoothed_timeline(timeline, cfg["curve_smoothing_s"])
    labels = summary["labels"]
    fig    = make_subplots(rows=2, cols=1, subplot_titles=["Sinal completo · modelo fixo · papel indicado no título", "ATTEMPT · média ± 1 DP entre trials"], vertical_spacing=0.2)
    origin = values.start_abs.min()
    trial_ids = set(values.trial)
    valid_trials = trial_ids if trials is None or "valid" not in trials else set(trials.loc[trials.valid, "trial"])
    if trials is not None:
        for trial in trials.itertuples():
            if trial.trial not in trial_ids:
                continue
            fig.add_vrect(x0=trial.attempt_start - origin, x1=trial.attempt_end - origin,
                          fillcolor=COLORS.get(trial.trial_class, "#777777"), opacity=.09, line_width=1,
                          annotation_text=f"{trial.trial_class} · {trial.trial}", row=1, col=1, exclude_empty_subplots=False)
    continuous='prediction_role' in values
    for cls in labels:
        traces = []
        if continuous:
            sub=values.sort_values('start_abs')
            fig.add_trace(go.Scatter(x=sub.start_abs-origin,y=sub[f'p_{cls}'],mode='lines',name=cls,legendgroup=cls,line=dict(color=COLORS[cls],width=1.6)),row=1,col=1)
        for trial, sub in values.groupby("trial"):
            if trial < 0:
                continue
            if not continuous:
                fig.add_trace(go.Scatter(x=sub.start_abs - origin, y=sub[f"p_{cls}"], mode="lines", name=cls,
                                    legendgroup=cls, showlegend=bool(trial == min(trial_ids)), line=dict(color=COLORS[cls], width=1.3)), row=1, col=1)
            if trial not in valid_trials:
                continue
            condition = sub.trial_class.iloc[0]
            if (cls in {"LEFT", "RIGHT", "REST_STIM"} and condition != cls) or (cls == "MOVE" and condition not in {"LEFT", "RIGHT", "BOTH"}):
                continue
            traces.append(pd.Series(sub[f"p_{cls}"].to_numpy(), index=sub.time_end.round(3)))
        if traces:
            grid, mean, support, sd = mean_curve(traces, cfg, with_spread=True)
            red, green, blue = bytes.fromhex(COLORS[cls].lstrip("#"))
            for bound, shade in [(np.clip(mean - sd, 0, 1), None), (np.clip(mean + sd, 0, 1), "tonexty")]:
                fig.add_trace(go.Scatter(x=grid, y=bound, mode="lines", line=dict(width=0),
                                          legendgroup=cls, showlegend=False, hoverinfo="skip", fill=shade,
                                          fillcolor=f"rgba({red},{green},{blue},.22)", connectgaps=False), row=2, col=1)
            fig.add_trace(go.Scatter(x=grid, y=mean, mode="lines", name=f"Média {cls}", legendgroup=cls,
                                    line=dict(color=COLORS[cls], width=3), customdata=np.column_stack([support, sd]),
                                    hovertemplate="%{x:.2f} s<br>P=%{y:.3f}<br>DP=%{customdata[1]:.3f}<br>n=%{customdata[0]:.0f} trials<extra></extra>"), row=2, col=1)
    for row in [1, 2]:
        fig.add_hline(y=summary["chance"], line_dash="dot", line_color="#666666", row=row, col=1)
        fig.update_yaxes(range=[0, 1], title_text="Probabilidade", row=row, col=1)
    fig.update_xaxes(title_text="Tempo desde primeira janela disponível (s)", row=1, col=1)
    fig.update_xaxes(title_text="Fim da janela relativo ao ATTEMPT (s)", range=[cfg["epoch_tmin"], cfg["epoch_tmax"]], row=2, col=1)
    fig.add_vline(x=0, line_dash="dot", row=2, col=1)
    role=summary.get('continuous_role','out-of-fold por trial')
    role={'in_sample_IM_treino_not_validation':'IM_treino · ajustado neste bloco (não é validação)', 'online_test_prior_IM_treino':'Teste online · modelo do IM_treino anterior'}.get(role,role)
    fig.update_layout(height=700, title=f"{summary['protocol']} · {role}<br>Média móvel causal {cfg['curve_smoothing_s']} s · não altera métricas")
    return fig


VALIDATION_LABELS = {"nested_trial_cv": "CV por bloco", "prior_calibration_proxy": "IM → online"}
BLOCK_LABELS = {"repouso_olhos": "Olhos abertos / fechados", "EM_treino": "Execução motora",
                "IM_treino": "Imagética motora", "online_com_feedback": "Online · com feedback",
                "online_sem_feedback": "Online · sem feedback", "online_definir": "Online · feedback indefinido"}
STAGE_LABELS = {"single_target": "1 perna", "two_legs": "2 pernas"}
PROJECT_LABELS = {"Brasil": "BR", "Italia": "IT"}


def _link(label, href, *, title=""):
    tooltip = f' title="{html.escape(str(title), quote=True)}"' if title else ""
    return f'<a href="{html.escape(href, quote=True)}"{tooltip}>{html.escape(str(label))}</a>'


def _cards(values):
    return '<div class="cards">' + "".join(
        f'<div class="card"><strong>{html.escape(str(value))}</strong>{html.escape(title)}</div>'
        for title, value in values
    ) + "</div>"


def _results_links(output, summary):
    links = {}
    for run_id in summary.run_id:
        path = quote(run_id, safe="")
        if (output / run_id / "report.html").is_file():
            links[run_id] = (f"{path}/report.html", "")
        elif (output / run_id / "error_traceback.txt").is_file():
            links[run_id] = (f"{path}/error_traceback.txt", " · erro")
    return links


def _overview_table(rows):
    if not rows:
        return "<p>Sem registros nesta seleção.</p>"
    headers = "".join(f"<th>{html.escape(column)}</th>" for column in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row.values()) + "</tr>" for row in rows)
    return f'<table class="record-table"><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table>'


def _trial_count(frame):
    return int(pd.to_numeric(frame.accepted_epochs, errors="coerce").fillna(0).sum())


def batch_comparison(output, results, excluded=()):
    """Build an offline catalog and keep the original granular data in CSV sidecars."""
    output = Path(output)
    columns = ["project", "group", "subject", "session", "stamp", "order", "cycle", "repetition", "run_id",
               "block_type", "stage", "feedback_condition", "include", "comment", "reason",
               "acquisition_status", "marker_status", "interrupt_reason", "cycle_proposal", "train_run_id",
               "used_train_run_id", "train_proposal", "link_status", "status", "total_epochs",
               "eligible_epochs", "accepted_epochs", "rejected_epochs", "excluded_trials",
               "bad_channels", "quality_flags", "analyses"]
    summary = pd.DataFrame([{k: r.get(k, "Brasil" if k == "project" else "") for k in columns} for r in results],
                           columns=columns)
    from acquisition_metadata import chronological

    if excluded:
        context = pd.DataFrame([{**{k: row.get(k, "") for k in columns}, "status": "Excluído pela curadoria"}
                                for row in excluded])
        summary = pd.concat([summary, context], ignore_index=True)
    summary = chronological(summary)
    links = _results_links(output, summary)
    rows, erd, cv = [], [], []
    for result in results:
        meta = {k: result.get(k, "Brasil" if k == "project" else "") for k in
                ["project", "subject", "session", "run_id", "block_type", "stage", "group", "channel_layout"]}
        rows.extend({**meta, **metric} for metric in result.get("classification", []))
        directory = output / result["run_id"]
        path = directory / "erd_metrics.csv"
        if path.exists():
            frame = pd.read_csv(path)
            if len(frame):
                erd.append(frame.assign(**meta))
        for path in directory.glob("*_fixed_cv.csv"):
            part = pd.read_csv(path)
            if part.empty:
                continue
            sidecar = path.with_name(path.name.replace("_fixed_cv.csv", ".json"))
            metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            part["protocol"] = metadata.get("protocol", path.stem.removesuffix("_fixed_cv").split("_", 2)[-1])
            part["validation"] = metadata.get("validation", "")
            cv.append(part.assign(**meta))
    performance = pd.DataFrame(rows)
    performance.to_csv(output / "comparison_runs.csv", index=False)
    performance.to_csv(output / "comparison_subjects.csv", index=False)
    pd.DataFrame(columns=["project", "subject", "session", "run_id", "pipeline_a", "pipeline_b", "delta_ba"]).to_csv(
        output / "pipeline_paired_differences.csv", index=False)
    group_comparison(output, performance)
    if erd:
        pd.concat(erd, ignore_index=True).to_csv(output / "erd_subjects.csv", index=False)

    report = Report("Catálogo de análise EEG", navigation=report_navigation())
    report.add_html(_cards([
        ("Sujeitos", len(summary[["project", "group", "subject"]].drop_duplicates())),
        ("Sessões", len(summary[["project", "group", "subject", "session"]].drop_duplicates())),
        ("Registros analisados", int(summary.status.eq("ok").sum())),
        ("Épocas aceitas", _trial_count(summary)),
    ]), "Visão geral")
    subjects = []
    for (project, cohort, subject), person in summary.groupby(["project", "group", "subject"], sort=False):
        project_label = PROJECT_LABELS.get(project, project)
        cohort_label = cohort if cohort != "UNASSIGNED" else ""
        title = " · ".join(filter(None, (project_label, cohort_label, subject)))
        person_name = report_filename(project, subject, cohort=cohort)
        person_report = Report(title, navigation=report_navigation(project, subject, cohort=cohort))
        session_rows = []
        for session, blocks in person.groupby("session", sort=False):
            session_name = report_filename(project, subject, session, cohort=cohort)
            session_report = Report(f"{title} · sessão {session}",
                                    navigation=report_navigation(project, subject, session, cohort=cohort))
            session_report.add_html(record_table(blocks, compact=True, links=links), "Blocos da sessão")
            if blocks.block_type.str.startswith("online_").any():
                session_report.add_html(
                    "<p>A transferência usa o modelo do bloco de imagética (IM) vinculado, "
                    "sem ajuste nos blocos online. Quando um canal exigido pelo modelo falta, "
                    "a transferência fica indisponível. A CV de um bloco responde a uma pergunta separada.</p>",
                    "Treino e teste", collapsible=True,
                )
            if len(performance):
                scores = performance[performance.run_id.isin(blocks.run_id)]
                if len(scores):
                    session_report.add_html(metric_table(scores), "Performance junto à qualidade por registro",
                                            collapsible=True)
            session_report.add_html(record_table(blocks), "Metadados e integridade da aquisição", collapsible=True)
            session_report.save(output / session_name)
            session_rows.append({"Sessão": _link(session, session_name), "Blocos": str(len(blocks)),
                                 "Épocas aceitas": str(_trial_count(blocks))})
        person_report.add_html(_overview_table(session_rows), "Sessões do sujeito")
        if len(performance):
            person_scores = performance.loc[performance.run_id.isin(person.run_id)]
            _person_score_figures(person_report, person_scores)
        person_report.add_html(record_table(person, compact=True, links=links),
                               "Todos os blocos deste sujeito", collapsible=True)
        person_report.save(output / person_name)
        subjects.append({"Sujeito": _link(subject, person_name), "Grupo": html.escape(cohort_label or "—"),
                         "Projeto": html.escape(project_label),
                         "Sessões": str(len(session_rows)), "Blocos": str(len(person)),
                         "Épocas aceitas": str(_trial_count(person))})
    report.add_html(_overview_table(subjects), "Sujeitos e sessões")
    report.add_html(
        "<p>" + _link("Abrir comparação de grupo", "group.html") +
        " · distribuições da acurácia balanceada (BACC) com um ponto por sujeito por combinação.</p>",
        "Análise de grupo",
    )
    report.add_html(record_table(summary, compact=True, links=links), "Relatórios individuais", collapsible=True)
    audit = [_link("Resultados por bloco", "comparison_runs.csv")]
    if (output / "unavailable_control.csv").is_file():
        audit.append(_link("Registros com arquivos ausentes", "unavailable_control.csv"))
    if cv:
        fixed = pd.concat(cv, ignore_index=True)
        fixed.to_csv(output / "fixed_parameter_cv.csv", index=False)
        fields = [c for c in ["candidate_id", "pipeline", "classifier", "window", "offset", "bands", "C", "gamma"]
                  if c in fixed]
        fixed[fields].drop_duplicates().to_csv(output / "parameter_combinations.csv", index=False)
        audit += [_link("CV de seleção e folds", "fixed_parameter_cv.csv"),
                  _link("Combinações · auditoria comum", "parameter_combinations.csv")]
    report.add_html("<p>" + " · ".join(audit) + "</p>", "Arquivos de auditoria", collapsible=True)
    report.save(output / "index.html")
    (output / "comparison.html").write_text(
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=index.html">'
        '<a href="index.html">Relatório geral</a>', encoding="utf-8")


def _score_models(part, field):
    return part.groupby(["pipeline", "classifier"], sort=False)[field]


def _draw_scores(ax, part, field, title, *, unit, chance=None):
    names = []
    for position, ((pipeline, model), data) in enumerate(_score_models(part, field)):
        scores = data.to_numpy(float)
        names.append(f"{pipeline.upper()} + {model}\nn={len(scores)}")
        count = len(scores)
        jitter = np.linspace(-.11, .11, count) if count > 1 else [0]
        if count > 1:
            ax.boxplot(scores, positions=[position], widths=.44, showfliers=False, manage_ticks=False)
        ax.scatter(position + np.asarray(jitter), scores, color="#126180", s=18, zorder=3)
    if chance is not None and pd.notna(chance):
        ax.axhline(chance, color=".55", ls=":", lw=.9)
    ax.set(title=title, ylim=(-.015, 1.025), ylabel=f"BACC por {unit}", xticks=range(len(names)),
           xticklabels=names)
    ax.tick_params(axis="x", labelsize=8, labelrotation=15)
    ax.grid(axis="y", alpha=.2, linewidth=.7)


def _plot_score_panels(report, cells, *, field, unit):
    import matplotlib.pyplot as plt

    for start in range(0, len(cells), 4):
        chunk = cells[start:start + 4]
        columns = min(2, len(chunk))
        fig, axes = plt.subplots((len(chunk) + columns - 1) // columns, columns, squeeze=False,
                                 figsize=(6.3 * columns, 3.6 * ((len(chunk) + columns - 1) // columns)),
                                 layout="constrained")
        for ax, (title, part, chance) in zip(axes.flat, chunk):
            _draw_scores(ax, part, field, title, unit=unit, chance=chance)
        for ax in list(axes.flat)[len(chunk):]:
            ax.set_visible(False)
        suffix = f" · painéis {start + 1}–{start + len(chunk)}" if len(cells) > 4 else ""
        report.add_figure(fig, f"Distribuição por {unit}{suffix}")
        plt.close(fig)


def _cell_title(block, stage, protocol, evaluation, rest):
    fields = [BLOCK_LABELS.get(block, block), STAGE_LABELS.get(stage, stage),
              str(protocol), VALIDATION_LABELS.get(evaluation, evaluation)]
    if isinstance(rest, str) and rest:
        fields.append(f"repouso {rest}")
    return " · ".join(value for value in fields[:2] if isinstance(value, str) and value) + "\n" + " · ".join(fields[2:])


def _person_score_figures(report, performance):
    values = performance.loc[performance.status.eq("ok")].copy()
    if values.empty:
        return
    if "classifier" not in values:
        values["classifier"] = "svm_rbf"
    if "rest_reference" not in values:
        values["rest_reference"] = ""
    if "chance" not in values:
        values["chance"] = np.nan
    dimensions = ["block_type", "stage", "protocol", "validation", "rest_reference"]
    report.add_html("<p>Cada ponto representa um bloco. A caixa marca Q25–Q75 e a linha central "
                    "é a mediana. São reunidos somente blocos do mesmo tipo, modalidade, montagem, "
                    "protocolo, origem de repouso e avaliação.</p>", "Comparação entre blocos")
    for montage, subset in values.groupby("channel_layout", sort=False, dropna=False):
        cells = [(_cell_title(*identity), part, part.chance.iloc[0])
                 for identity, part in subset.groupby(dimensions, sort=False, dropna=False)]
        first = len(report.items)
        _plot_score_panels(report, cells, field="balanced_accuracy", unit="bloco")
        title = f"Desempenho nos blocos deste sujeito · {montage}" if pd.notna(montage) and montage else "Desempenho nos blocos deste sujeito"
        report.group_since(first, title, wide=("distribuição",))


def group_comparison(output, performance):
    """Use one equally weighted descriptive point per subject and compatible cell."""
    report = Report("Comparação de grupo · sujeitos", navigation=report_navigation(group=True))
    report.add_html(
        "<p>Cada ponto representa a mediana das sessões e repetições de um sujeito na mesma combinação. "
        "A caixa marca Q25–Q75 e a linha central é a mediana entre sujeitos. "
        "CV por bloco e transferência IM → online aparecem em painéis separados.</p>",
        "Unidade de comparação",
    )
    values = performance.loc[performance.status.eq("ok")].copy() if "status" in performance else pd.DataFrame()
    for field, default in [("classifier", "svm_rbf"), ("rest_reference", ""), ("chance", np.nan)]:
        if field not in values:
            values[field] = default
    partitions = ["project", "group", "channel_layout"]
    dimensions = ["block_type", "stage", "protocol", "validation", "rest_reference"]
    subject_rows = []
    if not values.empty and set(partitions + dimensions).issubset(values):
        for (project, group, montage), subset in values.groupby(partitions, sort=False, dropna=False):
            cells = []
            for identity, part in subset.groupby(dimensions, sort=False, dropna=False):
                subject_values = (part.groupby(["pipeline", "classifier", "subject"], as_index=False)
                                  .agg(BACC=("balanced_accuracy", "median"), registros=("run_id", "nunique")))
                subject_rows.append(subject_values.assign(project=project, group=group, channel_layout=montage,
                                                           **dict(zip(dimensions, identity))))
                cells.append((_cell_title(*identity), subject_values, part.chance.iloc[0]))
            title = " · ".join(str(value) for value in [PROJECT_LABELS.get(project, project), group, montage]
                               if pd.notna(value) and str(value))
            first = len(report.items)
            _plot_score_panels(report, cells, field="BACC", unit="sujeito")
            report.group_since(first, title or "Comparações disponíveis", wide=("distribuição",))
    if subject_rows:
        pd.concat(subject_rows, ignore_index=True).to_csv(output / "group_subject_scores.csv", index=False)
        details = " · " + _link("Valores por sujeito", "group_subject_scores.csv")
    else:
        report.add_html("<p>Nenhuma avaliação com BACC disponível para comparação.</p>", "Disponibilidade")
        details = ""
    report.add_html("<p>" + _link("Resultados por registro", "comparison_runs.csv") + details + "</p>", "Auditoria",
                    collapsible=True)
    report.save(output / "group.html")


def parameter_distribution(frame, protocol, classifier):
    """Separate offsets and fixed band/feature/hyperparameter conditions; no connecting lines."""
    import matplotlib.pyplot as plt
    offsets=sorted(frame.offset.unique())
    fig,axes=plt.subplots(1,len(offsets),squeeze=False,figsize=(max(8,5*len(offsets)),5),layout='constrained')
    def label(row):
        import ast
        bank=ast.literal_eval(row.bands) if isinstance(row.bands,str) else row.bands
        bands=' + '.join(f'{lo:g}–{hi:g}' for lo,hi in bank)+' Hz'
        parts=[str(row.pipeline).upper(),bands]
        if classifier!='lda' and 'C' in row and pd.notna(row['C']):
            parts.append(f'C={row["C"]:g}')
        if classifier=='svm_rbf' and 'gamma' in row and pd.notna(row.gamma):
            parts.append(f'γ={row.gamma}')
        return ' · '.join(parts)
    frame=frame.copy()
    frame['condition']=frame.apply(label,axis=1)
    conditions=list(dict.fromkeys(frame.condition))
    colors=plt.get_cmap('tab10')
    windows=sorted(frame.window.unique())
    for ax,offset in zip(axes[0],offsets):
        part=frame[frame.offset==offset]
        for ci,condition in enumerate(conditions):
            subset=part[part.condition==condition]
            for window,scores in subset.groupby('window'):
                values=scores.balanced_accuracy.to_numpy(float)
                x=windows.index(window)+(ci-(len(conditions)-1)/2)*(.7/max(1,len(conditions)))
                color=colors(ci%10)
                if len(values)>1:
                    boxes=ax.boxplot([values],positions=[x],widths=.55/max(1,len(conditions)),showfliers=False,patch_artist=True,manage_ticks=False)
                    boxes['boxes'][0].set(facecolor=color,alpha=.25)
                ax.scatter(x+np.linspace(-.05,.05,len(values)),values,color=color,s=18)
                ax.scatter([x],[values.mean()],color=color,marker='D',s=45,label=condition if window==subset.window.min() else None)
        ax.set(xticks=range(len(windows)),xticklabels=[str(w) for w in windows],xlabel='Janela (s)',ylabel='BACC · seleção',ylim=(-.02,1.03),title=f'Offset {offset:g} s')
    # Include conditions that only occur in other offsets.
    mapping={}
    for ax in axes[0]:
        h,l=ax.get_legend_handles_labels();mapping.update(zip(l,h))
    fig.legend(mapping.values(),mapping.keys(),loc='outside lower center',ncols=min(2,max(1,len(mapping))),fontsize=10)
    fig.suptitle(f'{protocol} · {classifier} · folds dependentes; losango = média')
    return fig


def record_table(frame, compact=False, links=None):
    """Show essential results together and leave provenance in the expandable audit."""
    if compact:
        rows = []
        for record in frame.to_dict("records"):
            identifier = record.get("run_id", "")
            block = record.get("block_type", "")
            label = str(BLOCK_LABELS.get(block, block) or "Bloco")
            stage = record.get("stage")
            if stage in STAGE_LABELS:
                label += f" · {STAGE_LABELS[stage]}"
            if identifier in (links or {}):
                href, suffix = links[identifier]
                block_cell = _link(label + suffix, href, title=identifier)
            else:
                block_cell = html.escape(label)
            stamp = str(record.get("stamp") or "—")
            formatted = re.match(r"^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", stamp)
            if formatted:
                year, month, day, hour, minute, second = formatted.groups()
                stamp = f"{day}/{month}/{year} · {hour}:{minute}:{second}"
            accepted, total = record.get("accepted_epochs"), record.get("total_epochs")
            epochs = f"{accepted}/{total}" if pd.notna(accepted) and accepted != "" and total not in ("", 0) else "—"
            integrity = record.get("marker_status") or record.get("acquisition_status") or "—"
            status = record.get("status", "—")
            rows.append({"Sujeito / sessão": html.escape(f"{record.get('subject', '—')} / {record.get('session', '—')}"),
                         "Bloco": block_cell,
                         "Horário": html.escape(stamp),
                         "Épocas aceitas": html.escape(epochs),
                         "Integridade": html.escape(str(integrity)),
                         "Resultado": html.escape(str(status))})
        return _overview_table(rows)

    names = {"project": "Projeto", "group": "Grupo", "subject": "Sujeito", "session": "Sessão", "block_type": "Bloco",
             "run_id": "Registro", "total_epochs": "Total", "accepted_epochs": "Aceitas",
             "rejected_epochs": "Rejeitadas", "eligible_epochs": "Elegíveis", "excluded_trials": "Não elegíveis",
             "cycle": "Ciclo", "cycle_proposal": "Ciclo proposto", "order": "Ordem", "repetition": "Repetição",
             "stamp": "Aquisição", "stage": "Modalidade", "feedback_condition": "Feedback", "include": "Incluído",
             "comment": "Comentário", "reason": "Motivo", "acquisition_status": "Integridade",
             "marker_status": "Marcadores", "interrupt_reason": "Interrupção", "used_train_run_id": "IM usado",
             "train_run_id": "IM revisado", "train_proposal": "IM proposto", "link_status": "Vínculo",
             "analyses": "Análises", "bad_channels": "Excluídos", "quality_flags": "Alertas", "status": "Status"}
    view = frame[[c for c in names if c in frame]].copy()
    if "project" in view:
        view["project"] = view.project.replace(PROJECT_LABELS)
    if "stage" in view:
        view["stage"] = view.stage.replace(STAGE_LABELS)
    if "analyses" in view:
        view["analyses"] = view.analyses.map(lambda rows: " · ".join(
            f"{item['análise']}: {item['resultado']}" for item in rows) if isinstance(rows, list) else rows)
    for column in ["bad_channels", "quality_flags"]:
        if column in view:
            view[column] = view[column].map(lambda value: ", ".join(map(str, value)) or "—"
                                            if isinstance(value, (list, tuple)) else value)
    return view.rename(columns=names).to_html(index=False, escape=True, na_rep="—")
