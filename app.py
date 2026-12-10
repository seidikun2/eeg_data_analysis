"""Interface local: streamlit run app.py."""

from datetime import datetime, timezone
import json
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

import pandas as pd
import streamlit as st

from acquisition_metadata import EDITABLE, link_proposals
from eeg import BLOCKS, PROTOCOLS, read_control, save_table, scan, selection, settings, truth
from reporting import report_filename

st.set_page_config(page_title="EEG · relatórios", layout="wide")
st.title("EEG · análise e relatórios")
st.caption("Dados locais · controle manual · análise eletrofisiológica e classificação por trial")
root_text = st.sidebar.text_input("Pasta dos dados", value="")
out_text  = st.sidebar.text_input("Pasta de saída", value="analysis_outputs")
cfg_text  = st.sidebar.text_input("Configuração JSON (opcional)", value="")
root = Path(root_text).expanduser().resolve() if root_text else None
control = root / "dataset_index.csv" if root else None
projects, subjects, sessions, blocks, runs = [], [], [], [], []
tab_control, tab_quality, tab_analysis, tab_results = st.tabs(
    ["Controle dos dados", "Verificar qualidade", "Produzir relatório", "Consultar resultados"]
)
if root and root.is_dir() and st.sidebar.button("Atualizar índice", help="Preserva decisões existentes; novos arquivos começam excluídos."):
    try:
        scan(root, control)
        st.success("Índice atualizado.")
    except Exception as exc:
        st.error(str(exc))
if not control or not control.exists():
    with tab_control:
        st.info("Informe uma pasta de dados existente e clique em Atualizar índice para criar a tabela.")
else:
    frame = read_control(control)
    frame["include"] = truth(frame.include)
    for column in EDITABLE:
        if column not in frame:
            frame[column] = ""
    full_frame = frame.copy()
    projects=st.sidebar.multiselect("Projetos · vazio = todos",sorted(frame.project.unique()))
    if projects:
        frame=frame[frame.project.isin(projects)]
    subjects                               = st.sidebar.multiselect("Sujeitos · vazio = todos", sorted(frame.subject.unique()))
    subset                                 = frame[frame.subject.isin(subjects)] if subjects else frame
    sessions                               = st.sidebar.multiselect("Sessões · vazio = todas", sorted(subset.session.unique()))
    blocks = st.sidebar.multiselect("Tipos de bloco · vazio = todos", [*BLOCKS, "online_definir"])
    runs                                   = st.sidebar.multiselect("Registros · vazio = todos", subset.run_id.tolist())
    with tab_control:
        st.write("Revise ciclo, repetição, comentários, inclusão, exclusões e a origem do treino. IDs de trials começam em zero.")
        editable = EDITABLE
        editor   = st.data_editor(subset, hide_index=True, disabled=[c for c in frame if c not in editable],
                                 column_config={"block_type": st.column_config.SelectboxColumn(options=BLOCKS + ["online_definir"]),
                                                "exclude_trials": st.column_config.TextColumn(help="IDs separados por vírgula: 0,3,8"),
                                                "bad_channels": st.column_config.TextColumn(help="Nomes separados por vírgula: C3,CPz"),
                                                "train_run_id": st.column_config.TextColumn(help="Opcional: IM_treino anterior do mesmo sujeito para avaliação online proxy.")},
                                 key=f"editor_{root}")
        if st.button("Salvar controle", type="primary"):
            saved = full_frame.set_index("run_id")
            for row in editor.itertuples(index=False):
                for col in editable:
                    saved.loc[row.run_id, col] = getattr(row, col)
            save_table(link_proposals(saved.reset_index()), control)
            st.success("Decisões salvas em dataset_index.csv.")
    with tab_analysis:
        st.header("Gerar relatório individual, geral e da sessão")
        st.write("Os filtros da barra lateral são aplicados aos registros incluídos na tabela salva. O relatório geral reúne todos os registros selecionados.")
        mode      = st.selectbox("Análises", ["both", "ephys", "classification"],
                            format_func=lambda s: {"both": "Eletrofisiologia + classificação", "ephys": "Eletrofisiologia", "classification": "Classificação"}[s])
        detailed = st.checkbox("Salvar figura de épocas na auditoria (fora do relatório)", value=True)
        force = st.checkbox("Forçar recomputação dos checkpoints selecionados")
        protocols = st.multiselect("Protocolos", list(PROTOCOLS), default=["left_right"])
        compare = st.checkbox("Batch comparativo: avaliar TGSP e CSP separadamente", value=False,
                              help="Inclui TGSP e CSP no relatório geral e nas tabelas por sujeito; busca aninhada em cada pipeline. Mais demorado.")
        try:
            cfg = settings(cfg_text or None)
            with st.expander("Ajustar experimento e visualização"):
                cfg['classifiers']=st.multiselect("Classificadores",['lda','svm_linear','svm_rbf'],default=cfg.get('classifiers',['svm_rbf']))
                cfg['analysis_decimation']=st.selectbox("Decimação da análise (com antialias causal)",['auto',1,2],index=['auto',1,2].index(cfg.get('analysis_decimation','auto')))
                cfg["windows"] = st.multiselect("Janelas (s)", sorted(set([.5, 1., 1.5, 2., 2.5, 3.] + cfg["windows"])), default=cfg["windows"])
                cfg["offsets"] = st.multiselect("Offsets de treino (s)", sorted(set([0., .25, .5, 1.] + cfg["offsets"])), default=cfg["offsets"])
                bank_options = {json.dumps(v): v for v in ([[[8,30]], [[5,35]], [[8,13],[13,30]]] + cfg["bands"])}
                banks = st.multiselect("Bandas / bancos a testar", list(bank_options), default=[json.dumps(v) for v in cfg["bands"]])
                cfg["bands"] = [bank_options[v] for v in banks]
                cfg["svm_c"] = st.multiselect("SVM · valores de C", sorted(set([.01,.1,1.,10.,100.] + cfg["svm_c"])), default=cfg["svm_c"])
                cfg["svm_gamma"] = st.multiselect("SVM · gamma", list(dict.fromkeys(["scale", "auto"] + cfg["svm_gamma"])), default=cfg["svm_gamma"])
                cfg["search_budget"] = st.number_input("Máximo de candidatos por busca interna", 1, 200, int(cfg["search_budget"]))
                cfg["curve_smoothing_s"] = st.slider("Suavização visual causal (s)", .1, 2., float(cfg["curve_smoothing_s"]), .1)
                cfg['erp_baseline_mode']=st.selectbox('Baseline ERP',['attention','fixed'],index=0 if cfg.get('erp_baseline_mode','attention')=='attention' else 1)
                modes=['attention','preceding_pause','fixed']
                cfg['erd_baseline_mode']=st.selectbox('Baseline ERD/ERS',modes,index=modes.index(cfg['erd_baseline_mode']),format_func=lambda v:{'attention':'ATTENTION marcado (100 ms de margem)','preceding_pause':'PAUSA anterior por trial','fixed':'Intervalo fixo do JSON em PAUSA'}[v])
            if not cfg["windows"] or not cfg["offsets"] or not cfg["bands"] or not cfg["svm_c"] or not cfg["svm_gamma"] or not cfg["classifiers"]:
                raise ValueError("Selecione ao menos uma janela, offset, banco de bandas e valor de C.")

            chosen = selection(control, subjects, sessions, blocks, runs, projects)
            from analyze import estimate_seconds
            estimate=estimate_seconds(len(chosen),cfg,mode,protocols,compare)
            st.write(f"{len(chosen)} registros selecionados. Estimativa inicial: ~{estimate/60:.1f} min (heurística; depende de duração, canais e candidatos).")
            if not chosen.empty:
                st.dataframe(chosen[["run_id", "subject", "session", "block_type"]], hide_index=True)
            with tab_quality:
                st.header("Verificar qualidade")
                if st.button("Verificar dados antes da análise", disabled=chosen.empty):
                    from analyze import check_dataset
                    output = Path(out_text).expanduser().resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                    with st.spinner("Verificando arquivos, relógio, marcadores, épocas e viabilidade dos protocolos..."):
                        diagnostics = check_dataset(root, control, output, cfg, subjects, sessions, blocks, chosen.run_id.tolist(), protocols)
                    st.write(f"Diagnóstico salvo em {output}")
                    st.dataframe(pd.DataFrame([dict(run_id=r["run_id"], **c) for r in diagnostics for c in r["checks"]]), hide_index=True)
                    st.download_button("Baixar diagnóstico JSON", (output / "diagnostics.json").read_bytes(), "diagnostics.json", "application/json")
            if st.button("Gerar relatórios", type="primary", disabled=chosen.empty or (mode != "ephys" and not protocols)):
                from analyze import batch
                output = Path(out_text).expanduser().resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                indicator=st.progress(0,text=f'Estimativa inicial ~{estimate/60:.1f} min')
                def progress(done,total,remaining,name):
                    indicator.progress(done/max(1,total),text=f'{done}/{total} registros · restante estimado ~{remaining/60:.1f} min · {name}')
                with st.spinner("Processando CV por parâmetros, validação e relatórios..."):
                    results = batch(root, control, output, cfg, subjects, sessions, blocks, runs, mode, detailed, protocols, compare, progress=progress, projects=projects,
                                    cache_dir=output.parent / ".checkpoints", force=force)
                st.session_state["last_output"] = str(output)
                st.success(f"Execução concluída: {output}")
                st.dataframe(pd.DataFrame([{k:v for k,v in r.items() if k != "classification"} for r in results]), hide_index=True)
        except Exception as exc:
            st.error(str(exc))

with tab_results:
    st.header("4. Consultar resultados")
    output_root = Path(out_text).expanduser()
    choices     = sorted({p.parent for pattern in ["*/batch_results.json", "*/diagnostics.json"] for p in output_root.glob(pattern)}, reverse=True) if output_root.exists() else []
    if not choices:
        st.info("Gere um relatório para consultar os resultados aqui.")
    else:
        output  = st.selectbox("Execução", choices, format_func=lambda p: p.name)
        if (output / "diagnostics.json").exists():
            diagnostic_rows = json.loads((output / "diagnostics.json").read_text())
            if isinstance(diagnostic_rows,dict):
                diagnostic_rows=[diagnostic_rows]
            with st.expander("Diagnóstico detalhado e auditoria"):
                st.dataframe(pd.DataFrame([dict(run_id=r["run_id"], **c) for r in diagnostic_rows for c in r["checks"]]), hide_index=True)
                st.download_button("Baixar diagnóstico completo", (output / "diagnostics.json").read_bytes(), "diagnostics.json", "application/json", key="saved_diagnostics")
        results = json.loads((output / "batch_results.json").read_text()) if (output / "batch_results.json").exists() else []
        visible = [r for r in results if (not projects or r.get("project","Brasil") in projects) and (not subjects or r["subject"] in subjects)
                   and (not sessions or r["session"] in sessions) and (not blocks or r["block_type"] in blocks)
                   and (not runs or r["run_id"] in runs)]
        if (output / "index.html").exists():
            def make_bundle():
                bundle = BytesIO()
                with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
                    for artifact in sorted(output.rglob("*")):
                        if artifact.is_file() and artifact.suffix in {".html", ".csv", ".json", ".png", ".pdf", ".txt"}:
                            archive.write(artifact, artifact.relative_to(output))
                return bundle.getvalue()

            st.caption("Para navegar por grupo, sujeito e bloco, extraia o ZIP e abra index.html.")
            st.download_button("Baixar catálogo completo (ZIP)", make_bundle,
                               "relatorios.zip", "application/zip")
            group = output / "group.html"
            if group.exists():
                st.download_button("Baixar comparação de grupo", group.read_bytes(), "group.html", "text/html")
            st.download_button("Baixar relatório geral do batch", (output / "index.html").read_bytes(), "index.html", "text/html")
        for result in visible:
            with st.container():
                st.subheader(f"{dict(Brasil='BR', Italia='IT').get(result.get('project','Brasil'), result.get('project'))} · {result['subject']} · {result['session']} · {result['block_type']}")
                st.caption(result["run_id"])
                if result.get("comment"):
                    st.text(result["comment"])
                if result.get("missing_files"):
                    st.warning(result["status"])
                    continue
                if result["status"] != "ok":
                    st.error(result["status"])
                    continue
                folder = output / result["run_id"]
                st.caption("Baixe e abra o HTML no navegador para zoom, inspeção do raw e traçados contínuos. CV de seleção, CV aninhada e teste online têm papéis distintos.")
                counts=st.columns(3)
                for column,key,label in zip(counts,['total_epochs','accepted_epochs','rejected_epochs'],['Épocas totais','Aceitas','Rejeitadas']):
                    column.metric(label,result.get(key,'—'))
                st.caption(f"Canais excluídos: {', '.join(result.get('bad_channels',[])) or 'nenhum'} · Alertas: {', '.join(result.get('quality_flags',[])) or 'nenhum'}")
                st.dataframe(pd.DataFrame(result.get('analyses',[])),hide_index=True)
                if (folder/'report.html').exists():
                    st.download_button('Baixar relatório individual completo',(folder/'report.html').read_bytes(),f"{result['run_id']}_report.html",'text/html',key=f"report_{result['run_id']}")
                identity = result.get("project", "Brasil"), result["subject"], result["session"]
                session_file = output / report_filename(*identity, cohort=result.get("group", ""))
                if not session_file.exists():
                    session_file = output / report_filename(*identity)
                if session_file.exists():
                    st.download_button("Baixar relatório da sessão",session_file.read_bytes(),session_file.name,"text/html",key=f"session_{result['run_id']}")
                st.download_button("Baixar check individual", (folder / "check.html").read_bytes() if (folder / "check.html").exists() else (folder / "report.html").read_bytes(),
                                   file_name=f"{result['run_id']}.html", mime="text/html", key=result["run_id"])
                table=pd.DataFrame(result.get('classification',[]))
                if 'balanced_accuracy' in table:
                    st.dataframe(table.style.background_gradient(cmap='Blues',vmin=0,vmax=1,subset=['balanced_accuracy']),hide_index=True)
                else:
                    st.dataframe(table,hide_index=True)
