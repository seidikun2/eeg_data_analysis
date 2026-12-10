"""Report independent block CV and linked IM-to-online proxy evaluations."""

import html
import traceback

import numpy as np
import pandas as pd

from analysis_cache import MODELS, MODEL_DEPS, config_part
from classify import evaluate, fit_transfer, parameter_id, phase_target, save_result
from eeg import PROTOCOLS
from reporting import combine_sections, metric_table, timeline_plot


def missing_classes(run, accepted, protocol, rest=None):
    if rest is None:
        rest = "REST_STIM" if (run.trials.trial_class == "REST_STIM").any() else "REST"
    available = set()
    for trial in run.trials.itertuples():
        if not trial.valid or trial.trial not in accepted:
            continue
        available.add(phase_target(trial.trial_class, "ATTEMPT", protocol, rest))
        if np.isfinite(trial.attention_start):
            available.add(phase_target(trial.trial_class, "ATTENTION", protocol, rest))
        if trial.pause_source == "marker":
            available.add(phase_target(trial.trial_class, "PAUSE", protocol, rest))
    return set(PROTOCOLS[protocol]) - available


def classification_status(run, accepted, protocol, exc, phase=""):
    if isinstance(exc, ValueError):
        missing = missing_classes(run, accepted, protocol)
        if missing:
            return f"Indisponível: {', '.join(sorted(missing))} ausente{phase}"
        if str(exc).startswith(("Nenhum candidato viável", "Não há unidades", "A interseção dos candidatos",
                                "Busca interna inviável", "Classes ausentes", "Nenhuma parametrização completou")):
            return f"Indisponível: suporte insuficiente{phase}"
    return "Erro de execução; consultar auditoria"


def classify_block(run, epochs, transfer_run, transfer_epochs, training, train_source,
                   transfer_error, cfg, directory, report, protocols, compare, cache, epochs_key,
                   transfer_key, transfer_source_key, stage_keys):
    from analyze import classifier_figure, running_stage, save_figure

    metrics, failures = [], []
    is_online = run.row.block_type.startswith("online_")
    evaluations = [("nested_trial_cv", run, epochs, run.row.run_id, epochs_key)]
    if is_online:
        evaluations.append(("prior_calibration_proxy", transfer_run, transfer_epochs, train_source, transfer_key))
    variants = cfg["comparison_pipelines"] if compare else cfg["pipelines"]
    for variant in variants:
        for classifier in cfg["classifiers"]:
            first = len(report.items)
            experiment = {**cfg, "pipelines": [variant], "classifiers": [classifier]}
            model_config = config_part(experiment, MODELS)
            for protocol in protocols or PROTOCOLS:
                for validation, target, kept, source, input_key in evaluations:
                    proxy = validation == "prior_calibration_proxy"
                    metric = dict(protocol=protocol, pipeline=variant, classifier=classifier,
                                  validation=validation, train_source=source, rest_reference="")
                    metrics.append(metric)
                    label = "IM → online · proxy" if proxy else "CV aninhada · dentro do bloco"
                    prefix = f"{variant}_{classifier}_" if proxy or not is_online else f"block_cv_{variant}_{classifier}_"
                    if proxy and training is None:
                        metric["status"] = f"Indisponível: {transfer_error}"
                        continue
                    accepted = set(kept.metadata.trial)
                    train = training[0] if proxy else target
                    rest = "REST_STIM" if train.trials.trial_class.eq("REST_STIM").any() else "REST"
                    metric["rest_reference"] = {"rest_move": "PAUSA", "reststim_move": "REST_STIM",
                                                "rest_left_right": "REST_STIM" if rest == "REST_STIM" else "PAUSA"}.get(protocol, "")
                    missing_train = missing_classes(*training, protocol, rest) if proxy else set()
                    missing_target = missing_classes(target, accepted, protocol, rest)
                    if missing_train or missing_target:
                        missing = ", ".join(sorted(missing_train or missing_target))
                        reason = f"Indisponível: {missing} ausente" + (" no IM" if missing_train else "")
                        metric["status"] = reason
                        failures.append({**metric, "error": reason})
                        continue
                    fit_key = ""
                    combination = f"{protocol} · {variant.upper()} + {classifier}"
                    try:
                        fitted = None
                        if proxy:
                            fit_key = cache.key("transfer-fit", [transfer_source_key, protocol, model_config],
                                                ["classify.py"], MODEL_DEPS)
                            stage_keys[f"fit:{prefix}{protocol}"] = fit_key
                            with running_stage(f"Ajuste no IM · {combination}"):
                                fitted = cache.get("transfer-fit", fit_key,
                                                   lambda _: fit_transfer(*training, experiment, protocol))
                        key = cache.key("classification", [input_key, fit_key, protocol, model_config,
                                                             validation, run.row.block_type],
                                        ["classify.py"], MODEL_DEPS)
                        stage_keys[f"evaluate:{prefix}{protocol}"] = key
                        with running_stage(f"{label} · {combination}"):
                            result = cache.get("classification", key,
                                               lambda _: evaluate(target, experiment, protocol, accepted,
                                                                  training if proxy else None, fitted_transfer=fitted))
                        summary, predictions, _ = result
                        fixed = [{**record, "cv_source_run": source} for record in summary["fixed_parameter_cv"]]
                        summary = {**summary, "train_source": source, "pipeline": variant, "classifier": classifier,
                                   "fixed_parameter_cv": fixed, "rest_reference": metric["rest_reference"]}
                        save_result((summary, predictions, result[2]), directory, prefix)
                        save_figure(classifier_figure(summary, predictions, cfg), directory,
                                    f"classificacao_{prefix}{protocol}", cfg, report, title=f"{protocol} · {label}")
                        if fixed:
                            filename = html.escape(f"{prefix}{protocol}_fixed_cv.csv", quote=True)
                            report.add_html(f'<p>Mesmos folds por trial. <a href="{filename}">Resultados da CV fixa por fold</a>'
                                            ' · <a href="../index.html">Painéis de parâmetros e combinações</a>.</p>',
                                            f"{protocol} · CV fixa de seleção")
                        report.add_html(pd.DataFrame([dict(**summary["deployment_params"], treino=source,
                                                          papel=summary["continuous_role"])]).to_html(index=False),
                                        f"{protocol} · {label} · parâmetros")
                        continuous = pd.DataFrame(summary["_continuous_timeline"])
                        if not continuous.empty and variant == "tgsp" and classifier == "svm_rbf":
                            report.add_plotly(timeline_plot(summary, continuous, cfg, run.trials),
                                              f"{protocol} · timeline contínua")
                        selected = [r for r in fixed if r["candidate_id"] == parameter_id(summary["deployment_params"])]
                        metric.update(status="ok", balanced_accuracy=summary["balanced_accuracy"], chance=summary["chance"],
                                      n_trials=summary["n_trials"], selection_cv_bacc=float(np.mean(
                                          [r["balanced_accuracy"] for r in selected])) if selected else None)
                    except Exception as exc:
                        source_failed = proxy and fitted is None
                        diagnosis_run, diagnosis_trials = training if source_failed else (target, accepted)
                        metric["status"] = classification_status(diagnosis_run, diagnosis_trials, protocol, exc,
                                                                  " no IM" if source_failed else "")
                        failures.append({**metric, "error": str(exc), "traceback": traceback.format_exc()})
            combine_sections(report, first, f"{variant.upper()} + {classifier} · protocolos lado a lado")
    report.add_html(metric_table(pd.DataFrame(metrics)), "Classificação · resultados e impedimentos")
    return metrics, failures
