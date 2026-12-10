"""Dependencies and keys for each batch analysis stage."""

from dataclasses import replace
from pathlib import Path

import pandas as pd

from checkpoints import file_digest
from eeg import curate_trials, load_run, make_epochs


PREPROCESSING = (
    "scale_to_volts", "l_freq", "h_freq", "notch", "reference",
    "jitter_tolerance", "timestamp_policy", "max_timestamp_correction_s",
    "attempt_duration", "channel_names", "analysis_decimation",
)
QUALITY = ("reject_uv", "flat_uv", "epoch_tmin", "epoch_tmax")
EPHYS = ("baseline", "active", "frequencies", "mu", "beta", "dpi",
         "erd_baseline_mode", "erp_baseline_mode")
MODELS = (
    "step", "windows", "offsets", "bands", "pipelines", "classifiers",
    "svm_c", "svm_gamma", "outer_folds", "inner_folds", "search_budget",
    "seed", "fixed_parameter_cv", "reference", "notch",
)
SIGNAL_DEPS = ("mne", "numpy", "scipy", "pandas")
FIGURE_DEPS = (*SIGNAL_DEPS, "matplotlib", "plotly", "pillow")
MODEL_DEPS = (*SIGNAL_DEPS, "scikit-learn", "pyriemann")


def config_part(cfg, fields):
    return {field: cfg[field] for field in fields if field in cfg}


def prepared_run(root, row, cfg, cache):
    files = {name: file_digest(Path(root) / row[name]) for name in ("signal_path", "marker_path")}
    inputs = {name: row.get(name, "") for name in ("project", "bad_channels")}
    key = cache.key("preprocessing", [files, inputs, config_part(cfg, PREPROCESSING)],
                    ["eeg.py", "analysis_cache.py", "resting.py"], SIGNAL_DEPS)
    run = cache.get("preprocessing", key, lambda _: load_run(root, row.reindex([*inputs, *files], fill_value=""), cfg))
    exclusions = row.get("exclude_trials", "")
    current = curate_trials(replace(run, row=row), exclusions)
    quality_key = cache.key("epochs", [key, exclusions, config_part(cfg, QUALITY)], ["eeg.py", "analysis_cache.py"], SIGNAL_DEPS)
    def select_epochs(_):
        if not current.trials.valid.any():
            return None, None, pd.DataFrame({
                "trial": pd.Series(dtype=int), "trial_class": pd.Series(dtype=str),
                "accepted": pd.Series(dtype=bool), "drop_reason": pd.Series(dtype=str),
            })
        return make_epochs(current, cfg)

    epochs = cache.get("epochs", quality_key, select_epochs)
    return current, epochs, quality_key, files
