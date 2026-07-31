"""Factory for the three deep-learning models.

The Braindecode constructors have changed parameter names across releases.  The
small compatibility layer below preserves the paper configuration while
remaining usable with the supported Braindecode versions declared in
``pyproject.toml``.
"""

from __future__ import annotations

import inspect

from .toposeqnet import TopoSeqNet


def _supported_kwargs(callable_obj, candidates: dict[str, object]) -> dict[str, object]:
    """Return only keyword arguments accepted by ``callable_obj``."""
    signature = inspect.signature(callable_obj)
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        return candidates
    return {key: value for key, value in candidates.items() if key in signature.parameters}


def build_deep_model(
    name: str,
    n_chans: int,
    n_times: int,
    n_outputs: int,
    n_frames: int | None = None,
):
    """Construct one fixed deep model from Table 6 of the manuscript."""
    if name == "TopoSeqNet":
        if n_frames is None:
            raise ValueError("n_frames is required for TopoSeqNet.")
        return TopoSeqNet(n_outputs=n_outputs, n_frames=n_frames)

    try:
        from braindecode.models import EEGConformer, EEGNet
    except ImportError as exc:
        raise ImportError(
            "Braindecode is required for EEGNet and EEG Conformer. "
            "Install the project with the 'deep' extra."
        ) from exc

    common = {"n_chans": n_chans, "n_outputs": n_outputs, "n_times": n_times}

    if name == "EEGNet":
        candidates = {
            **common,
            "F1": 8,
            "D": 2,
            "F2": 16,
            "kernel_length": 64,
            "depthwise_kernel_length": 16,
            "pool1_kernel_size": 4,
            "pool2_kernel_size": 8,
            "pool_mode": "mean",
            "conv_spatial_max_norm": 1.0,
            "drop_prob": 0.25,
            "final_conv_length": "auto",
        }
        return EEGNet(**_supported_kwargs(EEGNet, candidates))

    if name == "EEG Conformer":
        candidates = {
            **common,
            "n_filters_time": 40,
            "filter_time_length": 25,
            "pool_time_length": 75,
            "pool_time_stride": 15,
            "drop_prob": 0.50,
            # Braindecode <=1.4 uses att_depth/att_heads; newer versions use
            # num_layers/num_heads.  Pass whichever names are available.
            "att_depth": 6,
            "att_heads": 10,
            "num_layers": 6,
            "num_heads": 10,
            "att_drop_prob": 0.50,
            "final_fc_length": "auto",
        }
        return EEGConformer(**_supported_kwargs(EEGConformer, candidates))

    raise KeyError(f"Unknown deep model {name!r}.")
