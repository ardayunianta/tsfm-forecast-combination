"""Zero-shot foundation models of the pool, each returning fev predictions on the 21-level quantile grid."""

from __future__ import annotations

from dataclasses import dataclass

import datasets
import fev
import torch

from .tasks import with_grid_quantiles


@dataclass(frozen=True)
class ModelSpec:
    family: str  # "chronos" or "timestral"
    path: str
    params_m: float  # parameter count in millions, from the model cards
    license: str


MODELS: dict[str, ModelSpec] = {
    "chronos-3-tiny": ModelSpec("chronos", "amazon/chronos-3-tiny", 25.0, "Apache-2.0"),
    "chronos-3-mini": ModelSpec("chronos", "amazon/chronos-3-mini", 46.0, "Apache-2.0"),
    "chronos-3-small": ModelSpec("chronos", "amazon/chronos-3-small", 155.6, "Apache-2.0"),
    "chronos-3-base": ModelSpec("chronos", "amazon/chronos-3-base", 473.4, "Apache-2.0"),
    "chronos-3-large": ModelSpec("chronos", "amazon/chronos-3-large", 1500.0, "Apache-2.0"),
    "chronos-2": ModelSpec("chronos", "amazon/chronos-2", 119.5, "Apache-2.0"),
    "timestral-28m": ModelSpec("timestral", "mistralai/Timestral-28M", 28.0, "Modified MIT (revenue cap)"),
    "timestral-209m": ModelSpec("timestral", "mistralai/Timestral-209M", 209.3, "Modified MIT (revenue cap)"),
    # Supervised baseline trained per window (see baselines.py); not a foundation model.
    "lightgbm-q": ModelSpec("lightgbm", "lightgbm", 0.0, "MIT"),
}

# The parameter-matched pool (484.4M) and its single-model comparator, Chronos-3 Base (473.4M).
POOL: list[str] = ["chronos-3-small", "chronos-2", "timestral-209m"]

# Rows x time steps per Timestral forward pass on Apple GPUs (see Forecaster.load).
TIMESTRAL_MPS_BATCH_BUDGET = 2**19


def _patch_chronos3_for_mps() -> None:
    """Run Chronos-3's context-scale features on the CPU when the model is on MPS.

    `chronos.chronos3.text_layers.context_scale_features` casts a count to float64, which MPS does not support.
    Computing that small (B, 4) feature block on the CPU and moving it back gives identical values.
    """
    from chronos.chronos3 import text_layers

    original = text_layers.context_scale_features
    if getattr(original, "_mps_patched", False):
        return

    def patched(context: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        if context.device.type == "mps":
            return original(context.cpu(), scale.cpu()).to(context.device)
        return original(context, scale)

    patched._mps_patched = True
    text_layers.context_scale_features = patched


def _patch_timestral_for_mps() -> None:
    """Run Timestral's two float64 normalisation steps on the CPU when the model is on MPS.

    `timestral.scaler.compute_causal_statistics` (causal running mean/std) and
    `TimestralForecaster._refine_block` (advancing refine frames) compute in float64, which MPS does not support.
    Neither uses model weights, so running them on the CPU and moving the results back gives the values a CUDA run
    computes.
    """
    from timestral import scaler
    from timestral.forecaster import TimestralForecaster

    stats = scaler.compute_causal_statistics
    if not getattr(stats, "_mps_patched", False):
        def causal_statistics(data, observation_mask, *args, **kwargs):
            if data.device.type == "mps":
                means, scales = stats(data.cpu(), observation_mask.cpu(), *args, **kwargs)
                return means.to(data.device), scales.to(data.device)
            return stats(data, observation_mask, *args, **kwargs)

        causal_statistics._mps_patched = True
        scaler.compute_causal_statistics = causal_statistics

    refine = TimestralForecaster._refine_block
    if not getattr(refine, "_mps_patched", False):
        def refine_block(self, quantiles, context, mask, target_rows):
            if quantiles.device.type == "mps":
                rows = None if target_rows is None else target_rows.cpu()
                return refine(self, quantiles.cpu(), context.cpu(), mask.cpu(), rows).to(quantiles.device)
            return refine(self, quantiles, context, mask, target_rows)

        refine_block._mps_patched = True
        TimestralForecaster._refine_block = refine_block


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Forecaster:
    """Loads one model once and forecasts every window of a fev task on the full quantile grid."""

    def __init__(self, name: str, device: str = "auto", batch_size: int = 128, compile: bool = False):
        if name not in MODELS:
            raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
        self.name = name
        self.spec = MODELS[name]
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.compile = compile
        self._impl = None

    def load(self) -> None:
        if self._impl is not None:
            return
        if self.spec.family == "chronos":
            from chronos import BaseChronosPipeline

            kwargs = {"dtype": torch.float32} if self.name == "chronos-2" else {}
            # transformers 5.x loads weights in parallel threads straight onto the target device, which aborts the
            # process on MPS (torch 2.14). Loading on the CPU and moving the module afterwards avoids it.
            load_device = "cpu" if self.device == "mps" else self.device
            pipeline = BaseChronosPipeline.from_pretrained(self.spec.path, device_map=load_device, **kwargs)
            if load_device != self.device:
                if self.name.startswith("chronos-3"):
                    _patch_chronos3_for_mps()
                pipeline.model.to(self.device)
                text_encoder = getattr(pipeline, "text_encoder", None)
                if text_encoder is not None and hasattr(text_encoder, "to"):
                    text_encoder.to(self.device)
            if self.compile:
                pipeline.compile()
            self._impl = pipeline
        elif self.spec.family == "lightgbm":
            from .baselines import LightGBMQuantile

            self.device = "cpu"
            self._impl = LightGBMQuantile()
        else:
            from .vendor.fev_timestral import TimestralModel

            kwargs = {}
            if self.device == "mps":
                _patch_timestral_for_mps()
                # fev's default budget (2**23 rows x time steps per forward pass) packs all windows of a task into
                # one batch, which needs about 17 GB for Timestral-209M at 32k context: more than a 16 GB Mac.
                # Items are forecast independently, so a smaller budget changes memory and speed, not results.
                kwargs["batch_budget"] = TIMESTRAL_MPS_BATCH_BUDGET
            model = TimestralModel(model_path=self.spec.path, device=self.device, **kwargs)
            model._load_forecaster()
            self._impl = model

    def predict(self, task: fev.Task) -> tuple[list[datasets.DatasetDict], float]:
        """Predictions for every window of `task` (on the 21-level grid) and the inference time in seconds."""
        self.load()
        grid_task = with_grid_quantiles(task)
        if self.spec.family == "chronos":
            return self._impl.predict_fev(grid_task, batch_size=self.batch_size, cross_learning=True)
        if self.spec.family == "lightgbm":
            return self._impl.predict_task(grid_task)
        predictions = self._impl.fit_predict(grid_task)
        return predictions, self._impl.inference_time
