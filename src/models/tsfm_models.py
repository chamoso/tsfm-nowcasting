from __future__ import annotations
import logging
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import ClassVar
import numpy as np
import pandas as pd
from src.models.econ_baselines import Forecast

logger = logging.getLogger(__name__)
DEFAULT_QUANTILES = (0.1, 0.5, 0.9)
MIN_CONTEXT = 8


@dataclass
class ComputeStats:
    n_calls: int = 0
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    extra: dict = field(default_factory=dict)

    def record(self, seconds: float) -> None:
        self.n_calls += 1
        self.seconds += seconds
        self.peak_rss_mb = max(self.peak_rss_mb, _rss_mb())

    def as_dict(self) -> dict:
        return {
            "n_calls": self.n_calls,
            "seconds": self.seconds,
            "peak_rss_mb": self.peak_rss_mb,
            "extra": dict(self.extra),
        }


def _rss_mb() -> float:
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024 * 1024) if usage > 10000000.0 else usage / 1024


@contextmanager
def _trusted_torch_load():
    import torch

    original = torch.load

    def _load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original(*args, **kwargs)

    torch.load = _load
    try:
        yield
    finally:
        torch.load = original


def _torch_device(requested: str | None = None):
    import torch

    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _BaseTSFM:
    name = "tsfm"
    supports_covariates = False

    def forecast_with_covariates(
        self,
        history: np.ndarray,
        past_covariates: pd.DataFrame,
        future_covariates: pd.DataFrame,
        horizon: int,
    ) -> Forecast:
        raise NotImplementedError(f"{self.name} does not accept covariates")

    def __init__(
        self,
        mode: str = "zero_shot",
        quantile_levels=DEFAULT_QUANTILES,
        context_length: int = 512,
    ):
        self.mode = mode
        self.quantile_levels = tuple(quantile_levels)
        self.context_length = context_length
        self.stats = ComputeStats()

    @classmethod
    def available(cls) -> bool:
        raise NotImplementedError

    def _raw_forecast(
        self, histories: list[np.ndarray], horizon: int
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _usable(self, histories: list[np.ndarray]) -> list[tuple[int, np.ndarray]]:
        usable = []
        for i, history in enumerate(histories):
            values = np.asarray(history, dtype=np.float32)
            values = values[np.isfinite(values)][-self.context_length :]
            if len(values) >= MIN_CONTEXT:
                usable.append((i, values))
        return usable

    def forecast_paths(self, histories: list[np.ndarray], horizon: int) -> np.ndarray:
        out = np.full((len(histories), horizon), np.nan, dtype=float)
        usable = self._usable(histories)
        if not usable:
            return out
        started = time.perf_counter()
        mean, _ = self._raw_forecast([h for _, h in usable], horizon)
        self.stats.record(time.perf_counter() - started)
        for row, (i, _) in enumerate(usable):
            out[i] = np.asarray(mean)[row, :horizon]
        return out

    def predict_batch(
        self, histories: list[np.ndarray], horizon: int
    ) -> list[Forecast]:
        out = [Forecast(mean=float("nan")) for _ in histories]
        usable = self._usable(histories)
        if not usable:
            return out
        started = time.perf_counter()
        mean, quantiles = self._raw_forecast([h for _, h in usable], horizon)
        self.stats.record(time.perf_counter() - started)
        levels = {level: k for k, level in enumerate(self.quantile_levels)}
        for row, (i, _) in enumerate(usable):
            q = np.asarray(quantiles)[row, horizon - 1]
            out[i] = Forecast(
                mean=float(np.asarray(mean)[row, horizon - 1]),
                q10=float(q[levels[0.1]]) if 0.1 in levels else None,
                q50=float(q[levels[0.5]]) if 0.5 in levels else None,
                q90=float(q[levels[0.9]]) if 0.9 in levels else None,
            )
        return out

    def predict(self, history: pd.Series, horizon: int = 1) -> Forecast:
        values = np.asarray(pd.Series(history).dropna(), dtype=float)
        return self.predict_batch([values], horizon)[0]


class ChronosWrapper(_BaseTSFM):

    def __init__(
        self,
        repo: str = "amazon/chronos-bolt-base",
        mode: str = "zero_shot",
        device: str | None = None,
        quantile_levels=DEFAULT_QUANTILES,
        context_length: int = 512,
    ):
        super().__init__(
            mode=mode, quantile_levels=quantile_levels, context_length=context_length
        )
        self.repo = repo
        self.device = device
        self.name = "chronos"
        self._pipeline = None

    @classmethod
    def available(cls) -> bool:
        try:
            import chronos
        except Exception:
            return False
        return True

    @property
    def pipeline(self):
        if self._pipeline is None:
            import torch
            from chronos import BaseChronosPipeline

            self._pipeline = BaseChronosPipeline.from_pretrained(
                self.repo,
                device_map=str(_torch_device(self.device)),
                torch_dtype=torch.float32,
            )
        return self._pipeline

    def _raw_forecast(self, histories, horizon):
        import torch

        quantiles, mean = self.pipeline.predict_quantiles(
            [torch.tensor(h) for h in histories],
            prediction_length=horizon,
            quantile_levels=list(self.quantile_levels),
        )
        return (mean.numpy(), quantiles.numpy())

    def finetune(
        self,
        series: list[np.ndarray],
        steps: int,
        lora: bool = True,
        lr: float = 0.0001,
        context_length: int = 64,
        prediction_length: int = 1,
        seed: int = 42,
        lora_rank: int = 8,
    ) -> dict:
        if steps <= 0:
            return {"steps": 0, "seconds": 0.0, "final_loss": float("nan")}
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        model = self.pipeline.model
        device = next(model.parameters()).device
        torch.manual_seed(seed)
        if lora and (not getattr(self, "_lora_applied", False)):
            from peft import LoraConfig, get_peft_model

            names = {
                name.split(".")[-1]
                for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear)
            }
            targets = sorted(names & {"q", "k", "v", "o"}) or sorted(names)[:4]
            model = get_peft_model(
                model,
                LoraConfig(
                    r=lora_rank,
                    lora_alpha=2 * lora_rank,
                    lora_dropout=0.05,
                    target_modules=targets,
                    bias="none",
                ),
            )
            self.pipeline.model = model
            self._lora_applied = True
        windows, labels = ([], [])
        need = context_length + prediction_length
        for values in series:
            values = np.asarray(values, dtype=np.float32)
            values = values[np.isfinite(values)]
            if len(values) < MIN_CONTEXT + prediction_length:
                continue
            for end in range(MIN_CONTEXT + prediction_length, len(values) + 1):
                start = max(0, end - need)
                windows.append(values[start : end - prediction_length])
                labels.append(values[end - prediction_length : end])
        if not windows:
            return {"steps": 0, "seconds": 0.0, "final_loss": float("nan")}
        width = max((len(w) for w in windows))
        padded = np.full((len(windows), width), np.nan, dtype=np.float32)
        for i, window in enumerate(windows):
            padded[i, width - len(window) :] = window
        dataset = TensorDataset(
            torch.tensor(padded), torch.tensor(np.asarray(labels, dtype=np.float32))
        )
        loader = DataLoader(dataset, batch_size=min(16, len(dataset)), shuffle=True)
        model.train()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr
        )
        started = time.perf_counter()
        done, last_loss = (0, float("nan"))
        while done < steps:
            for context, target in loader:
                loss = model(context=context.to(device), target=target.to(device)).loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                last_loss = float(loss.detach())
                done += 1
                if done >= steps:
                    break
        model.eval()
        seconds = time.perf_counter() - started
        self.stats.extra["finetune_seconds"] = (
            self.stats.extra.get("finetune_seconds", 0.0) + seconds
        )
        self.stats.extra["finetune_steps"] = (
            self.stats.extra.get("finetune_steps", 0) + done
        )
        return {"steps": done, "seconds": seconds, "final_loss": last_loss}


class LagLlamaWrapper(_BaseTSFM):
    CHECKPOINT_REPO = "time-series-foundation-models/Lag-Llama"
    CHECKPOINT_FILE = "lag-llama.ckpt"

    def __init__(
        self,
        checkpoint: str | None = None,
        mode: str = "zero_shot",
        device: str | None = None,
        quantile_levels=DEFAULT_QUANTILES,
        context_length: int = 64,
        num_samples: int = 100,
        seed: int = 42,
    ):
        super().__init__(
            mode=mode, quantile_levels=quantile_levels, context_length=context_length
        )
        self.checkpoint = checkpoint
        self.device = device
        self.num_samples = num_samples
        self.seed = seed
        self.name = "lagllama"
        self._predictors: dict[int, object] = {}

    @classmethod
    def available(cls) -> bool:
        try:
            from lag_llama.gluon.estimator import LagLlamaEstimator
        except Exception:
            return False
        return True

    def _checkpoint_path(self) -> str:
        if self.checkpoint and self.checkpoint != "lag-llama":
            return self.checkpoint
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=self.CHECKPOINT_REPO, filename=self.CHECKPOINT_FILE
        )

    def _build_predictor(self, horizon: int):
        import torch
        from lag_llama.gluon.estimator import LagLlamaEstimator

        path = self._checkpoint_path()
        device = _torch_device(self.device)
        with _trusted_torch_load():
            ckpt = torch.load(path, map_location=device, weights_only=False)
            args = ckpt["hyper_parameters"]["model_kwargs"]
            estimator = LagLlamaEstimator(
                ckpt_path=path,
                prediction_length=horizon,
                context_length=self.context_length,
                input_size=args["input_size"],
                n_layer=args["n_layer"],
                n_embd_per_head=args["n_embd_per_head"],
                n_head=args["n_head"],
                scaling=args["scaling"],
                time_feat=args["time_feat"],
                batch_size=64,
                num_parallel_samples=self.num_samples,
                device=device,
            )
            transformation = estimator.create_transformation()
            lightning_module = estimator.create_lightning_module()
        return estimator.create_predictor(transformation, lightning_module)

    def _call_seed(self, histories, horizon: int) -> int:
        digest = zlib.crc32(np.asarray([horizon, self.seed], dtype=np.int64).tobytes())
        for values in histories:
            digest = zlib.crc32(np.asarray(values, dtype=np.float32).tobytes(), digest)
        return digest & 2147483647

    def _raw_forecast(self, histories, horizon):
        import torch
        from gluonts.dataset.pandas import PandasDataset

        if horizon not in self._predictors:
            self._predictors[horizon] = self._build_predictor(horizon)
        predictor = self._predictors[horizon]
        frames = {
            str(i): pd.DataFrame(
                {"target": values},
                index=pd.period_range("2000-01-01", periods=len(values), freq="Q"),
            )
            for i, values in enumerate(histories)
        }
        numpy_state = np.random.get_state()
        with torch.random.fork_rng(devices=[]):
            seed = self._call_seed(histories, horizon)
            torch.manual_seed(seed)
            np.random.seed(seed)
            try:
                forecasts = list(
                    predictor.predict(
                        PandasDataset(frames, target="target"),
                        num_samples=self.num_samples,
                    )
                )
            finally:
                np.random.set_state(numpy_state)
        mean = np.full((len(histories), horizon), np.nan)
        quantiles = np.full(
            (len(histories), horizon, len(self.quantile_levels)), np.nan
        )
        for forecast in forecasts:
            i = int(forecast.item_id)
            samples = np.asarray(forecast.samples)[:, :horizon]
            mean[i] = samples.mean(axis=0)
            for k, level in enumerate(self.quantile_levels):
                quantiles[i, :, k] = np.quantile(samples, level, axis=0)
        return (mean, quantiles)


class TimesFMWrapper(_BaseTSFM):
    DECILE: ClassVar[dict[float, int]] = {0.1: 1, 0.5: 5, 0.9: 9}

    def __init__(
        self,
        repo: str = "google/timesfm-2.5-200m-pytorch",
        mode: str = "zero_shot",
        device: str | None = None,
        quantile_levels=DEFAULT_QUANTILES,
        context_length: int = 512,
        max_horizon: int = 16,
    ):
        super().__init__(
            mode=mode, quantile_levels=quantile_levels, context_length=context_length
        )
        self.repo = repo
        self.device = device
        self.max_horizon = max_horizon
        self.name = "timesfm"
        self._model = None
        self._xreg_model = None

    supports_covariates = True

    @classmethod
    def available(cls) -> bool:
        try:
            import timesfm

            return hasattr(timesfm, "TimesFM_2p5_200M_torch")
        except Exception:
            return False

    def _compiled(self, return_backcast: bool):
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.repo)
        model.compile(
            timesfm.ForecastConfig(
                max_context=self.context_length,
                max_horizon=self.max_horizon,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
                return_backcast=return_backcast,
            )
        )
        return model

    @property
    def model(self):
        if self._model is None:
            self._model = self._compiled(return_backcast=False)
        return self._model

    @property
    def xreg_model(self):
        if self._xreg_model is None:
            self._xreg_model = self._compiled(return_backcast=True)
        return self._xreg_model

    def _raw_forecast(self, histories, horizon):
        point, quantile = self.model.forecast(horizon=horizon, inputs=list(histories))
        point = np.asarray(point)[:, :horizon]
        deciles = np.asarray(quantile)[:, :horizon, :]
        quantiles = np.stack(
            [deciles[:, :, self.DECILE[level]] for level in self.quantile_levels],
            axis=-1,
        )
        return (point, quantiles)

    def forecast_with_covariates(
        self, history, past_covariates, future_covariates, horizon
    ):
        history = np.asarray(history, dtype=np.float32)
        covariates = {
            name: [
                np.concatenate(
                    [
                        past_covariates[name].to_numpy(dtype=np.float32),
                        future_covariates[name].to_numpy(dtype=np.float32),
                    ]
                )
            ]
            for name in future_covariates.columns
        }
        started = time.perf_counter()
        outputs, extra = self.xreg_model.forecast_with_covariates(
            inputs=[history],
            dynamic_numerical_covariates=covariates,
            xreg_mode="xreg + timesfm",
        )
        self.stats.record(time.perf_counter() - started)
        point = np.asarray(outputs[0], dtype=float)
        mean = float(point[horizon - 1])
        grid = np.asarray(extra[0], dtype=float)
        if (
            grid.ndim == 2
            and grid.shape[-1] == 10
            and np.isclose(grid[horizon - 1, 5], mean)
        ):
            row = grid[horizon - 1]
            return Forecast(
                mean=mean, q10=float(row[1]), q50=float(row[5]), q90=float(row[9])
            )
        return Forecast(mean=mean)


class Chronos2Wrapper(_BaseTSFM):
    supports_covariates = True

    def __init__(
        self,
        repo: str = "amazon/chronos-2",
        mode: str = "zero_shot",
        device: str | None = None,
        quantile_levels=DEFAULT_QUANTILES,
        context_length: int = 512,
    ):
        super().__init__(
            mode=mode, quantile_levels=quantile_levels, context_length=context_length
        )
        self.repo = repo
        self.device = device
        self.name = "chronos2"
        self._pipeline = None

    @classmethod
    def available(cls) -> bool:
        try:
            from chronos import Chronos2Pipeline
        except Exception:
            return False
        return True

    @property
    def pipeline(self):
        if self._pipeline is None:
            from chronos import Chronos2Pipeline

            self._pipeline = Chronos2Pipeline.from_pretrained(
                self.repo, device_map=str(_torch_device(self.device))
            )
        return self._pipeline

    def _raw_forecast(self, histories, horizon):
        quantiles, mean = self.pipeline.predict_quantiles(
            [np.asarray(h, dtype=np.float32) for h in histories],
            prediction_length=horizon,
            quantile_levels=list(self.quantile_levels),
        )
        return (
            np.stack([np.asarray(m)[0] for m in mean]),
            np.stack([np.asarray(q)[0] for q in quantiles]),
        )

    def forecast_with_covariates(
        self, history, past_covariates, future_covariates, horizon
    ):
        inputs = [
            {
                "target": np.asarray(history, dtype=np.float32),
                "past_covariates": {
                    name: past_covariates[name].to_numpy(dtype=np.float32)
                    for name in past_covariates.columns
                },
                "future_covariates": {
                    name: future_covariates[name].to_numpy(dtype=np.float32)
                    for name in future_covariates.columns
                },
            }
        ]
        started = time.perf_counter()
        quantiles, mean = self.pipeline.predict_quantiles(
            inputs,
            prediction_length=horizon,
            quantile_levels=list(self.quantile_levels),
        )
        self.stats.record(time.perf_counter() - started)
        q = np.asarray(quantiles[0])[0, horizon - 1]
        levels = {level: k for k, level in enumerate(self.quantile_levels)}
        return Forecast(
            mean=float(np.asarray(mean[0])[0, horizon - 1]),
            q10=float(q[levels[0.1]]) if 0.1 in levels else None,
            q50=float(q[levels[0.5]]) if 0.5 in levels else None,
            q90=float(q[levels[0.9]]) if 0.9 in levels else None,
        )


TSFM_REGISTRY = {
    "chronos": ChronosWrapper,
    "chronos2": Chronos2Wrapper,
    "lagllama": LagLlamaWrapper,
    "timesfm": TimesFMWrapper,
}
