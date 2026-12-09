from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from src.models.econ_baselines import Forecast

logger = logging.getLogger(__name__)


def backward_impute(X: pd.DataFrame, method: str = "locf") -> pd.DataFrame:
    if method not in {"locf", "expanding_mean"}:
        raise ValueError(f"Unknown imputation method: {method!r}")
    X = X.sort_index()
    if method == "locf":
        filled = X.ffill()
    else:
        expanding = X.expanding().mean().shift(1)
        filled = X.where(X.notna(), expanding)
    return filled.fillna(0.0)


def align_design(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    index = X.index.intersection(y.dropna().index)
    X_aligned = X.loc[index]
    keep = X_aligned.notna().all(axis=1)
    return (X_aligned.loc[keep], y.loc[index][keep])


class _SklearnNowcaster:
    name = "sklearn"

    def __init__(self, min_obs: int = 20, seed: int = 42, **params):
        self.min_obs = min_obs
        self.seed = seed
        self.params = params
        self._model = None
        self._columns: pd.Index | None = None

    def _make_model(self):
        raise NotImplementedError

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        df, y_train = align_design(X, y)
        if len(df) < self.min_obs or df.empty:
            self._model = None
            return
        self._columns = df.columns
        self._model = self._make_model()
        self._model.fit(df.to_numpy(dtype=float), y_train.to_numpy(dtype=float))

    def predict(self, X: pd.DataFrame) -> Forecast:
        if self._model is None or X.empty or self._columns is None:
            return Forecast(mean=float("nan"))
        row = X.reindex(columns=self._columns).iloc[[-1]].to_numpy(dtype=float)
        if not np.isfinite(row).all():
            return Forecast(mean=float("nan"))
        return Forecast(mean=float(self._model.predict(row)[0]))


class RFNowcaster(_SklearnNowcaster):
    name = "random_forest"

    def _make_model(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=self.params.get("n_estimators", 500),
            max_depth=self.params.get("max_depth", None),
            min_samples_leaf=self.params.get("min_samples_leaf", 1),
            max_features=self.params.get("max_features", 1.0),
            random_state=self.seed,
            n_jobs=self.params.get("n_jobs", 1),
        )


class XGBNowcaster(_SklearnNowcaster):
    name = "xgboost"

    def _make_model(self):
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=self.params.get("n_estimators", 800),
            max_depth=self.params.get("max_depth", 4),
            learning_rate=self.params.get("learning_rate", 0.05),
            subsample=self.params.get("subsample", 0.8),
            colsample_bytree=self.params.get("colsample_bytree", 0.8),
            reg_lambda=self.params.get("reg_lambda", 1.0),
            random_state=self.seed,
            n_jobs=self.params.get("n_jobs", 1),
            verbosity=0,
        )


class LSTMNowcaster:
    name = "lstm"

    def __init__(
        self,
        window: int = 8,
        hidden: int = 64,
        layers: int = 1,
        epochs: int = 100,
        patience: int = 10,
        batch: int = 16,
        lr: float = 0.001,
        val_fraction: float = 0.2,
        min_obs: int = 24,
        seed: int = 42,
        **_ignored,
    ):
        self.window = window
        self.hidden = hidden
        self.layers = layers
        self.epochs = epochs
        self.patience = patience
        self.batch = batch
        self.lr = lr
        self.val_fraction = val_fraction
        self.min_obs = min_obs
        self.seed = seed
        self._model = None
        self._mu: np.ndarray | None = None
        self._sigma: np.ndarray | None = None
        self._y_mu: float = 0.0
        self._y_sigma: float = 1.0
        self._columns: pd.Index | None = None

    @staticmethod
    def _windows(arr: np.ndarray, window: int) -> np.ndarray:
        return np.stack(
            [arr[i - window + 1 : i + 1] for i in range(window - 1, len(arr))]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        import torch
        from torch import nn

        df, y_train = align_design(X, y)
        if len(df) < max(self.min_obs, self.window + 4):
            self._model = None
            return
        self._columns = df.columns
        values = df.to_numpy(dtype=float)
        targets = y_train.to_numpy(dtype=float)
        seqs = self._windows(values, self.window)
        seq_targets = targets[self.window - 1 :]
        n_val = max(1, round(len(seqs) * self.val_fraction))
        n_train = len(seqs) - n_val
        if n_train < 4:
            self._model = None
            return
        flat_train = seqs[:n_train].reshape(-1, seqs.shape[2])
        self._mu = flat_train.mean(axis=0)
        self._sigma = flat_train.std(axis=0)
        self._sigma[self._sigma < 1e-08] = 1.0
        seqs_scaled = (seqs - self._mu) / self._sigma
        train_targets = seq_targets[:n_train]
        self._y_mu = float(train_targets.mean())
        self._y_sigma = float(train_targets.std())
        if self._y_sigma < 1e-08:
            self._y_sigma = 1.0
        seq_targets_scaled = (seq_targets - self._y_mu) / self._y_sigma
        torch.manual_seed(self.seed)
        lstm = nn.LSTM(
            input_size=seqs.shape[2],
            hidden_size=self.hidden,
            num_layers=self.layers,
            batch_first=True,
        )
        head = nn.Linear(self.hidden, 1)

        class _Net(nn.Module):

            def __init__(self):
                super().__init__()
                self.lstm = lstm
                self.head = head

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :]).squeeze(-1)

        model = _Net()
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        xb_all = torch.tensor(seqs_scaled, dtype=torch.float32)
        yb_all = torch.tensor(seq_targets_scaled, dtype=torch.float32)
        x_tr, y_tr = (xb_all[:n_train], yb_all[:n_train])
        x_va, y_va = (xb_all[n_train:], yb_all[n_train:])
        best_loss, best_state, bad_epochs = (float("inf"), None, 0)
        for _ in range(self.epochs):
            model.train()
            perm = torch.randperm(len(x_tr))
            for start in range(0, len(x_tr), self.batch):
                idx = perm[start : start + self.batch]
                opt.zero_grad()
                loss = loss_fn(model(x_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(model(x_va), y_va))
            if val_loss < best_loss - 1e-06:
                best_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self._model = model

    def predict(self, X: pd.DataFrame) -> Forecast:
        if self._model is None or self._columns is None or len(X) < self.window:
            return Forecast(mean=float("nan"))
        import torch

        values = X.reindex(columns=self._columns).to_numpy(dtype=float)
        window = values[-self.window :]
        if not np.isfinite(window).all():
            return Forecast(mean=float("nan"))
        scaled = (window - self._mu) / self._sigma
        with torch.no_grad():
            pred = self._model(torch.tensor(scaled[None, ...], dtype=torch.float32))
        return Forecast(mean=float(pred.item()) * self._y_sigma + self._y_mu)


ML_MODEL_REGISTRY = {
    "random_forest": RFNowcaster,
    "xgboost": XGBNowcaster,
    "lstm": LSTMNowcaster,
}
