"""Load non-MLP staged emulators as bolt `Function`s, without touching `bolt`.

`bolt-data`'s `bolt_data/ablation/export_emulator.py` stages a fitted
model-family emulator (kernel ridge, botorch GP, gradient boosting, ridge, or a
parametric scaling / mixing law) in the hub directory layout, with `config.json`
carrying a `kind` and a `model_file` instead of `model.safetensors`. The problem
classes in bolt always construct `MLPFunction(input_dim, model_path, ...)`;
rebinding that name to `make_function` below returns the real `MLPFunction` for
an MLP checkpoint and one of the wrappers here otherwise.

Every wrapper takes the same encoded input the MLP takes (bolt's `X_enc`: the
one-hot block exact 0/1, the token column = 1.0 for HPO; the raw 6 proportions
for DM) and returns predictions in the *standardized* y the staged
`model_standardize.csv` describes, so the problem class's `unstandardize_y` call
applies unchanged. The one encoding difference from the MLP is the one-hot
smoothing the ablation's featurizer applies (`one_hot * (1 - eps) + eps / num`);
it is recorded in `config.json` and applied here.

Only `make_function` is public. The GP needs botorch/gpytorch, and the sklearn
pickles need a compatible sklearn (with a `_loss` module alias for
HistGradientBoosting pickles across sklearn 1.8/1.9).
"""

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from bolt.functions.base import Function
from bolt.functions.mlp import MLPFunction


def _read_config(model_path):
    with open(Path(model_path).parent / "config.json") as f:
        return json.load(f)


class _StagedFunction(Function):
    """Shared input handling: one-hot smoothing + numpy round-trip."""

    def __init__(self, model_path, cfg):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg["input_dim"]
        self.output_dim = cfg["output_dim"]
        self.model_path = str(model_path)

    def _encode(self, X: torch.Tensor) -> np.ndarray:
        Xn = X.detach().to(dtype=torch.float64, device="cpu").clone()
        for blk in self.cfg.get("onehot_blocks", []):
            s, n, eps = blk["start"], blk["num"], blk["eps"]
            Xn[:, s:s + n] = Xn[:, s:s + n] * (1 - eps) + eps / n
        return Xn.numpy()

    def _finish(self, pred: np.ndarray, X: torch.Tensor) -> torch.Tensor:
        pred = np.asarray(pred, dtype=np.float64).reshape(len(X), -1)
        return torch.as_tensor(pred, dtype=X.dtype, device=X.device)


class SklearnFunction(_StagedFunction):
    """Ridge / kernel ridge / tree estimators pickled by export_emulator.py."""

    def __init__(self, model_path, cfg):
        super().__init__(model_path, cfg)
        self.est = _load_sklearn_pickle(model_path)

    def _evaluate_true(self, X):
        return self._finish(self.est.predict(self._encode(X)), X)


def _load_sklearn_pickle(path):
    import sys
    if "_loss" not in sys.modules:
        try:
            import sklearn._loss._loss as _cy_loss
            sys.modules["_loss"] = _cy_loss  # name used inside sklearn-1.8 HGB pickles
        except ImportError:
            pass
    with open(path, "rb") as f:
        return pickle.load(f)


class BotorchGPFunction(_StagedFunction):
    """One exact botorch SingleTaskGP per output, rebuilt from saved state + train data.

    Mirrors bolt_data/common/botorch_gp.py's construction so load_state_dict
    matches. The GPs are moved to the device of the first query (a benchmark run
    on cuda keeps the 8k x 8k kernel on the GPU; on CPU it still works, slower).
    """

    def __init__(self, model_path, cfg):
        super().__init__(model_path, cfg)
        self._payload = torch.load(model_path, map_location="cpu", weights_only=False)["outputs"]
        self._gps = None
        self._device = None

    @staticmethod
    def _build(entry, device):
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.input import Normalize
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
        from gpytorch.likelihoods import GaussianLikelihood

        train_x = entry["train_X"].to(device)
        train_y = entry["train_Y"].to(device)
        d = train_x.shape[-1]
        parts = entry["kernel_kind"].split("-")
        base, mods = parts[0], set(parts[1:])
        ard = None if "iso" in mods else d
        if base == "rbf":
            k = RBFKernel(ard_num_dims=ard)
        elif base in ("matern1.5", "matern2.5"):
            k = MaternKernel(nu=1.5 if base == "matern1.5" else 2.5, ard_num_dims=ard)
        else:
            raise ValueError(f"unknown kernel_kind {entry['kernel_kind']!r}")
        gp = SingleTaskGP(
            train_x, train_y,
            covar_module=ScaleKernel(k),
            likelihood=GaussianLikelihood(),
            input_transform=Normalize(d=d, bounds=entry["bounds"].to(device)),
            outcome_transform=Standardize(m=1),
        ).to(device)
        gp.load_state_dict({k_: v.to(device) for k_, v in entry["state_dict"].items()})
        gp.eval()
        return gp

    def _ensure(self, device):
        if self._gps is None or self._device != device:
            self._gps = [self._build(e, device) for e in self._payload]
            self._device = device

    def _evaluate_true(self, X):
        device = X.device
        self._ensure(device)
        Xn = torch.as_tensor(self._encode(X), dtype=torch.float64, device=device)
        cols = []
        with torch.no_grad():
            for gp in self._gps:
                cols.append(gp.posterior(Xn).mean.squeeze(-1))
        return torch.stack(cols, dim=1).to(dtype=X.dtype)


def _poly(F, degree, include_bias):
    from sklearn.preprocessing import PolynomialFeatures

    return PolynomialFeatures(degree=degree, include_bias=include_bias).fit_transform(F)


class ScalingLawFunction(_StagedFunction):
    """acc(x, D) = E(x) - exp(b(x)) * D^(-exp(l(x))), coefficients polynomial in x.

    `theta` = [a (k), b (k), l (ka)] over PolynomialFeatures(deg_ab | deg_alpha,
    include_bias=True) of the one-hot features without the token column; D is the
    token column rescaled to millions of tokens. Fit on raw accuracy, so the
    staged standardization is the identity.
    """

    def __init__(self, model_path, cfg):
        super().__init__(model_path, cfg)
        with open(model_path, "rb") as f:
            self.params = pickle.load(f)
        self.token_col = cfg["token_col"]
        self.lo, self.hi = cfg["token_range"]

    def _predict_one(self, p, F, D):
        th, deg_ab, deg_alpha = p["theta"], p["deg_ab"], p["deg_alpha"]
        Phi = _poly(F, deg_ab, True)
        Phi_al = _poly(F, deg_alpha, True) if deg_alpha > 0 else np.ones((len(F), 1))
        k = Phi.shape[1]
        a, b, l = th[:k], th[k:2 * k], th[2 * k:]
        alpha = np.exp(Phi_al @ l)
        return Phi @ a - np.exp(Phi @ b) * D ** (-alpha)

    def _evaluate_true(self, X):
        Xn = self._encode(X)
        F = np.delete(Xn, self.token_col, axis=1)
        D = (self.lo + Xn[:, self.token_col] * (self.hi - self.lo)) / 1e6
        cols = [self._predict_one(p, F, D) for p in self.params]
        return self._finish(np.stack(cols, axis=1), X)


class MixingLawFunction(_StagedFunction):
    """y(r) = c + k * exp(t . poly(r)) per objective (Ye et al. data mixing law)."""

    def __init__(self, model_path, cfg):
        super().__init__(model_path, cfg)
        with open(model_path, "rb") as f:
            self.params = pickle.load(f)

    def _predict_one(self, p, F):
        th = p["theta"]
        Phi = _poly(F, p["degree"], False)
        return th[0] + th[1] * np.exp(Phi @ th[2:])

    def _evaluate_true(self, X):
        F = self._encode(X)
        cols = [self._predict_one(p, F) for p in self.params]
        return self._finish(np.stack(cols, axis=1), X)


_BY_KIND = {
    "sklearn": SklearnFunction,
    "botorch_gp": BotorchGPFunction,
    "scaling_law": ScalingLawFunction,
    "mixing_law": MixingLawFunction,
}


def make_function(input_dim, model_path, categorical_inds=(), categorical_sizes=(),
                  hidden_dim=256, output_dim=1, n_layers=2):
    """Drop-in for `MLPFunction(...)` as bolt's problem classes call it.

    An MLP checkpoint (``*.safetensors`` / ``*.pt``) goes to the real MLPFunction
    unchanged. Anything else is a staged non-MLP emulator: its directory's
    config.json names the kind.
    """
    suffix = Path(model_path).suffix
    if suffix in (".safetensors", ".pt") and not Path(model_path).name == "gp.pt":
        return MLPFunction(input_dim, model_path, categorical_inds=list(categorical_inds),
                           categorical_sizes=list(categorical_sizes), hidden_dim=hidden_dim,
                           output_dim=output_dim, n_layers=n_layers)
    cfg = _read_config(model_path)
    kind = cfg.get("kind", "mlp")
    if kind == "mlp":
        return MLPFunction(input_dim, model_path, categorical_inds=list(categorical_inds),
                           categorical_sizes=list(categorical_sizes), hidden_dim=hidden_dim,
                           output_dim=output_dim, n_layers=n_layers)
    if kind not in _BY_KIND:
        raise ValueError(f"{model_path}: unknown staged emulator kind {kind!r}")
    if cfg["input_dim"] != input_dim or cfg["output_dim"] != output_dim:
        raise ValueError(f"{model_path}: config dims {cfg['input_dim']}->{cfg['output_dim']} "
                         f"do not match the problem's {input_dim}->{output_dim}")
    return _BY_KIND[kind](model_path, cfg)
