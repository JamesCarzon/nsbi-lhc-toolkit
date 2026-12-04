"""Implicit quantile network (IQN) for quantile regression of a test statistic on the parameters.

One network f(theta, tau) gives every quantile level tau in (0, 1) at once (Dabney et al. 2018):

* trunk psi(theta): MLP, ``depth`` layers of ``width``;
* tau embedding phi(tau) = ReLU(Linear([cos(pi i tau)]_{i < embed_dim})) -> width;
* head: MLP on psi(theta) * phi(tau) -> ``n_outputs`` (one statistic, or several sharing the trunk).

``monotone=True`` replaces the embedding and head by a non-crossing head, non-decreasing in tau by
construction: f = b(theta) + sum_k softplus(w_k(theta)) sigmoid((tau - c_k) / s), with fixed knots c_k
spread over (0, 1) and s their spacing.

Training (``IQNRegressor.fit``): theta and y standardized, n_tau levels tau ~ U(0, 1) drawn per row and
batch, pinball or quantile-Huber loss, AdamW. With validation data it early-stops on the mean pinball
loss at ``eval_alphas`` (the levels whose critical values are wanted) and records the best training
length in epochs (``best_epochs_``), so a refit on train + validation can reuse it (``epochs``).
Non-finite targets are masked out of the loss (per output, for a multi-output fit).
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim, width, depth, dropout):
    layers = []
    for i in range(depth):
        layers += [nn.Linear(in_dim if i == 0 else width, width), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class IQN(nn.Module):
    def __init__(self, in_dim, n_outputs=1, depth=3, width=128, embed_dim=64, dropout=0.0, monotone=False,
                 n_knots=32):
        super().__init__()
        self.n_outputs, self.monotone, self.n_knots = n_outputs, monotone, n_knots
        self.trunk = _mlp(in_dim, width, depth, dropout)
        if monotone:
            self.base = nn.Linear(width, n_outputs)
            self.increments = nn.Linear(width, n_outputs * n_knots)
            self.register_buffer("knots", (torch.arange(n_knots) + 0.5) / n_knots)
            # Start near a standard normal's quantile function (standardized y): total increment ~4 over
            # tau in (0, 1), centred at 0 -- softplus(0) per knot would start ~0.7 * n_knots wide.
            nn.init.constant_(self.increments.bias, math.log(math.expm1(4.0 / n_knots)))
            nn.init.constant_(self.base.bias, -2.0)
            with torch.no_grad():
                self.increments.weight.mul_(0.1)
        else:
            self.register_buffer("freqs", math.pi * torch.arange(embed_dim, dtype=torch.float32))
            self.embed = nn.Sequential(nn.Linear(embed_dim, width), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, n_outputs))

    def forward(self, x, tau):
        """x: (B, in_dim), tau: (B, T) -> quantiles (B, T, n_outputs)."""
        psi = self.trunk(x)
        if self.monotone:
            basis = torch.sigmoid((tau[..., None] - self.knots) * self.n_knots)            # (B, T, K)
            w = F.softplus(self.increments(psi)).view(-1, self.n_outputs, self.n_knots)    # (B, O, K)
            return self.base(psi)[:, None, :] + torch.einsum("btk,bok->bto", basis, w)
        phi = self.embed(torch.cos(tau[..., None] * self.freqs))                           # (B, T, W)
        return self.head(psi[:, None, :] * phi)


def quantile_loss(y, q, tau, mask, kind="pinball", kappa=1.0):
    """Mean pinball (or quantile-Huber) loss over the finite targets. y, mask: (B, O); q: (B, T, O);
    tau: (B, T)."""
    u = y[:, None, :] - q
    tau = tau[..., None]
    if kind == "pinball":
        loss = torch.maximum(tau * u, (tau - 1) * u)
    elif kind == "huber":
        abs_u = u.abs()
        huber = torch.where(abs_u <= kappa, 0.5 * u ** 2, kappa * (abs_u - 0.5 * kappa))
        loss = (tau - (u.detach() < 0).float()).abs() * huber / kappa
    else:
        raise ValueError(f"loss must be 'pinball' or 'huber', got {kind!r}")
    m = mask[:, None, :].expand_as(loss)
    return (loss * m).sum() / m.sum().clamp(min=1)


def resolve_device(device):
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class IQNRegressor:
    """sklearn-like IQN fit / predict. ``epochs``: training length without validation data (fractional
    epochs allowed; at least ``min_steps`` gradient steps either way). With validation data: up to
    ``max_epochs``, early-stopped after ``patience`` evaluation rounds without improvement; a round is
    one epoch or ``eval_steps`` steps, whichever is longer."""

    def __init__(self, depth=3, width=128, embed_dim=64, dropout=0.0, lr=1e-3, weight_decay=1e-5, batch_size=1024,
                 n_tau=16, loss="pinball", huber_kappa=1.0, epochs=None, max_epochs=200, patience=20, min_steps=2000,
                 eval_steps=200, monotone=False, n_knots=32, eval_alphas=(0.6827, 0.9545), device="auto", seed=0):
        self.depth, self.width, self.embed_dim, self.dropout = int(depth), int(width), int(embed_dim), float(dropout)
        self.lr, self.weight_decay, self.batch_size, self.n_tau = float(lr), float(weight_decay), int(batch_size), int(n_tau)
        self.loss, self.huber_kappa = loss, float(huber_kappa)
        self.epochs, self.max_epochs, self.patience = epochs, max_epochs, int(patience)
        self.min_steps, self.eval_steps = int(min_steps), int(eval_steps)
        self.monotone, self.n_knots = bool(monotone), int(n_knots)
        self.eval_alphas = [float(a) for a in eval_alphas]
        self.device, self.seed = resolve_device(device), int(seed)

    # --- data ----------------------------------------------------------------------------------------
    def _tensors(self, X, y=None):
        X = torch.as_tensor((np.asarray(X, dtype=float) - self.x_mean_) / self.x_std_, dtype=torch.float32,
                            device=self.device)
        if y is None:
            return X
        y = np.asarray(y, dtype=float).reshape(len(X), -1)
        mask = np.isfinite(y)
        y = np.where(mask, (y - self.y_mean_) / self.y_std_, 0.0)
        return (X, torch.as_tensor(y, dtype=torch.float32, device=self.device),
                torch.as_tensor(mask, dtype=torch.float32, device=self.device))

    def _set_scaling(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(len(X), -1)
        self.x_mean_, self.x_std_ = X.mean(0), X.std(0) + 1e-12
        y = np.where(np.isfinite(y), y, np.nan)
        self.y_mean_, self.y_std_ = np.nanmean(y, 0), np.nanstd(y, 0) + 1e-12

    # --- training ------------------------------------------------------------------------------------
    def _val_loss(self, Xv, yv, mv):
        self.model_.eval()
        with torch.no_grad():
            tau = torch.tensor(self.eval_alphas, device=self.device).expand(len(Xv), -1)
            losses = [quantile_loss(yv[s], self.model_(Xv[s], tau[s]), tau[s], mv[s], "pinball").item() * len(Xv[s])
                      for s in (slice(i, i + 65536) for i in range(0, len(Xv), 65536))]
        self.model_.train()
        return sum(losses) / len(Xv)

    def fit(self, X, y, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        self.multi_output_ = np.ndim(y) > 1
        y2 = np.asarray(y, dtype=float).reshape(len(X), -1)
        keep = np.isfinite(y2).any(1) & np.isfinite(np.asarray(X, dtype=float)).all(1)
        X, y2 = np.asarray(X, dtype=float)[keep], y2[keep]
        self._set_scaling(X, y2)
        Xt, yt, mt = self._tensors(X, y2)
        n = len(Xt)
        self.model_ = IQN(Xt.shape[1], yt.shape[1], self.depth, self.width, self.embed_dim, self.dropout,
                          self.monotone, self.n_knots).to(self.device)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        bs = min(self.batch_size, n)
        steps_per_epoch = math.ceil(n / bs)
        validate = X_val is not None
        if validate:
            Xv, yv, mv = self._tensors(X_val, np.asarray(y_val, dtype=float).reshape(len(X_val), -1))
            ok = mv.any(1)
            Xv, yv, mv = Xv[ok], yv[ok], mv[ok]
            total_steps = max(self.min_steps, int(self.max_epochs * steps_per_epoch))
            round_steps = max(steps_per_epoch, self.eval_steps)
        else:
            total_steps = max(self.min_steps, int(round(float(self.epochs) * steps_per_epoch)))
            round_steps = total_steps
        best, best_step, best_state, stale = np.inf, 0, None, 0
        step, perm, pos, running = 0, None, n, []
        t0 = time.time()
        self.model_.train()
        while step < total_steps:
            if pos >= n:
                perm, pos = torch.randperm(n, generator=gen, device=self.device), 0
            idx = perm[pos:pos + bs]
            pos += bs
            tau = torch.rand(len(idx), self.n_tau, generator=gen, device=self.device)
            loss = quantile_loss(yt[idx], self.model_(Xt[idx], tau), tau, mt[idx], self.loss, self.huber_kappa)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 50 == 0 or step == total_steps:
                running.append(loss.item())
            if validate and step % round_steps == 0:
                v = self._val_loss(Xv, yv, mv)
                if v < best:
                    best, best_step, stale = v, step, 0
                    best_state = {k: t.detach().clone() for k, t in self.model_.state_dict().items()}
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
        if validate:
            if best_state is None:  # fewer steps than one round
                best, best_step = self._val_loss(Xv, yv, mv), step
            else:
                self.model_.load_state_dict(best_state)
            self.best_val_loss_ = best
        else:
            best_step = step
        self.n_steps_, self.best_steps_ = step, best_step
        self.best_epochs_ = best_step / steps_per_epoch
        self.train_loss_ = float(np.mean(running[-10:]))
        self.fit_seconds_ = time.time() - t0
        self.model_.eval()
        return self

    # --- prediction ----------------------------------------------------------------------------------
    def predict(self, X, tau):
        """Quantiles at levels ``tau`` -> (len(X), len(tau)), or (len(X), len(tau), n_outputs) for a
        multi-output fit."""
        Xt = self._tensors(X)
        tau = torch.as_tensor(np.atleast_1d(tau), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q = torch.cat([self.model_(Xt[i:i + 65536], tau.expand(len(Xt[i:i + 65536]), -1))
                           for i in range(0, len(Xt), 65536)]).cpu().numpy()
        q = q * self.y_std_ + self.y_mean_
        return q if self.multi_output_ else q[..., 0]


class IQNFixedLevels:
    """``train_qr_algorithm(algorithm="iqn")`` adapter: an IQNRegressor whose ``predict(X)`` returns the
    fitted level(s) ``alpha``, shaped like CatBoost's Quantile / MultiQuantile predictions."""

    def __init__(self, alpha, **kwargs):
        self.alpha = alpha
        alphas = [alpha] if isinstance(alpha, float) else list(alpha)
        kwargs.setdefault("eval_alphas", alphas)
        kwargs.setdefault("epochs", 50)
        self.regressor = IQNRegressor(**kwargs)

    def fit(self, X, y):
        self.regressor.fit(X, y)
        return self

    def predict(self, X):
        q = self.regressor.predict(X, self.alpha)
        return q[:, 0] if isinstance(self.alpha, float) else q
