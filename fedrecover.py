"""FedRecover (Cao et al., IEEE S&P 2023), with a multi-epoch FedAvg mode.

Multi-epoch updates use the mean local displacement per epoch divided by eta
as a gradient proxy. The aggregation rule A is the repository's equal mean.
"""
import copy
import math
import os
import pickle
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from backdoor import backdoor_eval_kwargs, evaluate_backdoor
from model import model_init
from path_utils import resolve_output_path


class FedRecover:
    def __init__(self, model_path: str, history_path: str, config: dict,
                 history_dir: str = "./fl_history", save_dir: str = "./unlearned_models",
                 device: Optional[torch.device] = None):
        # model_path points to the final poisoned model, never the initial state.
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.global_model = model_init(config).to(self.device)
        self.param_names = tuple(k for k, p in self.global_model.named_parameters() if p.requires_grad)
        with open(history_path, "rb") as f:
            data = pickle.load(f)
        self.initial = data.get("initial_global_weights")
        self.protocol = data.get("training_protocol")
        protocol = self.protocol or {}
        self.single_step = protocol.get("local_steps") == 1
        self.train_epochs = (1 if self.single_step else
                             int(protocol.get("local_epochs", config.get("epochs", 1))))
        self.client_updates_history = data["client_updates_history"]
        self.aggregation_history = data["aggregation_history"]
        self.total_rounds = data["current_round"]
        self.client_ids = sorted({cid for clients in self.client_updates_history.values()
                                  for cid in clients})

    def _vector(self, state):
        # Never use dict order: stored weights and state_dict interleave BN differently.
        return torch.cat([torch.as_tensor(state[k], device=self.device).detach().reshape(-1)
                          for k in self.param_names])

    def _before(self, t):
        return self.initial if t == 0 else self.aggregation_history[t - 1]

    def _original_gradient(self, t, cid, before, eta):
        local = self.client_updates_history[t][cid]["weights"]
        return (before - self._vector(local)) / (eta * self.train_epochs)

    @staticmethod
    def lbfgs(buffer: List[Tuple[torch.Tensor, torch.Tensor]], v: torch.Tensor):
        """Algorithm 2. Compute Bv, not B^{-1}v, using only a 2s by 2s solve."""
        if not buffer:
            raise ValueError("L-BFGS requires warm-up observations")
        # Store the paper's columns as rows. D already contains the diagonal,
        # so L is strictly lower triangular, as in DeltaGrad (reference [34]).
        S, Y = (torch.stack(rows) for rows in zip(*buffer))
        A = (S @ Y.T).double()
        gram = (S @ S.T).double()
        L = A.tril(diagonal=-1)
        D = A.diag().diag()
        # Algorithm 2 lists b_1,...,b_s and uses b_{s-1} in line 4.
        # For the one-pair case only b_1 exists.
        j = -2 if len(buffer) > 1 else -1
        sigma = A[j, j] / gram[j, j]
        if not torch.isfinite(sigma):
            raise FloatingPointError("Degenerate L-BFGS scaling")
        matrix = torch.cat([torch.cat([-D, L.T], 1),
                            torch.cat([L, sigma * gram], 1)])
        rhs = torch.cat([(Y @ v).double(), sigma * (S @ v).double()])
        p = torch.linalg.solve(matrix, rhs).to(v.dtype)
        a, b = p.chunk(2)
        return sigma * v - (a @ Y + sigma * (b @ S))

    def _threshold(self, clients, rounds, eta, alpha):
        """Section IV-C: at most alpha of absolute coordinates exceed tau_t.

        Retain the largest floor(alpha*N)+1 values per round, streaming clients.
        """
        if not 0 <= alpha < 1:
            raise ValueError("fedrecover_tolerance must be in [0, 1)")
        tau = 0.0
        for t in rounds:
            before = self._vector(self._before(t))
            k = math.floor(alpha * len(clients) * before.numel()) + 1
            largest = before.new_empty(0)
            for cid in clients:
                values = self._original_gradient(t, cid, before, eta).abs_()
                top = values.topk(min(k, values.numel()), sorted=False).values
                candidates = torch.cat((largest, top))
                largest = candidates.topk(min(k, candidates.numel()), sorted=False).values
            if not torch.isfinite(largest).all():
                raise ValueError(f"Non-finite historical update in round {t}")
            tau = max(tau, largest.min().item())
        return tau

    def _exact_gradient(self, model, loader):
        """Algorithm 3, lines 1–5. No client mutates the broadcast model."""
        local = copy.deepcopy(model).train()
        try:
            data, target = next(iter(loader))
        except StopIteration as exc:
            raise ValueError("Cannot compute a gradient from an empty loader") from exc
        loss = nn.functional.cross_entropy(local(data.to(self.device)), target.to(self.device))
        params = dict(local.named_parameters())
        grads = torch.autograd.grad(loss, [params[k] for k in self.param_names])
        return torch.cat([g.reshape(-1) for g in grads]), dict(local.named_buffers())

    def _local_update(self, model, loader, eta, epochs):
        """Train an independent copy for complete passes with fresh SGD state."""
        local = copy.deepcopy(model).train()
        optimizer = torch.optim.SGD(local.parameters(), lr=eta,
                                    momentum=self.config.get("momentum", 0.9))
        steps = 0
        for _ in range(epochs):
            start = steps
            for data, target in loader:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(local(data.to(self.device)), target.to(self.device))
                loss.backward()
                optimizer.step()
                steps += 1
            if steps == start:
                raise ValueError("An empty loader cannot provide a full local epoch")
        delta = self._vector(model.state_dict()) - self._vector(local.state_dict())
        return delta / (eta * epochs), dict(local.named_buffers()), steps

    @torch.no_grad()
    def _apply_mean(self, model, gradient_sum, buffer_sums, count, eta):
        """Algorithm 3 line 6 / Algorithm 1 line 20. Apply eta exactly once."""
        offset = 0
        for name, p in model.named_parameters():
            if name in self.param_names:
                p.add_(gradient_sum[offset:offset + p.numel()].view_as(p), alpha=-eta / count)
                offset += p.numel()
        # BN moments and counters are not gradients. Refresh on fully exact rounds.
        for name, buf in model.named_buffers():
            if name in buffer_sums:
                mean = buffer_sums[name] / count
                buf.copy_(mean if buf.is_floating_point() else mean.round())

    def _round(self, model, t, clients, loaders, eta, tau, exact_round, W, G, epochs):
        before = self._vector(self._before(t))
        delta_w = self._vector(model.state_dict()) - before
        total = torch.zeros_like(before)
        buffer_sums = {}
        exact, abnormal, singular = [], [], []
        steps = {}
        for cid in clients:
            original = self._original_gradient(t, cid, before, eta)
            gradient = None
            if not exact_round:
                try:
                    hv = self.lbfgs(list(zip(W, G[cid])), delta_w)
                    estimate = original + hv
                    norm = estimate.abs().amax().item()
                    if not math.isfinite(norm):
                        singular.append(cid)
                    elif norm > tau:
                        abnormal.append(cid)
                    else:
                        gradient = estimate
                except (torch.linalg.LinAlgError, FloatingPointError):
                    # A singular compact system has no defined estimate.
                    singular.append(cid)
            if gradient is None:
                if self.single_step:
                    gradient, buffers = self._exact_gradient(model, loaders[cid])
                    steps[cid] = 1
                else:
                    gradient, buffers, steps[cid] = self._local_update(model, loaders[cid], eta, epochs)
                exact.append(cid)
                # IV-C: refresh each client's G on every exact response, even
                # when only that client was asked to fix an abnormal estimate.
                G[cid].append(gradient - original)
                for k, b in buffers.items():
                    if k not in buffer_sums:
                        buffer_sums[k] = torch.zeros_like(b)
                    buffer_sums[k].add_(b)
            total.add_(gradient)

        if not torch.isfinite(total).all():
            raise FloatingPointError(f"Non-finite aggregated gradient at round {t}")
        if len(exact) == len(clients):
            W.append(delta_w)
        else:
            buffer_sums.clear()
        # Undo the per-epoch normalization. Fully exact rounds equal local FedAvg.
        self._apply_mean(model, total, buffer_sums, len(clients), eta * epochs)
        return exact, abnormal, singular, steps

    def run(self, clients_to_remove: List[int], train_loaders, test_loader,
            save_model_path: Optional[str] = None, unlearn_rounds: Optional[List[int]] = None,
            max_rounds: Optional[int] = None, lr: Optional[float] = None,
            local_epochs: Optional[int] = None,
            init_state_dict: Optional[Dict[str, torch.Tensor]] = None
            ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """Algorithm 1. A truncated run must still start with the original round 0."""
        cfg = self.config
        eta = float(lr if lr is not None else cfg["lr"])
        if not math.isfinite(eta) or eta <= 0:
            raise ValueError("FedRecover requires a positive finite learning rate")
        if self.protocol is not None and (self.protocol["lr"] != eta
                                          or self.protocol["aggregation"] != "mean"):
            raise ValueError("Expected matching history learning rate and equal mean")
        epochs = int(local_epochs if local_epochs is not None else
                     cfg.get("fedrecover_epochs", 1 if self.single_step else 4))
        if epochs < 1 or self.train_epochs < 1:
            raise ValueError("Local epoch counts must be positive")
        if self.single_step and epochs != 1:
            raise ValueError("Single-minibatch history cannot be used for multi-epoch recovery. "
                             "Rerun original training with the restored epoch settings.")
        if not self.single_step and cfg.get("epochs", self.train_epochs) != self.train_epochs:
            raise ValueError("History does not match configured original training epochs")
        if self.initial is None:
            if init_state_dict is None:
                raise ValueError("Missing original initial_global_weights. Rerun original training "
                                 "or supply its exact initial checkpoint as init_state_dict.")
            self.initial = init_state_dict
        model = self.global_model
        model.load_state_dict({k: torch.as_tensor(x) for k, x in self.initial.items()})
        if init_state_dict is not None:
            if any(not torch.equal(v.cpu(), torch.as_tensor(init_state_dict[k]).cpu())
                   for k, v in model.state_dict().items()):
                raise ValueError("init_state_dict does not match the original initialization")

        if unlearn_rounds is not None:
            T = len(unlearn_rounds)
            if list(unlearn_rounds) != list(range(T)) or T > self.total_rounds:
                raise ValueError("FedRecover requires contiguous original rounds starting at 0")
        else:
            T = self.total_rounds if max_rounds is None else min(max_rounds, self.total_rounds)
        if T <= 0:
            raise ValueError("At least one recovery round is required")
        removed = set(clients_to_remove or [])
        clients = [i for i in self.client_ids if i not in removed]
        if not clients or not removed.issubset(self.client_ids):
            raise ValueError("Invalid removal list or no retained clients")
        for cid in clients:
            if isinstance(train_loaders, dict):
                available = cid in train_loaders
            else:
                available = 0 <= cid < len(train_loaders)
            if not available or train_loaders[cid] is None:
                raise ValueError(f"Missing original loader for retained client {cid}")
        for t in range(T):
            if (t and t - 1 not in self.aggregation_history) or not set(clients).issubset(
                    self.client_updates_history.get(t, {})):
                raise ValueError(f"Incomplete original history at round {t}")

        # Section V-A defaults for long runs and a reduced schedule for short runs.
        s = int(cfg.get("fedrecover_buffer_size", 2))
        Tw = int(cfg.get("fedrecover_warmup_rounds", min(T, s + 1) if T <= 25 else 20))
        Tc = int(cfg.get("fedrecover_correction_period", 5 if T <= 25 else 10))
        Tf = int(cfg.get("fedrecover_final_tuning_rounds", min(1 if T <= 25 else 5, T - Tw)))
        if s < 1 or Tc < 1 or min(Tw, Tf) < 0 or Tw + Tf > T:
            raise ValueError("Require s,Tc > 0, Tw,Tf >= 0 and Tw + Tf <= T")
        # The first global difference is zero. It must leave the buffer before estimation.
        estimating = Tw + Tf < T and Tc > 1
        if estimating and Tw <= s:
            raise ValueError("FedRecover requires warmup_rounds > buffer_size before estimation")
        tau = cfg.get("fedrecover_abnorm_threshold")
        if tau is None:
            tau = (self._threshold(clients, range(T), eta, cfg.get("fedrecover_tolerance", 1e-6))
                   if estimating else math.inf)
        tau = float(tau)
        if math.isnan(tau) or tau < 0:
            raise ValueError("fedrecover_abnorm_threshold must be nonnegative")

        W = deque(maxlen=s)
        G = {cid: deque(maxlen=s) for cid in clients}
        retrain_steps = T * (len(clients) if self.single_step else
                             self.train_epochs * sum(len(train_loaders[cid]) for cid in clients))
        if retrain_steps <= 0:
            raise ValueError("Retraining requires non-empty retained loaders")
        history = dict(round=[], phase=[], test_loss=[], test_accuracy=[],
                       backdoor_success_rate=[], exact_clients=[], abnormal_clients=[],
                       numerical_fallback_clients=[], threshold=tau,
                       round_costs=[],
                       exact_counts={cid: 0 for cid in clients})
        print(f"[FedRecover] T={T}, Tw={Tw}, Tc={Tc}, Tf={Tf}, s={s}, tau={tau:g}")
        for t in range(T):
            if t < Tw:
                phase = "warmup"
            elif t >= T - Tf:
                phase = "final"
            elif (t - Tw + 1) % Tc == 0:
                phase = "correction"
            else:
                phase = "estimate"
            exact, abnormal, singular, steps = self._round(
                model, t, clients, train_loaders, eta, tau, phase != "estimate", W, G, epochs)
            planned = exact if phase != "estimate" else []
            history["round_costs"].append({
                "planned_client_epochs": len(planned) * epochs if not self.single_step else 0,
                "fallback_client_epochs": (len(abnormal) + len(singular)) * epochs if not self.single_step else 0,
                "planned_steps": sum(steps[i] for i in planned),
                "abnormal_steps": sum(steps[i] for i in abnormal),
                "numerical_steps": sum(steps[i] for i in singular),
            })
            for cid in exact:
                history["exact_counts"][cid] += 1
            loss, acc = self._evaluate_model(model, test_loader)
            bdsr = evaluate_backdoor(model, test_loader, self.device, **backdoor_eval_kwargs(cfg))
            history["round"].append(t)
            history["phase"].append(phase)
            history["test_loss"].append(loss)
            history["test_accuracy"].append(acc)
            history["backdoor_success_rate"].append(bdsr)
            history["exact_clients"].append(exact)
            history["abnormal_clients"].append(abnormal)
            history["numerical_fallback_clients"].append(singular)
            print(f"[FedRecover {t+1}/{T}] {phase} exact={len(exact)}/{len(clients)} "
                  f"abnormal={len(abnormal)} numerical={len(singular)} "
                  f"loss={loss:.4f} acc={acc:.2f}% BDSR={bdsr:.2f}%")
        costs = history["round_costs"]
        budget = {key: sum(row[key] for row in costs) for key in costs[0]}
        budget["fallback_steps"] = budget["abnormal_steps"] + budget["numerical_steps"]
        budget["total_steps"] = budget["planned_steps"] + budget["fallback_steps"]
        budget["retrain_steps"] = retrain_steps
        for key in ("planned", "abnormal", "numerical", "fallback", "total"):
            budget[key + "_ratio"] = budget[key + "_steps"] / retrain_steps
        if not self.single_step:
            budget["retrain_client_epochs"] = T * self.train_epochs * len(clients)
            budget["planned_epochs_per_client"] = budget["planned_client_epochs"] / len(clients)
            budget["fallback_epochs_per_client_mean"] = budget["fallback_client_epochs"] / len(clients)
        history["budget"] = budget
        history["client_step_ratio"] = budget["total_ratio"]
        print(f"[FedRecover] SGD steps relative to retraining ({retrain_steps}): "
              f"planned={budget['planned_ratio']:.2%}, extra={budget['fallback_ratio']:.2%}, "
              f"total={budget['total_ratio']:.2%}")
        if save_model_path:
            path = resolve_output_path(save_model_path)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save(model.state_dict(), path)
        return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}, history

    def _evaluate_model(self,
                        model: nn.Module,
                        test_loader: torch.utils.data.DataLoader) -> Tuple[float, float]:
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                out = model(data)
                loss = nn.functional.cross_entropy(out, target, reduction='sum')
                total_loss += float(loss.item())
                pred = out.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        avg_loss = total_loss / max(1, total)
        acc = 100.0 * float(correct) / max(1, total)
        return avg_loss, acc
