import torch 
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
from typing import Dict, List, Tuple, Optional

from fedavg import get_model_weights, set_model_weights
from model import model_init
from federaser import FedEraser, is_bn_buffer, replay_bn_policy
from backdoor import backdoor_eval_kwargs, evaluate_backdoor
from path_utils import resolve_output_path
 


class HybridEraser:
    def __init__(self,
                 model_path: str,
                 history_path: str,
                 config: dict,
                 device: Optional[torch.device] = None,
                 kd_epochs_per_round: int = 2,
                 aggregation_interval: int = 5,
                 aggregation_alpha: float = 0.5,
                 use_dynamic_alpha: bool = True,
                 save_dir: str = './hybrid_results',
                 init_state_dict: Optional[Dict[str, torch.Tensor]] = None):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # === 新增：混合分支开关 ===
        # 仅保留 'federaser+kd'
        self.hybrid_branch = 'federaser+kd'

        # 显式配置优先，默认每 5 步融合，末步必融合。
        if 'aggregation_interval' in config:
            self.aggregation_interval = config['aggregation_interval']
        elif 'hybrid_aggregation_interval' in config:
            self.aggregation_interval = config['hybrid_aggregation_interval']
        else:
            self.aggregation_interval = aggregation_interval

        self.model_path = model_path
        self.history_path = history_path
        self.kd_epochs_per_round = kd_epochs_per_round
        self.aggregation_alpha = aggregation_alpha
        self.use_dynamic_alpha = use_dynamic_alpha
        # 将保存目录解析到 MyDrive（在 Colab 环境）
        self.save_dir = resolve_output_path(save_dir)
        os.makedirs(self.save_dir, exist_ok=True)

        # 仅按验证集准确率进行聚合（开关 + 模式）
        # accuracy_only_mode: 'ratio' -> alpha = fed_acc / (fed_acc + kd_acc)
        #                      'argmax' -> alpha = 1.0 if fed_acc >= kd_acc else 0.0
        self.accuracy_only_agg: bool = bool(config.get("accuracy_only_agg", False))
        # 强制仅使用比例分配（不支持胜者全拿）
        self.accuracy_only_mode: str = "ratio"

        self.dataset = config['dataset']

        # === 客户端侧分支：按 hybrid_branch 实例化 ===
        self.branch = FedEraser(model_path=model_path,
                                history_path=history_path,
                                config=config,
                                history_dir=os.path.join(self.save_dir, 'history'),
                                save_dir=os.path.join(self.save_dir, 'models'),
                                device=self.device)

        self.teacher_model = self.branch.global_model
        self.teacher_model.eval()
        self.shared_init_weights = self.branch.initial_weights(init_state_dict)
        self.remaining_clients: Optional[List[int]] = None
        self.student_model: Optional[nn.Module] = None
        self.train_loaders: List[DataLoader] = []

        self.test_loader: DataLoader = None
        self.val_loader: DataLoader = None
        self.kd_loader: DataLoader = None
        self._reset_run_state(0)

    def _reset_run_state(self, total_rounds: int) -> None:
        """Start a new controller trajectory without mutating an earlier run's history."""
        self._dyn_prev_alpha = float(self.aggregation_alpha)
        self._dyn_fed_ema: Optional[float] = None
        self._dyn_kd_ema: Optional[float] = None
        self._dyn_fed_hist: List[float] = []
        self._dyn_kd_hist: List[float] = []
        self._dyn_total_rounds = total_rounds
        self.history = {
            'round': [],
            'test_loss': [],
            'test_accuracy': [],
            'backdoor_success_rate': [],
            # 追加：分支前评估与KD前评估（每轮）
            'fed_round': [],
            'fed_loss': [],
            'fed_accuracy': [],
            'fed_backdoor_success_rate': [],
            'kd_round': [],
            'kd_loss': [],
            'kd_accuracy': [],
            'kd_backdoor_success_rate': [],
            # One controller entry per replay step, including steps without fusion.
            'alpha': [],
            'fed_val_accuracy': [],
            'kd_val_accuracy': [],
            # 追加：聚合后指标（与上面的 test_* 等价，单独留存便于导出）
            'agg_round': [],
            'agg_step': [],
            'agg_alpha': [],
            'agg_loss': [],
            'agg_accuracy': [],
            'agg_backdoor_success_rate': []
        }

    def _aggregate_weights(self, weights_a: Dict[str, np.ndarray],
                           weights_b: Dict[str, np.ndarray], alpha: float) -> Dict[str, np.ndarray]:
        """The released code fuses client and student BN buffers with the same alpha."""
        policy = replay_bn_policy(self.config)
        aggregated = {}
        for key, wa in weights_a.items():
            if is_bn_buffer(key) and policy != "client_average":
                aggregated[key] = wa.copy()
                continue
            wb = weights_b[key]
            if wa.shape != wb.shape:
                raise ValueError(f"Shape mismatch for {key}: {wa.shape} vs {wb.shape}")
            aggregated[key] = alpha * wa + (1.0 - alpha) * wb
            if key.rsplit(".", 1)[-1] == "num_batches_tracked":
                aggregated[key] = np.asarray(np.round(aggregated[key]), dtype=np.float32)
        return aggregated

    @torch.no_grad()
    def _validation_accuracies(self, client_model: nn.Module, student_model: nn.Module) -> Tuple[float, float]:
        """Compare both branches on the same clean batches, with no test-set fallback."""
        if self.val_loader is None:
            raise ValueError("Validation data is required for accuracy-based fusion")
        client_model.eval()
        student_model.eval()
        fed_correct = kd_correct = total = 0
        for data, target in self.val_loader:
            data, target = data.to(self.device), target.to(self.device)
            fed_correct += (client_model(data).argmax(1) == target).sum().item()
            kd_correct += (student_model(data).argmax(1) == target).sum().item()
            total += target.size(0)
        if not total:
            raise ValueError("Validation loader yielded no samples for fusion")
        return 100.0 * fed_correct / total, 100.0 * kd_correct / total

    def _evaluate_performance(self, model: nn.Module, loader: Optional[DataLoader] = None) -> Tuple[float, float, float]:
        eval_loader = loader if loader is not None else self.test_loader
        
        if eval_loader is None or len(eval_loader.dataset) == 0:
            print("Warning: _evaluate_performance called with no data.")
            return 0.0, 0.0, 0.0

        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in eval_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                test_loss += F.cross_entropy(output, target, reduction='sum').item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += len(target)
                
        test_loss /= total if total > 0 else 1
        accuracy = 100.0 * correct / total if total > 0 else 0.0
        
        backdoor_sr = evaluate_backdoor(
            model, eval_loader, self.device, **backdoor_eval_kwargs(self.config)
        )
        
        return test_loss, accuracy, backdoor_sr

    def run(self,
            clients_to_remove: List[int],
            train_loaders: List[DataLoader],
            test_loader: DataLoader,  # 测试集（由外部传入）
            val_loader: Optional[DataLoader],  # 动态权重和验证准确率比例模式需要验证集
            kd_loader: DataLoader,    # KD 训练集（保留客户端分片）
            max_rounds: Optional[int],
            batch_size: int,
            lr: float,
            local_epochs: int,
            kd_temperature: float,
            kd_alpha: float,
            output_excel_path: Optional[str] = None) -> Tuple[nn.Module, Dict]:
        
        if self.kd_epochs_per_round > 0 and self.aggregation_interval <= 0:
            raise ValueError("aggregation_interval must be positive for hybrid fusion")
        rounds_to_process = self.branch.replay_rounds(
            self.config.get("federaser_specific_rounds"), max_rounds
        )
        self._reset_run_state(len(rounds_to_process))
        loaders = self.branch.retained_loaders(clients_to_remove, train_loaders)
        self.remaining_clients = list(loaders)
        self.train_loaders = list(loaders.values())

        # (已修改) 设置验证集、测试集和KD训练集
        self.test_loader = test_loader
        self.val_loader = val_loader
        self.kd_loader = kd_loader

        # 学生初始化（KD 分支）
        self.student_model = model_init(self.config).to(self.device)
        # 使用共享的初始化权重作为 KD 学生的起点
        self.student_model = set_model_weights(self.student_model, self.shared_init_weights, self.device)
        self.student_model.train()

        current_branch_weights: Optional[Dict[str, np.ndarray]] = None
        current_branch_model: Optional[nn.Module] = None
        # 使用共享的初始化权重作为 Fed 分支首次轮次的起点
        current_branch_weights = dict(self.shared_init_weights)

        # Debug-only: if enabled, print baseline once and continue
        if self.config.get("debug_baseline_only"):
            print("[Debug][HybridEraser] Baseline printed (debug_baseline_only is ON), proceeding with training/aggregation...")
            tmp_model = model_init(self.config).to(self.device)
            tmp_model = set_model_weights(tmp_model, self.shared_init_weights, self.device)
            b_loss0, b_acc0, b_bsr0 = self._evaluate_performance(tmp_model)
            print(f"[Hybrid Baseline] Test Loss: {b_loss0:.4f}, Accuracy: {b_acc0:.2f}%, Backdoor SR: {b_bsr0:.2f}%")
        
        # Debug print only: show that Fed 和 KD 使用同一共享初始化，并打印一次基线，不中断训练
        if self.config.get("debug_print_baseline"):
            # 计算共享初始化权重的校验和
            shared_sum = 0.0
            for v in self.shared_init_weights.values():
                if isinstance(v, np.ndarray):
                    shared_sum += float(np.sum(v.astype(np.float64)))
            # 学生模型与 Fed 分支起点的校验和
            stud_sum = 0.0
            for v in get_model_weights(self.student_model).values():
                if isinstance(v, np.ndarray):
                    stud_sum += float(np.sum(v.astype(np.float64)))
            fed_sum = 0.0
            for v in current_branch_weights.values():
                if isinstance(v, np.ndarray):
                    fed_sum += float(np.sum(v.astype(np.float64)))
            print(f"[Debug][Hybrid] Shared init checksum: {shared_sum:.6e}")
            print(f"[Debug][Hybrid] Student init checksum: {stud_sum:.6e}")
            print(f"[Debug][Hybrid] Fed start checksum:    {fed_sum:.6e}")
            # 基线评估（一次），确保在同一分布下评估
            tmp_model = model_init(self.config).to(self.device)
            tmp_model = set_model_weights(tmp_model, self.shared_init_weights, self.device)
            b_loss0, b_acc0, b_bsr0 = self._evaluate_performance(tmp_model)
            print(f"[Hybrid Baseline Preview] Test Loss: {b_loss0:.4f}, Accuracy: {b_acc0:.2f}%, Backdoor SR: {b_bsr0:.2f}%")

        # Algorithm 2 uses t = 1..R, even when replaying sparse historical rounds.
        for step, round_idx in enumerate(rounds_to_process, start=1):
            print(f"\n--- Hybrid step {step}/{len(rounds_to_process)} (history index {round_idx}) ---")

            current_branch_weights = self.branch.replay_round(
                round_idx, current_branch_weights, loaders, lr, local_epochs, first=(step == 1)
            )

            # 将分支权重加载到临时模型以便评估
            current_branch_model = model_init(self.config).to(self.device)
            current_branch_model = set_model_weights(current_branch_model, current_branch_weights, self.device)

            # 聚合前评估客户端分支
            print("[Client-Branch Evaluation before aggregation]")
            b_loss, b_acc, b_bsr = self._evaluate_performance(current_branch_model)
            print(f"ClientBranch -> Test Loss: {b_loss:.4f}, Accuracy: {b_acc:.2f}%, Backdoor Recall: {b_bsr:.2f}%")
            # 记录 Fed 分支（聚合前）指标
            self.history['fed_round'].append(round_idx)
            self.history['fed_loss'].append(b_loss)
            self.history['fed_accuracy'].append(b_acc)
            self.history['fed_backdoor_success_rate'].append(b_bsr)

            # ========== KD 分支 ==========
            if self.kd_epochs_per_round > 0:
                print(f"[KD] Using {len(self.kd_loader.dataset)} samples for knowledge distillation")

                self.student_model.train()
                optimizer = optim.SGD(self.student_model.parameters(), lr=lr, momentum=0.9)
                for _ in range(self.kd_epochs_per_round):
                    for data, target in self.kd_loader:
                        data, target = data.to(self.device), target.to(self.device)
                        optimizer.zero_grad()
                        student_out = self.student_model(data)
                        with torch.no_grad():
                            teacher_out = self.teacher_model(data)
                        soft_loss = F.kl_div(
                            F.log_softmax(student_out / kd_temperature, dim=1),
                            F.softmax(teacher_out / kd_temperature, dim=1),
                            reduction='batchmean'
                        ) * (kd_temperature ** 2)
                        hard_loss = F.cross_entropy(student_out, target)
                        loss = kd_alpha * soft_loss + (1 - kd_alpha) * hard_loss
                        loss.backward()
                        optimizer.step()

                # 聚合前评估 KD 分支
                print("[KD Evaluation before aggregation]")
                kd_test_loss, kd_test_acc, kd_backdoor_sr = self._evaluate_performance(self.student_model)
                print(f"KD -> Test Loss: {kd_test_loss:.4f}, Accuracy: {kd_test_acc:.2f}%, Backdoor Recall: {kd_backdoor_sr:.2f}%")
                # 记录 KD 分支（聚合前）指标
                self.history['kd_round'].append(round_idx)
                self.history['kd_loss'].append(kd_test_loss)
                self.history['kd_accuracy'].append(kd_test_acc)
                self.history['kd_backdoor_success_rate'].append(kd_backdoor_sr)

                # Algorithm 2, line 6. The controller advances even between fusions.
                current_alpha = self.aggregation_alpha
                fed_acc_val = kd_acc_val = None
                if self.use_dynamic_alpha or self.accuracy_only_agg:
                    fed_acc_val, kd_acc_val = self._validation_accuracies(current_branch_model, self.student_model)
                    if self.accuracy_only_agg:
                        current_alpha = fed_acc_val / (fed_acc_val + kd_acc_val + 1e-9)
                    else:
                        current_alpha = self._compute_dynamic_alpha(step, fed_acc_val, kd_acc_val)
                self.history['alpha'].append(current_alpha)
                self.history['fed_val_accuracy'].append(fed_acc_val)
                self.history['kd_val_accuracy'].append(kd_acc_val)

                # Lines 7–16. One fusion path covers both periodic and terminal steps.
                if step % self.aggregation_interval != 0 and step != len(rounds_to_process):
                    continue
                combined_weights = self._aggregate_weights(
                    current_branch_weights, get_model_weights(self.student_model), current_alpha
                )
                
                policy = replay_bn_policy(self.config)
                if policy == "pooled_refresh" and any(is_bn_buffer(k) for k in combined_weights):
                    self.branch.refresh_replay_bn(combined_weights, loaders)
                current_branch_weights = combined_weights
                current_branch_model = set_model_weights(current_branch_model, combined_weights, self.device)
                student_params = combined_weights if policy != "frozen" else {
                    k: v for k, v in combined_weights.items() if not is_bn_buffer(k)
                }
                set_model_weights(self.student_model, student_params, self.device)
                if policy == "client_average" and any(is_bn_buffer(k) for k in combined_weights):
                    print(f"[BN] Fused client and student buffers at step {step}")

                print(f"[Aggregation] Fused step {step} with alpha={current_alpha:.4f}")
                test_loss, test_acc, backdoor_sr = self._evaluate_performance(current_branch_model)
                print(f"[Aggregation Evaluation] Step {step}: Test Loss = {test_loss:.4f}, Test Accuracy = {test_acc:.2f}%, Backdoor Recall = {backdoor_sr:.2f}%")
 
                self.history['round'].append(round_idx)
                self.history['test_loss'].append(test_loss)
                self.history['test_accuracy'].append(test_acc)
                self.history['backdoor_success_rate'].append(backdoor_sr)
                # 同步保存到 agg_* 便于导出
                self.history['agg_round'].append(round_idx)
                self.history['agg_step'].append(step)
                self.history['agg_alpha'].append(current_alpha)
                self.history['agg_loss'].append(test_loss)
                self.history['agg_accuracy'].append(test_acc)
                self.history['agg_backdoor_success_rate'].append(backdoor_sr)
 
        # 可选：导出 Excel
        if output_excel_path:
            from results_export import write_results_excel
            write_results_excel(output_excel_path, config=self.config, hybrid_history=self.history)

        return current_branch_model, self.history

    def _compute_dynamic_alpha(self, round_idx: int, fed_acc_val: float, kd_acc_val: float) -> float:
        """
        Compute dynamic alpha directly using validation accuracy (higher is better).
        Goals:
          - Combine current accuracy and historical trend (EMA and slope)
          - Early sensitive, later blunt (phase decay)
          - Smoothing to avoid jitter
        Returns alpha in [alpha_min, alpha_max] for aggregation: fed_alpha=alpha, kd_alpha=1-alpha.
        """
        # --- Hyperparameters (with sensible defaults) ---
        beta = float(self.config.get('dynamic_alpha_beta', 0.7))            # EMA factor for accuracy
        window = int(self.config.get('dynamic_alpha_window', 5))            # slope window length
        tau = float(self.config.get('dynamic_alpha_tau', max(8, self._dyn_total_rounds // 2 or 8)))  # phase half-life-ish
        base_sens = float(self.config.get('dynamic_alpha_base_sensitivity', 0.6))  # stronger sensitivity
        trend_weight = float(self.config.get('dynamic_alpha_trend_weight', 0.25))  # stronger trend impact
        trend_scale = float(self.config.get('dynamic_alpha_trend_scale', 4.0))
        smooth = float(self.config.get('dynamic_alpha_smooth', 0.8))        # alpha smoothing factor
        alpha_min = float(self.config.get('dynamic_alpha_min', 0.05))       # wider bounds
        alpha_max = float(self.config.get('dynamic_alpha_max', 0.95))
        max_step = float(self.config.get('dynamic_alpha_max_step', 0.20))   # allow faster moves
        gain = float(self.config.get('dynamic_alpha_gain', 1.5))            # amplify deviation from 0.5
        bias = float(self.config.get('dynamic_alpha_bias', 0.0))            # optional directional bias (Fed positive)

        # --- Update EMAs ---
        self._dyn_fed_ema = float(fed_acc_val) if self._dyn_fed_ema is None else (beta * self._dyn_fed_ema + (1.0 - beta) * float(fed_acc_val))
        self._dyn_kd_ema  = float(kd_acc_val)  if self._dyn_kd_ema  is None else (beta * self._dyn_kd_ema  + (1.0 - beta) * float(kd_acc_val))

        # --- Update raw history (use EMA values for slope to reduce noise) ---
        self._dyn_fed_hist.append(float(self._dyn_fed_ema))
        self._dyn_kd_hist.append(float(self._dyn_kd_ema))
        if len(self._dyn_fed_hist) > 100:
            self._dyn_fed_hist = self._dyn_fed_hist[-100:]
            self._dyn_kd_hist = self._dyn_kd_hist[-100:]

        def slope_last(xs: List[float], k: int) -> float:
            if len(xs) < 2:
                return 0.0
            n = min(k, len(xs) - 1)
            return (xs[-1] - xs[-(n+1)]) / float(n)

        fed_slope = slope_last(self._dyn_fed_hist, window)
        kd_slope  = slope_last(self._dyn_kd_hist, window)

        # --- Phase factor: early sensitive, later blunt ---
        # Decays with round index to reduce sensitivity over time
        phase = float(np.exp(- max(0, round_idx) / max(1e-6, tau)))

        # --- Current relative accuracy difference (normalized) ---
        avg_acc = 0.5 * (float(fed_acc_val) + float(kd_acc_val)) + 1e-9
        # diff > 0 means Fed better -> alpha should go up (favor Fed)
        diff = (float(fed_acc_val) - float(kd_acc_val)) / avg_acc

        # --- Trend adjustment (accuracy): if Fed improving faster than KD, further favor Fed ---
        trend_diff = fed_slope - kd_slope
        trend_term = trend_weight * np.tanh(trend_scale * trend_diff)

        # --- Sensitivity scales with phase ---
        sensitivity = base_sens * phase

        # --- Raw target around 0.5, shift by diff (Fed better -> alpha up) and trend (Fed improving faster -> alpha up) ---
        alpha_target = 0.5 + bias + gain * (sensitivity * diff + phase * trend_term)

        # --- Clamp to bounds ---
        alpha_target = float(np.clip(alpha_target, alpha_min, alpha_max))

        # --- Smooth and clamp per-step change ---
        alpha_smoothed = smooth * float(self._dyn_prev_alpha) + (1.0 - smooth) * alpha_target
        # Limit change per replay step to avoid jumps
        low = float(self._dyn_prev_alpha) - max_step
        high = float(self._dyn_prev_alpha) + max_step
        alpha_new = float(np.clip(alpha_smoothed, low, high))
        alpha_new = float(np.clip(alpha_new, alpha_min, alpha_max))

        print(f"[Dynamic Alpha] fed_acc={fed_acc_val:.2f}%, kd_acc={kd_acc_val:.2f}%, diff={diff:.4f}, "
              f"fed_slope={fed_slope:.5f}, kd_slope={kd_slope:.5f}, phase={phase:.3f}, "
              f"gain={gain:.2f}, bias={bias:.2f}")
        print(f"[Dynamic Alpha] target={alpha_target:.4f} (min={alpha_min:.2f}, max={alpha_max:.2f}), "
              f"smoothed={alpha_smoothed:.4f}, step<=±{max_step:.2f} -> alpha={alpha_new:.4f}")

        self._dyn_prev_alpha = alpha_new
        return alpha_new


# --- (已修改) 主函数 (run_hybrid_unlearning) ---
def run_hybrid_unlearning(config, train_loaders, test_loader, val_loader, kd_loader, global_model):
    """ 接受外部准备好的 test_loader, val_loader, kd_loader """
    
    # 数据已经在主notebook中分割好了，直接使用传入的loader
    val_size = len(val_loader.dataset) if val_loader is not None else 0
    print(f"[Data Split] Using provided data: test={len(test_loader.dataset)}, kd={len(kd_loader.dataset)}, val={val_size}")

    # 2. 初始化 HybridEraser。
    hybrid = HybridEraser(
        model_path=config["model_path"],
        history_path=config["history_path"],
        config=config,
        device=next(global_model.parameters()).device,
        init_state_dict=global_model.state_dict(),
        kd_epochs_per_round=config.get("hybrid_kd_epochs_per_round", 2),
        aggregation_interval=config.get("aggregation_interval", 5),
        aggregation_alpha=config.get("aggregation_alpha", 0.5),
        use_dynamic_alpha=config.get("use_dynamic_alpha", True),
        save_dir=os.path.join(config.get("save_dir", "."), "hybrid")
    )

    # 3. (已修改) 运行，传入已经分割好的 loader。
    erased_model, history = hybrid.run(
        clients_to_remove=config["unlearn_clients"],
        train_loaders=train_loaders,
        test_loader=test_loader,  # 传入测试集
        val_loader=val_loader,    # 传入验证集
        kd_loader=kd_loader,      # 传入 KD 集
        max_rounds=config.get("federaser_max_rounds"),
        batch_size=config.get("batch_size"),
        lr=config.get("lr"),
        local_epochs=config.get("federaser_epochs"),
        kd_temperature=config.get("kd_temperature"),
        kd_alpha=config.get("kd_alpha")
    )
    return erased_model, history
