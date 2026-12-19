import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader
from itertools import islice
import random
import numpy as np
import time
import os
import pickle
from typing import Dict, List, Tuple, Optional

from fedavg import fedavg, get_model_weights, set_model_weights
from model import model_init
from backdoor import backdoor_eval_kwargs, evaluate_backdoor
from path_utils import resolve_output_path


def is_bn_buffer(key: str) -> bool:
    return key.rsplit(".", 1)[-1] in {"running_mean", "running_var", "num_batches_tracked"}


def replay_bn_policy(config: dict) -> str:
    """Use the released client average by default. Preserve explicit archived settings."""
    if "bn_policy" in config:
        policy = config["bn_policy"]
        if policy not in ("client_average", "pooled_refresh", "frozen"):
            raise ValueError(f"Unknown bn_policy: {policy!r}")
        return policy
    if "reestimate_bn" in config:
        return "pooled_refresh" if config["reestimate_bn"] else "frozen"
    return "client_average"


def replay_bn_buffers(config, models, start):
    """Match the released FedAvg arithmetic for buffers only, including rounded counts."""
    buffers = {k: v for k, v in start.items() if is_bn_buffer(k)}
    if buffers and replay_bn_policy(config) == "client_average":
        averaged = fedavg([{k: model[k] for k in buffers} for model in models])
        print(f"[BN] Client average: {len(models)} retained models, {len(buffers)} buffers")
        return averaged
    return {k: v.copy() for k, v in buffers.items()}


@torch.no_grad()
def refresh_bn_stats(model, dataset, device, *, batch_size=128, seed=42, max_batches=50):
    """Recompute running statistics on a fixed, shuffled sample of retained training data."""
    layers = [m for m in model.modules() if isinstance(m, (
        nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm
    )) and m.track_running_stats]
    if not layers:
        return
    if not len(dataset) or max_batches < 1 or batch_size < 1:
        raise ValueError("BN refresh requires a nonempty dataset and positive batch limits")
    modes = [(m, m.training) for m in model.modules()]
    momenta = [m.momentum for m in layers]
    # Do not advance a client's sampler, a KD iterator, or the augmentation RNGs.
    py_state, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(seed), num_workers=0)
            model.eval()
            for layer in layers:
                layer.reset_running_stats()
                layer.momentum = None  # cumulative average, independent of the previous model
                layer.train()
            for data, _ in islice(loader, max_batches):
                model(data.to(device))
        finally:
            for layer, momentum in zip(layers, momenta):
                layer.momentum = momentum
            for module, training in modes:
                module.training = training
            random.setstate(py_state)
            np.random.set_state(np_state)


class FedEraser:
    def __init__(self, 
                 model_path: str,
                 history_path: str,
                 config: dict,
                 history_dir: str = './fl_history',
                 save_dir: str = './unlearned_models',
                 device: Optional[torch.device] = None):
        """
        初始化FedEraser

        参数:
            model_path: 联邦学习模型路径
            history_path: 完整联邦学习历史路径
            history_dir: 联邦学习历史目录
            save_dir: 移除客户端贡献后保存模型的目录
            device: 计算设备
        """
        # 初始化计时器
        self.timers = {
            'init': 0.0,
            'data_loading': 0.0,
            'aggregation': 0.0,
            'client_training': 0.0,
            'calibration': 0.0,
            'evaluation': 0.0,
            'rounds': {}
        }
        
        # 记录初始化开始时间
        init_start_time = time.time()
        
        # 设置设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        self.model_path = model_path
        self.history_path = history_path
        self.config = config
        self.history_dir = history_dir
        # 保存目录解析到 MyDrive（Colab）
        self.save_dir = resolve_output_path(save_dir)
        
        # 创建保存目录
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            
        # Load global model
        model_load_start = time.time()
        self.global_model = model_init(self.config).to(self.device)
        self.global_model.load_state_dict(torch.load(model_path, map_location=self.device))
        model_load_time = time.time() - model_load_start
        print(f"Model loading time: {model_load_time:.2f} seconds")
        
        # 加载历史记录
        history_load_start = time.time()
        with open(history_path, 'rb') as f:
            complete_data = pickle.load(f)
            
        self.client_updates_history = complete_data['client_updates_history']
        self.aggregation_history = complete_data['aggregation_history']
        self.initial_global_weights = complete_data.get('initial_global_weights')
        self.current_round = complete_data['current_round']
        history_load_time = time.time() - history_load_start
        print(f"History loading time: {history_load_time:.2f} seconds")
        
        # 获取客户端ID列表
        self.client_ids = set()
        for round_num in self.client_updates_history:
            self.client_ids.update(self.client_updates_history[round_num].keys())
        self.client_ids = sorted(list(self.client_ids))
        
        # 记录总初始化时间
        self.timers['init'] = time.time() - init_start_time
        
        print(f"Loaded federated learning history, total rounds: {self.current_round}, number of clients: {len(self.client_ids)}")
        print(f"FedEraser initialization time: {self.timers['init']:.2f} seconds")

    # ------------------------ 已修改：仅支持列表 ------------------------
    def select_remaining_clients(self, clients_to_remove: List[int]) -> List[int]:
        """
        选择除要移除的客户端外的所有客户端

        参数:
            clients_to_remove: 要移除的客户端ID（仅列表）

        返回:
            剩余客户端ID列表
        """
        remove_set = set(clients_to_remove or [])
        unknown = remove_set.difference(self.client_ids)
        if unknown:
            raise ValueError(f"Unknown client IDs to remove: {sorted(unknown)}")
        return [client_id for client_id in self.client_ids if client_id not in remove_set]
    # -------------------------------------------------------------------

    def get_client_model(self, client_id: int, round_num: int) -> Dict[str, np.ndarray]:
        """
        获取特定轮次的客户端模型权重
        
        参数:
            client_id: 客户端ID
            round_num: 轮次编号
            
        返回:
            客户端模型权重
        """
        if round_num in self.client_updates_history and client_id in self.client_updates_history[round_num]:
            return self.client_updates_history[round_num][client_id]['weights']
        else:
            raise ValueError(f"Client {client_id} does not exist in round {round_num}")
    
    def get_global_model_at_round(self, round_num: int) -> Dict[str, np.ndarray]:
        """
        获取特定轮次的全局模型权重
        
        参数:
            round_num: 轮次编号
            
        返回:
            全局模型权重
        """
        if round_num in self.aggregation_history:
            return self.aggregation_history[round_num]
        else:
            raise ValueError(f"Global model for round {round_num} does not exist")
    
    def initial_weights(self, init_state_dict=None) -> Dict[str, np.ndarray]:
        """Old histories may lack the original initialization."""
        if self.initial_global_weights is not None:
            return {k: v.copy() for k, v in self.initial_global_weights.items()}
        model = model_init(self.config)
        if init_state_dict is not None:
            model.load_state_dict(init_state_dict)
        return get_model_weights(model)

    def replay_rounds(self, requested: Optional[List[int]], max_rounds: Optional[int]) -> List[int]:
        if requested is not None:
            rounds = sorted(set(requested))
        else:
            interval = self.config.get("unlearn_interval", 1)
            if interval <= 0:
                raise ValueError("unlearn_interval must be positive")
            # The author's CM_intv = GM_intv[1:] - 1 uses zero-based client rounds.
            rounds = list(range(interval - 1, self.current_round, interval))
            if max_rounds and max_rounds > 0:
                rounds = rounds[:max_rounds]
        if not rounds or rounds[0] < 0 or rounds[-1] >= self.current_round:
            raise ValueError(f"Invalid replay rounds {rounds} for {self.current_round} training rounds")
        return rounds

    def retained_loaders(self, clients_to_remove: List[int],
                         train_loaders: List[DataLoader]) -> Dict[int, DataLoader]:
        remaining = self.select_remaining_clients(clients_to_remove)
        if not remaining:
            raise ValueError("No remaining clients for reconstruction")
        if isinstance(train_loaders, dict):
            loaders = train_loaders
        elif len(train_loaders) == len(self.client_ids):
            loaders = dict(zip(self.client_ids, train_loaders))
        else:
            loaders = dict(enumerate(train_loaders))
        missing = {cid for cid in remaining if loaders.get(cid) is None}
        if missing:
            raise ValueError(f"Missing loaders for retained clients {sorted(missing)}")
        return {cid: loaders[cid] for cid in remaining}

    def evaluate_model(self, model: torch.nn.Module, test_loader: DataLoader) -> Tuple[float, float]:
        """
        在测试集上评估模型性能
        
        参数:
            model: 要评估的模型
            test_loader: 测试数据加载器
            
        返回:
            (test_loss, test_accuracy)
        """
        # 记录评估开始时间
        eval_start = time.time()
        
        model.eval()
        test_loss = 0
        correct = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                test_loss += F.cross_entropy(output, target, reduction='sum').item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        
        test_loss /= len(test_loader.dataset)
        accuracy = 100. * correct / len(test_loader.dataset)
        
        # 记录评估时间
        eval_time = time.time() - eval_start
        self.timers['evaluation'] += eval_time
        
        print(f"Model evaluation time: {eval_time:.2f} seconds")
        
        return test_loss, accuracy
    
    def aggregate_remaining_clients(self, round_num: int, remaining_clients: List[int],
                                    start: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
        """Replay the first retained round directly, with equal client weights."""
        agg_start = time.time()
        models = [self.get_client_model(cid, round_num) for cid in remaining_clients]
        if not models:
            raise ValueError(f"No retained clients in round {round_num}")
        if start is None:
            start = self.initial_weights()
        result = replay_bn_buffers(self.config, models, start)
        for key, value in start.items():
            if is_bn_buffer(key):
                continue
            total = np.zeros_like(value)
            for model in models:
                total += model[key]
            total /= len(models)
            result[key] = total
        self.timers['aggregation'] += time.time() - agg_start
        return result

    @torch.no_grad()
    def refresh_replay_bn(self, weights: Dict[str, np.ndarray], loaders: Dict[int, DataLoader]) -> None:
        """Use the same retained sample after a replay update and after branch fusion."""
        keys = [key for key in weights if is_bn_buffer(key)]
        if not keys or replay_bn_policy(self.config) != "pooled_refresh":
            return
        dataset = ConcatDataset([loader.dataset for loader in loaders.values()])
        batch_size = self.config.get("batch_size") or getattr(next(iter(loaders.values())), "batch_size", None) or 128
        with torch.random.fork_rng(devices=[]):
            model = model_init(self.config).to(self.device)
        set_model_weights(model, weights, self.device)
        refresh_bn_stats(model, dataset, self.device, batch_size=batch_size,
                         seed=self.config.get("seed", 42))
        state = model.state_dict()
        for key in keys:
            weights[key] = state[key].detach().cpu().numpy().copy()
        print(f"[BN] Refreshed from {len(loaders)} retained clients, "
              f"{min(50, (len(dataset) + batch_size - 1) // batch_size)} mixed batches")

    def replay_round(self, round_idx: int, start: Dict[str, np.ndarray],
                     loaders: Dict[int, DataLoader], lr: float, epochs: int,
                     *, first: bool) -> Dict[str, np.ndarray]:
        """Shared FedEraser reconstruction for standalone and FedRecall clients."""
        participants = self.client_updates_history[round_idx]
        retained = [cid for cid in loaders if cid in participants]
        if not retained:
            raise ValueError(f"No retained participants in round {round_idx}")
        policy = replay_bn_policy(self.config)
        if first:
            result = self.aggregate_remaining_clients(round_idx, retained, start)
            if policy == "pooled_refresh":
                self.refresh_replay_bn(result, loaders)
            return result

        # Fed_Unlearn_base.py uses selected_GMs[epoch + 1], the original
        # post-round aggregate. The new reference is the pre-training model.
        old_global = self.get_global_model_at_round(round_idx)
        old_clients = [participants[cid]['weights'] for cid in retained]
        new_clients = self.train_clients_one_step(
            client_models=[start] * len(retained), global_model=start,
            train_loaders=[loaders[cid] for cid in retained], lr=lr, epochs=epochs,
        )
        result = self.unlearning_step_once(old_clients, new_clients, old_global, start)
        if policy == "pooled_refresh":
            self.refresh_replay_bn(result, loaders)
        return result

    def train_clients_one_step(self, 
                              client_models: List[Dict[str, np.ndarray]], 
                              global_model: Dict[str, np.ndarray], 
                              train_loaders: List[DataLoader],
                              lr: float = 0.01,
                              epochs: int = 1) -> List[Dict[str, np.ndarray]]:
        """
        对客户端模型进行一步训练
        
        参数:
            client_models: 客户端模型权重列表
            global_model: 全局模型权重
            train_loaders: 客户端训练数据加载器列表
            lr: 学习率
            epochs: 训练轮数
            
        返回:
            训练后的客户端模型权重列表
        """
        # 记录训练开始时间
        train_start = time.time()
        
        new_client_models = []
        client_times = []
        
        if len(client_models) != len(train_loaders):
            raise ValueError("Expected one loader per participating client")
        for i, train_loader in enumerate(train_loaders):
            # 记录客户端训练开始时间
            client_start = time.time()
            
            # 初始化模型
            model = model_init(self.config).to(self.device)
            
            # 加载全局模型权重（鲁棒类型与dtype转换）
            set_model_weights(model, global_model, self.device)
            
            # 设置优化器
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=self.config.get("momentum", 0.9))
            
            # 训练模型
            model.train()
            for epoch in range(epochs):
                # epoch_start = time.time()  # (未使用的变量；保持代码简洁)
                for batch_idx, (data, target) in enumerate(train_loader):
                    data, target = data.to(self.device), target.to(self.device)
                    optimizer.zero_grad()
                    output = model(data)
                    loss = F.cross_entropy(output, target)
                    loss.backward()
                    optimizer.step()
            
            # 提取权重
            new_weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            
            new_client_models.append(new_weights)
            
            # 记录客户端训练时间
            client_time = time.time() - client_start
            client_times.append(client_time)
            print(f"Client {i} total training time: {client_time:.2f} seconds")
        
        # 记录客户端训练统计信息
        if client_times:
            print(f"Client training time statistics - Min: {min(client_times):.2f}s, Max: {max(client_times):.2f}s, Average: {sum(client_times)/len(client_times):.2f}s")
        
        # 记录总训练时间
        train_time = time.time() - train_start
        self.timers['client_training'] += train_time
        
        print(f"Total training time for all clients: {train_time:.2f} seconds")
        
        return new_client_models
    
    def unlearning_step_once(self,
                             old_client_models: List[Dict[str, np.ndarray]],
                             new_client_models: List[Dict[str, np.ndarray]],
                             global_model_before_forget: Dict[str, np.ndarray],
                             global_model_after_forget: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Use the historical aggregate for step length and the current input for direction."""
        calib_start = time.time()
        if not old_client_models or len(old_client_models) != len(new_client_models):
            raise ValueError("Expected matching nonempty historical and current client sets")

        # Average deltas directly so identical clients produce an exact zero update.
        def mean_delta(models, key, start):
            delta = np.zeros_like(start)
            for client in models:
                delta += client[key] - start
            return delta / len(models)

        return_model_state = replay_bn_buffers(self.config, new_client_models, global_model_after_forget)
        for layer, new_start in global_model_after_forget.items():
            if is_bn_buffer(layer):
                continue
            old_delta = mean_delta(old_client_models, layer, global_model_before_forget[layer])
            new_delta = mean_delta(new_client_models, layer, new_start)
            new_norm = np.linalg.norm(new_delta)
            if new_norm > 1e-10:
                return_model_state[layer] = new_start + np.linalg.norm(old_delta) * (new_delta / new_norm)
            else:
                return_model_state[layer] = new_start.copy()

        calib_time = time.time() - calib_start
        self.timers['calibration'] += calib_time
        
        print(f"FedEraser calibration time: {calib_time:.2f} seconds")
        
        return return_model_state

    # ------------------------ 已修改：仅支持列表 ------------------------
    def run(self, 
            clients_to_remove: List[int],
            batch_size: int,
            lr: float,
            epochs: int,
            train_loaders: List[DataLoader],
            test_loader: DataLoader,
            save_model_path: Optional[str],
            unlearn_rounds: List[int],
            max_rounds: int,
            init_state_dict: Optional[Dict[str, torch.Tensor]] = None
        ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """
        首轮聚合保留客户端的历史模型，随后逐轮校准
        接口现在要求传入要移除的客户端ID列表

        参数:
            clients_to_remove: List[int]，要移除其贡献的客户端
            batch_size, lr, epochs, train_loaders, test_loader, save_model_path, unlearn_rounds, max_rounds:
                语义与之前相同

        返回:
            (final_weights, history)
        """
        total_start_time = time.time()
        print(f"Starting FedEraser, removing client IDs: {sorted(list(clients_to_remove or []))}")

        unlearn_rounds = self.replay_rounds(unlearn_rounds, max_rounds)
        loaders = self.retained_loaders(clients_to_remove, train_loaders)

        # ---------- 历史字典 ----------
        history = {
            'round': [],
            'test_loss': [],
            'test_accuracy': [],
            'round_time': [],
            'backdoor_success_rate': []
        }

        current_weights = self.initial_weights(init_state_dict)
        eval_model = model_init(self.config).to(self.device)
        set_model_weights(eval_model, current_weights, self.device)
        if self.config.get("debug_print_baseline"):
            # 计算一个简洁的初始化校验和，便于与其他分支对比
            checksum = 0.0
            for v in current_weights.values():
                if isinstance(v, np.ndarray):
                    checksum += float(np.sum(v.astype(np.float64)))
            print(f"[Debug][FedEraser] Init checksum: {checksum:.6e}")
        test_loss, test_accuracy = self.evaluate_model(eval_model, test_loader)
        backdoor_args = backdoor_eval_kwargs(self.config)
        backdoor_sr = evaluate_backdoor(eval_model, test_loader, self.device, **backdoor_args)
        print(f"Round -1 (baseline): Test Loss = {test_loss:.4f}, Accuracy = {test_accuracy:.2f}%, Backdoor SR = {backdoor_sr:.2f}%")
        history['round'].append(-1)
        history['test_loss'].append(test_loss)
        history['test_accuracy'].append(test_accuracy)
        history['round_time'].append(0.0)
        history['backdoor_success_rate'].append(backdoor_sr)
        
        # ---------- Debug: baseline-only flag now only prints; no early return ----------
        if self.config.get("debug_baseline_only"):
            print("[Debug] Baseline printed (debug_baseline_only is ON), proceeding with training...")

        # ---------- 轮次串行推进 ----------
        for step, round_idx in enumerate(unlearn_rounds):
            round_start_time = time.time()
            current_weights = self.replay_round(
                round_idx, current_weights, loaders, lr, epochs, first=(step == 0)
            )
            set_model_weights(eval_model, current_weights, self.device)
            test_loss, test_accuracy = self.evaluate_model(eval_model, test_loader)
            backdoor_sr = evaluate_backdoor(eval_model, test_loader, self.device, **backdoor_args)

            print(f"Round {round_idx}: Test Loss = {test_loss:.4f}, Accuracy = {test_accuracy:.2f}%, Backdoor SR = {backdoor_sr:.2f}%")
            round_time = time.time() - round_start_time
            history['round'].append(round_idx)
            history['test_loss'].append(test_loss)
            history['test_accuracy'].append(test_accuracy)
            history['round_time'].append(round_time)
            history['backdoor_success_rate'].append(backdoor_sr)

        # ---------- 完成 ----------
        if save_model_path:
            path = resolve_output_path(save_model_path)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save(eval_model.state_dict(), path)

        total_time = time.time() - total_start_time
        history['total_time'] = total_time
        return current_weights, history
    # -------------------------------------------------------------------
