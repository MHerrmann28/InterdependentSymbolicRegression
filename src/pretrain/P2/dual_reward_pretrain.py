from functools import partial
from torch.utils.data import DataLoader
from torch import set_float32_matmul_precision
import torch as T
from src.architectures.pvgnn import PVGNND
from Utils.visualize import Visualizer
import Utils.utils as myUtils
from tqdm import tqdm
from Utils.nesymres.data.data import RewardDataset, reward_collate_fn
from Utils.mathTree import MCTSTree
import hydra
from pathlib import Path
import torch.nn.functional as F
from torch_geometric.data import Batch


def create_dummy_data(cfg, device):
    max_batch_size = 100
    max_points = 800
    point_dim = 2

    test = {'x_0': 6, 'x_1': 7, 'abs': 8, 'acos': 9, 'add': 10, 'asin': 11, 'atan': 12, 'cos': 13, 'cosh': 14,
            'coth': 15, 'div': 16, 'exp': 17, 'ln': 18, 'mul': 19, 'pow': 20, 'sin': 21, 'sinh': 22, 'sqrt': 23,
            'tan': 24, 'tanh': 25, '-3': 26, '-2': 27, '-1': 28, '0': 29, '1': 30, '2': 31, '3': 32, '4': 33, '5': 34,
            'P': 0, 'S': 1, 'F': 2, 'FI': 3, 'FD': 4, 'c': 5}

    # preorder = [1, 7, 4, 16, 25, 18, 16, 28, 4, 2]
    preorder = [1, 10, 19, 6, 5, 19, 28, 19, 7, 10, 19, 6, 5, 18, 7, 2]
    tree = MCTSTree(test, prefix_tokens=preorder, shallow=True)
    dummy_graph = tree.to_graph_prefix(start_token=False)
    for node in dummy_graph.nodes:
        node.append(1.0)

    dummy_graph = dummy_graph.build_final_graph(is_undirected=False)
    dummy_graph.segments = T.tensor([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1])
    dummy_graphs = [dummy_graph for _ in range(max_batch_size)]
    for dummy_graph in dummy_graphs:
        dummy_graph.split_idx = 1
        dummy_graph.split_type = 1

    dummy_graphs = Batch.from_data_list(dummy_graphs).to(device)

    dummy_points = T.zeros(
        (max_batch_size, point_dim, max_points), device=device
    )

    dummy_points_2 = T.zeros(
        (max_batch_size, point_dim, max_points), device=device
    )

    return dummy_graphs, dummy_points, dummy_points_2, T.tensor(preorder, dtype=T.long, device=device)


@hydra.main(version_base="1.3", config_path="../../../conf", config_name="training/p2/training_dep")
def main(cfg):
    name = cfg.model_name
    model_path = cfg.model_save_path
    set_float32_matmul_precision('high')
    visualizer = Visualizer(name, 'train', 'dual', save_dir=cfg.vis_path)
    pvgnn = PVGNND(cfg.architecture)

    checkpoint = myUtils.load_model(cfg.model_load_path_dep, cfg.model_name)

    if checkpoint:
        pvgnn.load_state_dict(checkpoint['model_state_dict'])
        pvgnn.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        pvgnn.train()

    train_path = Path(hydra.utils.to_absolute_path(cfg.train_path))
    eval_path = Path(hydra.utils.to_absolute_path(cfg.val_path))

    dataset_train = RewardDataset(train_path)
    dataset_val = RewardDataset(eval_path)

    loader_train = DataLoader(dataset_train, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=cfg.n_workers,
                              pin_memory=True, collate_fn=partial(reward_collate_fn, cfg=cfg.dataset_train, type='train'))

    loader_val = DataLoader(dataset_val, batch_size=cfg.batch_size, shuffle=False, drop_last=False, num_workers=cfg.n_workers,
                              pin_memory=True, collate_fn=partial(reward_collate_fn, cfg=cfg.dataset_val, type='eval'))

    epochs = 25
    best_loss_val = float("inf")

    dummy_graphs, dummy_points, dummy_points_2, dummy_seq = create_dummy_data(cfg.dataset_train, pvgnn.device)
    pred = pvgnn(dummy_graphs, dummy_points, dummy_points_2)
    loss = pred["policy"].sum() * 0
    loss.backward()
    pvgnn.optimizer.zero_grad()

    for epoch in tqdm(range(epochs), desc="Training Progress", position=0, leave=True):
        pvgnn.train()
        total_loss = 0.0
        total_loss_val = 0.0

        batch_bar = tqdm(loader_train, desc=f"Epoch {epoch + 1}/{epochs}", position=1, leave=False, dynamic_ncols=True)

        for batch_idx, batch in enumerate(batch_bar):
            if batch is None:
                print("Skipped batch")
                continue

            loss = train_step(pvgnn, batch)
            total_loss += loss

            batch_bar.set_postfix({
                "Loss": f"{loss:.4f}",
                "Avg Loss": f"{total_loss / (batch_idx + 1): .4f},",
            })

            del loss

        batch_bar.close()

        avg_loss = total_loss / len(loader_train)

        tqdm.write(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {avg_loss:.4f}"
        )

        visualizer.add_loss(epoch + 1, avg_loss, 'Total Loss')
        visualizer.add_mse(epoch + 1, avg_loss, 'Train')

        if (epoch + 1) % cfg.val_interval == 0:
            pvgnn.eval()
            eval_bar = tqdm(loader_val, desc=f"Eval Epoch {epoch + 1}", position=2, leave=False)
            with T.no_grad():
                for batch_idx, batch in enumerate(eval_bar):
                    if batch is None:
                        print("Skipped batch")
                        continue

                    loss_val = eval_step(pvgnn, batch)
                    total_loss_val += loss_val

                    eval_bar.set_postfix({
                        "Loss": f"{loss_val:.4f}"
                    })

            eval_bar.close()

            avg_val_loss = total_loss_val / len(loader_val)
            tqdm.write(
                f"Validation Epoch {epoch + 1}/{epochs} | "
                f"Avg Loss: {avg_val_loss:.4f}"
            )

            visualizer.add_loss(epoch + 1, avg_val_loss, 'Validation')
            visualizer.add_mse(epoch + 1, avg_val_loss, 'Validation')
            visualizer.plot_loss()
            visualizer.plot_mse()
            visualizer.save_stats()

            if avg_val_loss < best_loss_val:
                best_loss_val = avg_val_loss
                myUtils.save_model_by_loss(pvgnn, model_path, name, avg_val_loss, 0, [])
            myUtils.save_model_by_count(pvgnn, model_path, name, 1, 0, 0, [])

            pvgnn.train()


def train_step(pvgnn, batch, include_value_grads=False):
    pvgnn.optimizer.zero_grad()

    points_ind = batch[0].to(pvgnn.device)
    points_dep = batch[1].to(pvgnn.device)
    graphs = batch[2].to(pvgnn.device)
    masks = batch[3].contiguous().view(-1).to(pvgnn.device)
    rewards = batch[4].contiguous().view(-1).to(pvgnn.device)

    prediction = pvgnn(graphs, points_ind, points_dep, detach_value=~include_value_grads)
    values = prediction["value"].permute(1, 0, 2).contiguous().view(-1, prediction["value"].shape[-1])

    v_loss_p_t = (values.squeeze(-1) - rewards) ** 2
    loss = (v_loss_p_t * masks).sum() / masks.sum()

    loss.backward()
    pvgnn.optimizer.step()

    return loss.item()


def eval_step(pvgnn, batch):
    points_ind = batch[0].to(pvgnn.device)
    points_dep = batch[1].to(pvgnn.device)
    graphs = batch[2].to(pvgnn.device)
    rewards = batch[4].to(pvgnn.device)
    ncs = batch[5].to(pvgnn.device)

    prediction = pvgnn(graphs, points_ind, points_dep)
    values = prediction["value"].permute(1, 0, 2).contiguous()
    rows = T.arange(values.size(0)).to(pvgnn.device)
    out_values = values[rows, ncs, :].squeeze()
    errors = F.mse_loss(out_values, rewards).item()

    return errors


if __name__ == "__main__":
    main()