from functools import partial
from torch.utils.data import DataLoader
from torch import set_float32_matmul_precision
import torch as T
from src.architectures.pvgnn import PVGNN
from Utils.visualize import Visualizer
import Utils.utils as myUtils
from tqdm import tqdm
from Utils.nesymres.data.data import NesymresDataset, custom_collate_fn
from Utils.mathTree import MCTSTree
import hydra
from pathlib import Path
from torch_geometric.data import Batch


def create_dummy_data(cfg, device):
    max_batch_size = 75
    max_points = 800
    point_dim = 2
    preorder = [1, 7, 4, 16, 25, 18, 16, 28, 4, 2]
    tree = MCTSTree(cfg.word2id, prefix_tokens=preorder, shallow=True)
    dummy_graph = tree.to_graph_prefix(start_token=False).build_final_graph(is_undirected=False)

    dummy_graphs = [dummy_graph for _ in range(max_batch_size)]
    dummy_graphs = Batch.from_data_list(dummy_graphs).to(device)

    dummy_points = T.zeros(
        (max_batch_size, point_dim, max_points), device=device
    )

    return dummy_graphs, dummy_points


@hydra.main(version_base="1.3", config_path="../../../conf", config_name="training/p1/training_ind")
def main(cfg):
    current_save = 0
    model_name = cfg.model_name
    model_path = cfg.model_path
    set_float32_matmul_precision('high')
    visualizer = Visualizer(model_name, 'train', 'single', save_dir=cfg.vis_path)
    pvgnn = PVGNN(cfg.architecture)
    use_nesymres = cfg.architecture.use_nesymres

    train_path = Path(hydra.utils.to_absolute_path(cfg.train_path_ind))
    val_path = Path(hydra.utils.to_absolute_path(cfg.val_path_ind))

    dataset_train = NesymresDataset(train_path, cfg.dataset_train)
    dataset_val = NesymresDataset(val_path, cfg.dataset_val)

    loader_train = DataLoader(dataset_train, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=cfg.n_workers,
                              pin_memory=True, collate_fn=partial(custom_collate_fn, cfg=cfg.dataset_train))

    loader_val = DataLoader(dataset_val, batch_size=cfg.batch_size, shuffle=False, drop_last=False, num_workers=cfg.n_workers,
                              pin_memory=True, collate_fn=partial(custom_collate_fn, cfg=cfg.dataset_val))

    epochs = 25
    ec_loss = T.nn.CrossEntropyLoss(ignore_index=0)

    best_loss_val = float("inf")

    dummy_graphs, dummy_points = create_dummy_data(cfg.dataset_train, pvgnn.device)
    pred = pvgnn(dummy_graphs, dummy_points)
    loss = pred["policy"].sum() * 0
    loss.backward()
    pvgnn.optimizer.zero_grad()

    for epoch in tqdm(range(epochs), desc="Training Progress", position=0, leave=True):
        pvgnn.train()
        total_loss = 0.0
        total_accuracy = 0.0

        total_loss_val = 0.0
        total_accuracy_val = 0.0

        batch_bar = tqdm(loader_train, desc=f"Epoch {epoch + 1}/{epochs}", position=1, leave=False, dynamic_ncols=True)

        for batch_idx, batch in enumerate(batch_bar):
            if batch is None:
                print("Skipped batch")
                continue

            targets = batch[1][:, 1:].contiguous().view(-1).long().to(pvgnn.device)
            points = batch[0].contiguous().to(pvgnn.device)

            if use_nesymres:
                seq = batch[1].to(pvgnn.device)
            else:
                seq = batch[3].to(pvgnn.device)

            pvgnn.optimizer.zero_grad()

            prediction = pvgnn(seq, points)
            logits = prediction["policy"].permute(1, 0, 2).contiguous().view(-1, prediction["policy"].shape[-1])
            predictions = logits.argmax(dim=1)
            acc_mask = targets != 0

            loss = ec_loss(logits, targets)
            accuracy = (predictions[acc_mask] == targets[acc_mask]).float().mean()

            loss.backward()
            #T.nn.utils.clip_grad_norm_(pvgnn.parameters(), max_norm=1.0)
            pvgnn.optimizer.step()

            total_loss += loss.detach().item()
            total_accuracy += accuracy.detach().item()

            batch_bar.set_postfix({
                "Loss": f"{loss.detach().item():.4f}",
                "Accuracy": f"{accuracy.detach().item(): .4f},",
                "Avg Loss": f"{total_loss / (batch_idx + 1): .4f},",
                "Avg Acc": f"{total_accuracy / (batch_idx + 1): .4f},"
            })

            del loss
            del predictions

        batch_bar.close()

        avg_loss = total_loss / len(loader_train)
        avg_accuracy = total_accuracy / len(loader_train)

        tqdm.write(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {avg_loss:.4f} | Accuracy: {avg_accuracy:.4f}"
        )

        visualizer.add_loss(epoch + 1, avg_loss, 'Train')
        visualizer.add_accuracy(epoch + 1, avg_accuracy, 'Train')

        if (epoch + 1) % cfg.val_interval == 0:
            pvgnn.eval()
            eval_bar = tqdm(loader_val, desc=f"Eval Epoch {epoch + 1}", position=2, leave=False)
            with T.no_grad():
                for batch_idx, batch in enumerate(eval_bar):
                    if batch is None:
                        print("Skipped batch")
                        continue

                    targets = batch[1][:, 1:].contiguous().view(-1).long().to(pvgnn.device)
                    points = batch[0].contiguous().to(pvgnn.device)

                    if use_nesymres:
                        seq = batch[1].to(pvgnn.device)
                    else:
                        seq = batch[3].to(pvgnn.device)

                    prediction = pvgnn(seq, points)
                    logits = prediction["policy"].permute(1, 0, 2).contiguous().view(-1, prediction["policy"].shape[-1])
                    predictions = logits.argmax(dim=1)
                    acc_mask = targets != 0

                    loss_val = ec_loss(logits, targets)
                    accuracy_val = (predictions[acc_mask] == targets[acc_mask]).float().mean()

                    total_loss_val += loss_val.item()
                    total_accuracy_val += accuracy_val.item()

                    eval_bar.set_postfix({
                        "Loss": f"{loss_val.item():.4f}",
                        "Accuracy": f"{accuracy_val.item():.4f}"
                    })

            eval_bar.close()

            avg_val_loss = total_loss_val / len(loader_val)
            avg_accuracy_val = total_accuracy_val / len(loader_val)
            tqdm.write(
                f"Validation Epoch {epoch + 1}/{epochs} | "
                f"Loss: {avg_val_loss:.4f} | Accuracy: {avg_accuracy_val:.4f}"
            )

            visualizer.add_loss(epoch + 1, avg_val_loss, 'Validation')
            visualizer.add_accuracy(epoch + 1, avg_accuracy_val, 'Validation')
            visualizer.plot_loss()
            visualizer.plot_accuracy()
            visualizer.save_stats()

            if avg_val_loss < best_loss_val:
                best_loss_val = avg_val_loss
                myUtils.save_model_by_loss(pvgnn, model_path, f"{model_name}_checkpoint", avg_val_loss, 0, [])
                current_save += 1

            pvgnn.train()


if __name__ == "__main__":
    main()