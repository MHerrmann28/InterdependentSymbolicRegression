from functools import partial
from torch.utils.data import DataLoader
from torch import set_float32_matmul_precision
import torch as T
from src.architectures.pvgnn import PVGNND
from Utils.visualize import Visualizer
import Utils.utils as myUtils
from tqdm import tqdm
from Utils.nesymres.data.data import InterdependentNesymresDataset, custom_interdep_collate_fn
from Utils.mathTree import MCTSTree
import hydra
from pathlib import Path
from torch_geometric.data import Batch


def create_dummy_data(cfg, device):
    max_batch_size = 80
    max_points = 800
    point_dim = 2
    #preorder = [1, 7, 4, 16, 25, 18, 16, 28, 4, 2]
    preorder = [1, 10, 19, 6, 5, 19, 28, 19, 7, 10, 19, 6, 5, 18, 7, 2]
    tree = MCTSTree(cfg.word2id, prefix_tokens=preorder, shallow=True)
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

    return dummy_graphs, dummy_points, dummy_points_2, T.tensor(preorder, dtype=T.long, device=device).repeat(max_batch_size, 1)


@hydra.main(version_base="1.3", config_path="../../../conf", config_name="training/p1/training_dep")
def main(cfg):
    current_save = 0
    model_name = cfg.model_name
    model_path = cfg.model_path
    set_float32_matmul_precision('high')
    visualizer = Visualizer(model_name, 'train', 'dual', save_dir=cfg.vis_path)
    pvgnnd = PVGNND(cfg.architecture)

    use_nesymres = cfg.architecture.use_nesymres

    train_path_ind = Path(hydra.utils.to_absolute_path(cfg.train_path_ind))
    train_path_dep = Path(hydra.utils.to_absolute_path(cfg.train_path_dep))
    val_path_ind = Path(hydra.utils.to_absolute_path(cfg.val_path_ind))
    val_path_dep = Path(hydra.utils.to_absolute_path(cfg.val_path_dep))

    dataset_train = InterdependentNesymresDataset(train_path_ind, train_path_dep, cfg.dataset_train_ind, cfg.dataset_train_dep)
    dataset_val = InterdependentNesymresDataset(val_path_ind, val_path_dep, cfg.dataset_val_ind, cfg.dataset_val_dep)

    loader_train = DataLoader(dataset_train, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=cfg.n_workers,
                              pin_memory=True, collate_fn=partial(custom_interdep_collate_fn,
                                                                  cfg_ind=cfg.dataset_train_ind,
                                                                  cfg_dep=cfg.dataset_train_dep,
                                                                  only_return_expr=True))

    loader_val = DataLoader(dataset_val, batch_size=cfg.batch_size, shuffle=False, drop_last=False, num_workers=cfg.n_workers,
                              pin_memory=True, collate_fn=partial(custom_interdep_collate_fn,
                                                                  cfg_ind=cfg.dataset_val_ind,
                                                                  cfg_dep=cfg.dataset_val_dep,
                                                                  only_return_expr=True))

    epochs = 25
    ec_loss = T.nn.CrossEntropyLoss(ignore_index=0)

    best_loss_val = float("inf")

    dummy_graphs, dummy_points, dummy_points_2, dummy_seq = create_dummy_data(cfg.dataset_train_dep, pvgnnd.device)
    pred = pvgnnd(dummy_graphs, dummy_points, dummy_points_2)
    loss = pred["policy"].sum() * 0
    loss.backward()
    pvgnnd.optimizer.zero_grad()

    for epoch in tqdm(range(epochs), desc="Training Progress", position=0, leave=True):
        pvgnnd.train()
        total_loss = 0.0
        total_accuracy = 0.0

        total_loss_val = 0.0
        total_accuracy_val = 0.0

        total_ind_samples = 0.0
        total_dep_samples = 0.0

        batch_bar = tqdm(loader_train, desc=f"Epoch {epoch + 1}/{epochs}", position=1, leave=False, dynamic_ncols=True)

        for batch_idx, batch in enumerate(batch_bar):
            if batch is None:
                print("Skipped batch")
                continue

            targets = batch[2][:, 1:].contiguous().view(-1).long().to(pvgnnd.device)
            points_ind = batch[0].contiguous().to(pvgnnd.device)
            points_dep = batch[1].contiguous().to(pvgnnd.device)

            total_ind_samples += points_ind.shape[2]
            total_dep_samples += points_dep.shape[2]

            if use_nesymres:
                seq = batch[2].to(pvgnnd.device)
            else:
                seq = batch[4].to(pvgnnd.device)

            pvgnnd.optimizer.zero_grad()

            prediction = pvgnnd(seq, points_ind, points_dep)
            logits = prediction["policy"].permute(1, 0, 2).contiguous().view(-1, prediction["policy"].shape[-1])
            predictions = logits.argmax(dim=1)
            acc_mask = targets != 0

            loss = ec_loss(logits, targets)
            accuracy = (predictions[acc_mask] == targets[acc_mask]).float().mean()

            loss.backward()
            #T.nn.utils.clip_grad_norm_(pvgnn.parameters(), max_norm=1.0)
            pvgnnd.optimizer.step()

            total_loss += loss.detach().item()
            total_accuracy += accuracy.detach().item()

            batch_bar.set_postfix({
                "Loss": f"{loss.detach().item():.4f}",
                "Accuracy": f"{accuracy.detach().item(): .4f}",
                "Avg Loss": f"{total_loss / (batch_idx + 1): .4f}",
                "Avg Acc": f"{total_accuracy / (batch_idx + 1): .4f}",
                "Avg Ind": f"{total_ind_samples / (batch_idx + 1): .4f}",
                "Avg Dep": f"{total_dep_samples / (batch_idx + 1): .4f}"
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
            pvgnnd.eval()
            eval_bar = tqdm(loader_val, desc=f"Eval Epoch {epoch + 1}", position=2, leave=False)
            with T.no_grad():
                for batch_idx, batch in enumerate(eval_bar):
                    if batch is None:
                        print("Skipped batch")
                        continue

                    targets = batch[2][:, 1:].contiguous().view(-1).long().to(pvgnnd.device)
                    points_ind = batch[0].contiguous().to(pvgnnd.device)
                    points_dep = batch[1].contiguous().to(pvgnnd.device)

                    if use_nesymres:
                        seq = batch[2].to(pvgnnd.device)
                    else:
                        seq = batch[4].to(pvgnnd.device)

                    prediction = pvgnnd(seq, points_ind, points_dep)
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
                myUtils.save_model_by_loss(pvgnnd, model_path, f"{model_name}_checkpoint", avg_val_loss, 0, [])
                current_save += 1

            pvgnnd.train()


if __name__ == "__main__":
    main()