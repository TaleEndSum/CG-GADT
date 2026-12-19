import warnings

warnings.simplefilter("ignore", UserWarning)
import re
import numpy as np
import pandas as pd
import random
import argparse
import os
import torch as t
import torch.nn
from torch_geometric.loader import NeighborLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import confusion_matrix, average_precision_score, f1_score, roc_auc_score
import config_load
from data_preprocess_cv import get_data, get_cell_line, CancerDataset as CancerDataset
from model import CGGADT
from CBFL import ClassBalancedFocalLoss


def arg_parse():
    parser = argparse.ArgumentParser(description="Train CGGADT arguments.")
    parser.add_argument(
        "-cv", "--cross_validation", dest="cv", help="use cross validation", action="store_true"
    )
    parser.add_argument("-g", "--gpu", dest="gpu", default=None)
    parser.add_argument(
        "-j", "--joint", dest="joint", help="to use joint data", action="store_true"
    )
    parser.add_argument("-l", "--load", dest="load", help="load data", action="store_true")
    parser.add_argument("-r", "--reverse", dest="reverse", action="store_true")
    parser.add_argument("--config", default="config.yaml", help="YAML settings")
    args = parser.parse_args()
    if not args.cv:
        parser.error("Use -cv to run the main cross-validation experiment.")
    return args


def drop_samples(dataset, fold, sample_neg=0.0, sample_pos=1.0, num_samples=0, random_seed=42):
    if sample_neg == 1 and sample_pos == 1:
        return []
    drop_neg = 1 - sample_neg
    drop_pos = 1 - sample_pos
    splitted_idx = dataset.get_idx_split(fold)
    train_idx = splitted_idx["train"]
    drop_neg_idx, drop_pos_idx = [], []
    for i in train_idx:
        if dataset[0].y[i][0]:
            drop_neg_idx.append(i.item())
        if dataset[0].y[i][1]:
            drop_pos_idx.append(i.item())
    num_neg_samples = len(drop_neg_idx)
    num_pos_samples = len(drop_pos_idx)
    random.seed(random_seed)
    if num_samples:
        num_neg = int(num_samples * num_neg_samples / (num_neg_samples + num_pos_samples))
        num_pos = num_samples - num_neg
        drop_neg_idx = random.sample(drop_neg_idx, num_neg_samples - num_neg)
        drop_pos_idx = random.sample(drop_pos_idx, num_pos_samples - num_pos)
    else:
        drop_neg_idx = random.sample(drop_neg_idx, int(num_neg_samples * drop_neg))
        drop_pos_idx = random.sample(drop_pos_idx, int(num_pos_samples * drop_pos))
    drop_idx = drop_neg_idx + drop_pos_idx
    print(
        f"Negatives: {num_neg_samples - len(drop_neg_idx)}, Positives: {num_pos_samples - len(drop_pos_idx)}"
    )
    dataset[0].train_mask[drop_idx, fold] = False

    return drop_idx


def get_model(params, dataset, args):
    if params["model"] == "CGGADT":
        model = CGGADT(
            dataset["ppi"].num_node_features,
            hidden_channels=params["hidden_channels"],
            heads=params["heads"],
            drop_rate=params["drop_rate"],
            hic_attn_drop_rate=params["ppi_attn_drop"],
            ppi_attn_drop_rate=params["ppi_attn_drop"],
            edge_dim=dataset["hic"][0].edge_dim,
            residual=True,
            devices_available=params["device"],
        )
    else:
        raise ValueError(f"Model {params['model']} is not supported or has been removed.")

    return model


def get_training_modules(params, dataset, args, pred=False):
    loss_func = ClassBalancedFocalLoss(gamma=1.5, beta=0.999)

    fold = params["fold"]

    params["sample_neg"] = 1.0 if pred else params["sample_neg"]
    print(
        "Drop ",
        1 - params["sample_neg"],
        "of negative train samples and ",
        1 - params["sample_pos"],
        "of positive train samples",
    )
    if isinstance(dataset, dict):
        drop_idx = drop_samples(
            dataset["hic"],
            fold,
            sample_neg=params["sample_neg"],
            sample_pos=params["sample_pos"],
            random_seed=params["random_seed"],
        )
    else:
        drop_idx = drop_samples(
            dataset,
            fold,
            sample_neg=params["sample_neg"],
            sample_pos=params["sample_pos"],
            random_seed=params["random_seed"],
        )

    print("params['sample_rate'] value:", params["sample_rate"])

    if params["sample_rate"] < 1:
        print("Drop ", (1 - params["sample_rate"]), "of train samples")
        drop_idx += drop_samples(
            dataset, fold, params["sample_rate"], params["sample_rate"], params["random_seed"]
        )
    elif params["sample_rate"] > 1:
        print(f"Sample {params['sample_rate']} train samples")
        drop_idx = drop_samples(
            dataset, fold, num_samples=params["sample_rate"], random_seed=params["random_seed"]
        )

    neighbors = params["neighbors"]

    if params["graph"] == "dual":
        params["model"] = "CGGADT"

    data_list = (
        [dataset["hic"][0], dataset["ppi"][0]] if params["graph"] == "dual" else [dataset[0]]
    )

    model = get_model(params, dataset, args)

    loader_list, valid_loader_list, test_loader_list, unknown_loader_list = [], [], [], []

    for data in data_list:
        data.edge_index = data.edge_index.contiguous()
        data.x = data.x.contiguous()
        if hasattr(data, "edge_attr"):
            data.edge_attr = data.edge_attr.contiguous()

        if pred:
            input_nodes = (
                data.train_mask[:, fold] + data.valid_mask[:, fold] + data.test_mask
            ).contiguous()
            loader_list.append(
                NeighborLoader(
                    data,
                    num_neighbors=neighbors,
                    batch_size=params["batch_size"],
                    subgraph_type="induced",
                    input_nodes=input_nodes,
                    shuffle=False if params["graph"] == "dual" else True,
                )
            )
        else:
            input_nodes_train = data.train_mask[:, fold].contiguous()
            input_nodes_valid = data.valid_mask[:, fold].contiguous()
            input_nodes_test = data.test_mask.contiguous()

            loader_list.append(
                NeighborLoader(
                    data,
                    num_neighbors=neighbors,
                    batch_size=params["batch_size"],
                    subgraph_type="induced",
                    input_nodes=input_nodes_train,
                    shuffle=False if params["graph"] == "dual" else True,
                )
            )
            valid_loader_list.append(
                NeighborLoader(
                    data,
                    num_neighbors=neighbors,
                    batch_size=params["batch_size"],
                    subgraph_type="induced",
                    input_nodes=input_nodes_valid,
                    shuffle=False if params["graph"] == "dual" else True,
                )
            )
            test_loader_list.append(
                NeighborLoader(
                    data,
                    num_neighbors=neighbors,
                    batch_size=params["batch_size"],
                    subgraph_type="induced",
                    input_nodes=input_nodes_test,
                )
            )

        input_nodes_unknown = data.unlabeled_mask.contiguous()
        unknown_loader_list.append(
            NeighborLoader(
                data,
                num_neighbors=neighbors,
                batch_size=params["batch_size"],
                subgraph_type="induced",
                input_nodes=input_nodes_unknown,
            )
        )

    optimizer = t.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )

    num_training_steps = (
        sum(data_list[0].train_mask[:, fold]) / params["batch_size"] * params["num_epochs"]
    )
    warmup_steps = 0.2 * num_training_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_training_steps
    )

    modules = {
        "dataset": dataset,
        "model": model,
        "loss_func": loss_func,
        "train_loader_list": loader_list,
        "valid_loader_list": valid_loader_list,
        "test_loader_list": test_loader_list,
        "unknown_loader_list": unknown_loader_list,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "drop_idx": drop_idx,
    }

    return modules


def calculate_metrics(y_true, y_pred, y_score):
    num_correct = np.equal(y_true, y_pred).sum()
    acc = num_correct / y_true.shape[0]
    cf_matrix = confusion_matrix(y_true=y_true, y_pred=y_pred, labels=[0.0, 1.0])
    auprc = average_precision_score(y_true=y_true, y_score=y_score)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_score)

    return acc, cf_matrix, auprc, f1, auc


def score_avg_perfomance(train_result, score_col, logfile):
    folds = len(score_col)
    y_true = train_result["Label"]
    y_score = train_result["avg_score"]
    y_pred = train_result["pred_label"]
    acc, cf_matrix, auprc, f1, auc = calculate_metrics(
        y_true.to_numpy(), y_pred.to_numpy(), y_score.to_numpy()
    )
    tp = cf_matrix[1, 1]
    with open(logfile, "a") as f:
        print(
            f"{folds}-folds AUPRC:{auprc:.4f}, AUROC:{auc:.4f}, ACC:{acc:.4f}, F1:{f1:.4f}, TP:{tp:.1f}",
            file=f,
            flush=True,
        )


def train(
    model,
    fold,
    train_loader_list,
    valid_loader_list,
    optimizer,
    devices,
    scheduler=None,
    loss_func=None,
):
    model.train()
    tot_loss = 0
    acc = 0
    data = None
    out = None
    steps = 0

    for data in zip(*train_loader_list):
        steps = steps + 1

        optimizer.zero_grad()
        size = data[0].batch_size

        out = model(data)
        out = out[:size]
        true_lab = data[0].y[:size][:, 1].to(devices)
        out = out.view(-1)
        loss = loss_func(out, true_lab.float())

        del out, true_lab
        loss.backward()
        tot_loss = tot_loss + loss.item()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
    tot_loss = tot_loss / steps

    model.eval()
    y_true = np.array([])
    y_score = np.array([])
    train_correct = 0
    num_train = 0
    for data in zip(*train_loader_list):
        size = data[0].batch_size
        with torch.no_grad():
            out = model(data)
            out = out[:size]
        true_lab = data[0].y[:size][:, 1].to(devices)
        out = out.view(-1)
        pred_lab = t.zeros(size, device=out.device)
        pred_lab[out > 0.5] = 1
        pred_lab = pred_lab.to(devices)
        train_correct += t.eq(pred_lab, true_lab).sum().float()
        num_train += size
        train_mask = data[0].train_mask[:size, fold]
        if y_score.size == 0:
            y_score = out[train_mask[:size]].cpu().detach()
        else:
            y_score = np.append(y_score, out.cpu().detach(), axis=0)
        y_true = np.append(y_true, true_lab.cpu().detach().numpy())

    train_acc = (train_correct / num_train).cpu().detach().numpy()
    train_auprc = average_precision_score(y_true=y_true, y_score=y_score)
    train_auc = roc_auc_score(y_true, y_score)
    print(f"Train AUPRC: {train_auprc:.4f}, AUROC: {train_auc:.4f}, ACC: {train_acc:.4f}")

    y_true = np.array([])
    y_pred = np.array([])
    y_score = np.array([])
    valid_loss = 0
    steps = 0
    for data in zip(*valid_loader_list):
        steps = steps + 1
        size = data[0].batch_size
        with torch.no_grad():
            out = model(data)
            out = out[:size]
        true_lab = data[0].y[:size][:, 1].to(devices)
        out = out.view(-1)
        pred_lab = t.zeros(size, device=out.device)
        pred_lab[out > 0.5] = 1
        pred_lab = pred_lab.to(devices)
        y_pred = np.append(y_pred, pred_lab.cpu().detach().numpy())
        if y_score.size == 0:
            y_score = out.cpu().detach()
        else:
            y_score = np.append(y_score, out.cpu().detach(), axis=0)
        y_true = np.append(y_true, true_lab.cpu().detach().numpy())
        valid_loss = valid_loss + loss_func(out, true_lab.float()).item()

    valid_loss = valid_loss / steps
    acc, cf_matrix, auprc, f1, auc = calculate_metrics(y_true, y_pred, y_score)

    return tot_loss, valid_loss, acc, cf_matrix, auprc, f1, auc, train_auprc, train_auc, train_acc


def train_model(modules, params, log_name, fold, head_info=False):
    """Track validation AP and serialize the training checkpoint at the end of the fold."""
    fold = params["fold"]
    logfile = params["logfile"]
    devices = params["device"]
    dataset = modules["dataset"]
    model = modules["model"]
    loader_list = modules["train_loader_list"]
    valid_loader_list = modules["valid_loader_list"]
    optimizer = modules["optimizer"]
    scheduler = modules["scheduler"]
    loss_func = modules["loss_func"]

    if isinstance(dataset, dict):
        data = dataset["ppi"][0]

    else:
        data = dataset[0]

    if head_info:
        config_load.print_config(logfile, params)
        with open(logfile, "a") as f:
            print(
                "Model: CGGADT\nTrain/Valid/Test: ",
                data.train_mask[:, fold].sum(),
                data.valid_mask[:, fold].sum(),
                data.test_mask.sum(),
                file=f,
                flush=True,
            )

    if head_info:
        with open(logfile, "a") as f:
            print(model, file=f, flush=True)

    if params["wandb"]:
        import wandb

        wandb.init(
            project=params["project"], config=params, settings=wandb.Settings(start_method="fork")
        )
        wandb.watch_called = False
        wandb.watch(model, log="all")

    print("Start Training")

    vmax_auprc = 0
    trigger_times = 0

    for epoch in range(params["num_epochs"]):
        (
            train_loss,
            valid_loss,
            acc,
            cf_matrix,
            auprc,
            f1,
            auc,
            train_auprc,
            train_auc,
            train_acc,
        ) = train(
            model, fold, loader_list, valid_loader_list, optimizer, devices, scheduler, loss_func
        )

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch: {epoch}, Train loss: {train_loss:.4f}, Acc: {acc:.4f}, "
                f"Auprc: {auprc:.4f}, TP: {cf_matrix[1, 1]}, F1: {f1:.4f}, Auroc: {auc:.4f}"
            )

        if params["wandb"]:
            wandb.log(
                {
                    "loss_epoch": train_loss,
                    "loss": valid_loss,
                    "Acc": acc,
                    "AUPRC": auprc,
                    "True_negative:": cf_matrix[0, 0],
                    "False_positive": cf_matrix[0, 1],
                    "False_negative": cf_matrix[1, 0],
                    "True_positive": cf_matrix[1, 1],
                    "auc": auc,
                    "f1 score": f1,
                    "train_auprc": train_auprc,
                    "train_auc": train_auc,
                    "train_acc": train_acc,
                }
            )

        if epoch >= params["num_epochs"] // 10:
            if auprc < vmax_auprc:
                trigger_times += 1
                if trigger_times == params["num_epochs"] // 5:
                    print("Early Stopping")
                    break
            else:
                trigger_times = 0
                vmax_auprc = auprc
                max_epoch = epoch
                best_acc = acc
                best_tp = cf_matrix[1, 1]
                best_auc = auc
                best_f1 = f1
                # Historical behavior: these state dictionaries reference live tensors.
                checkpoint = {
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                }

    if not os.path.exists(os.path.join(params["out_dir"], log_name)):
        os.makedirs(os.path.join(params["out_dir"], log_name), exist_ok=True)

    if params["wandb"]:
        run_name = re.findall(r"\d+", str(wandb.run.name))[0]
        model_dir = os.path.join(
            params["out_dir"], log_name, run_name + f"_{fold}_{vmax_auprc:.4f}_{best_tp}.pkl"
        )
    else:
        model_dir = os.path.join(
            params["out_dir"], log_name, f"{fold}_{vmax_auprc:.4f}_{best_auc:.4f}_{best_tp}.pkl"
        )

    t.save(checkpoint, model_dir)

    with open(logfile, "a") as f:
        if params["wandb"]:
            print(
                "{} epoch {}: AUPRC:{:.4f}, AUROC:{:.4f}, ACC:{:.4f}, F1:{:.4f}, TP:{:.1f}".format(
                    run_name, max_epoch, vmax_auprc, best_auc, best_acc, best_f1, best_tp
                ),
                file=f,
                flush=True,
            )
        else:
            print(
                "epoch {}: AUPRC:{:.4f}, AUROC:{:.4f}, ACC:{:.4f}, F1:{:.4f}, TP:{:.1f}".format(
                    max_epoch, vmax_auprc, best_auc, best_acc, best_f1, best_tp
                ),
                file=f,
                flush=True,
            )

    if isinstance(dataset, dict):
        dataset["hic"][0].train_mask[modules["drop_idx"], fold] = True
    else:
        dataset[0].train_mask[modules["drop_idx"], fold] = True

    if params["wandb"]:
        wandb.finish()

    return vmax_auprc, best_auc, best_acc, best_f1, best_tp, model_dir


def predict(model, loader_list, params, ckpt, labeled=True):
    """Return raw logits, historical class calls, labels and gene indices."""
    devices = params["device"]
    print(f"Loading model from {ckpt} ......")
    model.load_state_dict(t.load(ckpt)["state_dict"])
    model.eval()

    y_true = np.array([]) if labeled else None

    y_pred = np.array([])
    y_score = np.array([])
    y_index = np.array([])

    for data in zip(*loader_list):
        size = data[0].batch_size
        with t.no_grad():
            out = model(data)
            out = out[:size]
        out = t.squeeze(out)
        index = data[0].pos[:size]
        true_lab = data[0].y[:size][:, 1].to(devices) if labeled else None
        pred_lab = t.zeros(size, device=out.device)
        pred_lab[out > 0.5] = 1
        pred_lab = pred_lab.to(devices)
        if y_score.size == 0:
            y_score = out.cpu().detach().numpy()
        else:
            y_score = np.append(y_score, out.cpu().detach().numpy(), axis=0)
        y_pred = np.append(y_pred, pred_lab.cpu().detach().numpy())
        y_index = np.append(y_index, index.cpu().detach().numpy())

        y_true = np.append(y_true, true_lab.cpu().detach().numpy()) if labeled else None

    return y_score, y_pred, y_true, y_index


def pred_to_df(i, result, y_index, y_true, y_score):
    if i == 0:
        mid = (
            np.array([y_index, y_true, y_score]).T
            if y_true is not None
            else np.array([y_index, y_score]).T
        )
        result = pd.DataFrame(
            data=mid,
            columns=["gene_index", "Label", f"score_{i}"]
            if y_true is not None
            else ["gene_index", f"score_{i}"],
        )
    else:
        mid = np.array([y_index, y_score]).T
        mid = pd.DataFrame(data=mid, columns=["gene_index", f"score_{i}"])
        result = result.merge(mid)

    return result


def cv_train(args, configs, disturb=None):
    """Train and evaluate the folds using the original experiment protocol."""

    log_name = configs["log_name"]
    num_folds = configs["cv_folds"]

    dataset = (
        get_data(configs=configs, stable=configs["stable"])
        if disturb is None
        else get_data(configs=configs, stable=configs["stable"], disturb_list=disturb)
    )

    sum_auprc, sum_auc, sum_acc, sum_f1, sum_tp, train_result = [], [], [], [], [], []

    for j in range(configs["repeat"]):
        head_info = True if j == 0 else False

        for i in range(num_folds):
            if i != 0:
                head_info = False

            configs["fold"] = i

            modules = get_training_modules(configs, dataset, args)

            auprc, auc, acc, f1, tp, new_ckpt = train_model(
                modules,
                configs,
                log_name,
                i,
                head_info,
            )
            sum_auprc.append(auprc)
            sum_auc.append(auc)
            sum_acc.append(acc)
            sum_f1.append(f1)
            sum_tp.append(tp)

            y_score, y_pred, y_true, y_index = predict(
                modules["model"], modules["test_loader_list"], configs, new_ckpt
            )

            acc, cf_matrix, auprc, f1, auc = calculate_metrics(y_true, y_pred, y_score)

            tp = cf_matrix[1, 1]

            with open(configs["logfile"], "a") as f:
                print(
                    "Test AUPRC:{:.4f}, AUROC:{:.4f}, ACC:{:.4f}, F1:{:.4f}, TP:{:.1f}".format(
                        auprc, auc, acc, f1, tp
                    ),
                    file=f,
                    flush=True,
                )

            train_result = pred_to_df(i, train_result, y_index, y_true, y_score)

        score_col = [f"score_{i}" for i in range(num_folds)]
        train_result["avg_score"] = train_result[score_col].mean(axis=1)
        # Historical logit cutoff. Do not interpret as a probability cutoff.
        train_result["pred_label"] = train_result.apply(
            lambda x: 1 if x["avg_score"] > 0.5 else 0, axis=1
        )

        score_avg_perfomance(train_result, score_col, configs["logfile"])

    with open(configs["logfile"], "a") as f:
        print(
            "Avg AUPRC:{:.4f}±{:.4f}, AUC:{:.4f}±{:.4f}, ACC:{:.4f}±{:.4f}, F1:{:.4f}±{:.4f}, TP:{:.1f}±{:.1f}".format(
                np.average(sum_auprc),
                np.std(sum_auprc),
                np.average(sum_auc),
                np.std(sum_auc),
                np.average(sum_acc),
                np.std(sum_acc),
                np.average(sum_f1),
                np.std(sum_f1),
                np.average(sum_tp),
                np.std(sum_tp),
            ),
            file=f,
            flush=True,
        )


def main(args, configs):
    configs["log_name"] = f"{get_cell_line(configs['data_dir'])[1:]}_{configs['ppi']}"
    configs["logfile"] = os.path.join(configs["log_dir"], configs["log_name"] + ".txt")
    cv_train(args, configs)


if __name__ == "__main__":
    args = arg_parse()
    configs = config_load.get(args.config)
    gpu = f"cuda:{args.gpu}" if args.gpu else "cpu"
    configs["device"] = gpu
    # The source CLI uses -l to load stored masks and otherwise rebuilds the graphs.
    configs["load_data"] = args.load
    configs["joint"] = args.joint
    if args.reverse:
        configs["reverse"] = True
    main(args, configs)
