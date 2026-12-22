#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import yaml
import json
import argparse
from tqdm import tqdm
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import random
import numpy as np
import torch
import torch.optim as optim
from utility import Datasets
import models
import ipdb
import math
from grpo_trainer import GRPOTrainer
import copy
import wandb
from torch.utils.data import Subset, DataLoader

def build_sub_train_loader(dataset, ratio, batch_size, shuffle=True):
    full_ds = dataset.train_loader.dataset
    n = len(full_ds)
    k = int(n * ratio)

    indices = torch.randperm(n)[:k]
    sub_ds = Subset(full_ds, indices)

    return DataLoader(
        sub_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=dataset.train_loader.num_workers,
        collate_fn=dataset.train_loader.collate_fn,
        pin_memory=True
    )

def setup_seed(seed=2023):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_cmd():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", default="0",
                        type=str, help="which gpu to use")
    parser.add_argument("-d", "--dataset", default="spotify",
                        type=str, help="which dataset to use")
    parser.add_argument("-m", "--model", default="",
                        type=str, help="which model to use")
    parser.add_argument("-i", "--info", default="", type=str,
                        help="any auxilary info that will be appended to the log file name")
    parser.add_argument("-l", "--lr", default=1e-4,
                        type=float, help="Learning rate")
    parser.add_argument("-r", "--reg", default=1e-5,
                        type=float, help="weight decay")
    parser.add_argument("--end_weight", default=1,
                        type=float, help="end token loss decay")
    parser.add_argument("--length_reward", default=5,
                        type=float, help="reward of length")
    parser.add_argument("--target_len", default=0,
                        type=float, help="target bundel length")
    parser.add_argument("--limit_weight", default=5,
                        type=float, help="weight of limit length loss")
    parser.add_argument("--stage", default="input_len_1",
                        type=str, help="the valid data path")
    parser.add_argument("--rl_subsample", default=0.3,
                        type=float, help="the valid data path")
    parser.add_argument(
        "--weights",
        type=float,
        nargs=3,
        default=[1.0, 0.1, 10.0],
        metavar=("MODEL", "LEN", "JACCARD"),
        help="Reward weights: [model, length, jaccard]"
    )

    parser.add_argument("--item_augment", default="NA", type=str,
                        help="NA (No Augmentation), FD (Factor-wise Dropout), FN (Factor-wise Noise), MD (Modality-wise Noise)")
    parser.add_argument("--bundle_ratio", default=0.5, type=float,
                        help="the ratio of reserved items in a bundle, [0, 0.25, 0,5, 0.75, 1, 1.25, 1.5, 1.75, 2]")
    parser.add_argument("--bundle_augment", default="ID",
                        type=str, help="ID (Item Dropout), IR (Item Replacement)")
    parser.add_argument("--dropout_rate", default=0.2,
                        type=float, help="item-level dropout")
    parser.add_argument("--noise_weight", default=0.02,
                        type=float, help="item-level noise")
    parser.add_argument("--cl_temp", default=0.2, type=float,
                        help="tau for item-level contrastive learning")
    parser.add_argument("--cl_alpha", default=0, type=float,
                        help="alpha for item-level contrastive learning")
    parser.add_argument("--bundle_cl_temp", default=0.2, type=float,
                        help="tau for bundle-level contrastive learning")
    parser.add_argument("--bundle_cl_alpha", default=0.1, type=float,
                        help="alpha for bundle-level contrastive learning")
    parser.add_argument("--attention", default='', type=str,
                        help="wether to use layernorm or w_v")
    parser.add_argument("--trans_layer", default=1, type=int,
                        help="the number of layers for layernorm")
    parser.add_argument("--num_token", default=200, type=int,
                        help="the number of tokens (items in the bundle)")

    parser.add_argument("--input_num_item", default=1, type=int,
                        help="the number of items input in test")

    parser.add_argument("--seed", default=2023, type=int, help="")
    parser.add_argument("--epoch", default=-1, type=int, help="")

    args = parser.parse_args()
    return args


def main():
    conf = yaml.safe_load(open("./config.yaml"))
    print("load config file done!")

    paras = get_cmd().__dict__
    dataset_name = paras["dataset"]
    conf = conf[dataset_name]
    for p in paras:
        conf[p] = paras[p]

    os.environ['CUDA_VISIBLE_DEVICES'] = conf["gpu"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    conf["device"] = device

    setup_seed(conf["seed"])

    dataset = Datasets(conf)
    conf["num_users"] = dataset.num_users
    conf["num_bundles"] = dataset.num_bundles
    conf["num_items"] = dataset.num_items

    lr = paras['lr'] if "lr" in paras else conf['lrs'][0]
    l2_reg = paras['reg'] if "reg" in paras else conf['l2_regs'][0]
    embedding_size = paras['embedding_size'] if "embedding_size" in paras else conf['embedding_sizes'][0]
    num_layers = paras['num_layers'] if "num_layers" in paras else conf['num_layerss'][0]

    log_path = "./log/%s/%s" % (conf["dataset"], conf["model"])
    run_path = "./runs/%s/%s" % (conf["dataset"], conf["model"])
    checkpoint_model_path = "./checkpoints/%s/%s/model" % (
        conf["dataset"], conf["model"])
    checkpoint_conf_path = "./checkpoints/%s/%s/conf" % (
        conf["dataset"], conf["model"])
    if not os.path.isdir(run_path):
        os.makedirs(run_path)
    if not os.path.isdir(log_path):
        os.makedirs(log_path)
    if not os.path.isdir(checkpoint_model_path):
        os.makedirs(checkpoint_model_path)
    if not os.path.isdir(checkpoint_conf_path):
        os.makedirs(checkpoint_conf_path)

    conf["l2_reg"] = l2_reg
    conf["embedding_size"] = embedding_size

    settings = []
    if conf["info"] != "":
        settings += [conf["info"]]

    settings += ["Epoch%d" % (conf['epochs']), str(conf["batch_size_train"]),
                 str(lr), str(l2_reg), str(embedding_size),"reward_",str(conf['weights'])]

    conf["num_layers"] = num_layers

    setting = "_".join(settings)
    log_path = log_path + "/" + setting
    run_path = run_path + "/" + setting
    checkpoint_model_path = checkpoint_model_path + "/" + setting
    checkpoint_conf_path = checkpoint_conf_path + "/" + setting
    run = SummaryWriter(run_path)
    wandb.init(
        project=f"BundleLM-{conf['dataset']}",
        name=setting,
        config=conf
    )

    # 加载评估模型
    try:
        scorer_path = f"./checkpoints/{conf['dataset']}/reward_model/reward"
        reward_model = models.CLHE_ori(conf, dataset.graphs, dataset.features).to(device)
        pretrained_reward = torch.load(scorer_path)
        model_dict = reward_model.state_dict()
        shared_dict_target = {k: v for k, v in pretrained_reward.items()}
        model_dict.update(shared_dict_target)
        reward_model.load_state_dict(model_dict)
        print("load reward model done!")
    except:
        raise ValueError("Unimplemented reward model %s" % (conf["model"]))

    try:
        # 加载预训练模型 >>>>>>>>
        model = models.CLHE(conf, dataset.graphs, dataset.features, reward_model).to(device)
        pretrained_dict_target = torch.load(f"M1/{dataset_name}/CLHE/model/model_1")
        model_dict = model.state_dict()
        shared_dict_target = {k: v for k, v in pretrained_dict_target.items()}
        model_dict.update(shared_dict_target)
        model.load_state_dict(model_dict)
        print(f"load model{dataset_name}")
        # <<<<<<<<<<<<<
        # 直接训练
        # model = getattr(models, conf['model'])(
        #     conf, dataset.graphs, dataset.features).to(device)
    except:
        raise ValueError("Unimplemented model %s" % (conf["model"]))

    with open(log_path, "a") as log:
        log.write(f"{conf}\n")
        print(conf)
    ref_model = copy.deepcopy(model)
    optimizer = optim.Adam(model.parameters(), lr=lr,
                           weight_decay=conf["l2_reg"])
    # ipdb.set_trace()
    # batch_cnt = len(dataset.train_loader)
    # test_interval_bs = int(batch_cnt * conf["test_interval"])

    best_metrics, best_perform = init_best_metrics(conf)
    best_epoch = 0
    setup_seed(conf["seed"])
    num_epoch = conf['epochs'] if conf['epoch'] == -1 else conf["epoch"]
    grpo_trainer = GRPOTrainer(model, ref_model, reward_model, conf)
    torch.autograd.set_detect_anomaly(True)
    patience = 10
    no_improve_cnt = 0

    # metrics = {}
    # metrics["val"] = test(model, reward_model, dataset.val_loader, conf, 0, dataset_name, "val")
    # metrics["test"] = test(model, reward_model, dataset.test_loader, conf, 0, dataset_name, "test")
    # metrics["val"].pop("val_preds")
    # test_preds = metrics["test"].pop("val_preds")  # 提取并删除，以防污染 log
    # best_metrics, best_perform, best_epoch, is_better = log_metrics(
    #     conf, model, metrics, run, log_path, checkpoint_model_path, checkpoint_conf_path, 0,
    #     0, best_metrics, best_perform, best_epoch, test_preds)

    for epoch in range(num_epoch):
        # epoch_anchor = epoch * batch_cnt
        model.train(True)

        if conf.get("rl_subsample", 1.0) < 1.0:
            train_loader = build_sub_train_loader(
                dataset,
                ratio=conf["rl_subsample"],
                batch_size=conf["batch_size_train"],
                shuffle=True
            )
        else:
            train_loader = dataset.train_loader

        batch_cnt = len(train_loader)
        test_interval_bs = max(1, int(batch_cnt * conf["test_interval"]))
        epoch_anchor = epoch * batch_cnt

        pbar = tqdm(enumerate(train_loader),
                    total=len(train_loader))
        avg_losses = {}


        for batch_i, batch in pbar:
            model.train(True)
            optimizer.zero_grad()
            batch = [x.to(device) for x in batch]
            batch_anchor = epoch_anchor + batch_i

            losses = grpo_trainer.grpo_loss(batch)

            losses['loss'].backward(retain_graph=False)
            optimizer.step()

            reward_dict = losses.get('reward_dict', None)

            for l,v in losses.items():
                if not torch.is_tensor(v):
                    continue
                if l not in avg_losses:
                    avg_losses[l] = [losses[l].detach().cpu().item()]
                else:
                    avg_losses[l].append(losses[l].detach().cpu().item())

            pbar.set_description(
                "epoch: %d, " % epoch + ", ".join([
                    "%s: %.5f" % (l, v.detach().item())
                    for l, v in losses.items() if torch.is_tensor(v)
                ])
            )

            if reward_dict is not None:
                for k, v in reward_dict.items():
                    if torch.is_tensor(v):
                        run.add_scalar(f"reward/{k}", v.mean().detach().cpu().item(), batch_anchor)
                        wandb.log({f"reward/{k}": v.mean().detach().cpu().item(), "step": batch_anchor})
                    else:
                        run.add_scalar(f"reward/{k}", float(v), batch_anchor)
                        wandb.log({f"reward/{k}": float(v), "step": batch_anchor})

            if (batch_anchor + 1) % test_interval_bs == 0:
                metrics = {}
                # test(model, dataset.val_loader, conf, epoch)
                # test(model, dataset.test_loader, conf, epoch)
                metrics["val"] = test(model, reward_model, dataset.val_loader, conf, epoch, dataset_name, "val")
                metrics["test"] = test(model, reward_model, dataset.test_loader, conf, epoch, dataset_name, "test")
                metrics["val"].pop("val_preds")
                test_preds = metrics["test"].pop("val_preds")  # 提取并删除，以防污染 log
                best_metrics, best_perform, best_epoch, is_better = log_metrics(
                    conf, model, metrics, run, log_path, checkpoint_model_path, checkpoint_conf_path, epoch,
                    batch_anchor, best_metrics, best_perform, best_epoch, test_preds)
                if is_better:
                    no_improve_cnt = 0
                else:
                    no_improve_cnt += 1
        if no_improve_cnt >= patience:
            print(f"Early stopping at epoch {epoch}, best epoch {best_epoch}")
            return

        for l in avg_losses:
            run.add_scalar(l, np.mean(avg_losses[l]), epoch)
            wandb.log({l: np.mean(avg_losses[l]), "epoch": epoch})



        avg_losses = {}


def init_best_metrics(conf):
    best_metrics = {"val": {}, "test": {}}
    best_perform = {"val": {}, "test": {}}
    for key in best_metrics:
        best_metrics[key]["ppl"] = float("inf")
        best_metrics[key]["BLEU"] = 0.0
        best_metrics[key]["BLEU_multi"] = 0.0
        best_metrics[key]["BLEU_single"] = 0.0
        best_metrics[key]["Reward"] = 0.0
        best_metrics[key]["HitCount"] = 0.0
        best_metrics[key]["HitRate"] = 0.0
        best_metrics[key]["HitRecall"] = 0.0
        best_metrics[key]["HitPrecision"] = 0.0
    return best_metrics, best_perform


def write_log(run, log_path, step, metrics):
    curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    val_scores = metrics["val"]
    test_scores = metrics["test"]

    for m in val_scores:
        run.add_scalar(f"{m}/Val", val_scores[m], step)
        run.add_scalar(f"{m}/Test", test_scores[m], step)
        wandb.log({
            f"{m}/Val": val_scores[m],
            f"{m}/Test": test_scores[m],
            "step": step
        })

    val_str = f"{curr_time}, Val: ppl: {val_scores['ppl']:.4f}, BLEU_single: {val_scores['BLEU_single']}, BLEU_multi: {val_scores['BLEU_multi']}, HitCount: {val_scores['HitCount']:.4f}, HitRate: {val_scores['HitRate']:.4f}, HitRecall: {val_scores['HitRecall']:.4f}, HitPrecision: {val_scores['HitPrecision']:.4f}, Reward: {val_scores['Reward']:.4f}"
    test_str = f"{curr_time}, Test: ppl: {test_scores['ppl']:.4f}, BLEU_single: {test_scores['BLEU_single']}, BLEU_multi: {test_scores['BLEU_multi']}, HitCount: {test_scores['HitCount']:.4f}, HitRate: {test_scores['HitRate']:.4f}, HitRecall: {test_scores['HitRecall']:.4f}, HitPrecision: {test_scores['HitPrecision']:.4f}, Reward: {test_scores['Reward']:.4f}"
    with open(log_path, "a") as log:
        log.write(val_str + "\n")
        log.write(test_str + "\n")
    print(val_str)
    print(test_str)


def log_metrics(conf, model, metrics, run, log_path, checkpoint_model_path, checkpoint_conf_path, epoch, batch_anchor, best_metrics, best_perform, best_epoch, test_preds):
    write_log(run, log_path, batch_anchor, metrics)
    log = open(log_path, "a")

    # is_better = metrics["val"]["ppl"] < best_metrics["val"]["ppl"] and metrics["val"]["BLEU"] > best_metrics["val"]["BLEU"]
    is_better = metrics["val"]["BLEU"] > best_metrics["val"][
        "BLEU"]
    if is_better:
        torch.save(model.state_dict(), checkpoint_model_path)
        dump_conf = dict(conf)
        del dump_conf["device"]
        json.dump(dump_conf, open(checkpoint_conf_path, "w"))
        best_epoch = epoch
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for key in best_metrics:
            best_metrics[key]["ppl"] = metrics[key]["ppl"]
            best_metrics[key]["BLEU"] = metrics[key]["BLEU"]
            best_metrics[key]["BLEU_single"] = metrics[key]["BLEU_single"]
            best_metrics[key]["BLEU_multi"] = metrics[key]["BLEU_multi"]
            best_metrics[key]["Reward"] = metrics[key]["Reward"]
            best_metrics[key]["HitCount"] = metrics[key]["HitCount"]
            best_metrics[key]["HitRate"] = metrics[key]["HitRate"]
            best_metrics[key]["HitRecall"] = metrics[key]["HitRecall"]
            best_metrics[key]["HitPrecision"] = metrics[key]["HitPrecision"]
            best_perform[key] = f"{curr_time}, Best in epoch {best_epoch}: PPL={best_metrics[key]['ppl']:.4f}, BLEU_single={best_metrics[key]['BLEU_single']}, BLEU_multi={best_metrics[key]['BLEU_multi']}, HitCount={best_metrics[key]['HitCount']:.4f}, HitRate={best_metrics[key]['HitRate']:.4f}, HitRecall={best_metrics[key]['HitRecall']:.4f}, HitPrecision={best_metrics[key]['HitPrecision']:.4f}, Reward={best_metrics[key]['Reward']:.4f}"
            print(best_perform[key])
            log.write(best_perform[key] + "\n")
        # pred_save_path = f"./saved_preds/{conf['dataset']}/best_pred_end_weight_{conf['end_weight']}_length_reward{conf['length_reward']}_limit_weight_{conf['limit_weight']}.json"
        # os.makedirs(os.path.dirname(pred_save_path), exist_ok=True)
        # with open(pred_save_path, 'w') as f_pred:
        #     json.dump(test_preds, f_pred)

    log.close()
    return best_metrics, best_perform, best_epoch, is_better


def test(model, reward_model, dataloader, conf, epoch, dataset_name, stage):
    tmp_metrics = {}
    for m in ["ppl", "BLEU"]:
        tmp_metrics[m] = []


    device = conf["device"]
    model.eval()
    reward_model.eval()
    rs = model.propagate()
    pbar = tqdm(dataloader, total=len(dataloader))
    total_tokens = 0
    total_nll = 0
    all_preds = []
    all_gts = []
    rewards = []

    with torch.no_grad():
        for index, b_i_input, seq_b_i_input, seq_b_i_gt, seq_full in pbar:
            index = index.to(device)
            b_i_input = b_i_input.to(device)
            seq_b_i_input = seq_b_i_input.to(device)
            seq_full_device = seq_full.to(device)

            nll, n_token = model.ppl(seq_full_device)
            total_nll += nll
            total_tokens += n_token
            if dataset_name.startswith("spotify_dense"):
                max_gen_len = 40
            else:
                max_len_map = {
                    "spotify": 40,
                    "spotify_sparse": 40,
                    "spotify_40": 40,
                    "spotify_50": 50,
                    "spotify_60": 60,
                    "spotify_90": 90,
                    "pog_dense": 7,
                    "food": 10
                }
                max_gen_len = max_len_map.get(dataset_name)
                if max_gen_len is None:
                    raise ValueError(f"Unknown dataset: {dataset_name}")
            # auto regressive >>>>
            pred_bundle = model.generate_bundle(
                rs, (index, b_i_input, seq_b_i_input), max_gen_len)
            all_preds.extend(pred_bundle.tolist())
            all_gts.extend(seq_b_i_gt.tolist())
            rewards.append(score_bundles_with_reward(reward_model, pred_bundle, seq_full_device, conf, device))



    metrics = {
        "ppl": math.exp(total_nll / total_tokens) if total_tokens > 0 else float("inf"),
        "BLEU": 0,
        "BLEU_multi": 0,
        "BLEU_single": 0,
        "HitCount": 0,
        "HitRate": 0,
        "HitRecall": 0,
        "HitPrecision": 0,
        "Reward": 0
    }
    ref_path = os.path.join(conf['data_path'], conf['dataset'], f"ref_bundle_{stage}_seed{conf['seed']}_{conf['input_num_item']}.json")
    with open(ref_path, 'r') as f:
        references = json.load(f)
    bleu_scores_multi = compute_bleu_from_memory(conf, all_preds, references, pad_token=conf["num_items"]+1, end_token=conf["num_items"])
    bleu_single = compute_bleu_from_gt(conf, all_preds, all_gts, pad_token=conf["num_items"] + 1, end_token=conf["num_items"])
    metrics["BLEU_multi"] = bleu_scores_multi["BLEU"]
    metrics["BLEU_single"] = bleu_single["BLEU"]
    metrics["BLEU"] = metrics["BLEU_multi"]
    metrics.update(compute_hit_metrics(conf, all_preds, all_gts, pad_token=conf["num_items"] + 1, end_token=conf["num_items"]))
    metrics["val_preds"] = all_preds  # 添加预测结果供后续保存
    metrics["Reward"] = torch.stack(rewards).mean().item() if rewards else 0.0


    return metrics


def compute_bleu_from_memory(conf, pred_bundles, references, pad_token, end_token, max_bleu_n=4):
    from collections import defaultdict

    def jaccard_similarity(set1, set2):
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0

    scores = defaultdict(list)

    for idx, pred in enumerate(pred_bundles):

        input_len = conf["input_num_item"]
        vals = pred[0:input_len].tolist() if isinstance(pred[0:input_len], torch.Tensor) else pred[0:input_len]
        ref_key = ",".join(map(str, vals))

        # 处理剩余预测项
        pred = pred[input_len:]
        pred = [x.item() if isinstance(x, torch.Tensor) else x for x in pred]
        pred = [x for x in pred if x != pad_token and x != end_token]
        ref_bundles = references.get(ref_key, [])  # List[List[item]]

        pred_set = set(pred)
        best_sim = 0.0
        for ref in ref_bundles:
            ref_set = set(ref)
            sim = jaccard_similarity(pred_set, ref_set)
            best_sim = max(best_sim, sim)
        scores["BLEU"].append(best_sim)

    avg_scores = {
        "BLEU": sum(scores["BLEU"]) / len(scores["BLEU"]) if scores["BLEU"] else 0.0,
    }
    return avg_scores


def compute_bleu_from_gt(conf, pred_bundles, gt_bundles, pad_token, end_token):
    def jaccard_similarity(set1, set2):
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0

    scores = []
    input_len = conf["input_num_item"]

    for pred, gt in zip(pred_bundles, gt_bundles):
        pred_remain = pred[input_len:]
        pred_remain = [
            x for x in pred_remain
            if x != pad_token and x != end_token
        ]

        gt = [
            x for x in gt
            if x != pad_token and x != end_token
        ]

        pred_set = set(pred_remain)
        gt_set = set(gt)
        scores.append(jaccard_similarity(pred_set, gt_set))

    return {
        "BLEU": sum(scores) / len(scores) if scores else 0.0
    }


def compute_hit_metrics(conf, pred_bundles, gt_bundles, pad_token, end_token):
    input_len = conf["input_num_item"]
    hit_counts, hit_recalls, hit_precisions = [], [], []

    for pred, gt in zip(pred_bundles, gt_bundles):
        pred_items = [
            x for x in pred[input_len:]
            if x != pad_token and x != end_token
        ]
        gt_items = [
            x for x in gt
            if x != pad_token and x != end_token
        ]

        pred_set = set(pred_items)
        gt_set = set(gt_items)
        hit_count = len(pred_set & gt_set)

        hit_counts.append(hit_count)
        hit_recalls.append(hit_count / len(gt_set) if gt_set else 0.0)
        hit_precisions.append(hit_count / len(pred_set) if pred_set else 0.0)

    return {
        "HitCount": sum(hit_counts) / len(hit_counts) if hit_counts else 0.0,
        "HitRate": sum(hit_recalls) / len(hit_recalls) if hit_recalls else 0.0,
        "HitRecall": sum(hit_recalls) / len(hit_recalls) if hit_recalls else 0.0,
        "HitPrecision": sum(hit_precisions) / len(hit_precisions) if hit_precisions else 0.0,
    }


def score_bundles_with_reward(reward_model, bundles, target, conf, device):
    cos_sim = reward_model.get_bundle_embedding_cos(bundles, target)
    return cos_sim.mean()


if __name__ == "__main__":
    main()
