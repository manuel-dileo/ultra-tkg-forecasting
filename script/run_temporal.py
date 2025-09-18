import os
import sys
import math
import pprint
from itertools import islice

import torch
import torch_geometric as pyg
from torch import optim
from torch import nn
from torch.nn import functional as F
from torch import distributed as dist
from torch.utils import data as torch_data
from torch_geometric.data import Data

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from ultra import tasks, util
from ultra.models import Ultra
import json
from functools import reduce


separator = ">" * 30
line = "-" * 30


def train_and_validate(cfg, model, train_data, valid_data, device, logger, filtered_data=None, batch_per_epoch=None):
    if cfg.train.num_epoch == 0:
        return

    world_size = util.get_world_size()
    rank = util.get_rank()

    train_triplets = torch.cat([train_data.target_edge_index, train_data.target_edge_type.unsqueeze(0),\
                                train_data.target_edge_ts.unsqueeze(0)]).t()
    sampler = torch_data.DistributedSampler(train_triplets, world_size, rank)
    train_loader = torch_data.DataLoader(train_triplets, cfg.train.batch_size, sampler=sampler)

    batch_per_epoch = batch_per_epoch or len(train_loader)

    cls = cfg.optimizer.pop("class")
    optimizer = getattr(optim, cls)(model.parameters(), **cfg.optimizer)
    num_params = sum(p.numel() for p in model.parameters())
    logger.warning(line)
    logger.warning(f"Number of parameters: {num_params}")

    if world_size > 1:
        parallel_model = nn.parallel.DistributedDataParallel(model, device_ids=[device])
    else:
        parallel_model = model

    step = math.ceil(cfg.train.num_epoch / 10)
    best_result = float("-inf")
    best_epoch = -1

    batch_id = 0
    for i in range(0, cfg.train.num_epoch, step):
        parallel_model.train()
        for epoch in range(i, min(cfg.train.num_epoch, i + step)):
            if util.get_rank() == 0:
                logger.warning(separator)
                logger.warning("Epoch %d begin" % epoch)

            losses = []
            sampler.set_epoch(epoch)
            for batch in islice(train_loader, batch_per_epoch):
                batch = tasks.negative_sampling_temporal(train_data, batch, cfg.task.num_negative, strict=cfg.task.strict_negative)
                pred = parallel_model(train_data, batch)
                target = torch.zeros_like(pred)
                target[:, 0] = 1
                loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
                neg_weight = torch.ones_like(pred)
                if cfg.task.adversarial_temperature > 0:
                    with torch.no_grad():
                        neg_weight[:, 1:] = F.softmax(pred[:, 1:] / cfg.task.adversarial_temperature, dim=-1)
                else:
                    neg_weight[:, 1:] = 1 / cfg.task.num_negative
                loss = (loss * neg_weight).sum(dim=-1) / neg_weight.sum(dim=-1)
                loss = loss.mean()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if util.get_rank() == 0 and batch_id % cfg.train.log_interval == 0:
                    logger.warning(separator)
                    logger.warning("binary cross entropy: %g" % loss)
                losses.append(loss.item())
                batch_id += 1

            if util.get_rank() == 0:
                avg_loss = sum(losses) / len(losses)
                logger.warning(separator)
                logger.warning("Epoch %d end" % epoch)
                logger.warning(line)
                logger.warning("average binary cross entropy: %g" % avg_loss)

        epoch = min(cfg.train.num_epoch, i + step)
        if rank == 0:
            logger.warning("Save checkpoint to model_epoch_%d.pth" % epoch)
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict()
            }
            torch.save(state, "model_epoch_%d.pth" % epoch)
        util.synchronize()

        if rank == 0:
            logger.warning(separator)
            logger.warning("Evaluate on valid")
        result = test(cfg, model, valid_data, filtered_data=filtered_data, device=device, logger=logger)
        if result > best_result:
            best_result = result
            best_epoch = epoch

    if rank == 0:
        logger.warning("Load checkpoint from model_epoch_%d.pth" % best_epoch)
    state = torch.load("model_epoch_%d.pth" % best_epoch, map_location=device)
    model.load_state_dict(state["model"])
    util.synchronize()

def train_and_validate_forecasting(cfg, model, train_data, valid_data, device, logger, filtered_data=None, batch_per_epoch=None):
    if cfg.train.num_epoch == 0:
        return

    world_size = util.get_world_size()
    rank = util.get_rank()

    unique_timestamps = torch.unique(train_data.edge_ts).tolist()
    #split = unique_timestamps[int(0.8*len(unique_timestamps))]
    #split = unique_timestamps[-1]

    cls = cfg.optimizer.pop("class")
    optimizer = getattr(optim, cls)(model.parameters(), **cfg.optimizer)
    num_params = sum(p.numel() for p in model.parameters())
    logger.warning(line)
    logger.warning(f"Number of parameters: {num_params}")

    if world_size > 1:
        parallel_model = nn.parallel.DistributedDataParallel(model, device_ids=[device])
    else:
        parallel_model = model

    last_snap = int(0.9*len(unique_timestamps))
    for split in [unique_timestamps[last_snap]]:

        train_mask = train_data.edge_ts < split
        future_mask = (train_data.target_edge_ts >= split) & (train_data.target_edge_ts < int(split + 0.1 * len(unique_timestamps)))

        train_triplets = torch.cat(
            [train_data.target_edge_index[:, future_mask], train_data.target_edge_type[future_mask].unsqueeze(0),\
             train_data.target_edge_ts[future_mask].unsqueeze(0)]).t()

        #train_data_snap = train_data.clone()
        train_data_snap = Data(edge_index=train_data.edge_index[:, train_mask], edge_type=train_data.edge_type[train_mask],
                               num_nodes=train_data.num_nodes, edge_ts = train_data.edge_ts[train_mask],
                               target_edge_ts = train_data.target_edge_ts[future_mask],
                               target_edge_index=train_data.target_edge_index[:, future_mask],
                               target_edge_type=train_data.target_edge_type[future_mask],
                               num_relations=train_data.num_relations,
                               relation_graph = train_data.relation_graph
                               )


        sampler = torch_data.DistributedSampler(train_triplets, world_size, rank)
        train_loader = torch_data.DataLoader(train_triplets, cfg.train.batch_size, sampler=sampler)

        batch_per_epoch = batch_per_epoch or len(train_loader)


        step = math.ceil(cfg.train.num_epoch / 10)
        best_result = float("-inf")
        best_epoch = -1

        batch_id = 0
        for i in range(0, cfg.train.num_epoch, step):
            parallel_model.train()
            for epoch in range(i, min(cfg.train.num_epoch, i + step)):
                if util.get_rank() == 0:
                    logger.warning(separator)
                    logger.warning("Epoch %d begin" % epoch)

                losses = []
                sampler.set_epoch(epoch)
                for batch in islice(train_loader, batch_per_epoch):
                    batch = tasks.negative_sampling_temporal(train_data_snap, batch, cfg.task.num_negative, strict=cfg.task.strict_negative, forecasting=cfg.task.forecasting)
                    pred = parallel_model(train_data_snap, batch)
                    target = torch.zeros_like(pred)
                    target[:, 0] = 1
                    loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
                    neg_weight = torch.ones_like(pred)
                    if cfg.task.adversarial_temperature > 0:
                        with torch.no_grad():
                            neg_weight[:, 1:] = F.softmax(pred[:, 1:] / cfg.task.adversarial_temperature, dim=-1)
                    else:
                        neg_weight[:, 1:] = 1 / cfg.task.num_negative
                    loss = (loss * neg_weight).sum(dim=-1) / neg_weight.sum(dim=-1)
                    loss = loss.mean()

                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()

                    if util.get_rank() == 0 and batch_id % cfg.train.log_interval == 0:
                        logger.warning(separator)
                        logger.warning("binary cross entropy: %g" % loss)
                    losses.append(loss.item())
                    batch_id += 1

                if util.get_rank() == 0:
                    avg_loss = sum(losses) / len(losses)
                    logger.warning(separator)
                    logger.warning("Epoch %d end" % epoch)
                    logger.warning(line)
                    logger.warning("average binary cross entropy: %g" % avg_loss)

            epoch = min(cfg.train.num_epoch, i + step)
            if rank == 0:
                logger.warning("Save checkpoint to model_epoch_%d.pth" % epoch)
                state = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict()
                }
                torch.save(state, "model_epoch_%d.pth" % epoch)
            util.synchronize()

            if rank==0:
                logger.warning(separator)
                logger.warning("Evaluate on valid")
                result = test(cfg, model, valid_data, filtered_data=filtered_data, device=device, logger=logger)
                if result > best_result:
                    best_result = result
                    best_epoch = epoch

    if rank == 0:
        logger.warning("Load checkpoint from model_epoch_%d.pth" % best_epoch)
    state = torch.load("model_epoch_%d.pth" % best_epoch, map_location=device)
    model.load_state_dict(state["model"])
    util.synchronize()

def train_and_validate_single_step(cfg, model, train_data, valid_data, device, logger, batch_per_epoch=None):
    if cfg.train.num_epoch == 0:
        return

    world_size = util.get_world_size()
    rank = util.get_rank()

    unique_timestamps = torch.unique(train_data.edge_ts).tolist()
    first_test_ts = torch.min(train_data.target_edge_ts).item()

    cls = cfg.optimizer.pop("class")
    optimizer = getattr(optim, cls)(model.parameters(), **cfg.optimizer)
    num_params = sum(p.numel() for p in model.parameters())
    logger.warning(line)
    logger.warning(f"Number of parameters: {num_params}")

    multi_metrics = dict()

    if world_size > 1:
        parallel_model = nn.parallel.DistributedDataParallel(model, device_ids=[device])
    else:
        parallel_model = model

    for split in unique_timestamps[first_test_ts-2:len(unique_timestamps)-2]: # #first_test_ts+1
        print(f'Snapshot {split}')
        train_mask = train_data.edge_ts <= split
        if split == first_test_ts-2:
            #In the single step setting, it is allowed to fed the model with all the snapshots until the one to test
            #Hence, for predicting the first test snapshot, we use up to the last valid snapshot to train the model
            #Specifically, to predict the first test snap, the model is trained to predict the last valid, and then tested on the next snap
            future_mask = valid_data.target_edge_ts == split+1
        else:
            future_mask = train_data.target_edge_ts == split+1
        test_train_mask = train_data.edge_ts <= split+1
        test_mask = train_data.target_edge_ts == split+2

        if split == first_test_ts-2:
            train_triplets = torch.cat(
                [valid_data.target_edge_index[:, future_mask], valid_data.target_edge_type[future_mask].unsqueeze(0), \
                 valid_data.target_edge_ts[future_mask].unsqueeze(0)]).t()
        else:
            train_triplets = torch.cat(
                [train_data.target_edge_index[:, future_mask], train_data.target_edge_type[future_mask].unsqueeze(0),\
                train_data.target_edge_ts[future_mask].unsqueeze(0)]).t()

        #train_data_snap = train_data.clone()
        if split == first_test_ts-2:
            train_data_snap = Data(edge_index=train_data.edge_index[:, train_mask],
                                   edge_type=train_data.edge_type[train_mask],
                                   num_nodes=train_data.num_nodes, edge_ts=train_data.edge_ts[train_mask],
                                   target_edge_ts=valid_data.target_edge_ts[future_mask],
                                   target_edge_index=valid_data.target_edge_index[:, future_mask],
                                   target_edge_type=valid_data.target_edge_type[future_mask],
                                   num_relations=train_data.num_relations,
                                   relation_graph=train_data.relation_graph
                                   ).to(device)
        else:
            train_data_snap = Data(edge_index=train_data.edge_index[:, train_mask], edge_type=train_data.edge_type[train_mask],
                                   num_nodes=train_data.num_nodes, edge_ts = train_data.edge_ts[train_mask],
                                   target_edge_ts = train_data.target_edge_ts[future_mask],
                                   target_edge_index=train_data.target_edge_index[:, future_mask],
                                   target_edge_type=train_data.target_edge_type[future_mask],
                                   num_relations=train_data.num_relations,
                                   relation_graph = train_data.relation_graph
                                   ).to(device)

        test_data_snap = Data(edge_index=train_data.edge_index[:, test_train_mask], edge_type=train_data.edge_type[test_train_mask],
                               num_nodes=train_data.num_nodes, edge_ts = train_data.edge_ts[test_train_mask],
                               target_edge_ts = train_data.target_edge_ts[test_mask],
                               target_edge_index=train_data.target_edge_index[:, test_mask],
                               target_edge_type=train_data.target_edge_type[test_mask],
                               num_relations=train_data.num_relations,
                               relation_graph = train_data.relation_graph
                               ).to(device)

        sampler = torch_data.DistributedSampler(train_triplets, world_size, rank)
        train_loader = torch_data.DataLoader(train_triplets, cfg.train.batch_size, sampler=sampler)

        batch_per_epoch = batch_per_epoch or len(train_loader)


        step = math.ceil(cfg.train.num_epoch / 10)
        best_result = float("-inf")
        best_epoch = -1

        batch_id = 0
        for i in range(0, cfg.train.num_epoch, step):
            parallel_model.train()
            for epoch in range(i, min(cfg.train.num_epoch, i + step)):
                if util.get_rank() == 0:
                    logger.warning(separator)
                    logger.warning("Epoch %d begin" % epoch)

                losses = []
                sampler.set_epoch(epoch)
                for batch in islice(train_loader, batch_per_epoch):
                    batch = tasks.negative_sampling_temporal(train_data_snap, batch, cfg.task.num_negative, strict=cfg.task.strict_negative, forecasting=cfg.task.forecasting)
                    pred = parallel_model(train_data_snap, batch)
                    target = torch.zeros_like(pred)
                    target[:, 0] = 1
                    loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
                    neg_weight = torch.ones_like(pred)
                    if cfg.task.adversarial_temperature > 0:
                        with torch.no_grad():
                            neg_weight[:, 1:] = F.softmax(pred[:, 1:] / cfg.task.adversarial_temperature, dim=-1)
                    else:
                        neg_weight[:, 1:] = 1 / cfg.task.num_negative
                    loss = (loss * neg_weight).sum(dim=-1) / neg_weight.sum(dim=-1)
                    loss = loss.mean()

                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()

                    if util.get_rank() == 0 and batch_id % cfg.train.log_interval == 0:
                        logger.warning(separator)
                        logger.warning("binary cross entropy: %g" % loss)
                    losses.append(loss.item())
                    batch_id += 1

                if util.get_rank() == 0:
                    avg_loss = sum(losses) / len(losses)
                    logger.warning(separator)
                    logger.warning("Epoch %d end" % epoch)
                    logger.warning(line)
                    logger.warning("average binary cross entropy: %g" % avg_loss)

            epoch = min(cfg.train.num_epoch, i + step)
            if rank == 0:
                logger.warning("Save checkpoint to model_epoch_%d.pth" % epoch)
                state = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict()
                }
                torch.save(state, f"model_snap_{split}_epoch_{epoch}.pth")
            util.synchronize()

            if rank==0:
                logger.warning(separator)
                logger.warning("Evaluate on valid")
                result = test(cfg, model, test_data_snap, filtered_data=filtered_data, device=device, logger=logger)
                if result > best_result:
                    best_result = result
                    best_epoch = epoch

        if rank==0:
            print(f'Snap {split}')
            logger.warning("Load checkpoint from model_epoch_%d.pth" % best_epoch)
        state = torch.load(f"model_snap_{split}_epoch_{best_epoch}.pth", map_location=device)
        model.load_state_dict(state["model"])
        util.synchronize()
        result = test(cfg, model, test_data_snap, filtered_data=filtered_data, device=device, logger=logger, return_metrics=True)
        multi_metrics[int(split)] = {k:v.item() for k,v in result.items()}

    # Save to results.json
    with open("results_single_step.json", "w") as file:
        json.dump(multi_metrics, file, indent=4)  # indent for better readability
    print("Results saved to:", os.getcwd())



@torch.no_grad()
def test(cfg, model, test_data, device, logger, filtered_data=None, return_metrics=False):
    world_size = util.get_world_size()
    rank = util.get_rank()
    test_triplets = torch.cat([test_data.target_edge_index, test_data.target_edge_type.unsqueeze(0),\
                               test_data.target_edge_ts.unsqueeze(0)]).t()
    sampler = torch_data.DistributedSampler(test_triplets, world_size, rank)
    test_loader = torch_data.DataLoader(test_triplets, cfg.train.batch_size, sampler=sampler)

    model.eval()
    rankings = []
    num_negatives = []
    tail_rankings, num_tail_negs = [], []  # for explicit tail-only evaluation needed for 5 datasets
    for batch in test_loader:
        t_batch, h_batch = tasks.all_negative_temporal(test_data, batch)
        t_pred = model(test_data, t_batch)
        h_pred = model(test_data, h_batch)
        if filtered_data is None:
            t_mask, h_mask = tasks.strict_negative_mask_temporal(test_data, batch)
        else:
            t_mask, h_mask = tasks.strict_negative_mask_temporal(filtered_data, batch)
        pos_h_index, pos_t_index, pos_r_index, pos_time_index = batch.t()
        t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask)
        h_ranking = tasks.compute_ranking(h_pred, pos_h_index, h_mask)
        num_t_negative = t_mask.sum(dim=-1)
        num_h_negative = h_mask.sum(dim=-1)

        rankings += [t_ranking, h_ranking]
        num_negatives += [num_t_negative, num_h_negative]

        tail_rankings += [t_ranking]
        num_tail_negs += [num_t_negative]

    ranking = torch.cat(rankings)
    num_negative = torch.cat(num_negatives)
    all_size = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size[rank] = len(ranking)

    # ugly repetitive code for tail-only ranks processing
    tail_ranking = torch.cat(tail_rankings)
    num_tail_neg = torch.cat(num_tail_negs)
    all_size_t = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_t[rank] = len(tail_ranking)
    if world_size > 1:
        dist.all_reduce(all_size, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_t, op=dist.ReduceOp.SUM)

    # obtaining all ranks 
    cum_size = all_size.cumsum(0)
    all_ranking = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_ranking[cum_size[rank] - all_size[rank]: cum_size[rank]] = ranking
    all_num_negative = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_num_negative[cum_size[rank] - all_size[rank]: cum_size[rank]] = num_negative

    # the same for tails-only ranks
    cum_size_t = all_size_t.cumsum(0)
    all_ranking_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_ranking_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = tail_ranking
    all_num_negative_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_num_negative_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = num_tail_neg
    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_ranking_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative_t, op=dist.ReduceOp.SUM)

    metrics = {}
    if rank == 0:
        for metric in cfg.task.metric:
            if "-tail" in metric:
                _metric_name, direction = metric.split("-")
                if direction != "tail":
                    raise ValueError("Only tail metric is supported in this mode")
                _ranking = all_ranking_t
                _num_neg = all_num_negative_t
            else:
                _ranking = all_ranking 
                _num_neg = all_num_negative 
                _metric_name = metric
            
            if _metric_name == "mr":
                score = _ranking.float().mean()
            elif _metric_name == "mrr":
                score = (1 / _ranking.float()).mean()
            elif _metric_name.startswith("hits@"):
                values = _metric_name[5:].split("_")
                threshold = int(values[0])
                if len(values) > 1:
                    num_sample = int(values[1])
                    # unbiased estimation
                    fp_rate = (_ranking - 1).float() / _num_neg
                    score = 0
                    for i in range(threshold):
                        # choose i false positive from num_sample - 1 negatives
                        num_comb = math.factorial(num_sample - 1) / \
                                   math.factorial(i) / math.factorial(num_sample - i - 1)
                        score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
                    score = score.mean()
                else:
                    score = (_ranking <= threshold).float().mean()
            logger.warning("%s: %g" % (metric, score))
            metrics[metric] = score
    mrr = (1 / all_ranking.float()).mean()

    return mrr if not return_metrics else metrics

import torch
from torch_geometric.data import Data

def extract_recent_edges(train_data: Data, percent: float) -> Data:
    """
    Extract the most recent `percent`% of edges based on timestamps from the given train_data.
    
    Args:
        train_data (Data): The input data containing timestamped edges.
        percent (float): The percentage of most recent edges to keep (e.g., 20 for 20%).
    
    Returns:
        Data: A new Data object containing only the most recent `percent`% edges.
    """
    num_edges = train_data.edge_ts.size(0)
    num_recent_edges = int(percent / 100.0 * num_edges)
    
    # Sort edges by timestamp in descending order
    sorted_indices = torch.argsort(train_data.edge_ts, descending=True)
    recent_indices = sorted_indices[:num_recent_edges]
    
    # Create new Data object with only the most recent edges
    recent_data = Data(
        edge_index=train_data.edge_index[:, recent_indices],
        edge_type=train_data.edge_type[recent_indices],
        edge_ts=train_data.edge_ts[recent_indices],
        num_nodes=train_data.num_nodes,
        target_edge_ts=train_data.target_edge_ts,
        target_edge_index=train_data.target_edge_index,
        target_edge_type=train_data.target_edge_type,
        num_relations=train_data.num_relations,
        relation_graph=train_data.relation_graph
    )
    
    return recent_data

def filter_by_min_ts(data):
    """Filters a PyG Data object to keep only edges with the minimum target_edge_ts."""
    min_ts = data.target_edge_ts.min()  # Find the minimum timestamp
    indices = (data.target_edge_ts == min_ts).nonzero(as_tuple=True)[0]  # Get indices where ts == min_ts

    # Clone to avoid modifying the original data
    filtered_data = data.clone()

    # Apply filtering on target_* fields
    filtered_data.target_edge_ts = data.target_edge_ts[indices]
    filtered_data.target_edge_index = data.target_edge_index[:, indices]
    filtered_data.target_edge_type = data.target_edge_type[indices]

    return filtered_data


if __name__ == "__main__":
    args, vars = util.parse_args()
    cfg = util.load_config(args.config, context=vars)
    working_dir = util.create_working_directory(cfg)

    cfg.dataset['forecasting'] = cfg.task.forecasting
    cfg.dataset['single_step'] = cfg.task.single_step

    torch.manual_seed(args.seed + util.get_rank())

    logger = util.get_root_logger()
    if util.get_rank() == 0:
        logger.warning("Random seed: %d" % args.seed)
        logger.warning("Config file: %s" % args.config)
        logger.warning(pprint.pformat(cfg))
    
    task_name = cfg.task["name"]
    dataset = util.build_dataset(cfg)
    device = util.get_device(cfg)
    
    train_data, valid_data, test_data = dataset[0], dataset[1], dataset[2]
    train_data = train_data.to(device)
    valid_data = valid_data.to(device)
    test_data = test_data.to(device)

    cfg.model.entity_model['num_nodes'] = train_data.num_nodes

    model = Ultra(
        rel_model_cfg=cfg.model.relation_model,
        entity_model_cfg=cfg.model.entity_model,
    )

    if "checkpoint" in cfg and cfg.checkpoint is not None:
        state = torch.load(cfg.checkpoint, map_location="cpu")
        model.load_state_dict(state["model"], strict=False)

    #model = pyg.compile(model, dynamic=True)
    model = model.to(device)
    
    if task_name == "InductiveInference":
        # filtering for inductive datasets
        # Grail, MTDEA, HM datasets have validation sets based off the training graph
        # ILPC, Ingram have validation sets from the inference graph
        # filtering dataset should contain all true edges (base graph + (valid) + test) 
        if "ILPC" in cfg.dataset['class'] or "Ingram" in cfg.dataset['class']:
            # add inference, valid, test as the validation and test filtering graphs
            full_inference_edges = torch.cat([valid_data.edge_index, valid_data.target_edge_index, test_data.target_edge_index], dim=1)
            full_inference_etypes = torch.cat([valid_data.edge_type, valid_data.target_edge_type, test_data.target_edge_type])
            test_filtered_data = Data(edge_index=full_inference_edges, edge_type=full_inference_etypes, num_nodes=test_data.num_nodes)
            val_filtered_data = test_filtered_data
        else:
            # test filtering graph: inference edges + test edges
            full_inference_edges = torch.cat([test_data.edge_index, test_data.target_edge_index], dim=1)
            full_inference_etypes = torch.cat([test_data.edge_type, test_data.target_edge_type])
            test_filtered_data = Data(edge_index=full_inference_edges, edge_type=full_inference_etypes, num_nodes=test_data.num_nodes)

            # validation filtering graph: train edges + validation edges
            val_filtered_data = Data(
                edge_index=torch.cat([train_data.edge_index, valid_data.target_edge_index], dim=1),
                edge_type=torch.cat([train_data.edge_type, valid_data.target_edge_type])
            )

    else:
        # for transductive setting, use the whole graph for filtered ranking
        filtered_data = Data(edge_index=dataset._data.target_edge_index, edge_ts = dataset._data.target_edge_ts, edge_type=dataset._data.target_edge_type, num_nodes=dataset[0].num_nodes)
        val_filtered_data = test_filtered_data = filtered_data

    val_filtered_data = val_filtered_data.to(device)
    test_filtered_data = test_filtered_data.to(device)

    if cfg.task['training_percent'] < 100:
        train_data = extract_recent_edges(train_data, cfg.task['training_percent'])
        #cfg.task.forecasting = False


    #valid_data = filter_by_min_ts(valid_data)
    #test_data = filter_by_min_ts(test_data)
    #print(f'train : {torch.max(train_data.edge_ts)}')
    #print(f'valid : {torch.max(valid_data.edge_ts)}')
    #print(f'test: {torch.max(test_data.edge_ts)}')
    if cfg.task.forecasting:
        if cfg.task.single_step:
            train_and_validate_single_step(cfg, model, test_data, valid_data, device=device, batch_per_epoch=cfg.train.batch_per_epoch, logger=logger)
            sys.exit()
        else:
            train_and_validate_forecasting(cfg, model, train_data, valid_data, filtered_data=val_filtered_data, device=device,
                                           batch_per_epoch=cfg.train.batch_per_epoch, logger=logger)
    else:
        train_and_validate(cfg, model, train_data, valid_data, filtered_data=val_filtered_data, device=device, batch_per_epoch=cfg.train.batch_per_epoch, logger=logger)
    if util.get_rank() == 0:
        logger.warning(separator)
        logger.warning("Evaluate on valid")
    test(cfg, model, valid_data, filtered_data=val_filtered_data, device=device, logger=logger)
    if util.get_rank() == 0:
        logger.warning(separator)
        logger.warning("Evaluate on test")
    test(cfg, model, test_data, filtered_data=test_filtered_data, device=device, logger=logger)
