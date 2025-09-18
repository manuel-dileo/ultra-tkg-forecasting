<div align="center">

# Fine-tuning ULTRA for Temporal Knowledge Graph Reasoning #

</div>

Code behind the work "Fine-tuning foundational model for temporal knowledge graph reasoning", accepted at the "New Frontiers in Mining Complex Patterns" workshp @ ECML PKDD 2025

## Original ULTRA repository ##

This repository is a fork of the original [ULTRA repository](https://github.com/DeepGraphLearning/ULTRA) authored by [Michael Galkin], [Zhaocheng Zhu], and [Xinyu Yuan].

You can refer to the original repo to all the info about ULTRA, installation, checkpoints and how to run experiments.

## Reproduce our experiments

To reproduce our experiments ULTRA (TE+FT), simply run from the terminal:
```bash
python script/run_temporal.py -c config/transductive/inference_temporal.yaml --dataset ICEWS14 --epochs 10 --bpe null --gpus [0] --ckpt /path/to/ultra/ckpts/ultra_50g.pth
```
where dataset option can be any from [ICEWS14, ICEWS18, YAGO, WIKI, GDELT]. You need to substitute the ckpt path with your actual path to the ultra ckpts.

To reproduce our experiments ULTRA (Zero-shot) and ULTRA (FT), change the model definition in the inference_temporal.yaml configuration file this way:
```yaml
model:
  class: Ultra
  relation_model:
    class: RelNBFNet
    input_dim: 64
    hidden_dims: [64, 64, 64, 64, 64, 64]
    message_func: distmult
    aggregate_func: sum
    short_cut: yes
    layer_norm: yes
    time_encoding: positional
  entity_model:
    class: EntityNBFNet
    input_dim: 64
    hidden_dims: [64, 64, 64, 64, 64, 64]
    message_func: distmult
    time_encoding: positional
    use_temporal_boundary: no
    aggregate_func: sum
    short_cut: yes
    layer_norm: yes
```
and the run from the terminal:
```bash
python script/run_temporal.py -c config/transductive/inference_temporal.yaml --dataset ICEWS14 --epochs 10 --bpe null --gpus [0] --ckpt /path/to/ultra/ckpts/ultra_50g.pth
```
For fine-tuning, set the epochs equal to zero for zero-shot inference.

Finally, this is an example to run our experiments without GPUs:
```bash
python script/run_temporal.py -c config/transductive/inference_temporal.yaml --dataset ICEWS14 --epochs 10 --bpe null --gpus null --ckpt /path/to/ultra/ckpts/ultra_50g.pth
```

## Citation ##

If you find this codebase useful in your research, please cite the paper:
```
```
