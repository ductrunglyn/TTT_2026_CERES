# CERES

Code for the paper **"CERES: Routing-Aware Multi-View Learning for Cause Recognition and Remaining-Time Prognosis of
Anomaly Episodes in Agricultural Wireless Sensor Networks"** (Tran Tuan Toan, Hoang Duc Trung, Le Hoang Son).

[Tiếng Việt](README_vi.md)

## Problem

An agricultural wireless sensor network (WSN) of 40 nodes sends its measurements to one gateway (the sink). Most nodes
cannot reach the sink directly and forward their packets through a parent node. The parent links form a **routing
tree**, and the tree changes over time. Every 5 minutes (one step), each node reports operational indicators in four
groups: routing, link, traffic and energy. It also reports environmental variables such as temperature, humidity, pH
and light.

The network can suffer five kinds of fault: congestion burst (CB), interference (INT), link degradation (LD), node
failure (NF) and battery drain (BD). At every step and for every node, three tasks are solved:

| Task | Question | Metrics |
|---|---|---|
| T1 · node state recognition | Is the node normal, or which cause affects it? (6 classes) | macro-F1, binary PR-AUC |
| T2 · anomaly episode detection | When does each anomaly start and end? | episode-level F1 (IoU ≥ 0.5) |
| T3 · remaining-time prognosis | How long will an ongoing anomaly last? | C-index, integrated Brier score (IBS), MAE |

The data are the ns-3 simulated **AIRC-LABWSN** benchmark, in two blocks:

- **Block A** (2023–2024): used for training and validation.
- **Block B** (2025): differs from block A in radio library, season and traffic. The first 20 % of block B is used for
  adaptation experiments and the remaining 80 % is the test set.

## The CERES model

**CERES** (*Cause-resolved Episodes over Routing-aware Evolving Sensor graphs*) is an end-to-end neural network built
on Graph WaveNet. It produces all three outputs from one shared representation:

- **Multi-view encoding:** the four groups of network channels are encoded separately. An attention over views chooses,
  per node and step, which group to rely on.
- **Dynamic routing tree:** at every step, the model rebuilds two directed propagation matrices (child → parent,
  parent → child) from the observed routing tree. They are used next to a distance graph and a learned graph.
- **Environment through a closed gate:** the environmental variables modulate the network features through FiLM
  multiplied by `tanh(a)`, with `a = 0` at initialisation.
- **Joint heads:** a 6-class state head (T1) and a discrete-time hazard head with 5 causes × 13 time bins (T3).
  T2 is obtained by a parameter-free episode decoder. The decoder joins steps of the same cause and drops runs that
  are too short.

The model is causal (it uses only the past), has a receptive field of 94 steps (≈ 8 hours) and 1.15 M parameters.

## Requirements

- Linux, Python 3.10, an NVIDIA GPU with ≥ 8 GB memory (tested on RTX 5090, CUDA 12.8)
- PyTorch ≥ 2.4 and the packages in `requirements.txt`

## Installation

```bash
git clone https://github.com/ductrunglyn/TTT_2026_CERES.git
cd TTT_2026_CERES
conda create -n ceres python=3.10 -y && conda activate ceres
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # pick the build for your CUDA
pip install -r requirements.txt
python -m pytest -q tests
```

## Data and pretrained weights

Download from [Google Drive](https://drive.google.com/drive/folders/1MgI8TrxCZxxJGQcQZI_cJl9W2JeaQQpC) into the
repository root and unpack:

```bash
tar -xzf CERES_cache.tar.gz      # cache/A, cache/B   — preprocessed dataset (required)
tar -xzf CERES_results.tar.gz    # results/<run>/     — weights and scores of all runs in the paper
```

To rebuild `cache/` from the raw AIRC-LABWSN tables instead, set `CERES_DATA_DIR` to the folder that contains
`block_2023_2024/` and `block_2025/` and run `python data/build_arrays.py`.

## Usage

### Test the pretrained CERES

```bash
python predict.py --name reg_r1_wd --part val
python predict.py --name reg_r1_wd --part test
python report.py --names reg_r1_wd             # scores in results/reg_r1_wd/report.json
```

### Train and test CERES

```bash
python train.py --model ceres --reg r1_wd --name my_ceres
python predict.py --name my_ceres --part val
python predict.py --name my_ceres --part test
python report.py --names my_ceres
```

### Baselines

| Baseline | Train |
|---|---|
| Graph WaveNet, MTGNN, STGCN, MS-TCN | `python train.py --model {gwnet,mtgnn,stgcn,mstcn} --reg r1_wd --name base_<model>_r1` |
| TimesNet, iTransformer | `python train_window.py --model {timesnet,itransformer} --reg r1_wd --name base_<model>_r1` |
| HistGradientBoosting, GDN, ActionFormer, DeepHit | `python baselines/{hgb,gdn,actionformer,deephit}.py --name base_<model>` |
| Kaplan–Meier | no training (`python report.py --names base_km`) |

Test:

- First two rows: run `predict.py --part val` and `--part test` as for CERES.
- Third row: run `python baselines/<model>.py --name base_<model> --predict-test`.
- Then score with `python report.py --names <runs>`.

To test the pretrained baselines, skip the training command.

### Reproduce all results of the paper

```bash
tools/reproduce_paper.sh                                     # about 3–4 h on one RTX 5090
python summary.py --main reg_r1_wd --suffix _r1 --out SUMMARY_CERES_r1.md   # tables only, from existing scores
```

Results are written to `results/SUMMARY_CERES_r1.md`; figures and LaTeX tables of the paper to `paper/`.

## Citation

```bibtex
@article{toan2026ceres,
  title  = {CERES: Routing-Aware Multi-View Learning for Cause Recognition and Remaining-Time Prognosis of
            Anomaly Episodes in Agricultural Wireless Sensor Networks},
  author = {Tran Tuan Toan and Hoang Duc Trung and Le Hoang Son},
  year   = {2026}
}
```

Parts of the baselines are adapted from their official repositories (MIT / BSD licences); the source is given at the
top of each file.
