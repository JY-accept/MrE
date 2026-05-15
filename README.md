[README.md](https://github.com/user-attachments/files/27782972/README.md)
# MrE: Mixture-routing Experts for Efficient Multimodal Foundation Models

> **Enhancing Reliability and Efficiency of Multimodal Foundation Models in Industrial Inspection via Dynamic Mixture-of-Experts Routing**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3+-red.svg)](https://pytorch.org/)

Official PyTorch implementation of **MrE**, a Mixture-of-Experts-based multimodal model enhanced with **dynamic two-tier routing**, **lightweight adapter connections**, **fine-grained expert segmentation**, **feature distillation regularization**, and **multi-expert load balancing**. MrE is designed for resource-constrained, real-time industrial scenarios such as architecture, engineering, and construction (AEC).

---

## ✨ Highlights

- **Two-tier dynamic routing** — coarse-grained layer skipping + fine-grained Top-K expert selection.
- **Lightweight bottleneck adapters** that bridge the feature gap when one or several transformer layers are skipped (chained-adapter flush rule).
- **Fine-grained expert segmentation** — each original expert is split into `m` sub-experts (`D → D/m`, `N → mN`), keeping the total parameter count strictly unchanged (`N·D² = mN·D·(D/m)`).
- **Two-stage training** — Stage 1 trains the teacher's FFN, Stage 2 freezes the teacher and trains only the **router + adapters + MoE experts** under feature distillation.
- **Feature-distillation regularization with a smoothed skip-rate hinge** — `L_total'' = soft_min(L_dist, L_hinge)` (Eq. 22-25 of the paper).
- **Load-balancing loss** with the standard `f · P` gradient form to ensure that each of the `mN` sub-experts is fully trained.
- **Reproducibility** — all hyper-parameters reported in the paper (`d=4096`, `L=32`, `m=4`, `N=8`, `K=4`, `c=64`, `α: 0.5→1.0`, `φ=0.01`, `γ=1.0`) are exposed in `configs/`.

---

## 📦 Installation

```bash
git clone https://github.com/JY-accept/MrE.git
cd MrE

# Recommended: create a fresh virtual environment
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# Install MrE + dependencies
pip install -e .
```

Tested with PyTorch 2.3.1 / CUDA 12.2 / Python 3.10 on a single NVIDIA H100 80GB (SXM5). The reference implementation also runs on a single consumer GPU (e.g. RTX 3090/4090) with the toy configuration in `configs/mre_toy.yaml`.

---

## 🚀 Quick Start

### 1. Run the toy end-to-end demo (synthetic data, no MLLM checkpoint needed)

```bash
python scripts/run_toy.py --config configs/mre_toy.yaml
```

This builds a tiny MrE stack (`L=4`, `d=128`, `m=2`, `N=4`, `K=2`), runs both training stages on synthetic multimodal-like tensors, and reports `accuracy`, `samples/s`, and `skip_rate`, so you can verify that every component works end-to-end in a few minutes on CPU or a single GPU.

### 2. Train MrE on a real LLaVA-V1.5-7B / Qwen2.5-VL-7B / DeepSeek-VL-7B backbone

```bash
# Stage 1 — teacher fine-tuning (only the FFNs of the backbone are unfrozen)
python scripts/train_stage1.py --config configs/mre_llava_7b.yaml

# Stage 2 — MrE fine-tuning (router + adapters + MoE experts only)
python scripts/train_stage2.py --config configs/mre_llava_7b.yaml --teacher_ckpt runs/stage1/teacher.pt
```

### 3. Inference / evaluation

```bash
python scripts/evaluate.py \
    --config configs/mre_llava_7b.yaml \
    --ckpt   runs/stage2/mre.pt \
    --threshold 0.2 \
    --dataset GQA
```

`--threshold` corresponds to the layer-routing skip threshold `τ ∈ {0.1, 0.2, 0.3, 0.4}` reported in Table 1.

---

## 🧱 Architecture (MrE Algorithm Block, Section 3)

The MrE transformer block replaces each dense layer with the following routing logic (`mre/modules/mre_block.py`):

```text
                                  ┌──────────────────────────────┐
                                  │  Routing branch (no MHA  )   │
                                  │                              │
   input h, question Q  ─┬───────►│  r_i^(0)  ⊕  r_i^(h)         │
                         │        │  z_i = W_r^T · [r_i^(0),r_h] │
                         │        │  p_skip = Softmax(α·z_i)[1]  │
                         │        └────────────┬─────────────────┘
                         │                     │
                         │      ┌──────────────┴─────────────┐
                         │      │ skip = (p_skip > τ)        │
                         │      └──────┬──────────────┬──────┘
                         ▼             ▼              ▼
                 ┌────────────┐  skip layer        keep layer
                 │ skip_run++ │   (chained         │
                 │ (no FFN)   │    adapter)        │
                 └─────┬──────┘                    ▼
                       │                ┌─────────────────────┐
                       │                │ MHA  +  MoE_Block   │
                       │                │ (Top-K=4 / mN=32)   │
                       │                │ + load-balance loss │
                       │                └──────────┬──────────┘
                       ▼                           │
              flush chained A_k(h) when skip ends ▼
                                ┌──────── next layer ────────┐
```

### Two-tier routing

1. **Layer-level skip** (`mre/modules/router.py`) — `Softmax(α · Wr^T [r^(0), r^(h)])`, hardened to a `(skip / no-skip)` decision at inference via threshold `τ`.
2. **Expert-level Top-K** (`mre/modules/moe.py`) — same temperature `α`, then `TopK(K=4, mN=32)` and L1-renormalisation so the selected experts' weights sum to 1 per token.

### Lightweight chained adapters

When the router skips several consecutive layers, adapters are accumulated and flushed at the moment the next layer is kept:

```
A_{end} ∘ … ∘ A_{start}  applied in residual form, cost O(skip_run · c · d)
```

This is implemented exactly as Algorithm Block 1, Step 1 of the paper.

### Feature distillation regularizer

```python
L_dist  = γ · mean_i || f_t[i] - f_s[i] ||² 2
L_hinge = max(B - skip_rate, 0)
L_reg   = soft_min(L_dist, L_hinge)   # log-sum-exp smoothed min
```

implemented in `mre/training/distillation.py` (Equations 22–25 of the paper).

### Load-balancing loss

`mre/training/load_balance.py` implements the standard MoE form

```python
L_ExpBal = φ · mN · sum( stop_gradient(f) · P )
```

where `f` is the empirical assignment frequency over the `mN` sub-experts and `P` is the mean soft routing probability per expert.

---

## 🗂 Repository layout

```
MrE/
├── mre/
│   ├── modules/
│   │   ├── router.py            # Eq. (3)-(10): layer-level dynamic routing
│   │   ├── adapter.py           # Eq. (5): bottleneck adapter (d → c → d)
│   │   ├── moe.py               # Eq. (11)-(13): fine-grained Top-K experts
│   │   └── mre_block.py         # Algorithm Block 1: MHA + routing + MoE
│   ├── models/
│   │   ├── mre_model.py         # full transformer stack (L layers)
│   │   └── teacher.py           # frozen dense teacher (Stage-1 output)
│   ├── training/
│   │   ├── load_balance.py      # Eq. (14)-(21)
│   │   ├── distillation.py      # Eq. (22)-(25)
│   │   ├── trainer.py           # Stage-1 / Stage-2 training loops
│   │   └── scheduler.py         # gating-temperature anneal 0.5→1.0
│   ├── data/
│   │   ├── synthetic.py         # toy multimodal dataset
│   │   └── multimodal.py        # GQA / ScienceQA / POPE / MMAD loaders
│   └── utils/
│       ├── config.py            # YAML config loader
│       ├── seeding.py           # deterministic seeds (0..4 used in paper)
│       └── metrics.py           # accuracy, samples/s, skip-rate
├── configs/                     # YAML configs (toy + 7B backbones)
├── scripts/                     # train / evaluate / run_toy entry points
├── tests/                       # unit tests for every module
├── examples/                    # notebooks-style demos
├── docs/                        # additional documentation
└── README.md
```

---

## 🔢 Reproducing Table 1 (paper)

The MrE checkpoints in the paper were trained on 8× H100; reproducing the exact rows of Table 1 requires the original LLaVA-V1.5-7B / Qwen2.5-VL-7B / DeepSeek-VL-7B weights. Once those are placed under `checkpoints/<backbone>/`, run:

```bash
bash scripts/reproduce_table1.sh
```

This launches five-seed (`0,1,2,3,4`) runs for every (backbone × dataset × τ) cell and writes mean ± std as well as paired t-test p-values to `results/table1.csv`. See `docs/REPRODUCIBILITY.md` for full protocol.

---

## ⚖️ Citation

```bibtex
@article{mre2026,
  title   = {Enhancing Reliability and Efficiency of Multimodal Foundation Models in Industrial Inspection via Dynamic Mixture-of-Experts Routing},
  author  = {Anonymous},
  journal = {Engineering Applications of Artificial Intelligence},
  year    = {2026},
}
```

---

## 📝 License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for details. Model weights downloaded from third-party backbones (LLaVA, Qwen, DeepSeek) remain governed by their respective licenses.

---

## 🙏 Acknowledgements

MrE is built on top of the open-source efforts of **LLaVA**, **Qwen-VL**, **DeepSeek-VL**, **HuggingFace Transformers**, and **PyTorch**, and is inspired by the line of work on DeepSeekMoE, Mixtral, FLAN-MoE, MoME, RoE, and SMoLoRA.
