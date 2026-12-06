# MedicineAI: Pill Identification on the Edge (NVIDIA Jetson)

MedicineAI identifies prescription pills from photos. It takes a consumer photo of a pill, front and/or back, and retrieves the matching pill type from a reference gallery of **4,902 pill types**. It uses deep metric learning (a ResNet50 embedding network trained with combined classification and metric losses) and similarity search. All training, evaluation and retrieval run **on an 8 GB NVIDIA Jetson Orin NX edge device**, with no cloud GPU.

> **Result:** on the held-out ePillID test fold, which was never used for training or model selection, the fine-tuned model reaches **89.3% top-1** and **99.8% top-5** two-sided retrieval accuracy over 4,902 pill types (mAP 0.942). Training took about 5 hours on a Jetson Orin NX. Earlier small-batch runs reached **about 1%**.

---

## Why this problem is hard

- **Low-shot.** Each pill type has only 2–7 images, and most classes have one reference image per side.
- **Fine-grained.** Thousands of pills are small white round tablets that differ only in an imprint.
- **Domain shift.** References are studio images (NIH), but queries are phone photos with varied lighting, background and angle.
- **Edge hardware.** The Jetson Orin NX has 8 GB of *unified* memory shared by the CPU, GPU, OS and desktop. A ResNet50 with two 9,804-way heads and the Adam optimizer has to fit next to everything else.

## Approach

```
consumer photo(s) ──► ResNet50 backbone ──► GAvP pooling ──► 2048-d embedding (MLP + tanh)
                                                                 │
                     ┌───────────────────────────────────────────┼──────────────────────┐
                     ▼                                           ▼                      ▼
           cosine-softmax head (CE)              ArcFace margin head            online contrastive +
           9,804 classes (front/back)                                         triplet loss (hard negatives)
                                                                 │
                            inference: cosine similarity vs. reference embeddings
                            front+back query pairs → per-pill-type score → ranked list
```

- **Model:** the multi-head metric-learning model from the [ePillID benchmark](https://github.com/usuyama/ePillID-benchmark): ImageNet-pretrained ResNet50, global average pooling (GAvP), and a 2048-d embedding. Front and back are trained as separate classes.
- **Losses:** cross-entropy (×1.0), ArcFace (×0.1), contrastive (×1.0) and triplet (×1.0).
- **Balanced batch sampler:** each batch contains consumer and reference images of the same pill types plus random "distractor" reference pills, so the metric losses have real positives and negatives.
- **Evaluation:** two-sided retrieval. Each query is a simulated front+back photo pair, matched against all 4,902 pill types and scored with top-1/top-5 accuracy, mAP and micro-averaged AP.
- **Baseline:** frozen ImageNet ResNet50 embeddings with a FAISS inner-product index (`scripts/extract_features.py`, `scripts/build_faiss_index.py`).

## Results

Data: the ePillID dataset (13,532 images, 4,902 pill types), using the official 5-fold consumer-image split. Validation (model selection) is fold 3, and the held-out test is fold 4.

| Model | Setting | Top-1 | Top-5 | mAP |
|---|---|---|---|---|
| Frozen ImageNet ResNet50 + FAISS | one held-out query per class, all images as gallery* | 14.9% | 29.7% | n/a |
| Fine-tuned, earlier attempt | batch 4–8, fp32, 1–5 epochs | 0.8% | 2.6% | 0.025 |
| Fine-tuned, this work: best epoch (110) on validation | batch 32, AMP, two-sided, fold 3 | 87.1% | 99.8% | 0.931 |
| **Fine-tuned, this work: held-out test** | same checkpoint, two-sided, fold 4 (626 query pairs) | **89.3%** | **99.8%** | **0.942** |
| Fine-tuned, held-out test, one photo only | front only / back only | 78.3% / 76.2% | 95.2% / 94.4% | 0.856 / 0.843 |

\*The baseline used a simpler protocol, so its row is a reference point, not a like-for-like comparison. The fine-tuned rows use the benchmark's own evaluator (cosine similarity against the full 4,902-type reference gallery). The checkpoint was selected on fold 3 only, so fold 4 is an unbiased test. Two-sided queries combine the front and back photos; a single photo is clearly harder.

Validation progress over 120 epochs (stopped manually once it had clearly levelled off; best checkpoint at epoch 110):

![Training curve: validation accuracy and ranking quality per epoch](docs/images/training_curve.png)


| Epoch | 0 | 4 | 10 | 20 | 40 | 60 | 80 | 110 (best) |
|---|---|---|---|---|---|---|---|---|
| Top-1 | 12.6% | 53.4% | 74.3% | 83.1% | 88.9% | 86.7% | 88.1% | 87.1% |
| micro-AP | 0.021 | 0.224 | 0.503 | 0.642 | 0.769 | 0.775 | 0.793 | 0.801 |

## Engineering highlights

These are the problems I diagnosed and fixed to make research code from a datacenter GPU run reliably on an edge device:

1. **Found why training wasn't learning.** Earlier runs used batch sizes of 4–8 to fit in memory. The balanced sampler builds each batch around about 7 images per pill type, so a batch of 8 held **one** pill type, and the contrastive and triplet losses had almost no real negatives. Profiling memory against batch size led to a batch of 32 with mixed precision. Accuracy went from about 1% to over 83%.
2. **Mixed precision done safely.** fp16 autocast runs on the ResNet50 backbone. The cosine and ArcFace heads (`acos`/`sqrt` margins over 9,804 classes) are pinned to fp32 to avoid numerical instability. GPU memory peaks at 2.9 GB.
3. **Fixed an out-of-memory crash caused by a leak.** Training was killed by the Linux OOM killer after about 10 epochs. Process-level memory tracking (RSS and swap) traced it to the evaluator creating a 3-million-point matplotlib precision-recall figure at every validation and never closing it, which leaked 300–600 MB each time. After the fix, process memory stays flat at about 2.37 GB across validations.
4. **Exactly resumable training.** Each epoch saves an atomic checkpoint with the model, optimizer, LR scheduler, AMP scaler, early-stopping state, metric history and RNG states. After the OOM crash, training resumed from the last epoch with no lost progress beyond one epoch. A one-command `tmux` launcher handles new and resumed runs, with per-run configs, logs and `tegrastats` telemetry.
5. **Ported legacy code to a modern stack.** The original code targeted Python 3.6 and Azure ML. It now runs on PyTorch 2.8 (CUDA 12.6, Jetson sm_87 build), NumPy 1.26 and scikit-learn 1.7. That required a local experiment logger in place of Azure ML, loading a LabelEncoder pickle from scikit-learn 0.19, NumPy alias compatibility for imgaug, and tensor-API fixes.
6. **Corrected a metric misreading.** An earlier report quoted "79.87% top-1" for a checkpoint whose real top-1 was 0.80%, a decimal-place misread. Auditing the evaluation code caught it, and each result now records the metric definition it was computed with.

## Hardware and stack

| | |
|---|---|
| Device | NVIDIA Jetson Orin NX 8 GB (Seeed reComputer), Ampere GPU with 1,024 CUDA cores, 6× Cortex-A78AE |
| Software | JetPack 6.2 (L4T R36.4.3), CUDA 12.6, cuDNN 9.3, Ubuntu 22.04 |
| ML | PyTorch 2.8 and torchvision 0.23 (Jetson wheels), FAISS, scikit-learn, imgaug |
| Ops | Remote access through Tailscale and VS Code Remote-SSH, `tmux`, `tegrastats` |

## Repository layout

```
MedicineAI/
├── code/ePillID-benchmark/   # git submodule: my fork (pateldevxd/ePillID-benchmark), branch `medicineai-jetson`
│                             #   (AMP, resumable checkpoints, OOM fix, modern-stack port)
├── scripts/
│   ├── train_jetson.sh            # launch / resume a training run in tmux (per-run logs + telemetry)
│   ├── summarize_run.py           # per-epoch metrics table + training-curve figure from a run's logs
│   ├── evaluate_trained_model.py  # standalone two-sided retrieval evaluation of a checkpoint
│   ├── extract_features.py        # ImageNet ResNet50 embeddings (baseline)
│   ├── build_faiss_index.py       # FAISS inner-product index over embeddings
│   ├── evaluate_retrieval.py / evaluate_heldout.py / analyze_errors.py   # baseline evaluation
│   └── search_pills.py / visual_search.py   # query the index with an image
└── docs/ENGINEERING_LOG.md   # audit findings, experiments, bugs and fixes
```

## Reproducing

```bash
git clone --recursive https://github.com/pateldevxd/MedicineAI.git
cd MedicineAI
python3 -m venv .venv && source .venv/bin/activate
# Jetson: install PyTorch from the Jetson AI Lab index (JetPack 6, CUDA 12.6)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
pip install -r requirements.txt

# Download the ePillID data (see the upstream repo) into datasets/ePillID/ePillID_data/
scripts/train_jetson.sh                       # new run (batch 32, AMP); prints the run directory
scripts/train_jetson.sh classification_results/<run_dir>   # resume after an interruption
```

## Roadmap

- [x] Final held-out (fold 4) evaluation: 89.3% top-1 / 99.8% top-5 (two-sided)
- [ ] Write-up against published ePillID results
- [ ] Export the embedding network to ONNX and TensorRT (fp16) for real-time inference on Jetson
- [ ] FAISS gallery built from fine-tuned embeddings, plus an image-query REST API
- [ ] Integrate NIH/NLM C3PI images (133k-image manifest; NDC-based label mapping and de-duplication)
- [ ] Five-fold cross-validation

## Acknowledgements and data

- Model and benchmark code: **ePillID** by Usuyama et al., *"ePillID Dataset: A Low-Shot Fine-Grained Benchmark for Pill Identification"*, CVPR Workshops 2020 (MIT License, [usuyama/ePillID-benchmark](https://github.com/usuyama/ePillID-benchmark)). My changes are on the `medicineai-jetson` branch of the submodule.
- Images: the NIH/NLM Pill Image Recognition Challenge and the C3PI collection. Datasets and trained weights are not redistributed in this repository.

*Research prototype, not a medical device. Do not use it to make medication decisions.*
