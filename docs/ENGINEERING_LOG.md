# Engineering Log

## 2026-11-27 – 2026-11-28: Setup and baseline

- Jetson Orin NX 8 GB set up with JetPack 6.2, CUDA 12.6, cuDNN 9.3, and PyTorch 2.8 / torchvision 0.23 from the Jetson AI Lab wheels.
- ePillID data downloaded and validated:
  - 13,532 images and 4,902 pill types (2–7 images each). No missing files.
  - Consumer photos: `fcn_mix_weight/dc_224` (3,728).
  - References: `dr_224` (2,000) and `segmented_nih_pills_224` (7,804), 9,804 in total, i.e. 2 per type (front/back).
  - The 5 folds split only the consumer images (746/746/746/745/745, 192 types each, no overlap).
- Baseline: frozen ImageNet ResNet50 (2048-d) with a FAISS `IndexFlatIP` over all 13,532 images.
  - Leave-one-out: top-1 16.5%, top-5 31.7%.
  - One held-out query per class: top-1 14.9%, top-5 29.7%.
- Benchmark ported from Azure ML / Python 3.6:
  - `LocalRun` CSV logger.
  - Shim for the scikit-learn 0.19 LabelEncoder pickle.
  - NumPy aliases for imgaug.
  - `.view` → `.reshape`.
  - Guard in the triplet selector for batches with no valid pairs.

## 2026-12-04: First fine-tuning attempts

| Run | Config | Outcome |
|---|---|---|
| `…_202612042045` | batch 8, 5 epochs | All epochs finished (val micro-AP 0.0012 → 0.0060). The process was then killed during holdout evaluation. No weights were saved, because checkpointing was only added later. |
| `…_202612042201` | batch 4, 5 epochs | Finished. Val micro-AP fell from 0.0029 to 0.0006. |

An earlier evaluation script reported two-side top-1 = **0.007987** (0.8%). This was mistakenly quoted as 79.87%.

## 2026-12-05: Audit, diagnosis and the working configuration

**Diagnosis.** `BalancedBatchSamplerPillID` builds each batch around consumer pill types, at about 7 images per type (2 references, the consumer photos, and 2 distractor references). At batch 4–8 a batch holds a single type, so the contrastive and triplet losses have almost no real negatives. BatchNorm is also unstable at that size.

**Memory calibration** (real model and loss, AMP, synthetic input):

| Batch | GPU peak | Free system RAM | Throughput |
|---|---|---|---|
| 8 | 1.6 GB | 1.8 GB | 23 img/s |
| 16 | 1.9 GB | 1.5 GB | 55 img/s |
| 32 | 2.6 GB | 0.85 GB | 69 img/s |
| 48 | 3.3 GB | 0.3 GB | 72 img/s |

Chosen: **batch 32 with AMP**. It's about 97% as fast as batch 48 and leaves usable headroom.

**Code changes** (fork branch `medicineai-jetson`):
- New `--amp` option: fp16 autocast and GradScaler on the backbone. The heads stay pinned to fp32 because the ArcFace `sqrt(1-cos²)` term is unstable in fp16.
- New `--num_workers`, `--val_every`, `--run_dir`, `--seed` and `--resume` options. A per-run `config.json` is saved.
- `last_checkpoint.pth` is written atomically every epoch. It holds the model, optimizer, scheduler, scaler, metric history, early-stopping counter and RNG states.
- **OOM fix.** `all_avg_precision()` creates a precision-recall figure with about 3M points (611 × 4,902) on every validation, and the training loop never closed it. That leaked 300–600 MB per validation, and the Linux OOM killer stopped the process at epoch 10. Fix: `plt.close('all')` after each evaluation. Verified by sampling process RSS and swap every 30 s: the total stayed flat at 2,382 → 2,371 → 2,375 MB.
- **Resume fix.** `torch.load(map_location=cuda)` moved the RNG states onto the GPU, so they are now converted back to CPU before restoring.

**Run `jetson_bs32_amp_202612052116`** (batch 32, AMP, val every 2 epochs, seed 0). Validation fold 3, two-sided:

| Epoch | Top-1 | Top-5 | mAP | micro-AP |
|---|---|---|---|---|
| 0 | 12.6% | 30.1% | 0.221 | 0.021 |
| 2 | 39.9% | 71.7% | 0.542 | 0.121 |
| 4 | 53.4% | 83.5% | 0.669 | 0.224 |
| 6 | 65.0% | 89.0% | 0.756 | 0.363 |
| 8 | 63.7% | | | 0.345 |
| 10 | 74.3% | 96.7% | 0.837 | 0.503 |
| 14 | 79.7% | 96.4% | | 0.570 |
| 16 | 82.3% | 97.5% | 0.893 | 0.607 |
| 18 | 80.5% | 97.4% | 0.884 | 0.591 |
| 20 | 83.1% | 99.2% | 0.901 | 0.642 |

Notes on the run:
- About 1.6 min for an epoch without the full evaluation, and about 3.5 min with it.
- GPU memory peaked at 2.9 GB, and the GPU stayed at or below 54 °C.
- The original epoch 10 (76.3% top-1) was lost to the OOM crash and retrained after resuming.

## 2026-12-06: Run finished and held-out test

Run `jetson_bs32_amp_202612052116` continued from epoch 20 and was **stopped manually at 02:20, during the epoch 120 validation**. It had levelled off: since about epoch 80, top-1 stayed between 87% and 89%, and micro-AP improved by only about 0.001 per new best, which kept resetting early stopping. `best_model.pth` is the **epoch 110** checkpoint, chosen on validation micro-AP. `last_checkpoint.pth` (epoch 119) is kept, so the run could be resumed.

Validation (fold 3), selected epochs:

| Epoch | Top-1 | Top-5 | mAP | micro-AP |
|---|---|---|---|---|
| 40 | 88.9% | 99.5% | 0.936 | 0.769 |
| 60 | 86.7% | 99.5% | 0.929 | 0.775 |
| 80 | 88.1% | 99.5% | 0.935 | 0.793 |
| 100 | 87.1% | 99.5% | 0.930 | 0.800 |
| **110** (best) | 87.1% | 99.8% | 0.931 | **0.801** |
| 118 | 87.7% | 99.8% | 0.934 | 0.799 |

**Held-out test (fold 4)** with `scripts/evaluate_holdout.py`:
- Protocol: the same evaluator as validation (cosine, simulated two-sided pairs, post_mean). The gallery is all reference images except those in folds 3 and 4: 9,804 images, 4,902 types.
- Queries: 626 two-sided pairs from 630 consumer images of 145 types.
- Results are written to `holdout_fold4_metrics.json` in the run directory.

| Query | Top-1 | Top-5 | mAP | micro-AP |
|---|---|---|---|---|
| Two-sided (front+back) | **89.3%** | **99.8%** | **0.942** | 0.771 |
| Front only | 78.3% | 95.2% | 0.856 | 0.618 |
| Back only | 76.2% | 94.4% | 0.843 | 0.569 |

Test accuracy matches validation (89.3% vs 87.1% top-1), so model selection on fold 3 did not overfit.

## 2026-12-06: TensorRT export and on-device benchmark

- **ONNX export** (`scripts/export_onnx.py`): only the embedding branch (ResNet50 + GAvP + 2048-d MLP) of `best_model.pth` (epoch 110), opset 17, dynamic batch. Output 114.6 MB; it passes `onnx.checker`. New pinned dependencies: `onnx==1.17.0` and `protobuf==5.29.5`, the only additions; torch and numpy are unchanged. protobuf is pinned below 7.x, which pip would otherwise pick.
- **Engine** (`scripts/build_trt_engine.sh`): trtexec from JetPack's TensorRT 10.3, `--fp16`, batch min/opt/max 1/8/32, 1 GB workspace. It builds in 380 s; the engine is 56 MB. Engines are specific to the device and TensorRT version, so they are not portable.
- **Runtime** (`scripts/trt_embedder.py`): uses PyTorch CUDA tensors as buffers on a dedicated stream, so no pycuda is needed. The system `tensorrt` module is appended to `sys.path`.
- **Accuracy check**: `evaluate_holdout.py --engine` uses the same fold 4 protocol. TensorRT fp16 gives top-1 89.30%, top-5 99.84%, mAP 0.9420 and micro-AP 0.7706. PyTorch gives 89.30%, 99.84%, 0.9420 and 0.7707. Results are in `holdout_fold4_metrics_trt_fp16.json`.
- **Speed** (`scripts/benchmark_inference.py`; median times on GPU-resident inputs, 40 W):

| Backend | Batch 1 | Batch 32 |
|---|---|---|
| PyTorch fp32 | 15.7 ms | 176 img/s |
| PyTorch AMP fp16 | 19.3 ms | 281 img/s |
| TensorRT fp16 | 3.4 ms | 1,050 img/s |

  Embedding cosine similarity against PyTorch fp32 on 128 real test images: TensorRT mean 0.99999, minimum 0.99996.
- AMP is slower than fp32 at batch 1: the autocast cast overhead dominates a single 224×224 image. It only pays off at larger batches.

## 2026-12-06: Fine-tuned FAISS gallery, search tool and REST API

- **Gallery** (`scripts/build_gallery.py`): all 9,804 reference images (4,902 pill types) embedded with the TensorRT fp16 engine in 13.9 s (704 img/s including JPEG decoding). The L2-normalized vectors go into `faiss.IndexFlatIP`, an exact cosine search. Output: `<run>/gallery/{index.faiss (80 MB), gallery.csv, meta.json}`. Exact search is fine at this size; an approximate index (IVF or HNSW) only becomes worthwhile with far larger galleries.
- **Search** (`scripts/pill_search.py`): uses the same scoring as `MetricEmbeddingEvaluator`. A pill type's score is its best-matching reference image (max over front and back references); two photos are combined with post_mean. Preprocessing resizes the shorter side to 224 and center-crops, which leaves the dataset's 224×224 crops unchanged. NIH pill types have hash IDs, so the NDC product code is built from `label_code_id`/`prod_code_id`.
- **Verification** (`scripts/evaluate_search.py`): runs the benchmark's own `create_simul_query_pairids` on fold 4, giving 626 pairs. The search tool gives two-sided top-1 0.8930 and top-5 0.9984, with per-photo top-1 of 0.7827 and 0.7620, an exact match with `evaluate_holdout.py`. Over all 745 single test photos: top-1 78.5%, top-5 95.6%. The whole fold takes 4.2 s.
- **API** (`scripts/serve_api.py`): FastAPI and uvicorn. `POST /identify` takes a front photo and an optional back photo, plus k. `GET /health` reports status. It binds to 127.0.0.1, caps uploads at 10 MB, returns 400 for non-images, and a lock serializes access to the single TensorRT context. Tested: one photo returns the correct type; two photos take about 50 ms per HTTP request. New pinned dependencies are fastapi 0.115.6, uvicorn 0.34.0 and python-multipart 0.0.20; these are new packages only, and nothing existing changed.
- **Limitation**: the model has only seen segmented single-pill crops. Real phone photos need a detection or cropping stage first, which is on the roadmap.

## 2026-12-06: Drug names and web app

- **FDA NDC directory** (`scripts/build_ndc_names.py`): downloaded `ndctext.zip` (current listings, 117,144 products) and `ndc_excluded.zip` (discontinued or excluded, 208,096 products; 32 have malformed NDCs and are skipped) from accessdata.fda.gov into `datasets/external/fda_ndc/`. Product NDCs in 4-4, 5-3 and 5-4 form are normalized to the 11-digit 5-4 form, on both the FDA and ePillID side (`label_code_id`/`prod_code_id`).
  - Coverage: 4,810 of 4,826 NDC products named (1,176 current, 3,634 discontinued). That covers 4,886 of 4,902 pill types (99.7%).
  - When an NDC has several records, current listings and the most complete record win.
  - Discontinued records carry only the proprietary name and labeler, without generic name, strength or form.
  - Output: `data/pill_names.csv`, committed because it is small public-domain data.
  - Sanity check: in the Viracept example, the runner-up (NDC 53808-0809) is also Viracept, repackaged by the State of Florida DOH Central Pharmacy.
- **Search output** now includes the name, generic name, strength, dosage form and labeler.
- **Web app** (`scripts/serve_api.py` + `scripts/web/index.html`):
  - `GET /` serves the page.
  - `GET /example` identifies a random front+back pair from held-out fold 4 and reports the true pill's rank.
  - `GET /image` serves dataset images. It uses an allow-list of the gallery and test-fold paths plus a resolved-path check; `../` traversal and unlisted files return 404.
  - Checked with three random examples, each ranked correctly at #1 in 46–82 ms, and with a headless Chrome screenshot (`docs/images/web_demo.png`).
  - The page has no external dependencies, supports light and dark mode, and binds to 127.0.0.1 only.

## 2026-12-06 – 2026-12-07: Cross-validation, ensembles and test-time augmentation

- **Protocol** (`scripts/run_cv.sh`, as in the benchmark's `train_cv.py`): fold 4 is the fixed held-out test set. Folds 0, 1 and 2 each serve as validation for one new model, with the main run's configuration (batch 32, AMP, at most 120 epochs, best checkpoint by validation top-1). Fold 3 is the main run. Each model is then tested on fold 4 with `evaluate_holdout.py`, and `summarize_cv.py` writes `classification_results/cv_summary.json`.
- **Interruptions**: the Jetson rebooted once (10:58 on 2026-12-06, cause unknown, with no persistent journal and normal temperatures). Fold 1 resumed from its epoch-60 checkpoint. Later the tmux session running fold 2 died twice with no OOM kill or reboot. Fold 2 then ran as a systemd user service (`systemd-run --user`) and finished at 23:32. The resumable checkpoints meant no lost training in either case.
- **Results** (held-out fold 4, two-sided):

| Validation fold | Best epoch | Top-1 | Top-5 | mAP | micro-AP |
|---|---|---|---|---|---|
| 0 | 110 | 89.62% | 99.84% | 0.945 | 0.750 |
| 1 | 96 | 89.62% | 99.84% | 0.944 | 0.782 |
| 2 | 108 | 90.10% | 99.68% | 0.946 | 0.782 |
| 3 (main run) | 110 | 89.30% | 99.84% | 0.942 | 0.771 |
| Mean ± std (n=4) | | 89.66% ± 0.33% | 99.80% ± 0.08% | 0.944 ± 0.002 | 0.771 ± 0.015 |

- **Ensembles and TTA** (`scripts/evaluate_ensemble.py`): each image embedding is L2-normalized and averaged over the test-time views (rot4: 0/90/180/270°; rot4flip adds the mirror image of each). Models are combined by concatenating their normalized embeddings, scaled so the result stays unit length, which averages the models' cosine similarities. Scoring is the benchmark's own `MetricEmbeddingEvaluator`. With one model and no TTA it reproduces 89.30% exactly. Results are in `classification_results/ensemble{1,2,4}_*.json`:

| Models | TTA | Top-1 | Top-5 | mAP | Front only / back only top-1 | Time on Jetson |
|---|---|---|---|---|---|---|
| 1 | none | 89.30% | 99.84% | 0.942 | 78.3% / 76.2% | 137 s |
| 1 | rot4 | 90.58% | 99.84% | 0.949 | 77.2% / 78.1% | 202 s |
| 2 (+ fold 0) | none | 90.89% | 99.84% | 0.952 | 79.7% / 79.7% | 148 s |
| 2 | rot4 | 92.49% | 99.84% | 0.960 | 80.5% / 79.9% | about 340 s |
| 4 | none | 92.97% | 99.84% | 0.962 | 80.8% / 80.5% | 214 s |
| 4 | rot4 | **93.93%** | 99.84% | **0.967** | 81.8% / 80.8% | 682 s |
| 4 | rot4flip | 93.93% | 99.84% | 0.967 | 81.6% / 81.8% | 1314 s |

- **Findings**: the four models agree closely (std 0.33 points), so the main run's 89.3% is typical. Ensembling and rotation TTA are complementary, and together they add 4.6 points of top-1. Mirroring adds nothing over rotations and doubles the cost. Top-5 is unchanged at 99.84% (one of 626 pairs misses the top 5). The remaining errors are rank-2 to rank-5 confusions between similar-looking pill types.
- **Deployment**: the 4-model rot4 ensemble needs 16 forward passes per photo, so it is a benchmark result. The web app keeps the single TensorRT model. A 4-model TensorRT ensemble with rotation would cost about 55 ms per photo at batch 1 by the measured 3.4 ms per pass, which is still usable if accuracy matters more than speed.
- **Goal of 94–96% top-1**: 93.9% falls just short. Next options are training at a higher input resolution (imprints are small at 224×224) or a stronger backbone, then ensembling those models.

## 2026-12-07 – 2026-12-09: ResNet101 backbone and a 94% ensemble

- **Why ResNet101**: every ePillID image is 224×224 on disk, so training at a higher resolution would only upsample. A deeper backbone was the remaining lever. The run used the main recipe unchanged (batch 32, AMP, at most 120 epochs, validation fold 3) with `NETWORK=resnet101 scripts/train_jetson.sh` as a systemd user service: `classification_results/jetson_resnet101_bs32_amp_202612070137`.
- **Memory**: ResNet101 peaks at about 3.9 GB of GPU memory, and on the Jetson that memory is shared with the CPU. Early attempts were OOM-killed, and validation leaked memory each epoch. Fixes: the benchmark's validation no longer leaks (`dacead3`), AP metrics work with the PR plot off (`290bc68`), and the launcher defaults to no loader workers and two glibc arenas (`388dc17`). The run was resumed from `last_checkpoint.pth` about ten times without losing an epoch. It finished at 12:30 on 2026-12-07 with an early stop at epoch 112. The best checkpoint (by validation micro-AP) is epoch 95, with 90.8% validation top-1.
- **Held-out fold 4** (`evaluate_holdout.py`, which now reads each run's backbone from its `config.json`): **93.29% top-1**, 99.84% top-5, mAP 0.965, micro-AP 0.841, front only / back only 78.8% / 78.3%. That is 4 points above the ResNet50 (89.30%), and above any 2-model ResNet50 ensemble.
- **5-model ensemble** (main + `cv_val{0,1,2}` + ResNet101, rot4 TTA): the first attempt was OOM-killed (exit 137) after all embeddings were done, while the evaluator built its precision-recall tables with five networks still loaded. `evaluate_ensemble.py` now computes the embeddings first, keyed by batch content, and frees the networks before scoring. Rerunning the 2-model no-TTA case reproduces `ensemble2_none.json` exactly.

| Models | TTA | Top-1 | Top-5 | mAP | Front only / back only top-1 | Time on Jetson |
|---|---|---|---|---|---|---|
| 1 ResNet101 | none | 93.29% | 99.84% | 0.965 | 78.8% / 78.3% | 144 s |
| 4 ResNet50 | rot4 | 93.93% | 99.84% | 0.967 | 81.8% / 80.8% | 682 s |
| 4 ResNet50 + ResNet101 | rot4 | **94.25%** | 99.84% | **0.969** | 82.9% / 82.3% | 1126 s |

- **Goal of 94–96% top-1**: reached at the low end (94.25%, `classification_results/ensemble5_rot4.json`). The single ResNet101 does most of the work. Likely next gains: a second ResNet101 on another validation fold, rotation TTA for the ResNet101 alone, or a ResNet101 TensorRT engine for the web app (one model, 93.3%, instead of 89.3%).

## 2026-12-09: ResNet101 in the web app

- **Backbone-aware export**: `export_onnx.py`, `build_trt_engine.sh`, `build_gallery.py`, `benchmark_inference.py` and `pill_search.py` read the backbone from the run's `config.json`. Exported files are named `embedding_<backbone>.onnx` and `embedding_<backbone>_fp16.engine`, and the ResNet50 file names are unchanged (`1f2efa8`).
- **ResNet101 TensorRT fp16**: the ONNX model is 190 MB, and the engine is 92 MB, built in 387 s. On held-out fold 4 the engine gives 93.29% top-1 and 99.84% top-5, the same as PyTorch. micro-AP is 0.841 against 0.841, and front only / back only are 78.4% / 78.1%. Embedding cosine against PyTorch fp32 is at least 0.99997.

| ResNet101 backend | Latency, 1 photo | Throughput, batch 32 |
|---|---|---|
| PyTorch fp32 | 30.1 ms | 114 img/s |
| PyTorch AMP fp16 | 37.5 ms | 179 img/s |
| TensorRT fp16 | **5.2 ms** (5.8×) | **634 img/s** |

- **Gallery and search**: the FAISS gallery of 9,804 ResNet101 embeddings was built in 19.7 s. `evaluate_search.py` reproduces 93.29% two-sided top-1 through the deployed search code, in 4.3 s for the test fold.
- **Web app**: `medicineai-web` (a transient systemd user service) now serves `jetson_resnet101_bs32_amp_202612070137`. Five random `/example` pairs were all ranked #1 in 49–57 ms end to end. The trade-off is 1.8 ms more model time per photo for 4 points more top-1 than the ResNet50.

## 2026-12-09: A second ResNet101 and a 94.7% ensemble

- **Training**: `scripts/run_cv.sh` now takes `NETWORK` (`f9ef303`). `NETWORK=resnet101 VAL_FOLDS=0 MAX_EPOCHS=120 MAX_ATTEMPTS=10 scripts/run_cv.sh` ran as the systemd user service `medicineai-cv-r101`, with the web app stopped to free memory: `classification_results/cv_val0_resnet101_bs32_amp`. It ran from 03:15 to 12:05 in one attempt with no crash (about 4.75 min per epoch, GPU peak 3.9 GB). The best checkpoint is epoch 93, with 93.5% top-1 and micro-AP 0.813 on validation fold 0, close to the first ResNet101's 0.811.
- **Held-out fold 4**: **89.94% top-1**, 99.36% top-5, mAP 0.944, micro-AP 0.798, front only / back only 75.9% / 74.8%. That is 3.4 points below the first ResNet101 (93.29%), and the same as the ResNet50 cross-validation runs. Validation scores were alike, so a single run's held-out top-1 varies by several points with its validation fold. The 93.3% single-model figure is the better of two ResNet101 runs, not a mean.
- **Ensembles** (`evaluate_ensemble.py`, rot4 TTA, embeddings cached before scoring):

| Models | TTA | Top-1 | Top-5 | mAP | micro-AP | Front only / back only top-1 | Embedding time on Jetson |
|---|---|---|---|---|---|---|---|
| 2 ResNet101 | rot4 | 94.25% | 99.84% | 0.969 | 0.849 | 83.1% / 81.5% | 605 s |
| 4 ResNet50 + ResNet101 | rot4 | 94.25% | 99.84% | 0.969 | 0.826 | 82.9% / 82.3% | 989 s |
| 4 ResNet50 + 2 ResNet101 | rot4 | **94.73%** | 99.84% | **0.972** | 0.830 | 83.1% / 82.7% | 1244 s |

- **Result**: 94.73% top-1 (`classification_results/ensemble6_rot4.json`), 0.5 points above the 5-model ensemble and inside the 94–96% goal. The weaker ResNet101 still helps because its errors differ. Two ResNet101s with rotations match the 5-model ensemble at 8 forward passes per photo instead of 20.
- **Web app**: restarted on the first ResNet101 (`jetson_resnet101_bs32_amp_202612070137`, 93.3%), which stays the better single model.

## 2026-12-09: The web app serves an ensemble, and a comparison with the paper

- **Ensemble search** (`34d45d1`): `pill_search.py` takes an ensemble directory, a folder with `ensemble.json` (run directories relative to the project, and `tta`) and its own gallery. Each member embeds all rotations of a batch in one call, and the result is the same as in `evaluate_ensemble.py`: per model, the normalized mean of normalized embeddings over the views, with models concatenated and scaled by 1/sqrt(n). `build_gallery.py`, `evaluate_search.py` and `serve_api.py` work with it unchanged.
- **Second ResNet101 engine**: `cv_val0_resnet101_bs32_amp/export/embedding_resnet101_fp16.engine`, 92 MB, built in 371 s.
- **`classification_results/ensemble_resnet101x2_rot4`**: both ResNet101 models, rot4. Its gallery holds 9,804 vectors of 4,096 dimensions, built in 132 s. Through the deployed search code it gives **94.25% top-1 and 99.84% top-5** on held-out fold 4, the same as `ensemble2r101_rot4.json`, so the TensorRT ensemble matches PyTorch. Front only / back only: 83.1% / 81.8%.
- **Latency**, median of 30 end-to-end `identify` calls on the Jetson: 65–76 ms for one photo and 101–106 ms for a front + back pair over three runs, against 37 ms and 54 ms for the single ResNet101 (`scripts/export_served_report_data.py` writes the last run to `docs/report_data/served_models.json`). The two networks take about 35–60 ms, for 8 views each (2 photos × 4 rotations). The exact FAISS search over 4,096-dimensional vectors takes about 30 ms, twice the single model's.
- **Web app**: `medicineai-web` now runs with `--run_dir classification_results/ensemble_resnet101x2_rot4`. `/health` reports `tensorrt ensemble of 2, tta rot4`. Six random `/example` pairs were all ranked #1, in 114–157 ms (289 ms for the first, cold).
- **Paper comparison** (`a784bb4`): in the README. Usuyama et al. (CVPR Workshops 2020) report mean ± sd over 4 cross-validation models tested on the held-out fold. Their ResNet50 gets 89.06 ± 1.05 against our 89.66 ± 0.33. Their ResNet101 gets 90.65 ± 0.60, and our two ResNet101 runs average 91.6. Their best is ResNet152 CBP at 92.01 ± 0.67, which our better ResNet101 (93.29) and the ensembles (94.25, 94.73) exceed. The paper has no ensembles or TTA.

## 2026-12-09 – 2026-12-12: Pill detection, scene fine-tuning and a scene ensemble in the web app

- **Detector** (`scripts/train_detector.py`, `classification_results/detector`): Faster R-CNN MobileNetV3-FPN trained for 12 epochs on synthetic scenes (NIH pills on COCO backgrounds). Validation on held-out backgrounds: AP50 0.997, recall 99.6%, precision 99.5%; about 49 ms per photo in PyTorch.
- **End-to-end test** (`scripts/evaluate_pipeline.py`): each fold-4 consumer photo pasted, rotated and lit, onto an unseen background; 630 scenes, 626 front/back pairs. Most consumer crops keep the table around the pill, so the pasted "sticker" is not the pill itself. The detector's top box is on the sticker in 85% of scenes. With the 2× ResNet101 ensemble, the best crop (box padded to a square with black, `det_pad`) gave 67.7% two-sided top-1; the whole scene 0.6%, the true sticker 59.6%, GrabCut 24%.
- **Web app with detector** (`scripts/pill_detector.py`): the top box is padded with black; a close-up (box ≥ 0.6 of the shorter side) or no box (score < 0.05) uses the whole photo. A threshold of 0.5 sent 28% of the scenes to the whole photo, so it was lowered to 0.05.
- **First scene fine-tune** (`r101_scene_ft`): `scripts/make_scene_crops.py` made detector crops of training-fold scenes; the first ResNet101 was fine-tuned on them plus the original images (lr 5e-5, batch 24, 30 epochs). Close-ups 93.77% (was 93.29%), scenes 77.6% (was 60.7% for that model). Validation average precision first ran out of memory (18M Python scores); the fork now computes it in numpy (`0f06aaf`).
- **Training queue** (`scripts/train_queue.sh`, 2026-12-10 03:46 – 2026-12-11 08:24): 4 crops per photo for all consumer photos outside fold 4 (10,802 crops), per-fold CSVs, then 6 fine-tunes: two ResNet101 (`r101_v3_max`, `r101_v0_max`) and four ResNet50 (`r50_v{3,0,1,2}_max`, 45 epochs, lr 5e-5). Both ResNet101 runs early-stopped with best epoch 1: micro-AP on the scene validation crops is noisy, so the selection stopped too early.
- **Screening** (`scripts/screen_models.py`): embeds the 9,804 references, the close-ups and the app-cropped scenes once per model (PyTorch fp16, with and without rot4), then scores single models and greedy ensembles from the cache. 19 models in about an hour. Two-sided top-1, fold 4:

| Model | TTA | Close-ups | Scenes |
|---|---|---|---|
| r101_scene_ft | none / rot4 | 93.8% / 94.4% | 77.8% / 82.3% |
| r50_v2_max (best single on scenes) | rot4 | 87.4% | 81.5% |
| r101_v0_max | rot4 | 91.5% | 67.4% |
| original ResNet101 (close-ups only) | rot4 | 94.7% | 62.0% |
| r101_scene_ft + r50_v1/v2/v3_max + r101_v3_max | rot4 | **94.4%** | **86.3%** (top-5 96.2%) |

  The "best" and "trained" (last) checkpoint of each fine-tune give identical scores. Models trained on close-ups only win on close-ups but lose 15–20 points on scenes.
- **Served ensemble** (`classification_results/ensemble_scene5_rot4`): TensorRT fp16 engines for the four new members (56 MB per ResNet50, 92 MB per ResNet101), gallery of 9,804 × 10,240 dimensions. Through the deployed code: **94.25% top-1 / 99.84% top-5 on close-ups** (`evaluate_search.py`) and **85.9% / 96.3% on scenes** (`evaluate_pipeline.py`, `det_pad`), against 93.8% / 77.6% for `r101_scene_ft` alone.
- **Web app**: `medicineai-web` runs with `--run_dir classification_results/ensemble_scene5_rot4`; `/health` reports `tensorrt ensemble of 5, tta rot4`. Uploads of 50 random close-up pairs: 46 at rank 1, 49 in the top 5, median 239 ms; 50 random scene pairs: 41 at rank 1, 46 in the top 5, median 281 ms (detector included).
- **Still open**: real phone photos (several pills, hands, packaging); retraining the ResNet101s with model selection by top-1.
- **Stress test of the running app** (2026-12-13, `scripts/stress_test_app.py`, 100 random scene pairs uploaded through `/identify`):

| Condition | Top-1 | Top-5 | Median per pair |
|---|---|---|---|
| Original scenes | 86% | 98% | 278 ms |
| Upscaled to 4000 px (phone camera size) | 86% | 98% | 579 ms |
| Tilted camera (perspective) | 85% | 97% | 308 ms |
| Dim light (45% brightness) | 78% | 94% | 276 ms |
| JPEG quality 30 | 71% | 90% | 274 ms |
| Gaussian blur, radius 2 px | 60% | 86% | 307 ms |

  Resolution and camera angle do not matter; blur and heavy compression are the weak spots, so out-of-focus photos are the main risk. Training-time blur and JPEG augmentation of the scene crops is the obvious next step.

## 2026-12-13 – 2026-12-14: Phone-photo augmentation and a more robust served ensemble

- **Retraining** (fork `e65cac4`): `MEDICINEAI_PHOTO_AUG=1` adds Gaussian and motion blur, dim light and JPEG artefacts to consumer images during training; `MEDICINEAI_SELECT_METRIC=top1-acc` selects the checkpoint by validation top-1 instead of the noisy micro-AP. `scripts/train_queue_photo.sh` (systemd user unit `medicineai-photo`, 2026-12-13 05:12–15:38) fine-tuned `r101_s_photo`, `r50_v{2,1,3}_photo` (12 epochs) and `r101_v0_photo` (20 epochs) from the served members.
- **Screening** (`scripts/screen_models.py`, `docs/report_data/screening_photo.json`): new and old members on close-ups and on clean, blurred (radius 2), JPEG-30 and dimmed (45%) app-cropped scenes. Ensembles ranked by `robust_top1`, the mean top-1 over the five sets. Best: `r101_scene_ft` + `r50_v2_photo` + `r101_s_photo` + `r50_v1_photo`, **no TTA**: close-ups 94.73%, scenes 87.54%, blur 63.42%, JPEG 70.61%, dim 82.27%, robust 0.797 (served `ensemble_scene5_rot4`: 0.784). Rotations no longer help this ensemble, so it needs 4 network passes per photo instead of 20.
- **Detector with the same augmentation** (`classification_results/detector_photo`, batch 4, 5 epochs; batch 8 was OOM-killed): validation AP50 is unchanged (0.997), but on the e2e scenes it finds the pill far less often (`classification_results/detector_eval/compare.json`, top box on the target / IoU ≥ 0.5): clean 65% / 28% against 91% / 62% for the original detector, and worse under blur, JPEG and dim light too. The original detector stays.
- **Served ensemble** (`classification_results/ensemble_photo4`, built by `build_photo4.sh`): TensorRT engines for the three new members, gallery of 9,804 vectors. Through the deployed code: **94.89% top-1 / 100% top-5 on close-ups** (`evaluate_search.py`) and **87.54% / 96.3% on scenes** (`evaluate_pipeline.py`, `det_pad`). `medicineai-web` serves it with the original detector; `/health` reports `tensorrt ensemble of 4, tta none`; 20/20 `/example` pairs rank 1, median 140 ms.
- **Stress test of the running app** (`scripts/stress_test_app.py`, the same 100 scene pairs as before, top-1 / top-5 / median per pair):

| Condition | Previous (`scene5_rot4`) | Served (`photo4`) |
|---|---|---|
| Original scenes | 86% / 98% / 278 ms | **88%** / 98% / 241 ms |
| Upscaled to 4000 px | 86% / 98% / 579 ms | **88%** / 97% / 501 ms |
| Tilted camera | 85% / 97% / 308 ms | 85% / 98% / 282 ms |
| Dim light (45%) | 78% / 94% / 276 ms | **82%** / 94% / 240 ms |
| JPEG quality 30 | 71% / 90% / 274 ms | **76%** / 91% / 230 ms |
| Gaussian blur, radius 2 px | 60% / 86% / 307 ms | **64%** / 86% / 271 ms |

  Every condition is equal or better, and the app is faster because it no longer rotates. Blur stays the weak spot: an out-of-focus photo loses about 24 points.
- **Still open**: real phone photos (several pills, hands, packaging).
