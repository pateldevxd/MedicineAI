# MedicineAI: Pill Identification on the Edge (NVIDIA Jetson)

MedicineAI identifies prescription pills from photos. It takes a consumer photo of a pill, front and/or back, and retrieves the matching pill type from a reference gallery of **4,902 pill types**. It uses deep metric learning (a ResNet50 embedding network trained with combined classification and metric losses) and similarity search. All training, evaluation and retrieval run **on an 8 GB NVIDIA Jetson Orin NX edge device**, with no cloud GPU.

> **Result:** on the held-out ePillID test fold, which was never used for training or model selection, the fine-tuned model reaches **89.3% top-1** and **99.8% top-5** two-sided retrieval accuracy over 4,902 pill types (mAP 0.942). Across four cross-validation models it scores **89.7% ± 0.3%**. A ResNet101 model reaches **93.3%** on its own, and an ensemble of the four ResNet50 models plus two ResNet101 models with rotation test-time augmentation reaches **94.7% top-1** (mAP 0.972). Training took about 5 hours on a Jetson Orin NX. Earlier small-batch runs reached **about 1%**. Exported to **TensorRT fp16**, the model embeds a photo in **3.4 ms** on the Jetson (4.7× faster than PyTorch), with identical test accuracy. A web app, CLI and REST API find the pill in an uncropped photo with a detector and identify it with a 4-model TensorRT ensemble fine-tuned for phone photos: **94.9% top-1** on held-out close-ups and **87.5%** on synthetic uncropped scenes, in about **240 ms** for a front and back photo, with drug names from the FDA NDC directory. A single ResNet101 (93.3%) answers in about 54 ms.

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

### Cross-validation

Following the benchmark's protocol, fold 4 stays the fixed test set and one model is trained per validation fold (0–3), each for up to 120 epochs with the same configuration (`scripts/run_cv.sh`, about 5 hours per fold on the Jetson):

| Validation fold | Best epoch | Top-1 | Top-5 | mAP |
|---|---|---|---|---|
| 0 | 110 | 89.6% | 99.8% | 0.945 |
| 1 | 96 | 89.6% | 99.8% | 0.944 |
| 2 | 108 | 90.1% | 99.7% | 0.946 |
| 3 (main run) | 110 | 89.3% | 99.8% | 0.942 |
| **Mean ± std** | | **89.7% ± 0.3%** | **99.8% ± 0.1%** | **0.944** |

The spread is small, so the 89.3% of the main run is a typical result, not a lucky split.

### Ensembles and test-time augmentation

The four cross-validation models, and two ResNet101 models trained with the same recipe (validation folds 3 and 0), can be combined with no retraining (`scripts/evaluate_ensemble.py`). Each image's embedding is averaged over four rotations (pills have no fixed orientation in a photo), and models are combined by concatenating their normalized embeddings, which averages their cosine similarities. Held-out fold 4:

| Models | Test-time augmentation | Top-1 | Top-5 | mAP |
|---|---|---|---|---|
| 1 ResNet50 | none | 89.3% | 99.8% | 0.942 |
| 1 ResNet50 | 4 rotations | 90.6% | 99.8% | 0.949 |
| 1 ResNet101 (validation fold 3) | none | 93.3% | 99.8% | 0.965 |
| 1 ResNet101 (validation fold 0) | none | 89.9% | 99.4% | 0.944 |
| 2 ResNet50 | none | 90.9% | 99.8% | 0.952 |
| 2 ResNet50 | 4 rotations | 92.5% | 99.8% | 0.960 |
| 4 ResNet50 | none | 93.0% | 99.8% | 0.962 |
| 4 ResNet50 | 4 rotations | 93.9% | 99.8% | 0.967 |
| 4 ResNet50 | 4 rotations + mirror | 93.9% | 99.8% | 0.967 |
| 2 ResNet101 | 4 rotations | 94.25% | 99.8% | 0.969 |
| 4 ResNet50 + ResNet101 | 4 rotations | 94.25% | 99.8% | 0.969 |
| **4 ResNet50 + 2 ResNet101** | **4 rotations** | **94.7%** | **99.8%** | **0.972** |

Ensembling and rotation each help, and the gains add up. Mirror images add nothing over rotations and double the cost. The deeper ResNet101 alone gains 4 points over a ResNet50 and carries most of the final ensemble. The second ResNet101 scores only 89.9% alone, the same as a ResNet50, so a single run's held-out score varies by several points with its validation fold; it still adds half a point to the ensemble because its mistakes differ. The six-model ensemble runs 24 forward passes per photo, so it stays a benchmark result. The web app serves the two ResNet101 models with rotations instead (8 passes per photo, 94.25%), with TensorRT engines.

### Comparison with the ePillID paper

The ePillID paper (Usuyama et al., *ePillID Dataset: A Low-Shot Fine-Grained Benchmark for Pill Identification*, CVPR Workshops 2020) reports multi-head metric learning, the method used here, with two-sided queries. Its MAP@1 is the top-1 accuracy above, MAP is mAP and GAP is micro-AP. Paper figures are the mean ± standard deviation of the holdout metrics of 4-fold cross-validation: four models, each chosen on a different validation fold, tested on the held-out fold. The ResNet50 row of this work follows the same protocol; the ResNet101 rows are single runs.

| Model | Top-1 (MAP@1) | mAP (MAP) | micro-AP (GAP) |
|---|---|---|---|
| Paper: ResNet50 | 89.06 ± 1.05 | 94.02 | 78.27 |
| Paper: ResNet101 | 90.65 ± 0.60 | 94.99 | 79.83 |
| Paper: best, ResNet152 + compact bilinear pooling | 92.01 ± 0.67 | 95.76 | 81.20 |
| This work: ResNet50, 4 cross-validation models | 89.66 ± 0.33 | 94.42 | 77.10 |
| This work: ResNet101, validation fold 3 (served) | 93.29 | 96.49 | 84.14 |
| This work: ResNet101, validation fold 0 | 89.94 | 94.39 | 79.79 |
| This work: 2 ResNet101 + 4 rotations | 94.25 | 96.95 | 84.85 |
| **This work: 4 ResNet50 + 2 ResNet101 + 4 rotations** | **94.73** | **97.15** | 82.97 |

The ResNet50 reproduces the paper's ResNet50. The two ResNet101 runs average 91.6% top-1, a little above the paper's ResNet101, and the better one scores above the paper's best mean (92.01%). The ensembles go further, but the paper reports no ensembles or test-time augmentation, so they are not a like-for-like comparison. A single run is not a mean: the two ResNet101 runs here differ by 3.4 points, far more than the paper's ± 0.60, so more ResNet101 runs are needed for a firm comparison.

### Real photos: pill detection and scene fine-tuning

ePillID's consumer photos are already cropped to one pill. A real phone photo is not, so the web app first finds the pill with a detector (Faster R-CNN MobileNetV3-FPN, trained on synthetic scenes of NIH pills pasted onto COCO backgrounds; AP50 0.997). The identifier then sees the detector's box padded to a square with black (`scripts/pill_detector.py`).

To test the whole pipeline, each held-out fold-4 photo was pasted, rotated, lit and shadowed, onto an unseen background photo: 630 scenes, 626 front/back pairs (`scripts/evaluate_pipeline.py`). Fine-tuning the identifiers on detector crops of training-fold scenes closed most of the gap:

| Served model | Close-up pairs, top-1 | Scene pairs, top-1 | Scene pairs, top-5 |
|---|---|---|---|
| 2× ResNet101 + rot4 (trained on close-ups only) | 94.25% | 67.7% | 85.6% |
| ResNet101 fine-tuned on scene crops | 93.77% | 77.6% | 94.6% |
| 5 scene fine-tuned models + rot4 | 94.25% | 85.9% | 96.3% |
| **4 models, 3 of them also trained with phone-photo augmentation, no TTA (served)** | **94.89%** | **87.5%** | **96.3%** |

Both ensembles were chosen by `scripts/screen_models.py`, which caches every model's embeddings once and then scores single models and greedy ensembles in seconds. TensorRT numbers through the deployed search code.

**Phone-photo robustness.** A stress test of the app showed blur and heavy JPEG compression as the weak spots, so three members were fine-tuned again with blur, motion blur, dim light and JPEG artefacts on the training photos (`MEDICINEAI_PHOTO_AUG=1`, model selection by top-1). Screening then ranked ensembles by a robust score: mean top-1 over close-ups and clean, blurred, JPEG-30 and dimmed scenes. The served ensemble (`classification_results/ensemble_photo4`: `r101_scene_ft`, `r101_s_photo`, `r50_v1_photo`, `r50_v2_photo`) scores 0.797 against 0.784 for the previous one, and needs no rotations, so it runs 4 forward passes per photo instead of 20. Fine-tuning the detector with the same augmentation made it worse (it found the pill in 65% of scenes against 91%), so the original detector stays.

Stress test of the running app, the same 100 synthetic scene pairs uploaded through `/identify` (`scripts/stress_test_app.py`), top-1 / top-5:

| Condition | Previous ensemble | Served ensemble |
|---|---|---|
| Original scenes | 86% / 98% | **88% / 98%** |
| Upscaled to 4000 px | 86% / 98% | **88% / 97%** |
| Tilted camera | 85% / 97% | 85% / 98% |
| Dim light (45%) | 78% / 94% | **82% / 94%** |
| JPEG quality 30 | 71% / 90% | **76% / 91%** |
| Gaussian blur, radius 2 px | 60% / 86% | **64% / 86%** |

Blur is still the weak spot, so a sharp photo matters more than resolution or angle.

### On-device inference (TensorRT)

The embedding network (the only part needed at query time) is exported to ONNX and compiled into a TensorRT fp16 engine on the Jetson. Speed is measured on the Jetson Orin NX at 40 W, as model time on preprocessed 224×224 images:

| Backend | Latency, 1 photo | Throughput, batch 32 | Held-out top-1 / top-5 |
|---|---|---|---|
| PyTorch fp32 | 15.7 ms | 176 img/s | 89.3% / 99.8% |
| PyTorch AMP (fp16 autocast) | 19.3 ms | 281 img/s | n/a |
| **TensorRT fp16** | **3.4 ms** (4.7× faster) | **1,050 img/s** (6×) | **89.3% / 99.8%** |
| ResNet101 PyTorch fp32 | 30.1 ms | 114 img/s | 93.3% / 99.8% |
| ResNet101 PyTorch AMP | 37.5 ms | 179 img/s | n/a |
| **ResNet101 TensorRT fp16** | **5.2 ms** (5.8× faster) | **634 img/s** (5.6×) | **93.3% / 99.8%** |

The TensorRT embeddings agree with PyTorch fp32 to a cosine similarity of at least 0.99996 on real test photos, and the engine scores the same on the held-out fold when run through the benchmark's own evaluator. The engine is 56 MB, against 115 MB for the fp32 ONNX model. Rows without a backbone are the ResNet50. The ResNet101 engine (92 MB) also matches PyTorch exactly on the held-out fold (minimum cosine 0.99997), and costs 1.8 ms more per photo.

## Run the web app

### On the Jetson where the models are trained (this project's device)

```bash
cd ~/MedicineAI
source .venv/bin/activate

# Start it in the terminal (Ctrl+C stops it)
python scripts/serve_api.py --run_dir classification_results/ensemble_photo4
# -> open http://127.0.0.1:8000  (API docs: http://127.0.0.1:8000/docs)
```

Or keep it running in the background as a systemd user service:

```bash
systemd-run --user --unit=medicineai-web --working-directory="$HOME/MedicineAI" \
  --setenv=PYTHONUNBUFFERED=1 \
  "$HOME/MedicineAI/.venv/bin/python" scripts/serve_api.py --run_dir classification_results/ensemble_photo4

systemctl --user status medicineai-web       # is it running?
journalctl --user -u medicineai-web -f       # live log
systemctl --user stop medicineai-web         # stop it (start again with the systemd-run line above)
curl -s 127.0.0.1:8000/health                # {"status":"ok", ... "backend":"tensorrt ensemble of 4", "detector":true}
```

It takes about 10 s to start (loading 4 TensorRT engines, the gallery and the detector) and uses about 1.6–1.8 GB of RAM, so stop it before training. The transient unit does not survive a reboot: run the `systemd-run` line again after one.

**Open it from your laptop.** The app listens on localhost only. Forward the port over SSH and open http://127.0.0.1:8000 on the laptop:

```bash
ssh -L 8000:127.0.0.1:8000 <user>@<jetson-ip>
```

In VS Code Remote-SSH the port is forwarded automatically (Ports tab). `--host 0.0.0.0` makes it reachable on the local network instead; it has no login, so only do that on a trusted network.

| Option | Use |
|---|---|
| `--run_dir DIR` | a single run or an ensemble directory (with `ensemble.json` and `gallery/`) |
| `--port 8000` / `--host 127.0.0.1` | where it listens |
| `--pytorch` | use `best_model.pth` instead of the TensorRT engines (slower, works without TensorRT) |
| `--no_detector` | identify uploads as they are, without cropping |

### From a fresh clone

The trained weights, TensorRT engines and galleries (several GB) are not in git: `classification_results/` is ignored. After installing (see [Reproducing](#reproducing)) and either training the models or copying `classification_results/` from the Jetson, build what the app needs:

```bash
for RUN in r101_scene_ft r50_v2_photo r101_s_photo r50_v1_photo; do
  python scripts/export_onnx.py classification_results/$RUN             # -> export/*.onnx
  scripts/build_trt_engine.sh classification_results/$RUN fp16          # -> export/*_fp16.engine (rebuild per device)
done
python scripts/build_gallery.py classification_results/ensemble_photo4  # embed the 9,804 reference images
python scripts/build_ndc_names.py --download                            # drug names from the FDA NDC directory
python scripts/evaluate_search.py classification_results/ensemble_photo4  # check: 94.89% top-1 on held-out fold 4
python scripts/serve_api.py --run_dir classification_results/ensemble_photo4
```

The detector is `classification_results/detector/best_model.pth` (`python scripts/train_detector.py`). Without a GPU or TensorRT, add `--pytorch` to `build_gallery.py` and `serve_api.py`.

## Try it: identify a pill

![Web app: a held-out test pair identified as Ramipril (Teva), ranked first, with the matching reference image](docs/images/web_demo.png)

```bash
RUN=classification_results/ensemble_photo4                # the served ensemble, or any single run directory
python scripts/serve_api.py --run_dir $RUN                  # open http://127.0.0.1:8000
```

The web page takes a front photo and an optional back photo and shows the top 5 pill types with drug name, strength, manufacturer, NDC code, match score and the closest reference image. **Try a test example** runs a random pair from the held-out test fold and marks the correct pill.

The fine-tuned model embeds all 9,804 reference images (4,902 pill types) into a FAISS index. A query photo is matched against every reference image, scored per pill type, and with two photos the front and back scores are averaged. This is exactly the benchmark's scoring: run on the held-out fold, the tool reproduces the measured accuracy, **94.89% top-1 / 100% top-5** for the served ensemble. Uploads go through the pill detector first, so uncropped photos work too (87.5% top-1 on the synthetic test scenes, see above).

`--run_dir` takes a single run or an ensemble directory: a folder with an `ensemble.json` and its own gallery. The served one combines four models fine-tuned on scene crops, three of them with phone-photo augmentation, exactly as `scripts/evaluate_ensemble.py` does:

```json
{"run_dirs": ["classification_results/r101_scene_ft", "classification_results/r50_v2_photo",
              "classification_results/r101_s_photo", "classification_results/r50_v1_photo"], "tta": "none"}
```

| Served model (TensorRT fp16) | Held-out top-1 | One photo | Front + back photos |
|---|---|---|---|
| ResNet101 | 93.3% | 37 ms | 54 ms |
| **2 ResNet101 + 4 rotations** | **94.25%** | **65 ms** | **105 ms** |

Median end-to-end time on the Jetson, 30 runs, with the web app running (`scripts/export_served_report_data.py`, varies by about ±5 ms between runs): read the photos, embed, search all 9,804 references, rank 4,902 pill types.

From the command line:

```bash
python scripts/build_gallery.py $RUN                        # embed the gallery (14 s with TensorRT)
python scripts/build_ndc_names.py --download                # drug names from the FDA NDC directory
python scripts/pill_search.py front.jpg back.jpg --run_dir $RUN
```

```
2 photo(s), 40.4 ms, gallery of 9804 reference images / 4902 pill types

rank  score  NDC product drug (FDA NDC directory)          labeler
1     0.951  63010-0027  VIRACEPT 625 mg                   AGOURON
2     0.690  53808-0809  Viracept                          State of Florida DOH Central P
3     0.653  00456-1550  Savella 50 mg                     Allergan, Inc.
```

The runner-up here is the same drug (Viracept) from a different supplier, so the model's second guess is visually and pharmacologically sensible.

As a REST API (FastAPI; binds to localhost by default; interactive docs at `/docs`):

```bash
curl -X POST 127.0.0.1:8000/identify -F front=@front.jpg -F back=@back.jpg -F k=5
```

**Drug names.** ePillID labels pills only by NDC code. `scripts/build_ndc_names.py` joins those codes with the FDA's current and discontinued NDC listings, after normalizing the 4-4, 5-3 and 5-4 code formats. That names **4,886 of 4,902 pill types (99.7%)**. Strength and dosage form are only available for products that are still listed (about a quarter); the discontinued listings omit them.

| End to end on the Jetson (TensorRT fp16) | Time |
|---|---|
| One photo: decode, embed, search 9,804 references, rank | about 28 ms (median of 30) |
| Two photos through the CLI | about 45 ms (median of 30) |
| Two photos over HTTP (`/identify`) | about 50 ms (single ResNet50, no detector) |
| Two uploads over HTTP, served ensemble (detector + 4 models) | about 240 ms (median of 100 scene pairs; 500 ms at 4000 px) |

The model was trained on ePillID consumer photos, which are segmented 224×224 crops of a single pill. Photos taken differently, such as uncropped, several pills, or unusual lighting, go through the pill detector first. Accuracy on uncropped photos was measured on synthetic scenes (87.5% top-1 for a front + back pair); real phone photos with several pills, or the pill touching other objects, will score lower (see [Real photos from the web](#real-photos-from-the-web)).

### Real photos from the web

As a last check, the served app was given freely licensed real photos of pills from Wikimedia Commons (one photo each, no back side). Of about 23 photos, only 4 showed a pill type that is in the 4,902-type gallery:

| Photo | Rank of the right pill |
|---|---|
| Cialis 20 mg, one tablet on a table | **1** (score 0.88) |
| Viagra, "Pfizer" side, cut off at the edge | 2 |
| Nexium 40 mg, close-up of several capsules | 3 |
| Nexium 40 mg, a pile of about 30 capsules | not in the top 5 |

Four photos are too few for an accuracy figure, but they show the limits that matter for real use:

1. **Coverage.** The gallery is the 4,902 US prescription pill types of ePillID (2019). Most photos found online show pills it does not contain: ibuprofen, other manufacturers' generics, non-US products. A real tool needs a gallery of current products, such as NIH/NLM reference images.
2. **No "unknown pill" answer.** A pill that is not in the gallery still gets a confident answer (a Lupin sertraline tablet came back as levothyroxine), with scores of 0.65–0.79, not far below a correct match.
3. **One pill per photo.** In a pile, the detector picks one capsule that is partly hidden or shows its blank side.

So the best photo is one pill, sharp, imprint up, plus a second photo of the back. This is a research project, not a medical device: always confirm a pill with a pharmacist.

## Engineering highlights

These are the problems I diagnosed and fixed to make research code from a datacenter GPU run reliably on an edge device:

1. **Found why training wasn't learning.** Earlier runs used batch sizes of 4–8 to fit in memory. The balanced sampler builds each batch around about 7 images per pill type, so a batch of 8 held **one** pill type, and the contrastive and triplet losses had almost no real negatives. Profiling memory against batch size led to a batch of 32 with mixed precision. Accuracy went from about 1% to over 83%.
2. **Mixed precision done safely.** fp16 autocast runs on the ResNet50 backbone. The cosine and ArcFace heads (`acos`/`sqrt` margins over 9,804 classes) are pinned to fp32 to avoid numerical instability. GPU memory peaks at 2.9 GB.
3. **Fixed an out-of-memory crash caused by a leak.** Training was killed by the Linux OOM killer after about 10 epochs. Process-level memory tracking (RSS and swap) traced it to the evaluator creating a 3-million-point matplotlib precision-recall figure at every validation and never closing it, which leaked 300–600 MB each time. After the fix, process memory stays flat at about 2.37 GB across validations.
4. **Exactly resumable training.** Each epoch saves an atomic checkpoint with the model, optimizer, LR scheduler, AMP scaler, early-stopping state, metric history and RNG states. After the OOM crash, training resumed from the last epoch with no lost progress beyond one epoch. A one-command `tmux` launcher handles new and resumed runs, with per-run configs, logs and `tegrastats` telemetry.
5. **Ported legacy code to a modern stack.** The original code targeted Python 3.6 and Azure ML. It now runs on PyTorch 2.8 (CUDA 12.6, Jetson sm_87 build), NumPy 1.26 and scikit-learn 1.7. That required a local experiment logger in place of Azure ML, loading a LabelEncoder pickle from scikit-learn 0.19, NumPy alias compatibility for imgaug, and tensor-API fixes.
6. **Edge deployment with verified accuracy.** I exported the embedding branch to ONNX with a dynamic batch size and built a TensorRT fp16 engine. A small runtime wrapper uses PyTorch CUDA buffers on a dedicated stream, so it needs no extra CUDA bindings. It plugs into the original evaluator, which proved the 4.7× faster engine loses no accuracy.
7. **A search tool verified against the benchmark.** The FAISS search pipeline re-implements the evaluator's scoring (best match per pill type, front/back averaging). Running it on the benchmark's own held-out query pairs gives the same accuracy to the decimal, and it evaluates the fold in 4 s, against 2 min for the original evaluator.
8. **Corrected a metric misreading.** An earlier report quoted "79.87% top-1" for a checkpoint whose real top-1 was 0.80%, a decimal-place misread. Auditing the evaluation code caught it, and each result now records the metric definition it was computed with.

## Hardware and stack

| | |
|---|---|
| Device | NVIDIA Jetson Orin NX 8 GB (Seeed reComputer), Ampere GPU with 1,024 CUDA cores, 6× Cortex-A78AE |
| Software | JetPack 6.2 (L4T R36.4.3), CUDA 12.6, cuDNN 9.3, Ubuntu 22.04 |
| ML | PyTorch 2.8 and torchvision 0.23 (Jetson wheels), FAISS, scikit-learn, imgaug |
| Deployment | ONNX (opset 17), TensorRT 10.3 fp16 engine built with `trtexec`, FAISS, FastAPI and uvicorn |
| Ops | Remote access through Tailscale and VS Code Remote-SSH, `tmux`, `tegrastats` |

## Repository layout

```
MedicineAI/
├── code/ePillID-benchmark/   # git submodule: my fork (pateldevxd/ePillID-benchmark), branch `medicineai-jetson`
│                             #   (AMP, resumable checkpoints, OOM fix, modern-stack port)
├── scripts/
│   ├── train_jetson.sh            # launch / resume a training run in tmux (per-run logs + telemetry)
│   ├── summarize_run.py           # per-epoch metrics table + training-curve figure from a run's logs
│   ├── evaluate_holdout.py        # held-out test-fold evaluation (PyTorch checkpoint or TensorRT engine)
│   ├── export_onnx.py             # export the embedding network to ONNX (dynamic batch)
│   ├── build_trt_engine.sh        # build a TensorRT fp16 engine with trtexec
│   ├── trt_embedder.py            # TensorRT runtime wrapper (PyTorch CUDA buffers)
│   ├── benchmark_inference.py     # latency/throughput: PyTorch fp32 / AMP vs TensorRT
│   ├── build_gallery.py           # embed the reference gallery with the fine-tuned model -> FAISS index
│   ├── pill_search.py             # identify a pill from 1-2 photos (CLI + PillSearcher class)
│   ├── evaluate_search.py         # verify the search tool against the benchmark on the held-out fold
│   ├── serve_api.py               # FastAPI web app + REST API (/identify, /example)
│   ├── web/index.html             # the web page (single file, no external dependencies)
│   ├── build_ndc_names.py         # NDC code -> drug name from the FDA NDC directory
│   ├── run_cv.sh                  # cross-validation: one model per validation fold, resumable
│   ├── summarize_cv.py            # per-fold held-out metrics with mean and standard deviation
│   ├── evaluate_ensemble.py       # ensembles of checkpoints and test-time augmentation
│   ├── export_report_data.py      # numbers behind the project report -> docs/report_data
│   ├── evaluate_trained_model.py  # standalone two-sided retrieval evaluation of a checkpoint
│   ├── extract_features.py        # ImageNet ResNet50 embeddings (baseline)
│   ├── build_faiss_index.py       # FAISS inner-product index over embeddings
│   ├── evaluate_retrieval.py / evaluate_heldout.py / analyze_errors.py   # baseline evaluation
│   └── search_pills.py / visual_search.py   # query the baseline (ImageNet) index with an image
├── data/pill_names.csv        # NDC product -> drug name, strength, form, labeler (public FDA data)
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

RUN=classification_results/<run_dir>
python scripts/evaluate_holdout.py $RUN                     # final test on held-out fold 4
python scripts/export_onnx.py $RUN                          # -> $RUN/export/embedding_<backbone>.onnx
scripts/build_trt_engine.sh $RUN fp16                       # -> TensorRT engine (about 6 min on Orin NX)
python scripts/evaluate_holdout.py $RUN --engine export/embedding_<backbone>_fp16.engine
python scripts/benchmark_inference.py $RUN                  # speed: PyTorch vs TensorRT
python scripts/build_gallery.py $RUN                        # FAISS gallery from fine-tuned embeddings
python scripts/evaluate_search.py $RUN                      # search tool reproduces the held-out accuracy
python scripts/serve_api.py --run_dir $RUN                  # REST API on 127.0.0.1:8000

scripts/run_cv.sh                                           # cross-validation folds 0-2 (resumable)
python scripts/evaluate_ensemble.py $RUN classification_results/cv_val{0,1,2}_bs32_amp --tta rot4
NETWORK=resnet101 scripts/train_jetson.sh                   # ResNet101 run (validation fold 3)
NETWORK=resnet101 VAL_FOLDS=0 scripts/run_cv.sh             # ResNet101 on validation fold 0

python scripts/train_detector.py                             # pill detector on synthetic scenes
python scripts/make_scene_crops.py                           # detector crops of training-fold scenes
scripts/train_queue.sh                                       # fine-tune the models on scene crops
python scripts/screen_models.py r101_scene_ft r50_v1_max ... # single models + ensembles, close-ups and scenes

ENS=classification_results/ensemble_photo4                    # contains ensemble.json (see above)
python scripts/build_gallery.py $ENS                         # needs each member's TensorRT engine
python scripts/evaluate_search.py $ENS                       # 94.89% top-1 on held-out fold 4 (close-ups)
python scripts/evaluate_pipeline.py --run_dir $ENS           # 87.5% top-1 on the synthetic scenes
python scripts/serve_api.py --run_dir $ENS
```

## Roadmap

- [x] Final held-out (fold 4) evaluation: 89.3% top-1 / 99.8% top-5 (two-sided)
- [x] Comparison with published ePillID results (see above)
- [x] Export the embedding network to ONNX and TensorRT (fp16): 3.4 ms per photo, with no accuracy loss
- [x] FAISS gallery built from fine-tuned embeddings, a search CLI and a REST API (about 50 ms per query)
- [x] Pill detection and cropping for uncropped phone photos; scene fine-tuned 5-model ensemble: 85.9% top-1 on synthetic scenes, 94.25% on close-ups
- [x] Drug names for NDC codes from the FDA NDC directory (99.7% of pill types)
- [x] Web app: photo upload, top-5 matches with names and reference images
- [ ] Integrate NIH/NLM C3PI images (133k-image manifest; NDC-based label mapping and de-duplication)
- [x] Cross-validation (4 models, fold 4 held out): 89.7% ± 0.3% top-1; 4-model ensemble + rotation TTA: 93.9%
- [x] ResNet101 backbone: 93.3% alone; 5-model ensemble + rotation TTA: 94.25% (goal: 94%+)
- [x] Second ResNet101 (validation fold 0): 6-model ensemble + rotation TTA: **94.7%**
- [x] Web app serves 2 ResNet101 + rotation TTA in TensorRT: 94.25% top-1, about 100 ms per front + back query
- [x] Web app serves the scene ensemble (5 models, rotation TTA, detector): about 240–280 ms per front + back upload
- [x] Phone-photo augmentation (blur, JPEG, dim light): served 4-model ensemble, 94.89% close-ups / 87.5% scenes, no TTA
- [x] Real photos from the web: right pill ranked 1st, 2nd and 3rd on three of four in-gallery photos; gallery coverage and unknown pills are the main limits
- [ ] Not done: a gallery of current products, an "unknown pill" answer, several pills per photo

**Status (December 2026): complete.** The served app is `classification_results/ensemble_photo4` with the original detector.

## Acknowledgements and data

- Model and benchmark code: **ePillID** by Usuyama et al., *"ePillID Dataset: A Low-Shot Fine-Grained Benchmark for Pill Identification"*, CVPR Workshops 2020 (MIT License, [usuyama/ePillID-benchmark](https://github.com/usuyama/ePillID-benchmark)). My changes are on the `medicineai-jetson` branch of the submodule.
- Images: the NIH/NLM Pill Image Recognition Challenge and the C3PI collection. Datasets and trained weights are not redistributed in this repository.

*Research prototype, not a medical device. Do not use it to make medication decisions.*
