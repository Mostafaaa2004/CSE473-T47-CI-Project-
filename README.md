# CSE473 Computational Intelligence Project (Team T47)

**Course:** CSE473 Computational Intelligence, Ain Shams University (Team T47)
**Goal:** Train a Convolutional Autoencoder from scratch on a 10-class 64x64 RGB subset of ImageNet-1k (Part A), then test whether its learned encoder helps downstream classification under 100% labels and scarce 10% labels (Part B).

---

## 1. Quick Links (GitHub, Shared Drive & One-Click Colab)

- **GitHub Repo (all code, docs & notebooks):**
  https://github.com/Mostafaaa2004/CSE473-T47-CI-Project-
- **Shared Google Drive (`data/` and `results/` only):**
  https://drive.google.com/drive/folders/1jifb2dXVqpJI1cEsbHBz9zzgqOFl7ReM
- **Architecture Visual Guide (4-page PDF):**
  `doc/autoencoder_illustration.pdf`
- **One-Click Google Colab Notebooks:**
  1. **Part A - Autoencoder (Teammate A):**
     https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/01_autoencoder.ipynb
  2. **Part B - Frozen Probes & Fine-Tuning (Teammate B):**
     https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/02_probes_and_finetune.ipynb
  3. **Part B - Random Baseline & ResNet-18 Ceiling (Teammate C):**
     https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/03_baseline_and_resnet18.ipynb
  4. **Final Report & TEST Confusion Matrix:**
     https://colab.research.google.com/github/Mostafaaa2004/CSE473-T47-CI-Project-/blob/main/notebooks/04_final_report.ipynb

---

## 2. How Teammates Get Started (Step-by-Step)

### Step A: Connect the Shared Google Drive Folder (Do This Once!)
1. Open the shared Drive link above (ask the team owner for Editor access to your Gmail).
2. **CRITICAL:** In Google Drive, go to **Shared with me** -> right-click `CSE473_T47_CI_Project` -> **Organize -> Add shortcut to Drive -> My Drive**.
   - Why? Google Colab only mounts `My Drive`, not `Shared with me`. Creating this shortcut makes `/content/drive/MyDrive/CSE473_T47_CI_Project` work identically for every teammate with zero code edits.

### Step B: How GitHub + Drive Work Together
- **GitHub (`src/`, `scripts/`, `notebooks/`, `doc/`):** Stores all Python code and thin Colab notebooks. Never put big `.npz` or `.pt` files in Git (GitHub blocks files > 100 MB, and `.gitignore` already excludes `data/*` and `results/*`).
- **Google Drive (`data/` and `results/`):** Stores `imagenet10_64x64.npz` (~140 MB) and all training checkpoints (`last.pt`, `best.pt`, `history.csv`, `done.json`) so progress survives Colab disconnects and teammates automatically share trained models.
- **Keep notebooks thin:** All real logic lives in `.py` files under `src/`. Each Colab notebook automatically runs `git clone` / `git pull` on Cell 1 so everyone runs the exact same latest code.

### Step C: Exact Team Run Order
1. **Dataset Build (1 teammate, ONCE on Kaggle):**
   - Run `scripts/build_subset.py` inside a Kaggle notebook with the *ImageNet Object Localization Challenge* attached (or run the offline single-cell copy if Kaggle Internet is off).
   - Upload the generated files (`imagenet10_64x64.npz`, `*.npy`, `splits.json`, `dataset_meta.json`, `checksums.json`) into `Google Drive -> CSE473_T47_CI_Project/data/`.
2. **Part A (Teammate A on Colab T4 GPU):**
   - Open Notebook 01 -> Runtime -> GPU -> Run All.
   - Runs the mandatory interrupt-at-epoch-2/resume-at-epoch-3 smoke test, trains all 4 AE runs (40 epochs each), saves reconstruction grids, and writes `results/part_a_autoencoder/ae_summary.json` with the winning encoder.
3. **Part B (Teammates B & C IN PARALLEL on Colab T4 GPUs):**
   - **Teammate B** (after Part A finishes) runs Notebook 02 -> extracts frozen un-augmented latents once, runs Linear Probe + 1-hidden-layer MLP Probe + Fine-Tuned AE.
   - **Teammate C** runs Notebook 03 -> runs Random-Init Baseline + ImageNet-pretrained ResNet-18 Ceiling.
   - Because each teammate calls separate runner files writing to separate subfolders under `results/part_b/`, nobody edits the same file or overwrites each other's checkpoints.
4. **Final Report (Anyone after Notebooks 01, 02, 03 finish):**
   - Run Notebook 04 -> generates `results/final_report/final_report.md`, `final_report_table.csv`, pairwise `mean gap > max std` verdicts, and the best model's TEST confusion matrix.

---

## 3. End-to-End Pipeline Map

```text
[Kaggle (once)]    Raw 160 GB ImageNet (10 train folders + official val labels)
                         |  scripts/build_subset.py
                         v
[Drive: data/]     imagenet10_64x64.npz (<200 MB uint8) + split index files
                         |
                         v
[Colab: Person A]  01_autoencoder.ipynb  (40 epochs x 4 runs, NO labels used)
                         |  saves best.pt + recon_grid.png + ae_summary.json
                         v
[Drive: results/part_a_autoencoder/]
          |                                           |
          v                                           v
[Colab: Person B]                           [Colab: Person C]
02_probes_and_finetune.ipynb                03_baseline_and_resnet18.ipynb
- Frozen Linear Probe (on saved latents)    - Random-Init Baseline (same arch as FT)
- Frozen 1-Layer MLP  (on saved latents)    - ResNet-18 Ceiling (TEST only)
- Fine-Tuned AE       (unlocked encoder)
          |                                           |
          +---------------------+---------------------+
                                |
                                v
[Colab: Final]     04_final_report.ipynb
                   -> 100% & 10% tables, ALL trials, std-rule verdicts, TEST CM
```

---

## 4. What Every File Does and Why

### Shared Config & Preprocessing (Phase 1)
| File | What It Does | Why We Built It |
|---|---|---|
| `src/config.py` | Stores the 10 classes (`0..9`), `IMAGE_SIZE=64`, `SPLIT_SEED=47`, `TEN_PERCENT_SEEDS=[47,147,247]`, `AUGMENTATION_CFG`, `MAX_CLASSIFIER_STEPS=4000`, `MAX_TRIALS_PER_MODEL=8`, early-stopping rules, and `get_paths()`. | Single source of truth so every teammate uses identical labels, splits, augmentations, and fairness limits. |
| `src/preprocessing/transforms.py` | Applies EXIF orientation, converts grayscale (`L`), `CMYK`, `RGBA`, or palette (`P`) images to RGB, resizes shorter side to 64 (bicubic), center-crops 64x64 (`uint8`). | Prevents aspect-ratio squishing and avoids crashes on non-RGB ImageNet photos. |
| `src/preprocessing/splits.py` | Builds deterministic class-stratified `TRAIN` (90%), `VAL` (10%), and fixed `TRAIN 10%` indices, plus `verify_splits()` overlap checks. | Keeps all 10 classes balanced and prevents any TRAIN/VAL/TEST data leakage. |
| `src/preprocessing/imagenet_io.py` | Finds `train/`, `val/`, and `LOC_val_solution.csv` (or CLS-LOC XMLs), scans only our 10 classes alphabetically, skips `EXCLUDED_FILENAMES`, and filters the 500 official TEST images. | Avoids scanning the other 990 ImageNet classes and guarantees exact reproducibility. |
| `scripts/build_subset.py` | Runs the 3 modules above to pack all images atomically into ONE `<200 MB` `.npz` + `.npy` index files + JSON metadata + SHA-256 checksums, plus `--smoke-test`. | Loading one `.npz` in Colab RAM takes ~2s instead of 20+ minutes opening 13,500 files on Drive. |

### Shared Training Infrastructure (Phase 2)
| File | What It Does | Why We Built It |
|---|---|---|
| `src/utils/seed.py` | `set_seed()`, `get_rng_state()`, `set_rng_state()` across Python, NumPy, PyTorch CPU, and CUDA GPU. | Ensures reproducible runs and seamless RNG continuity after resuming from `last.pt`. |
| `src/utils/checkpoint.py` | Atomic (`temp -> os.replace`) saves for `last.pt`, `best.pt`, `history.csv`, `done.json`, `trials.csv`, accumulated training time, and running max of `torch.cuda.max_memory_allocated()`. | Survives Colab disconnects cleanly, skips already-finished runs, and avoids duplicate CSV rows. |
| `src/data/dataset.py` | Loads `imagenet10_64x64.npz` into RAM, converts `uint8 (64,64,3)` to `float32 (3,64,64)` in `[0, 1]`, and builds `AUGMENTATION_CFG` + seeded `DataLoader`s. | Fast in-RAM batching and guaranteed identical image augmentation across Part B classifiers. |

### Part A: Autoencoder (Phase 3)
| File | What It Does | Why We Built It |
|---|---|---|
| `src/models/autoencoder.py` | Defines `ConvEncoder` (`3x64x64 -> 4x stride-2 conv blocks -> Flatten -> Linear -> latent_dim`), `ConvDecoder` (`ConvTranspose2d k=4,s=2,p=1 -> Sigmoid`), `ConvAutoencoder`, and `add_gaussian_noise()`. | Standard-layer hourglass architecture (no pretrained weights) that separates `encoder` for clean reuse in Part B; `k=4,s=2` prevents decoder checkerboards. |
| `src/trainers/train_ae.py` | Runs the 4 Part A experiments (`d=128`, `d=32`, `d=512`, `d=128` denoising with input-only noise), evaluates clean VAL MSE, saves 8-pair original-vs-rebuilt PNG grids, plus `run_interrupt_resume_test()`. | Tests latent bottlenecks + denoising fairly on clean VAL MSE and proves epoch-2 interrupt -> epoch-3 resume works. |
| `doc/autoencoder_illustration.pdf` | 4-page visual guide with TikZ diagrams, exact parameter tables (`2,131,811` params at `d=128`), and MSE / Gaussian NLL explanation. | Explains every architecture and math choice visually for the team and final report. |
| `notebooks/01_autoencoder.ipynb` | Thin 5-cell Colab launcher for Teammate A. | Runs smoke test, all 4 AE runs, and displays reconstruction grids without heavy code in notebooks. |

### Part B: Classifiers, Fairness & Final Report (Phase 4)
| File | What It Does | Why We Built It |
|---|---|---|
| `src/utils/metrics.py` | Computes Top-1 accuracy, macro-F1, `10x10` confusion matrix, 3-seed `mean +/- std`, and `compare_models_by_std_rule()` (`|mean_a - mean_b| > max(std_a, std_b)`). | Enforces objective, automated statistical comparison across 10%-label repeats. |
| `src/models/probes.py` & `src/trainers/train_probes.py` | Extracts frozen un-augmented latents once to disk (`winner_latents.npz`), then tunes & trains `(a) LinearProbe` (6 trials) and `(b) 1-hidden-layer MLPProbe` (8 trials) + 3-seed 10% repeats. | Measures how linearly and nonlinearly separable Part A's frozen representations are. |
| `src/models/classifiers.py` | Defines `EncoderClassifier` (used for both Fine-Tuned AE and Random Baseline) and `ResNet18Classifier` (supporting `standard` and `small_64` stems with internal ImageNet normalization). | Guarantees identical architecture between Fine-Tuned AE and Random Baseline, and keeps DataLoader pixel range `[0,1]` uniform across all models. |
| `src/trainers/train_image_clf.py` | Shared trainer enforcing `augment_train=True`, `MAX_CLASSIFIER_STEPS=4000`, early stopping on `val_loss`, `<=8` trials on 100%, and unchanged winning settings across 3 seeds on 10%. | Prevents any hidden fairness mismatch between Fine-Tune, Baseline, and ResNet-18. |
| `src/trainers/run_finetune.py` | Teammate B's 8-trial + 3-seed runner for Fine-Tuned AE. | Isolates Teammate B's experiment config cleanly. |
| `src/trainers/run_baseline_resnet.py` | Teammate C's 8-trial + 3-seed runners for Random Baseline and ResNet-18 Ceiling (`4 standard + 4 small_64` stem trials). | Isolates Teammate C's experiment config cleanly and tags ResNet-18 as TEST-only ceiling. |
| `src/utils/report.py` | Aggregates all `*_summary.json` and `*_trials.csv` files into `final_report_table.csv`, `final_report.md`, `final_comparisons.json`, and best fair model TEST confusion matrix (`.txt` + `.png`). | One-command generation of every required report table, trial log, and confusion matrix. |
| `notebooks/02..04_*.ipynb` | Thin Colab launchers for Teammate B (`02`), Teammate C (`03`), and Final Report (`04`). | Clean Git-friendly entry points for each teammate. |

---

## 5. Dependencies & Local Environment

See [`requirements.txt`](requirements.txt):
- **Dataset builder & local checks:** `Python 3.8+`, `numpy>=1.21.0`, `Pillow>=9.0.0`
- **Model training & plots (pre-installed on Google Colab):** `torch>=2.0.0`, `torchvision>=0.15.0`, `matplotlib>=3.5.0`

**On Google Colab / Kaggle:** Nothing extra to install -- all required libraries are already pre-installed!

**Optional local setup (only if running smoke tests on your own laptop):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/build_subset.py --smoke-test
```

---

## 6. Dataset, Fairness & Checkpointing Notes

- **Dataset classes (0..9):** `0: black swan`, `1: malamute`, `2: Siberian husky`, `3: meerkat`, `4: warthog`, `5: hard disc`, `6: jersey`, `7: lifeboat`, `8: book jacket`, `9: gyromitra`.
- **Splits (`SPLIT_SEED = 47`):** `TEST` = 500 official ILSVRC-2012 val images (50/class, never used for tuning or early stopping); `VAL` = 10% stratified from train folders (~1,300); `TRAIN` = remaining 90% (~11,700); `TRAIN 10%` = one fixed stratified 10% subset of `TRAIN` (~1,170).
- **Removed/corrupt images:** If any offensive or broken photo must be deleted, add its exact filename to `EXCLUDED_FILENAMES` in `src/config.py` and rebuild via `scripts/build_subset.py`.
- **Checkpointing & Resuming Note:** Every run writes `last.pt` atomically at the end of every epoch (`model`, `optimizer`, `scheduler`, `epoch`, `global_step`, `best_val`, `no_improve_epochs`, `history`, `total_train_time_sec`, running max `peak_gpu_mem_bytes`, and all 4 RNG states) and `done.json` on completion. **Note:** DataLoader shuffle order in an interrupted epoch can differ from an uninterrupted run after resuming from `last.pt`.

---

## 7. Assumptions

1. **(a) Autoencoder pretraining in the 10% label experiment:** We assume the autoencoder trains unsupervised (using NO labels) on ALL `TRAIN` images, and the 10% label limit applies strictly to supervised classifier training (probes and fine-tuning).
2. **(b) Frozen probes and the "same augmentation" rule:** Frozen probes (linear probe and 1-hidden-layer MLP) train on latent vectors encoded once from un-augmented images and saved to disk, so image-level augmentation does not apply to them. The "same augmentation" rule is enforced across every classifier trained directly on images (fine-tuned AE encoder, random-init baseline, and ResNet-18).
3. **(c) ResNet-18 on 64x64 images:** Tested BOTH the standard ImageNet stem (7x7 stride-2 + maxpool) and a 64x64 small-stride stem (3x3 stride-1 conv, no maxpool) inside ResNet-18's 8 allowed trials (4 trials each), letting VAL select the winning stem. Because ResNet-18 saw TRAIN and VAL images during ImageNet pretraining, it is compared on TEST ONLY as an upper ceiling, not a fair rival.
