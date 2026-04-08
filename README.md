# Carleton Campus Navigation Assistant
**COMP 4107 - Group 99**

An intelligent campus navigation web application that combines building image
classification, voice-driven NLP, course scheduling, and k-shortest-path
routing on Carleton University's campus map.

---

## Project Structure

```
project-group-99/
|
|-- README.md
|-- requirements.txt          # All Python dependencies
|-- setup_env.sh              # One-shot venv + dependency installer
|-- launch.sh                 # Start all three backend services in tmux
|
|-- data/                     # All datasets in one place
|   |-- campus_images/        # Labelled building photos (4 classes)
|   |   |-- Herzberg_Laboratories/
|   |   |-- Nicol_Building/
|   |   |-- Southam_Hall/
|   |   `-- Tory_Building/
|   |-- audio/                # Carleton voice clips (.m4a) + metadata.csv
|   `-- courses/              # Scraped course schedule CSVs
|       |-- fall2025/
|       |   `-- carleton_courses_clean_*.csv
|       |-- winter2026/
|       |   `-- carleton_courses_clean_*.csv
|       `-- scrape_interactive.py   # Playwright scraper to refresh data
|
|-- src/                      # All source code, organized by component
|   |
|   |-- config.py             # Central path + hyperparameter config (shared)
|   |-- data_loader.py        # PyTorch dataset + augmentation pipeline
|   |-- utils.py              # Shared utilities
|   |
|   |-- cnn/                  # Building image classifier (ResNet50)
|   |   |-- model.py          # ResNet50 feature extractor + head
|   |   |-- inference.py      # Evaluation helpers, confusion matrix
|   |   |-- ensemble.py       # K-fold ensemble inference wrapper
|   |   |-- train.py          # Single-fold cross-validation trainer
|   |   `-- sweep.py          # Full hyperparameter sweep (5 configs x 5 folds)
|   |
|   |-- cae/                  # Convolutional Autoencoder (anomaly detection)
|   |   |-- model.py          # Encoder-decoder architecture
|   |   |-- inference.py      # Reconstruction error + threshold logic
|   |   |-- train.py          # CAE trainer (unsupervised, MSE loss)
|   |   |-- train_anomaly.py  # One-class SVM anomaly head trainer
|   |   `-- eval_ood.py       # CAE vs. Oxford-IIIT Pet OOD evaluation
|   |
|   |-- voice/                # Whisper ASR fine-tuning pipeline
|   |   |-- finetune.py       # Fine-tune whisper-tiny on Carleton clips
|   |   |-- recognizer.py     # Standalone mic-based recognition demo
|   |   |-- organizer.py      # Organise raw audio into metadata.csv
|   |   |-- generate_csv.sh   # Shell helper to regenerate metadata CSV
|   |   `-- sentences_w_building.txt  # Training transcription sentences
|   |
|   `-- webapp/               # Flask APIs + frontend
|       |-- classify_api.py   # Building classifier API (port 5002)
|       |-- nlp_api.py        # NLP + voice assistant API (port 5001)
|       |-- campus_map_app/   # Static frontend served by run.py
|       |   |-- index.html
|       |   |-- script.js
|       |   |-- buildings.js
|       |   |-- graph_data.js
|       |   |-- traffic_data.json
|       |   `-- run.py        # Map proxy (port 8000)
|       `-- graph_tools/      # One-off scripts to (re)build graph data
|           |-- Graph.py, Node.py
|           |-- connect_graph.py, find_nodes.py, get_nodes.py
|           |-- generate_traffic_data.py
|           `-- mlHeuristic.py
|
|-- models/                   # Trained model artefacts
|   |-- best_model_fold_*.pth         # CNN ensemble weights (5 folds)
|   |-- cae_best.pth                  # Best CAE checkpoint
|   |-- cae_threshold.npy             # CAE anomaly threshold
|   |-- anomaly_detector.pkl          # One-class SVM
|   |-- anomaly_scaler.pkl
|   |-- anomaly_threshold.npy
|   `-- whisper-tiny-carleton-final/  # Fine-tuned Whisper model
|
|-- experiments/              # Evaluation scripts and generated results
|   |-- run_cae_report.py     # Generate CAE evaluation tables + histogram
|   |-- run_cae_report_tmux.sh
|   |-- plot_sweep_results.py
|   |-- cae_results/          # Output: tables_report.md, CSVs, histogram PNG
|   `-- results/              # CNN sweep: confusion matrices, accuracy plots
|
`-- docs/                     # Report write-up documents
    |-- METHODOLOGY_FULL.md
    |-- METHODS_RESULTS_DISCUSSION.md
    `-- RESULTS_FULL.md
```

> `data/oxford-iiit-pet/` (OOD evaluation dataset) and `.venv/` are git-ignored.
> The pet dataset is downloaded automatically by `src/cae/train_anomaly.py`
> via torchvision on first run.

---

## Quick Start

### 1. Install dependencies

```bash
bash setup_env.sh
```

Creates `.venv/` and installs all packages from `requirements.txt`.

### 2. Launch the web application

```bash
bash launch.sh
```

Kills any stale processes on ports 5001/5002/8000, then starts three services
in a tmux session named **carleton**:

| tmux window | Service | Port |
|---|---|---|
| `nlp` | NLP + Voice API (`src/webapp/nlp_api.py`) | 5001 |
| `classify` | Building Classifier API (`src/webapp/classify_api.py`) | 5002 |
| `map` | Frontend Proxy (`src/webapp/campus_map_app/run.py`) | 8000 |

The script prints the exact SSH port-forwarding command:

```
ssh -N -L 8000:localhost:8000 student@<server-ip>
```

Then open **http://localhost:8000** in your browser.

---

## Feature Overview

| Feature | Component |
|---|---|
| Building image classification | `src/cnn/` - ResNet50 5-fold ensemble |
| Anomaly / OOD rejection | `src/cae/` - Convolutional Autoencoder |
| Course schedule lookup | `src/webapp/nlp_api.py` + `data/courses/` |
| Voice assistant | `src/voice/` (Whisper ASR) + `src/webapp/nlp_api.py` |
| K-shortest path routing | `src/webapp/campus_map_app/` (Yen's algorithm) |
| Natural language query | `src/webapp/nlp_api.py` (spaCy + sentence-transformers) |

---

## Training

All training scripts read paths from `src/config.py`.

```bash
# CNN ensemble (5-fold hyperparameter sweep)
.venv/bin/python src/cnn/sweep.py

# CAE (anomaly detection backbone)
.venv/bin/python src/cae/train.py

# One-class SVM anomaly head
.venv/bin/python src/cae/train_anomaly.py

# Re-fine-tune Whisper (requires data/audio/ populated)
.venv/bin/python src/voice/finetune.py
```

---

## Evaluation

```bash
# CAE evaluation tables and reconstruction-error histogram
bash experiments/run_cae_report_tmux.sh
# Results -> experiments/cae_results/tables_report.md

# CNN sweep accuracy + confusion matrix plots
.venv/bin/python experiments/plot_sweep_results.py
```

Pre-generated results are already present in `experiments/cae_results/`
and `experiments/results/`.
