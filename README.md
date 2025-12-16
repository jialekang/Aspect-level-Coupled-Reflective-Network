# Aspect-level-Coupled-Reflective-Network
## Description
This repository provides the official implementation of ACR-Net (Aspect-level Coupled Reflective Network) proposed in the paper:

Ideology-Aware Sentiment Analysis in Political Education Reviews Using Aspect-Level Coupled Reflective Network

ACR-Net is designed for fine-grained sentiment analysis in Ideological and Political (I&P) course reviews.
Unlike traditional sentiment analysis methods that focus solely on overall polarity, ACR-Net jointly models:

1. Aspect-level sentiment polarity (positive / neutral / negative)

2. Aspect-level ideological stance (progressive / neutral / conservative)

The model further enhances robustness and interpretability by incorporating LLM-based reflective reasoning to handle implicit, metaphorical, and indirect sentiment expressions.

## Dataset Information
### Dataset Source
The dataset is collected from the Chinese University MOOC platform, consisting of student comments on ideological and political education courses.

### Dataset Characteristics
Total comments: ~12,000
Language: Chinese (with English case studies used for qualitative analysis)
Annotation level: Aspect-level
Aspects include (but are not limited to):
Course content
Teaching methods
Teacher performance
Learning experience
Ideological orientation

### Labels
Each aspect instance is manually annotated with:
Sentiment polarity:
1. Positive
2. Neutral
3. Negative
Ideological stance:
1. Progressive
2. Neutral
3. Conservative
The dataset is balanced to avoid strong class imbalance between positive and negative sentiment samples.

```bash
Data availability:
The dataset used in this study is publicly available at Figshare:
https://doi.org/10.6084m9.figshare.30892628
```
## Code Information
### Project Structure
```bash
.
├── data/                   # Dataset files and preprocessing outputs
├── models/
│   ├── ica.py               # Ideology–Emotion Coupling Analysis (ICA)
│   ├── swn.py               # Sentiment-Weighted Network (SWN)
│   ├── rsc.py               # Reflective Sentiment Calibration (RSC)
│   └── acr_net.py           # Full ACR-Net model
├── utils/
│   ├── data_loader.py       # Data loading and batching
│   ├── metrics.py           # Precision / Recall / F1
│   └── prompt_templates.py  # LLM prompt templates
├── train.py                 # Model training script
├── evaluate.py              # Evaluation and ablation studies
├── config.yaml              # Hyperparameter configuration
└── README.md

```
### Key Components
ICA module: Joint aspect-level modeling of sentiment polarity and ideological stance using coupled representations and GCN-based aggregation

SWN module: Aspect-aware lexical-level sentiment weighting with entropy regularization

RSC module: LLM-based reflective calibration using multiple reasoning chains

Joint loss function: Combines main task loss, ICA loss, SWN regularization loss, and RSC KL-divergence loss

## Usage Instructions
### Data Preparation
Download the dataset from Figshare and place it under the data/ directory.
```bash
data/
├── train.json
├── dev.json
└── test.json
```
Each data sample should contain:

Raw comment text

Extracted aspects

Aspect-level sentiment labels

Aspect-level ideology labels

### Training the Model
Run the following command to train ACR-Net:
```bash
python train.py --config config.yaml
```
Key training settings:

Optimizer: AdamW

Batch size: 16

Epochs: 30

Dropout: 0.5

Cross-validation: 10-fold

### Evaluation
To evaluate a trained model:
```bash
python evaluate.py --model_path checkpoints/acr_net.pt
```
Evaluation metrics:

Precision

Recall

F1-score

All results reported in the paper are obtained using 10-fold cross-validation.

## Runtime Environment Requirements
### Hardware
NVIDIA GPU (recommended: RTX 3090 / RTX 4090)

≥ 32 GB RAM (64 GB recommended)

### Software
Python ≥ 3.10

PyTorch ≥ 2.0.1

CUDA 11.7

cuDNN 8.9

## Python Dependencies

```bash
torch
transformers
numpy
scikit-learn
pyyaml
tqdm
openai   # or other LLM API SDK
```

```bash
Note:
The RSC module requires access to a Large Language Model (e.g., GPT-4o, GPT-3.5-turbo, or open-source LLMs such as LLaMA).
```

## Methodology
The overall workflow of ACR-Net consists of the following steps:

1. Aspect Extraction

Use LLM prompting to identify aspect terms from each comment.

2. Aspect-Level Coupled Modeling (ICA)

Predict sentiment polarity and ideological stance for each aspect.

Fuse them into a unified sentiment–ideology representation.

Apply GCN to model inter-aspect semantic relations.

3. Lexical Sentiment Weighting (SWN)

Assign aspect-aware weights to sentiment-bearing words.

Enhance focus on critical emotional trigger words.

4. Reflective Sentiment Calibration (RSC)

Generate multiple LLM-based reasoning chains.

Recalibrate sentiment predictions via adaptive fusion.

5. Joint Optimization

Train all modules end-to-end using a multi-component loss function.


## Citation
