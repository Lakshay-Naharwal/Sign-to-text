# Sign-to-Text | Indian Sign Language

A computer-vision and temporal deep-learning research prototype for Indian Sign Language (ISL) **known-sign recognition and assisted text composition**. It processes video clips and, in the local Gradio interface, records from a webcam. The online demo is intentionally constrained to a reviewed vocabulary rather than claiming fluent sentence translation.

## What works
- 262 known signs from AI4Bharat INCLUDE; ranked suggestions with confidence and manual confirmation.
- Experimental paused multi-sign recognition, requiring distinct signs separated by hands-out pauses.
- Reviewable text composition and conservative optional phrase templates.
- Local-only experimental modes for Amrita everyday signs and editable fingerspelling when their separately evaluated data/checkpoints are available. They are not included in this public demo release.

## Measured results
| Experiment | Held-out evaluation |
|---|---|
| INCLUDE isolated sign classifier | **96.81% top-1**, 99.75% top-5, macro-F1 96.33% on 816 test clips / 262 classes |
| Video-upload integration | 12/12 preselected held-out clips |
| Paused sequence path (synthetic concatenations) | 9 segments detected, 8/9 signs correct; 2/3 exact sequences |
| Cross-corpus BridgeConn diagnostic | 15.87% top-1 on 63 label matches |
| Original CSLRT continuous sentence benchmark | 88.10% WER, 0% exact matches on 96 test clips |
| Full GloSL sentence model | 112.26% WER, 0% exact on 1,212 test clips |

These are **different tasks and datasets**; the 96.81% is not a sentence translation result, nor proof of signer-independent recognition. The INCLUDE split is official and clip-disjoint; signer independence is unverified. See [Model card](MODEL_CARD.md) for scope, provenance and limitations.

## Architecture
Video frames → MediaPipe Holistic → normalized upper-body and hand geometry (352 features) → 48-frame sequence → temporal CNN + bidirectional GRU + attention pooling → ranked 262-class prediction → explicit human review.

## Run locally (CPU)
A Python 3.12 or 3.13 environment is recommended for portable installation.
```bash
python -m venv .venv
# Activate the environment (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
python -m demo.download_models
python app_mvp.py --port 7866
```
Open http://127.0.0.1:7866. The Windows launcher `run_isl_demo.bat` uses the project's existing virtual environment. The publicly distributed model is INCLUDE only. Local additional models remain optional; don't assume their accuracy transfers to new users.

## Free-hosting demo
**[Try the live demo](https://lakshay-isl.streamlit.app/)**. Choose one of the built-in videos or upload a short permitted clip. The included examples are face-obscured derivatives with [source attribution](demo/samples/README.md); they are not an accuracy benchmark.

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```
The Streamlit demo supports uploaded videos and explicit sign review. It includes resource limits (20 MB, 12 seconds, <=60 fps, <=1080p), a serial inference lock, temporary-file cleanup, and checksum verification of the model assets. On a fresh machine, the MediaPipe task is fetched from the official versioned Google URL. For a browser webcam demo use the local Gradio interface.

## Reproducing the INCLUDE model
Use the upstream [INCLUDE dataset](https://github.com/AI4Bharat/INCLUDE) and official clip split, in accordance with its dataset license. Raw video and derived training arrays are deliberately not distributed here. The preprocessing and training scripts under `src/` use local `data/raw`, `data/splits`, and `data/include_mvp_v1` directories. For CUDA training on a compatible machine use `requirements-training.txt`; preserve splits before training and validate on unseen sources.

## Data, privacy and scope
- [INCLUDE dataset](https://huggingface.co/datasets/ai4bharat/INCLUDE), CC BY 4.0, Sridhar et al., ACM Multimedia 2020. The included trained INCLUDE checkpoint is a derived research artifact; see [Model card](MODEL_CARD.md).
- MediaPipe is a third-party dependency and model asset; the app fetches the official pretrained asset rather than rehosting it.
- Raw signer videos, facial/pose datasets, detailed recording IDs, research-only checkpoints, and personal logs are intentionally excluded. Only a small, face-obscured set of CC BY 4.0 demonstration video derivatives is included. Respect source dataset terms and obtain consent before recording/deploying signer footage.
- This tool can make incorrect suggestions and must not be used as a substitute for a qualified interpreter. Continuous sentence translation is future research requiring signer-diverse aligned annotations and independent evaluation.
