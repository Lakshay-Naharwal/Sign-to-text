<div align="center">

# Sign-to-Text 🤟

### Indian Sign Language recognition, with a human in the loop.

Turn a short ISL signing video into ranked text suggestions, review the result, and compose editable text.

[![Live demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://lakshay-isl.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Holistic-00897B?style=for-the-badge)

**[Try it now →](https://lakshay-isl.streamlit.app/)** · [Model card](MODEL_CARD.md) · [Run locally](#run-locally)

</div>

---

## See it in action

No setup or camera required. Open the **[live demo](https://lakshay-isl.streamlit.app/)** and choose a built-in clip.

1. Select **Good afternoon**, **Hello**, **Book**, or **Gift**.
2. Click **Recognize** to run the model on the actual video.
3. Review the ranked predictions and confirm or correct the sign.
4. Add the reviewed sign to your text. Try another clip to compose more text.

You can also upload a short video of a single supported ISL sign. The blank **No hands** clip demonstrates rejection when reliable hand landmarks are missing.

> **Scope:** This is a fixed-vocabulary isolated-sign recognition prototype, not unrestricted ISL-to-English sentence translation. The online interface deliberately focuses on one sign per video and reviewed text composition.

## Results at a glance

| **262** | **96.81%** | **99.75%** | **816** |
| :---: | :---: | :---: | :---: |
| Known sign classes | Test top-1 accuracy | Test top-5 accuracy | Held-out test clips |

The results above are for the official **INCLUDE isolated-sign clip split**; macro-F1 was 96.33%. The samples in the live demo were selected for usability and are not an independent benchmark. Signer independence is not verified, and performance can drop on unfamiliar signers, cameras, and data sources.

## How it works

The pipeline uses lightweight landmark sequences rather than feeding every full-resolution frame into a video network.

~~~mermaid
flowchart LR
    A["Video / local webcam"] --> B["MediaPipe Holistic"]
    B --> C["Normalized pose + hands<br/>352 features"]
    C --> D["48-frame sequence"]
    D --> E["Temporal CNN"]
    E --> F["Bidirectional GRU"]
    F --> G["Attention pooling"]
    G --> H["262-class predictions"]
    H --> I["Human review + editable text"]
~~~

- **Computer vision:** MediaPipe Holistic and OpenCV extract upper-body and hand landmarks.
- **Sequence modeling:** PyTorch temporal CNN, bidirectional GRU, and attention pooling learn sign movement over time.
- **Decision support:** Ranked candidates with confidence, rejection of clips without reliable hand detection, and explicit correction before text composition.
- **Deployment:** Streamlit for the public CPU demo; Gradio for local video upload and webcam capture.

## Project structure

~~~text
Sign-to-text/
├── app_mvp.py                # Local Gradio interface
├── demo/
│   ├── streamlit_app.py      # Public web demo
│   ├── engine.py             # Portable CPU inference
│   ├── samples/              # Face-obscured, attributed demo clips
│   ├── download_models.py    # Verified MediaPipe model download
│   └── smoke_test.py        # Inference smoke checks
├── checkpoints/
│   └── include_mvp_v1.pt     # Evaluated INCLUDE model
├── src/
│   ├── preprocessing/        # Landmark extraction and data pipeline
│   ├── training/             # Model architecture and training
│   └── inference/            # Reviewed text composition
├── MODEL_CARD.md
└── requirements.txt
~~~

## Run locally

Python 3.12 or 3.13 is recommended.

~~~bash
git clone https://github.com/Lakshay-Naharwal/Sign-to-text.git
cd Sign-to-text
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m demo.download_models
python app_mvp.py --port 7866
~~~

Open [localhost:7866](http://127.0.0.1:7866). The Windows launcher run_isl_demo.bat also starts the local application using the existing environment.

To run the online interface locally instead:

~~~bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
~~~

The hosted demo limits clips to 20 MB, 12 seconds, 60 fps, and 1080p. Expensive inference is serialized, temporary videos are cleaned up, and model assets are checksum-verified.

## Research beyond isolated recognition

The project also evaluated several approaches to continuous ISL, including an experimental paused-sign pipeline and large-scale pose-to-text models. These investigations exposed important generalization limitations.

| Experiment | Held-out evaluation |
| --- | --- |
| INCLUDE video-upload integration | 12/12 preselected clips recognized |
| Prior experimental paused sequence path | 8/9 signs correct on 3 synthetic sequences; not production-ready |
| Cross-corpus BridgeConn diagnostic | 15.87% top-1 on 63 label matches |
| CSLRT continuous sentence model | 88.10% word error rate; 0% exact on 96 clips |
| GloSL sentence model | 112.26% word error rate; 0% exact on 1,212 clips |

The experimental paused mode and optional separately evaluated everyday-sign/fingerspelling modes remain local research features, not public demo functionality. The next research step is signer-diverse, human-verified sentence and gloss annotations rather than assuming isolated accuracy transfers to fluent signing.

## Dataset, attribution & responsible use

- **Training and evaluation:** [AI4Bharat INCLUDE](https://huggingface.co/datasets/ai4bharat/INCLUDE) (CC BY 4.0), Sridhar et al., ACM Multimedia 2020. See the [paper](https://doi.org/10.1145/3394171.3413528) and upstream [code](https://github.com/AI4Bharat/INCLUDE).
- **Reproducibility:** The public checkpoint and training code use the official clip split. Download the source dataset separately under its license; place it in the documented data paths under data/raw, data/splits, and data/include_mvp_v1. CUDA-specific training dependencies are in requirements-training.txt.
- **Demo assets:** Only four attributed face-obscured video derivatives and one synthetic negative-control clip are bundled. See [sample credits](demo/samples/README.md). Original signer recordings, facial/pose datasets, and restricted research checkpoints are not distributed.
- **Limitations:** This tool can make mistakes and is not a substitute for a qualified interpreter. Obtain permission before uploading signing footage, and review generated suggestions before relying on them.

---

<div align="center">

Built with Python, computer vision and sequence models by **Lakshay**.

[Live Demo](https://lakshay-isl.streamlit.app/) · [GitHub](https://github.com/Lakshay-Naharwal)

</div>
