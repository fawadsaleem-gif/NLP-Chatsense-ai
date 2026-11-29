<div align="center">

# ChatSense AI
### WhatsApp Conversation Intelligence

**Turn exported conversations into interactive, explainable insights.**

[![GitHub](https://img.shields.io/badge/GitHub-Source%20Code-181717?logo=github)](https://github.com/fawadsaleem-gif/NLP-Chatsense-ai)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-orange?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Render](https://img.shields.io/badge/Deployment-Render-46E3B7?logo=render&logoColor=black)](https://render.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Explore | Discover | Understand**

![ChatSense AI animated workflow](assets/chatsense-workflow.gif)

<sub>Animated workflow: import → parse → analyse → explore</sub>

</div>

---

## Overview

ChatSense AI is an interactive Natural Language Processing (NLP) application that transforms a WhatsApp `.txt` export into a conversation analytics workspace. It combines participant and activity statistics with exploratory NLP, topic modelling, phrase analysis and experimental text-style classification.

> **Privacy first:** Use synthetic, anonymised or properly consented data. Do not upload private conversations to a public demo. The included sample conversation is fictional. Review the hosting platform's privacy and retention settings before uploading any data.

## Live application

ChatSense AI is deployed as a Python web service on **Render**. Add the public service URL here once you have copied it from the Render dashboard:

**Live demo:** `https://nlp-chatsense-ai.onrender.com/`

The Render service is connected to this GitHub repository. When a change is pushed to the configured `main` branch, Render can automatically build and deploy the latest commit.

## Core capabilities

| Area | Capabilities |
|---|---|
| Conversation analytics | Message totals, participant activity, daily/hourly patterns, media and deleted-message placeholders |
| Topic intelligence | LDA and NMF topic discovery, keyword-based theme suggestions, topic prevalence, representative messages, daily topic activity and topic mix |
| N-gram exploration | Unigrams, bigrams, trigrams, phrase frequency, participant comparisons and phrase-to-message exploration |
| Text signals | Emoji frequency, question detection, optional language detection and simple lexicon-based wording indicators |
| Text-style classification | Experimental Neutral/Flirty classifier using a saved CountVectorizer + Linear SVC pipeline |
| Interface | Interactive Gradio tabs, tables, charts, file upload and message exploration |

### Dashboard previews

<details open>
<summary><strong>Daily topic activity</strong></summary>
<br>
<p align="center">
  <img src="assets/daily-topic-activity.png" alt="Daily topic activity chart" width="100%">
</p>
</details><details>
<summary><strong>Daily topic mix</strong></summary>
<br>
<p align="center">
  <img src="assets/daily-topic-mix.png" alt="Daily topic mix chart" width="100%">
</p>
</details>

## System architecture

```mermaid
flowchart TD
    A[Browser / User] --> B[Render Web Service]
    B --> C[Gradio interface]
    C --> D[Python application]
    D --> E[WhatsApp TXT parser]
    E --> F[Conversation analytics]
    E --> G[Text intelligence: n-grams and signals]
    E --> H[LDA and NMF topic modelling]
    E --> I[Saved text-style classifier]
    F --> J[Interactive results]
    G --> J
    H --> J
    I --> J
    J --> A
```

### Request lifecycle

1. A user opens the hosted Gradio interface in a browser.
2. The browser sends an upload or interaction request to the Render-hosted Python application.
3. The WhatsApp parser extracts timestamps, participants, message text and supported placeholders.
4. Analytics and NLP services process the parsed messages.
5. The interface returns tables, predictions and visualisations to the browser.

## Machine-learning classifier

The experimental classifier uses **CountVectorizer + Linear Support Vector Classification (Linear SVC)**. The saved pipeline is loaded for inference; it is not retrained for each uploaded conversation. The model artifact is maintained in the repository under `models/` (expected filename: `chatsense_tuned_linear_svm.joblib`).

The reported held-out evaluation on the synthetic style-transformation dataset was:

| Metric | Result |
|---|---:|
| Accuracy | 98.26% |
| Balanced accuracy | 97.91% |
| Macro F1 | 97.69% |

These metrics describe performance on the project's held-out synthetic dataset only. They do not establish equivalent performance on natural conversations. The labels describe text style in that dataset and must not be interpreted as evidence of a person's actual intentions, attraction, feelings or behaviour.

## Technology stack

| Layer | Technology | Role |
|---|---|---|
| Language | Python | Application and analysis logic |
| Interface | Gradio | Interactive browser-based dashboard |
| Data processing | Pandas, NumPy | Parsing and tabular/numerical processing |
| Machine learning | scikit-learn | Vectorisation, Linear SVC, LDA and NMF |
| Model persistence | Joblib | Save and load the trained classifier pipeline |
| Visualisation | Plotly and Matplotlib | Interactive and static charts |
| Version control | Git and GitHub | Source history and collaboration |
| Hosting | Render Web Service | Runs the Python application in the cloud |

## Development and deployment workflow

The current release follows a straightforward Git-based deployment workflow:

```text
Local development
      ↓
Local application check
      ↓
Git add → Git commit → Git push
      ↓
GitHub repository (main)
      ↓
Render detects the new commit
      ↓
Build: pip install -r requirements.txt
      ↓
Start: python app.py
      ↓
Hosted Gradio application
```

### Render configuration

| Setting | Value |
|---|---|
| Service type | Web Service |
| Runtime | Python 3 |
| Branch | `main` |
| Root directory | Repository root (blank) |
| Build command | `pip install -r requirements.txt` |
| Start command | `python app.py` |
| Region | Frankfurt, EU Central |
| Instance | Free tier |

The root `app.py` imports the Gradio `demo` object and starts the server using Render's assigned `PORT` environment variable, binding to `0.0.0.0`.

**Free-tier considerations:** the service may spin down after inactivity and take time to wake up. CPU and memory are limited, so large uploads or topic-modelling workloads may be slower or exceed available memory.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/fawadsaleem-gif/NLP-Chatsense-ai.git
cd NLP-Chatsense-ai
```

### 2. Create an environment

```bash
conda create -n chatsense python=3.11 -y
conda activate chatsense
```

Alternatively, use Python's built-in `venv`.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
python app.py
```

Open the local URL printed by Gradio (typically `http://127.0.0.1:7860`).

### 5. Try the synthetic sample

Upload `data/sample/whatsapp_chat_synthetic.txt` through the interface. The sample is fictional and intended for demonstration and testing.

## Repository structure

```text
NLP-Chatsense-ai/
├── app.py                         # Render/local application entry point
├── app/
│   ├── app.py                     # Gradio interface and callbacks
│   └── services/
│       ├── analytics.py           # Conversation statistics
│       ├── classification.py      # Text-style classifier integration
│       ├── reporting.py           # HTML report generation
│       ├── stage7_intelligence.py # Topic and text intelligence
│       └── whatsapp_parser.py     # WhatsApp TXT parsing
├── assets/                        # Screenshots and animated workflow
├── data/sample/                   # Fictional demonstration data
├── docs/METHODOLOGY.md            # Methodology and limitations
├── models/                        # Saved classifier artifact
├── requirements.txt               # Python dependencies
├── DEPLOYMENT_CHECKLIST.md
├── LICENSE
└── README.md
```

## Methodology, interpretation and limitations

| Component | Interpretation | Limitation |
|---|---|---|
| LDA / NMF | Finds recurring word patterns in a collection of messages | The two models are independent; their topic IDs and outputs should not be directly equated |
| Theme suggestions | Rule-based keyword labels | Heuristic labels, not verified semantic interpretations or LLM-generated explanations |
| Topic assignment | Selects a dominant topic score for a message | A dominant score is not proof of one exclusive meaning |
| N-grams | Counts recurring one-, two- and three-word sequences | Frequency does not equal importance or intent |
| Sentiment indicators | Matches words against a simple English lexicon | Context, sarcasm, negation and multilingual text are not reliably handled |
| Language detection | Estimates language when the optional dependency is available | Short messages can be unreliable |
| Call information | Counts supported explicit call-event markers | Ordinary text such as “I missed your call” is not itself a call-event record |
| Classifier | Predicts neutral/flirty text-style labels | Synthetic training labels do not represent actual human intent or feelings |

Small conversations are useful for demonstrating the workflow, but are not sufficient for robust behavioural conclusions. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for more detail.

## Engineering practices and roadmap

**In place**
- [x] Git-based source control and commit history
- [x] Dependency declaration in `requirements.txt`
- [x] Local application launch and manual verification
- [x] GitHub-connected Render deployment
- [x] Saved model artifact for inference

**Potential engineering improvements**
- [ ] Automated unit and integration tests with `pytest`
- [ ] GitHub Actions workflow to run tests on pull requests and pushes
- [ ] Docker image for reproducible packaging
- [ ] Staging environment separate from the public service
- [ ] Structured application logging and health checks
- [ ] Model versioning, provenance and reproducible evaluation
- [ ] Resource and performance testing for larger conversations

These are planned improvements, not claims that the current release already implements them.

## License

This project is distributed under the MIT License. See [`LICENSE`](LICENSE).
