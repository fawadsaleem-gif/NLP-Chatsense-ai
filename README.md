<div align="center">

# 💬 ChatSense AI
### WhatsApp Conversation Intelligence

**Explore conversations through analytics, topic discovery and experimental flirt-style classification.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.32.0-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Render](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?logo=render&logoColor=black)](https://nlp-chatsense-ai.onrender.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**[🚀 Open the live application](https://nlp-chatsense-ai.onrender.com)**  

**Parse · Analyse · Discover · Explore**

</div>

---

## Project overview

ChatSense AI is a Python application that analyses exported WhatsApp `.txt` conversations and presents the results in an interactive Gradio dashboard. It combines conversation statistics, participant activity, topic modelling, phrase exploration, text indicators and an experimental Neutral/Flirty text-style classifier.

The goal is to make large, unstructured chat exports easier to explore—not to make definitive judgements about people or relationships.

## Visual overview

![ChatSense AI project overview](assets/chatsense-ai-overview.png)

*Project infographic: system workflow, capabilities, model context and technology stack. The charts and sample values in this designed overview are illustrative; consult the model evaluation section for the reported classifier results.*

## Animated workflow

![ChatSense AI workflow](assets/chatsense-workflow.gif)

*WhatsApp TXT export → parsing and preprocessing → conversation analytics and NLP → interactive dashboard.*

## Key features

| Module | What it provides |
|---|---|
| **WhatsApp parser** | Extracts timestamps, sender names and message text from supported WhatsApp TXT exports. |
| **Conversation overview** | Message totals, participant counts, media/deleted placeholders and activity summaries. |
| **Participant analytics** | Participant message counts and activity comparisons. |
| **Activity analysis** | Daily and hourly activity charts and weekday/hour heatmaps. |
| **Topic discovery** | LDA and NMF topic modelling, topic keywords, heuristic theme labels, prevalence and representative messages. |
| **Topic evolution** | Daily topic counts, topic mix over time and participant–topic comparisons. |
| **Text intelligence** | Unigram, bigram and trigram analysis, phrase exploration, emoji frequency and question detection. |
| **Sentiment indicators** | Transparent word-lexicon counts as exploratory wording signals. |
| **Flirt-style classification** | Experimental Neutral/Flirty message labels from a trained CountVectorizer + Linear SVC pipeline, when the model artifact is available. |
| **Export** | Generates an HTML report with core analysis outputs. |

## Dashboard sections

The Gradio interface is organised into the following areas:

- **Overview** — key conversation metrics and activity visualisations.
- **Participants** — participant-level statistics.
- **NLP Intelligence** — experimental Neutral/Flirty predictions and message-level NLP view.
- **Topic Discovery** — LDA/NMF themes, keywords, prevalence and representative messages.
- **Topic Evolution** — daily topic activity and topic-share changes.
- **Participant–Topic** — compares participant contributions across discovered topics.
- **Text Intelligence** — n-grams, emoji frequency, questions and language estimates.
- **N-gram Analysis** — phrase frequency and participant comparisons.
- **Sentiment Indicators** — lexicon-based wording counts.
- **Message Explorer** — filter and inspect messages.
- **Export & Reports** — download a generated HTML report.

## How the system works

```mermaid
flowchart TD
    A[WhatsApp TXT export] --> B[Parser]
    B --> C[Structured messages]
    C --> D[Conversation analytics]
    C --> E[LDA and NMF topic modelling]
    C --> F[N-gram and text indicators]
    C --> G[Optional Neutral / Flirty classifier]
    D --> H[Gradio dashboard]
    E --> H
    F --> H
    G --> H
    H --> I[Explore charts, tables and HTML report]
```

1. Upload a WhatsApp TXT export.
2. The parser extracts supported message records and creates a structured table.
3. Analytics and NLP modules calculate conversation-level and message-level results.
4. The dashboard presents interactive charts, tables and filters.
5. An HTML report can be generated for the core analysis.

## Flirt-style classifier: model and evaluation

The optional classifier uses **CountVectorizer + Linear Support Vector Classification (Linear SVC)**. It predicts one of two dataset labels: `Neutral` or `Flirty`.

The training data was based on the Hugging Face `shirshatzman/flirtflip-dataset`, containing 1,071 original examples and generated gentle, playful and bold rewrites. A group-aware train/test split kept rewrites derived from the same original message together, reducing the risk of related variants appearing in both training and test sets.

### Held-out evaluation

| Metric | Result |
|---|---:|
| Accuracy | 98.26% |
| Balanced accuracy | 97.91% |
| Macro F1-score | 97.69% |

These are results on the project's held-out, synthetic style-transformation dataset. They are **not** evidence of 98% accuracy at detecting real-world flirting, attraction, romantic interest or intent. Real conversations contain context, shared history, sarcasm, cultural variation and ambiguity that this dataset does not represent.

The model artifact is optional and is not bundled in this public release. To enable classifier predictions, place a compatible file at:

```text
models/chatsense_tuned_linear_svm.joblib
```

The loader accepts a scikit-learn pipeline directly or a dictionary containing a `pipeline` entry. Without the artifact, the rest of the application remains usable, but classifier predictions are unavailable.

## Methodology and limitations

| Component | Interpretation and limitation |
|---|---|
| LDA / NMF | Exploratory statistical topic models. Their topic IDs are independent and should not be compared as if they represent the same topics. |
| Theme labels | Keyword-based heuristic labels; they are not human-verified semantic summaries. |
| Dominant topic | A message is associated with its strongest topic score; this does not mean the message has only one meaning. |
| N-grams | Frequency of word sequences, not importance, intent or significance. |
| Sentiment indicators | English word-lexicon counts, not a validated sentiment model or a measurement of someone's emotional state. Context, negation, sarcasm and multilingual wording can be missed. |
| Language detection | Optional estimates; short messages may be classified unreliably. |
| Flirt-style classification | Learns labels from synthetic writing-style transformations. It cannot determine actual feelings, intentions, attraction or behaviour. |
| Call events | The current parser does not configure explicit call-event extraction; ordinary text mentioning a call is not treated as a call record. |

**Use responsibly:** results are exploratory signals for understanding text patterns. Do not use them to judge, profile, accuse or make consequential decisions about people.

## Privacy

- Use synthetic data for public demonstrations.
- Only analyse conversations you have permission to use.
- Do not commit private WhatsApp exports, personal identifiers or private chat screenshots to the repository.
- Review the hosting provider's privacy, processing and retention settings before uploading any conversation to a hosted instance.
- Uploaded conversation text is processed by the application during the analysis session; do not assume that a public hosting environment is appropriate for sensitive data.

## Run locally

### Requirements

- Python 3.11
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/fawadsaleem-gif/NLP-Chatsense-ai.git
cd NLP-Chatsense-ai
```

### 2. Create and activate an environment

**Conda:**

```bash
conda create -n chatsense python=3.11 -y
conda activate chatsense
```

Or use `venv`:

```bash
python -m venv .venv
```

Activate the environment using the command for your operating system.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the app

```bash
python app.py
```

Open the local Gradio URL printed in the terminal (usually `http://127.0.0.1:7860`).

### 5. Try the synthetic sample

Upload this fictional sample through the interface:

```text
data/sample/whatsapp_chat_synthetic.txt
```

The sample is provided for demonstration and does not represent a real conversation.

## Technology stack

| Technology | Role |
|---|---|
| Python | Application and analysis logic |
| Gradio | Interactive web interface |
| Pandas / NumPy | Data preparation and numerical operations |
| scikit-learn | CountVectorizer, Linear SVC, LDA and NMF |
| Joblib | Persisting and loading the optional classifier pipeline |
| Plotly / Matplotlib | Data visualisation |
| langdetect | Optional language estimation |
| Git / GitHub | Version control and source hosting |
| Render | Cloud deployment |

## Repository structure

```text
NLP-Chatsense-ai/
├── app.py                         # Application entry point
├── app/
│   ├── app.py                     # Gradio interface and callbacks
│   └── services/
│       ├── analytics.py           # Conversation statistics and charts
│       ├── classification.py      # Optional Neutral/Flirty classifier
│       ├── reporting.py           # HTML report generation
│       ├── stage7_intelligence.py # Topics, n-grams and text indicators
│       └── whatsapp_parser.py     # WhatsApp TXT parsing
├── assets/
│   ├── chatsense-ai-overview.png  # Project infographic
│   ├── chatsense-workflow.gif     # Animated workflow
│   ├── daily-topic-activity.png  # Topic activity preview
│   └── daily-topic-mix.png       # Topic mix preview
├── data/sample/                  # Fictional demonstration data
├── docs/                         # Supporting project documentation
├── models/                       # Optional local model artifact
├── requirements.txt
├── DEPLOYMENT_CHECKLIST.md
├── LICENSE
└── README.md
```

## Live application and deployment

**Live demo:** [https://nlp-chatsense-ai.onrender.com](https://nlp-chatsense-ai.onrender.com)

The application is deployed as a Python web service on Render. The repository includes a root `app.py` launcher that starts the Gradio application using the host-provided port. On Render's free instance, the service may spin down after inactivity; the first visit after a spin-down can take around a minute while the service wakes up. Availability depends on the deployment remaining active and within the hosting provider's current limits.

Typical service settings:

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements.txt` |
| Start command | `python app.py` |
| Branch | `main` |
| Hosting | Render Web Service |

On Render's free instance, the service may spin down after inactivity and take time to wake when a visitor returns. Free-tier CPU and memory limits may also affect larger conversations and topic-modelling workloads. See [`DEPLOYMENT_CHECKLIST.md`](DEPLOYMENT_CHECKLIST.md) before redeploying.

## AI-assisted development

AI tools were used as supporting aids for technical explanations, debugging assistance and documentation refinement. The application’s data processing, topic modelling and message classification are implemented with conventional Python and scikit-learn methods. The Neutral/Flirty classifier is **not an LLM**. Suggestions from AI tools were reviewed and checked against the project rather than treated as authoritative output.

## Roadmap

- Add automated parser and analysis tests.
- Add GitHub Actions for continuous integration.
- Improve handling of WhatsApp export-format variations.
- Add clearer model-availability diagnostics in the UI.
- Evaluate on a larger, diverse and appropriately consented dataset before making broader claims about text-style classification.
- Improve resource handling for larger conversations and hosted deployments.

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE).

---

<div align="center">

**ChatSense AI — Explore conversations through data, not assumptions.**

[Back to top](#-chatsense-ai)

</div>
