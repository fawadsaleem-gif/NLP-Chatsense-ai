---
title: ChatSense AI
emoji: 💬
colorFrom: indigo
colorTo: cyan
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
python_version: 3.11
pinned: false
---

# ChatSense AI
### WhatsApp Conversation Intelligence

**Turn a WhatsApp text export into an explorable conversation analytics workspace.**

ChatSense AI is a Python + Gradio project for analysing exported WhatsApp `.txt` conversations. It combines participant and activity analytics with exploratory NLP features in one interactive dashboard.

> **Privacy first:** Use synthetic, anonymised, or consented data only. Do not upload private conversations to a public demo. The public Space is intended for synthetic demonstrations. Review the hosting platform's data handling and visibility settings before uploading any conversation.

## Highlights

- **Conversation analytics:** message volume, participant activity, daily/hourly patterns, activity heatmap, media and deleted-message placeholders.
- **Topic discovery:** LDA and NMF topic modelling, keyword-based theme suggestions, topic prevalence and representative messages.
- **Topic evolution:** daily topic counts and percentage mix, with LDA and NMF displayed separately.
- **N-gram intelligence:** unigram, bigram and trigram frequency, participant comparisons and phrase-to-message exploration.
- **Text signals:** emoji frequency, question detection, optional language detection and simple lexicon-based wording indicators.
- **Experimental text-style classifier:** optional Neutral/Flirty predictions when a locally supplied model artifact is available.
- **Interactive exploration:** filters, tables, Plotly charts and an HTML report.

## Screenshots

### Daily topic activity

![Daily topic activity](assets/daily-topic-activity.png)

### Daily topic mix

![Daily topic mix](assets/daily-topic-mix.png)

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/chatsense-ai.git
cd chatsense-ai
```

### 2. Create and activate an environment

```bash
conda create -n chatsense python=3.11 -y
conda activate chatsense
```

Or use Python's built-in `venv`.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch

```bash
python app.py
```

Open the local Gradio URL printed in the terminal.

## Try the synthetic example

Upload `data/sample/whatsapp_chat_synthetic.txt` in the app. This sample is fictional and intended only to demonstrate the workflow. It contains no real private conversation.

## Optional classifier model

The repository intentionally does **not** include a trained model binary. To enable the experimental Neutral/Flirty prediction tab, place your compatible `joblib` model bundle here:

```text
models/chatsense_tuned_linear_svm.joblib
```

The bundle may be either a scikit-learn pipeline directly or a dictionary containing a `pipeline` key. Without this artifact, the app still runs and the classifier reports that predictions are unavailable.

The classifier was trained using a synthetic style-transformation dataset. Its output is not evidence of a person's intent, attraction, feelings, or real-world behaviour. Do not use it to make decisions about people.

## Methodology and limitations

- LDA and NMF are exploratory unsupervised models. Their topic solutions are independent; topic IDs and labels are not directly comparable between models.
- Theme names are heuristic keyword-based suggestions, not verified semantic interpretations or LLM-generated labels.
- Topic assignments use the strongest topic score per message. Topic shares are calculated within each model.
- N-gram counts describe repeated word sequences, not importance or meaning.
- Sentiment indicators are simple English lexicon counts; they do not reliably handle context, sarcasm, negation or multilingual text.
- Language detection on short messages can be unreliable.
- Emoji extraction may split complex multi-codepoint emoji.
- Call events are not inferred from ordinary text. The current parser does not claim missed-call counts unless explicit call-event parsing is implemented.
- Small conversations are useful for testing, not for drawing robust behavioural conclusions.

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for further details.

## Project structure

```text
chatsense-ai/
├── app.py
├── app/
│   ├── app.py
│   └── services/
│       ├── analytics.py
│       ├── classification.py
│       ├── reporting.py
│       ├── stage7_intelligence.py
│       └── whatsapp_parser.py
├── assets/
├── data/sample/
├── docs/
├── models/                 # optional model artifact; not committed
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Roadmap

- Topic Explorer with message drill-down.
- More robust WhatsApp export-format coverage and parser tests.
- Improved date-range and participant comparisons.
- Additional privacy controls and deployment hardening.

## Acknowledgements

Built as an applied NLP and data-science portfolio project. The dashboard uses Gradio, pandas, scikit-learn and Plotly.

## License

MIT. See [`LICENSE`](LICENSE).
