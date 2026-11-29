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

<div align="center">

# 💬 ChatSense AI
### WhatsApp Conversation Intelligence

**Turn exported conversations into interactive, explainable insights.**

[![GitHub repository](https://img.shields.io/badge/GitHub-Source%20Code-181717?logo=github)](https://github.com/fawadsaleem-gif/NLP-Chatsense-ai)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Portfolio%20Project-blueviolet)](#project-status)

**Explore • Discover • Understand**

</div>

---

## 🗺️ Project at a glance

![ChatSense AI project overview](assets/chatsense-ai-overview.png)

*System overview, workflow, dashboard capabilities, model context, technology stack and deployment at a glance.*

## ✨ What is ChatSense AI?

ChatSense AI is an interactive NLP application that transforms a WhatsApp `.txt` export into a conversation analytics workspace. It combines participant and activity statistics with exploratory natural-language processing (NLP), topic modelling and phrase analysis.

Instead of manually scanning long chat exports, users can explore **who participated, when messages were sent, which themes appear, and which phrases recur**—through a Gradio dashboard.

> 🔒 **Privacy matters:** Use synthetic, anonymised or properly consented data. Do not upload private conversations to a public demo. The included sample is fictional. Check the hosting platform's privacy and retention settings before uploading any data.

## 🚀 Explore the capabilities

<table>
<tr>
<td width="50%">

### 📊 Conversation analytics
- Message counts and participant activity
- Daily and hourly activity patterns
- Media and deleted-message placeholders
- Interactive tables and charts

</td>
<td width="50%">

### 🧠 Topic intelligence
- LDA and NMF topic discovery
- Keyword-based theme suggestions
- Topic prevalence and representative messages
- Daily topic activity and topic mix

</td>
</tr>
<tr>
<td width="50%">

### 🔎 N-gram exploration
- Unigrams, bigrams and trigrams
- Phrase frequency ranking
- Participant phrase comparisons
- Phrase-to-message exploration

</td>
<td width="50%">

### 💡 Text signals
- Emoji frequency
- Question detection
- Optional language detection
- Simple lexicon-based wording indicators

</td>
</tr>
</table>

### 🧪 Experimental text-style classification

An optional Neutral/Flirty text-style classifier can run when a compatible locally supplied model artifact is present. It was trained using a **synthetic style-transformation dataset**. Its predictions must not be interpreted as evidence of anyone's intentions, attraction, feelings or real-world behaviour.

---

## 🖼️ Dashboard preview

<details open>
<summary><strong>📈 Daily topic activity</strong> — message counts assigned to discovered topics</summary>
<br>

![Daily topic activity](assets/daily-topic-activity.png)

</details>

<details>
<summary><strong>🧩 Daily topic mix</strong> — relative topic share by date</summary>
<br>

![Daily topic mix](assets/daily-topic-mix.png)

</details>

---

## ⚡ Get started locally

### 1. Clone the repository

```bash
git clone https://github.com/fawadsaleem-gif/NLP-Chatsense-ai.git
cd NLP-Chatsense-ai
```

### 2. Create an environment

**Conda (recommended):**

```bash
conda create -n chatsense python=3.11 -y
conda activate chatsense
```

Or create a virtual environment with `venv`.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch ChatSense AI

```bash
python app.py
```

Open the local Gradio address printed in your terminal.

### 5. Try the sample conversation

Upload this fictional sample through the app:

```text
data/sample/whatsapp_chat_synthetic.txt
```

It is provided to demonstrate the workflow and does not represent a real private conversation.

---

## 🧭 How it works

```mermaid
flowchart TD
    A[WhatsApp TXT export] --> B[Parser and message preparation]
    B --> C[Conversation analytics]
    B --> D[Text feature extraction]
    B --> E[LDA and NMF topic modelling]
    B --> F[Unigram, bigram and trigram analysis]
    C --> G[Interactive Gradio dashboard]
    D --> G
    E --> G
    F --> G
```

1. **Input:** provide a WhatsApp text export.
2. **Parse:** identify message timestamps, participants, message text and supported placeholders.
3. **Analyse:** calculate activity statistics and run the available NLP analyses.
4. **Explore:** inspect results through tables, charts and message-level views.

---

## 🧪 Methodology, interpretation & limitations

ChatSense AI is an exploratory analytics tool—not a system for determining people's private thoughts or relationships.

| Component | What it does | Important limitation |
|---|---|---|
| LDA / NMF | Finds recurring word patterns across messages | Models discover topics independently; their topic IDs and labels are not directly comparable |
| Theme suggestions | Applies keyword rules to suggest readable names | Labels are heuristic, not verified semantic interpretations or LLM-generated explanations |
| Topic assignment | Assigns each message to its strongest topic score | A dominant assignment is not proof that a message has one exclusive meaning |
| N-grams | Counts recurring one-, two- and three-word sequences | Frequency does not equal importance or intent |
| Sentiment indicators | Counts words from a simple English lexicon | Context, sarcasm, negation and multilingual text are not reliably handled |
| Language detection | Estimates language where the optional dependency is available | Short messages can produce unreliable results |
| Emoji analysis | Counts emoji-like Unicode sequences | Complex multi-codepoint emoji may be split |
| Call information | Uses explicit supported event markers only | Ordinary text such as “I missed your call” is not a call-event record |

Small conversations are suitable for testing the workflow, but not for robust behavioural conclusions. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for additional detail.

---

## 🗂️ Project structure

```text
NLP-Chatsense-ai/
├── app.py                         # Application entry point
├── app/
│   ├── app.py                     # Gradio interface
│   └── services/
│       ├── analytics.py           # Conversation statistics
│       ├── classification.py      # Optional text classifier
│       ├── reporting.py           # HTML report generation
│       ├── stage7_intelligence.py # Topic and text intelligence
│       └── whatsapp_parser.py     # WhatsApp TXT parsing
├── assets/                        # Dashboard screenshots
├── data/
│   └── sample/                    # Fictional demonstration data
├── docs/
│   └── METHODOLOGY.md
├── models/                        # Optional local model artifact
├── requirements.txt
├── DEPLOYMENT_CHECKLIST.md
├── LICENSE
└── README.md
```

---

## 🧩 Optional classifier model

The model binary is intentionally not included in this repository. To enable the experimental classifier, place a compatible joblib bundle at:

```text
models/chatsense_tuned_linear_svm.joblib
```

The bundle may be a scikit-learn pipeline directly or a dictionary containing a `pipeline` key. Without this artifact, the rest of the application can still be used; classifier predictions will be unavailable.

Only use a model artifact that you have permission to distribute and that contains no private or sensitive training data.

---

## 🛣️ Project status & roadmap

**Implemented in this release**

- [x] WhatsApp TXT parsing and conversation analytics
- [x] Interactive Gradio dashboard
- [x] LDA and NMF topic discovery
- [x] Topic activity and topic-mix visualisations
- [x] Unigram, bigram and trigram analysis
- [x] Participant phrase comparisons
- [x] Emoji, question and optional language signals
- [x] Synthetic demonstration conversation

**Potential next improvements**

- [ ] Topic Explorer with deeper message drill-down
- [ ] Broader WhatsApp export-format coverage and parser tests
- [ ] More date-range and participant comparisons
- [ ] Additional privacy controls and deployment hardening

---

## 🧰 Built with

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)

---

## 🤖 AI-assisted development

ChatGPT was used as a supporting tool during development for technical explanations, brainstorming, debugging assistance, and documentation/README refinement. The project direction, implementation decisions, integration, and testing were reviewed and carried out by the developer. AI-generated suggestions were treated as drafts and checked against the running application; they were not accepted as authoritative without review.

AI was not used to infer real users’ private intentions or relationships. The optional message classifier is a conventional scikit-learn model trained on synthetic style-transformation examples, not an LLM-based emotion or intent detector.

---

## 🤝 Contributing

Ideas, bug reports and improvements are welcome. For substantial changes, open an issue first to discuss the proposal. Please do not submit real WhatsApp conversations, personal information or other private data in issues or pull requests.

## 📄 License

Released under the MIT License. See [`LICENSE`](LICENSE).

---

<div align="center">

**ChatSense AI — Explore conversations through data, not assumptions.**

Made as an applied NLP and data-science portfolio project.

[⬆ Back to top](#-chatsense-ai)

</div>
