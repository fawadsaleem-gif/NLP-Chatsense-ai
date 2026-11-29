# Publishing checklist

## Before publishing

- [ ] Replace `YOUR_USERNAME` in README clone command after creating the repository.
- [ ] Check `git status` and confirm no private exports, credentials, model binaries or personal screenshots are staged.
- [ ] Run `pip install -r requirements.txt` in a clean Python 3.11 environment.
- [ ] Run `python app.py` and test the supplied synthetic chat.
- [ ] Confirm the classifier is marked unavailable if the optional model file is absent.

## GitHub

1. Create a **public** repository named `chatsense-ai` (or your preferred name) on GitHub. Do not initialise it with a README or license because those are already included.
2. In this folder, run:

```bash
git init
git add .
git status
git commit -m "feat: publish ChatSense AI conversation intelligence dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/chatsense-ai.git
git push -u origin main
```

3. Replace `YOUR_USERNAME` with your GitHub username. Confirm the repository page shows README, screenshots, source and sample data.
4. Add repository topics: `nlp`, `text-analytics`, `whatsapp`, `gradio`, `scikit-learn`, `topic-modeling`, `python`.
5. Add a short repository description: `Privacy-conscious WhatsApp conversation analytics with topic modelling, n-gram intelligence and interactive NLP visualisations.`

## Hugging Face Spaces

1. Sign in to Hugging Face and create a new **Space**.
2. Choose **Gradio** as the SDK and **Public** visibility if you want a public portfolio demo.
3. Name it `chatsense-ai`.
4. Upload/push the same release files to the Space repository. The root `README.md` contains the required Space metadata and `app.py` is the entry point.
5. Wait for the Space to build. Review the build logs if it fails.
6. Open the Space and upload only `data/sample/whatsapp_chat_synthetic.txt` for the public demonstration.
7. Add the Space URL to the GitHub README and add the GitHub URL to the Space README after both are live.

### Hugging Face Git upload (optional)

```bash
pip install -U huggingface_hub
hf auth login
hf repos create YOUR_USERNAME/chatsense-ai --repo-type space --space-sdk gradio
```

Then clone the Space repository, copy the contents of this release folder into it, and push:

```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/chatsense-ai
# Copy the release contents into the cloned Space folder, then:
git add .
git commit -m "Deploy ChatSense AI Gradio Space"
git push
```

## Important publishing boundaries

- Do not commit the local `models/chatsense_tuned_linear_svm.joblib` unless you deliberately choose to publish it and have verified its licensing and contents. The public release works without it; classifier predictions will be unavailable.
- Do not upload real WhatsApp chat exports to GitHub or a public Space.
- Do not put access tokens in source code, README files, screenshots or commits. Use `hf auth login` locally or platform secrets for any future API credentials.
