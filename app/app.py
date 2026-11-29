from pathlib import Path
import sys
import tempfile

import gradio as gr
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.whatsapp_parser import parse_whatsapp_chat
from app.services.classification import classify_messages, load_model
from app.services.analytics import build_analysis
from app.services.reporting import build_html_report
from app.services.stage7_intelligence import run_stage7

MODEL_PATH = PROJECT_ROOT / "models" / "chatsense_tuned_linear_svm.joblib"
MODEL, MODEL_STATUS = load_model(MODEL_PATH)

def analyze_chat(file_path, participant_filter, start_date, end_date,
                 message_type_filter, prediction_filter, topic_count):
    if not file_path:
        raise gr.Error("Please upload a WhatsApp TXT export.")
    try:
        full_df = classify_messages(parse_whatsapp_chat(file_path), MODEL)
        view = full_df.copy()

        if participant_filter:
            view = view[view["sender"].isin(participant_filter)]
        if start_date:
            try:
                view = view[view["date"] >= pd.to_datetime(start_date).date()]
            except Exception:
                raise gr.Error("Start date must use YYYY-MM-DD.")
        if end_date:
            try:
                view = view[view["date"] <= pd.to_datetime(end_date).date()]
            except Exception:
                raise gr.Error("End date must use YYYY-MM-DD.")
        if start_date and end_date and pd.to_datetime(start_date).date() > pd.to_datetime(end_date).date():
            raise gr.Error("Start date cannot be later than end date.")
        if message_type_filter and "All" not in message_type_filter:
            view = view[view["message_type"].isin(message_type_filter)]
        if prediction_filter and "All" not in prediction_filter:
            view = view[view["prediction"].isin(prediction_filter)]
        if view.empty:
            raise gr.Error("No messages match the selected filters.")

        analysis = build_analysis(view)
        stage7 = run_stage7(view, int(topic_count))

        summary = f"""
## Conversation summary

- **Messages in export:** {len(full_df):,}
- **Messages matching filters:** {len(view):,}
- **Participants in export:** {full_df['sender'].nunique()}
- **Media placeholders:** {(full_df['message_type'] == 'Media').sum()}
- **Deleted-message placeholders:** {(full_df['message_type'] == 'Deleted').sum()}
- **Explicit call-event records:** 0 (no call-event parser is configured)
- **NLP model:** {MODEL_STATUS}
- **Stage 7 text messages analysed:** {stage7['text_message_count']}

> **NLP limitation:** Neutral/Flirty predictions are experimental text-style labels from a synthetic training dataset, not evidence of anyone's intentions or feelings.
>
> **Sentiment limitation:** Stage 7 sentiment is a simple word-lexicon indicator. It is not a validated sentiment model and does not establish a person's emotional state.
>
> **Topic limitation:** LDA/NMF themes are exploratory statistical patterns. Suggested theme names are heuristic labels based on keywords.
>
> **Privacy:** Uploaded conversation text is processed in this app session. Use synthetic data for public demonstrations and do not publish private exports.
"""
        explorer = view[[
            "datetime", "sender", "message", "message_type", "prediction"
        ]].copy()
        explorer["datetime"] = explorer["datetime"].astype(str)

        # Stage 7 tables are bounded to keep the Gradio interface responsive.
        report_path = build_html_report(view, analysis)

        return (
            summary,
            analysis["kpi"]["total_messages"],
            analysis["kpi"]["participants"],
            analysis["kpi"]["media"],
            analysis["kpi"]["deleted"],
            analysis["participant_fig"],
            analysis["daily_fig"],
            analysis["hourly_fig"],
            analysis["heatmap_fig"],
            analysis["nlp_fig"],
            analysis["word_fig"],
            analysis["emoji_fig"],
            analysis["type_fig"],
            analysis["participant_table"],
            explorer,
            stage7["topics"],
            stage7["topic_fig"],
            stage7["representatives"],
            stage7["evolution"],
            stage7["evolution_fig"],
            stage7["evolution_pct_fig"],
            stage7["evolution_pct"],
            stage7["participant_topics"],
            stage7["participant_topic_fig"],
            stage7["unigrams"],
            stage7["bigrams"],
            stage7["trigrams"],
            stage7["sentiment"],
            stage7["sentiment_fig"],
            stage7["questions"],
            stage7["language"],
            stage7["emoji"],
            report_path,
            stage7["ngram_fig"],
            stage7["ngram_participant_fig"],
            stage7["ngram_summary"],
            stage7["ngram_participants"],
            stage7["phrase_messages"]
        )
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Analysis failed: {type(exc).__name__}: {exc}")

def update_participants(file_path):
    if not file_path:
        return gr.Dropdown(choices=[], value=[])
    parsed = parse_whatsapp_chat(file_path)
    people = sorted(parsed["sender"].dropna().unique().tolist())
    return gr.Dropdown(choices=people, value=[])

with gr.Blocks(title="ChatSense AI") as demo:
    gr.Markdown(
        "# ChatSense AI\n"
        "### WhatsApp Conversation Intelligence\n"
        "Explore conversation patterns, participants, language and topics."
    )
    with gr.Row():
        chat_file = gr.File(label="WhatsApp TXT export", file_types=[".txt"], type="filepath")
        with gr.Column():
            analyze_btn = gr.Button("Analyze conversation", variant="primary")
            clear_btn = gr.Button("Clear analysis")

    with gr.Accordion("Analysis filters", open=True):
        with gr.Row():
            participants_filter = gr.Dropdown(
                label="Participants (leave empty for all)", choices=[], multiselect=True
            )
            start_date = gr.Textbox(label="Start date (YYYY-MM-DD)", placeholder="Optional")
            end_date = gr.Textbox(label="End date (YYYY-MM-DD)", placeholder="Optional")
        with gr.Row():
            type_filter = gr.CheckboxGroup(
                label="Message type", choices=["All", "Text", "Media", "Deleted"], value=["All"]
            )
            prediction_filter = gr.CheckboxGroup(
                label="NLP category", choices=["All", "Neutral", "Flirty", "Not classified"], value=["All"]
            )
            topic_count = gr.Slider(2, 10, value=5, step=1, label="Number of topics per model")

    summary = gr.Markdown("Upload a WhatsApp TXT export and select **Analyze**.")
    with gr.Row():
        kpi_messages = gr.Number(label="Messages matching filters", interactive=False)
        kpi_people = gr.Number(label="Participants", interactive=False)
        kpi_media = gr.Number(label="Media placeholders", interactive=False)
        kpi_deleted = gr.Number(label="Deleted placeholders", interactive=False)

    with gr.Tabs():
        with gr.Tab("Overview"):
            participant_plot = gr.Plot(label="Messages per participant")
            with gr.Row():
                daily_plot = gr.Plot(label="Daily activity")
                hourly_plot = gr.Plot(label="Hourly activity")
            heatmap_plot = gr.Plot(label="Activity heatmap: weekday × hour")

        with gr.Tab("Participants"):
            participant_table = gr.Dataframe(label="Participant statistics", interactive=False)

        with gr.Tab("NLP Intelligence"):
            nlp_plot = gr.Plot(label="Neutral / Flirty experimental predictions")
            with gr.Row():
                word_plot = gr.Plot(label="Most frequent words")
                emoji_plot = gr.Plot(label="Emoji frequency")
            type_plot = gr.Plot(label="Message type distribution")
            gr.Markdown(
                "Neutral/Flirty predictions are experimental text-style classifications. "
                "They are not evidence of intent or feelings."
            )

        with gr.Tab("Topic Discovery"):
            gr.Markdown("### LDA and NMF discovered themes")
            topic_table = gr.Dataframe(label="Topic themes, keywords and prevalence", interactive=False, wrap=True)
            topic_plot = gr.Plot(label="Topic prevalence")
            representative_table = gr.Dataframe(label="Representative messages per topic", interactive=False, wrap=True)

        with gr.Tab("Topic Evolution"):
            gr.Markdown(
                "### How conversation themes change over time\n"
                "LDA and NMF are shown in separate panels because their topic solutions are independent. "
                "Daily bars show message counts; the second chart shows each theme's share of that model's daily assignments."
            )
            evolution_table = gr.Dataframe(label="Daily topic counts", interactive=False)
            evolution_plot = gr.Plot(label="Daily topic activity — message counts")
            evolution_pct_plot = gr.Plot(label="Daily topic mix — percentage")
            evolution_pct_table = gr.Dataframe(label="Daily topic counts and percentage share", interactive=False)

        with gr.Tab("Participant–Topic"):
            participant_topic_table = gr.Dataframe(label="Participant contribution by topic", interactive=False)
            participant_topic_plot = gr.Plot(label="Participant–topic comparison")

        with gr.Tab("Text Intelligence"):
            with gr.Row():
                unigram_table = gr.Dataframe(label="Unigrams", interactive=False)
                bigram_table = gr.Dataframe(label="Bigrams", interactive=False)
                trigram_table = gr.Dataframe(label="Trigrams", interactive=False)
            emoji_table = gr.Dataframe(label="Emoji frequency", interactive=False)
            question_table = gr.Dataframe(label="Messages containing questions", interactive=False, wrap=True)
            language_table = gr.Dataframe(label="Indicative language detection", interactive=False)

        with gr.Tab("N-gram Analysis"):
            gr.Markdown(
                "### Discover recurring words and phrases\n"
                "Unigrams contain one word, bigrams two consecutive words, and trigrams three. "
                "Counts represent occurrences after stopword filtering; they are exploratory, not topic labels."
            )
            ngram_plot = gr.Plot(label="Ranked unigram, bigram and trigram frequency")
            ngram_participant_plot = gr.Plot(label="Participant comparison — top phrases by type")
            ngram_table = gr.Dataframe(
                label="Ranked n-grams", interactive=False, wrap=True
            )
            ngram_people_table = gr.Dataframe(
                label="Participant usage by phrase", interactive=False, wrap=True
            )
            phrase_messages_table = gr.Dataframe(
                label="Original messages containing ranked phrases", interactive=False, wrap=True
            )

        with gr.Tab("Sentiment Indicators"):
            sentiment_table = gr.Dataframe(label="Lexicon-based wording indicators", interactive=False, wrap=True)
            sentiment_plot = gr.Plot(label="Wording indicator distribution")
            gr.Markdown(
                "This is a transparent dictionary count, not a trained sentiment model. "
                "Sarcasm, context, negation and multilingual messages can be misread."
            )

        with gr.Tab("Message Explorer"):
            message_table = gr.Dataframe(label="Messages matching filters", interactive=False, wrap=True)

        with gr.Tab("Export & Reports"):
            report_file = gr.File(label="Download interactive HTML report")
            gr.Markdown(
                "The HTML report includes the core overview charts and participant table. "
                "The Stage 7 detailed tables remain viewable in the dashboard."
            )

    outputs = [
        summary, kpi_messages, kpi_people, kpi_media, kpi_deleted,
        participant_plot, daily_plot, hourly_plot, heatmap_plot,
        nlp_plot, word_plot, emoji_plot, type_plot, participant_table,
        message_table, topic_table, topic_plot, representative_table,
        evolution_table, evolution_plot, evolution_pct_plot, evolution_pct_table, participant_topic_table,
        participant_topic_plot, unigram_table, bigram_table, trigram_table,
        sentiment_table, sentiment_plot, question_table, language_table,
        emoji_table, report_file, ngram_plot, ngram_participant_plot, ngram_table,
        ngram_people_table, phrase_messages_table
    ]

    analyze_btn.click(
        analyze_chat,
        inputs=[
            chat_file, participants_filter, start_date, end_date,
            type_filter, prediction_filter, topic_count
        ],
        outputs=outputs
    )
    chat_file.change(update_participants, inputs=chat_file, outputs=participants_filter)

    def clear_dashboard():
        # Clear file/filter controls plus every displayed analysis output.
        return (
            None, [], "", "", ["All"], ["All"], 5,
            "Upload a WhatsApp TXT export and select **Analyze**.",
            *([None] * (len(outputs) - 1))
        )

    clear_btn.click(
        clear_dashboard,
        inputs=[],
        outputs=[
            chat_file, participants_filter, start_date, end_date,
            type_filter, prediction_filter, topic_count,
            *outputs
        ]
    )


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
