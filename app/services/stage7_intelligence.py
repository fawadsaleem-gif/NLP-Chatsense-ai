"""Stage 7: advanced, exploratory NLP intelligence for ChatSense AI.

Implements LDA/NMF topic discovery, readable heuristic theme labels,
topic prevalence, representative messages, topic evolution, participant-topic
analysis, n-grams, keyword frequency, emoji/question analysis, and a
transparent lexicon-based sentiment estimate.

These methods are exploratory. They do not infer a person's intent or
reliably measure their emotional state.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


STOP_WORDS = [
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "to", "of",
    "in", "on", "at", "for", "from", "with", "by", "about", "as", "is",
    "are", "was", "were", "be", "been", "being", "it", "this", "that",
    "these", "those", "i", "you", "he", "she", "we", "they", "me", "him",
    "her", "us", "them", "my", "your", "our", "their", "mine", "yours",
    "not", "no", "yes", "yeah", "ok", "okay", "thanks", "thank", "please",
    "hello", "hi", "hey", "good", "morning", "afternoon", "evening",
    "just", "can", "could", "would", "should", "will", "shall", "do",
    "does", "did", "done", "have", "has", "had", "get", "got", "getting",
    "let", "know", "one", "also", "much", "very", "really"
]

SENTIMENT_LEXICON = {
    "positive": {
        "good", "great", "excellent", "happy", "love", "like", "nice",
        "thanks", "thank", "helpful", "perfect", "beautiful", "better",
        "amazing", "wonderful", "agree", "success", "approved", "clear"
    },
    "negative": {
        "bad", "poor", "wrong", "issue", "problem", "difficult", "delay",
        "late", "confusing", "confused", "unhappy", "hate", "dislike",
        "fail", "failed", "error", "missing", "urgent", "concern", "worry"
    }
}

THEME_RULES = [
    ({"facade", "façade", "elevation", "cladding", "curtain", "wall"}, "Façade and Envelope Design"),
    ({"daylight", "sunlight", "lighting", "shadow", "glare", "window"}, "Daylight and Lighting"),
    ({"pdf", "document", "reference", "image", "file", "attachment", "drawing"}, "Document and Drawing Exchange"),
    ({"meeting", "schedule", "agenda", "call", "tomorrow", "calendar"}, "Meetings and Coordination"),
    ({"review", "revised", "revision", "feedback", "comment", "approve"}, "Design Review and Revisions"),
    ({"entrance", "access", "circulation", "door", "corridor", "lobby"}, "Spatial Planning and Access"),
    ({"material", "product", "insulation", "thermal", "concrete", "timber"}, "Materials and Building Performance"),
    ({"cost", "budget", "price", "estimate", "expense", "quote"}, "Cost and Budget"),
    ({"construction", "site", "installation", "contractor", "build", "施工"}, "Construction and Site Coordination"),
    ({"plan", "section", "model", "design", "layout", "room"}, "Design Development")
]

def clean_for_nlp(text: Any) -> str:
    text = str(text or "").lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s'-]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()

def suggest_theme(keywords: list[str]) -> str:
    terms = set(keywords)
    ranked = []
    for trigger_words, label in THEME_RULES:
        score = len(terms.intersection(trigger_words))
        if score:
            ranked.append((score, label))
    if ranked:
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return ranked[0][1]
    meaningful = [w for w in keywords[:3] if w]
    return " / ".join(w.title() for w in meaningful) if meaningful else "General Conversation"

def _vectorizer_and_matrix(texts: list[str], kind: str):
    cls = CountVectorizer if kind == "count" else TfidfVectorizer
    kwargs = dict(
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        min_df=1,
        max_df=1.0,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]{1,}\b"
    )
    vectorizer = cls(**kwargs)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix

def _topic_records(model_name, doc_topic, components, feature_names, source_df):
    records, assignment_rows = [], []
    if doc_topic.size == 0:
        return records, assignment_rows
    dominant = doc_topic.argmax(axis=1)
    for topic_idx, component in enumerate(components):
        order = component.argsort()[::-1]
        keywords = [str(feature_names[i]) for i in order[:8]]
        theme = suggest_theme(keywords)
        scores = doc_topic[:, topic_idx]
        rep_idx = np.argsort(scores)[::-1][:3]
        reps = [
            str(source_df.iloc[i]["message"]).replace("\n", " ")[:260]
            for i in rep_idx if scores[i] > 0
        ]
        count = int(np.sum(dominant == topic_idx))
        prevalence = 100.0 * count / max(len(dominant), 1)
        topic_id = f"{model_name}_{topic_idx + 1}"
        records.append({
            "model": model_name,
            "topic_id": topic_id,
            "theme": theme,
            "keywords": ", ".join(keywords),
            "message_count": count,
            "prevalence_pct": round(prevalence, 2),
            "representative_messages": "\n".join(reps)
        })
    for row_idx, topic_idx in enumerate(dominant):
        assignment_rows.append({
            "row_index": int(row_idx),
            "model": model_name,
            "topic_id": f"{model_name}_{int(topic_idx) + 1}",
            "theme": records[int(topic_idx)]["theme"],
            "topic_strength": float(doc_topic[row_idx, int(topic_idx)])
        })
    return records, assignment_rows

def _safe_empty_fig(title):
    fig = go.Figure()
    fig.update_layout(title=title, template="plotly_white")
    return fig

def _top_terms(texts, ngram_range=(1, 1), top_n=20):
    if not texts:
        return pd.DataFrame(columns=["term", "count"])
    try:
        vec = CountVectorizer(
            stop_words=STOP_WORDS,
            ngram_range=ngram_range,
            min_df=1,
            max_features=top_n,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]{1,}\b"
        )
        x = vec.fit_transform(texts)
        counts = np.asarray(x.sum(axis=0)).ravel()
        out = pd.DataFrame({"term": vec.get_feature_names_out(), "count": counts})
        return out.sort_values(["count", "term"], ascending=[False, True]).reset_index(drop=True)
    except ValueError:
        return pd.DataFrame(columns=["term", "count"])


def _advanced_ngram_analysis(text_df: pd.DataFrame, top_n: int = 30):
    """Rank n-grams and build participant-aware comparison data/figures.

    The comparison chart uses a small top-N set for readability. Counts are
    token-sequence occurrences; the phrase explorer retains the original
    messages containing each phrase.
    """
    columns = ["ngram_type", "phrase", "count", "participants", "participant_counts"]
    empty = pd.DataFrame(columns=columns)
    if text_df.empty:
        return empty, empty.copy(), _safe_empty_fig("N-gram frequency"), empty.copy(), _safe_empty_fig("N-gram use by participant")

    records, phrase_rows, participant_rows = [], [], []
    for n, label in [(1, "Unigram"), (2, "Bigram"), (3, "Trigram")]:
        try:
            vec = CountVectorizer(
                stop_words=STOP_WORDS, ngram_range=(n, n), min_df=1,
                token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]{1,}\b"
            )
            matrix = vec.fit_transform(text_df["nlp_text"].tolist())
            terms = vec.get_feature_names_out()
            totals = np.asarray(matrix.sum(axis=0)).ravel()
            ranked_idx = np.argsort(-totals, kind="stable")[:top_n]
            for idx in ranked_idx:
                phrase = str(terms[idx])
                count = int(totals[idx])
                if count <= 0:
                    continue
                records.append({"ngram_type": label, "phrase": phrase, "count": count})
                rows = matrix[:, idx].toarray().ravel()
                per_person = {}
                for sender, occurrences in zip(text_df["sender"].fillna("Unknown").astype(str), rows):
                    if occurrences:
                        per_person[sender] = per_person.get(sender, 0) + int(occurrences)
                participant_rows.extend({
                    "ngram_type": label, "phrase": phrase,
                    "participant": sender, "occurrences": occurrences
                } for sender, occurrences in sorted(per_person.items()))
                for row_i, occurrences in enumerate(rows):
                    if occurrences:
                        row = text_df.iloc[row_i]
                        phrase_rows.append({
                            "ngram_type": label, "phrase": phrase,
                            "occurrences_in_message": int(occurrences),
                            "datetime": str(row.get("datetime", "")),
                            "sender": str(row.get("sender", "Unknown")),
                            "message": str(row.get("message", ""))[:500]
                        })
        except ValueError:
            continue

    summary = pd.DataFrame(records)
    participant_detail = pd.DataFrame(participant_rows)
    if not summary.empty:
        participant_counts = participant_detail.groupby("phrase")["participant"].nunique().to_dict() if not participant_detail.empty else {}
        summary["participants"] = summary["phrase"].map(participant_counts).fillna(0).astype(int)
        summary["participant_counts"] = summary["phrase"].map(
            participant_detail.groupby("phrase").apply(
                lambda x: " | ".join(f"{r.participant}: {r.occurrences}" for r in x.itertuples()),
                include_groups=False
            ).to_dict() if not participant_detail.empty else {}
        ).fillna("")
        summary = summary.sort_values(["ngram_type", "count", "phrase"], ascending=[True, False, True]).reset_index(drop=True)
        chart = px.bar(
            summary, x="count", y="phrase", color="ngram_type", facet_row="ngram_type",
            orientation="h", title="Most frequent words and phrases (top 30 per type)",
            labels={"count": "Occurrences", "phrase": "Word / phrase", "ngram_type": "Phrase length"},
            template="plotly_white", height=max(650, min(1200, 24 * len(summary)))
        )
        chart.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"}, margin={"l": 150, "r": 30, "t": 80, "b": 50})
        chart.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    else:
        chart = _safe_empty_fig("N-gram frequency (not enough text)")

    if not participant_detail.empty:
        # Restrict the comparison to the ten most frequent phrases per n-gram type.
        top_phrases = summary.groupby("ngram_type", group_keys=False).head(10)[["ngram_type", "phrase"]]
        comparison = participant_detail.merge(top_phrases, on=["ngram_type", "phrase"], how="inner")
        participant_fig = px.bar(
            comparison, x="occurrences", y="phrase", color="participant",
            facet_row="ngram_type", barmode="group", orientation="h",
            title="Phrase frequency by participant (top 10 per phrase type)",
            labels={"occurrences": "Occurrences", "phrase": "Word / phrase", "participant": "Participant"},
            template="plotly_white", height=max(650, 220 * comparison["ngram_type"].nunique())
        )
        participant_fig.update_layout(margin={"l": 150, "r": 30, "t": 90, "b": 50}, legend_title_text="Participant")
        participant_fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    else:
        participant_fig = _safe_empty_fig("Participant phrase comparison unavailable")

    return summary, participant_detail, chart, pd.DataFrame(phrase_rows), participant_fig

def _emoji_table(texts, top_n=25):
    # Unicode ranges cover common emoji blocks; multi-codepoint sequences may be split.
    pattern = re.compile(
        "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
    )
    counts = Counter()
    for text in texts:
        counts.update(pattern.findall(str(text)))
    return pd.DataFrame(counts.most_common(top_n), columns=["emoji", "count"])

def _sentiment_table(df):
    rows = []
    for _, row in df.iterrows():
        words = re.findall(r"[a-zA-Z']+", str(row["message"]).lower())
        pos = sum(w in SENTIMENT_LEXICON["positive"] for w in words)
        neg = sum(w in SENTIMENT_LEXICON["negative"] for w in words)
        score = pos - neg
        label = "Positive wording" if score > 0 else "Negative wording" if score < 0 else "Neutral / no lexicon match"
        rows.append({
            "datetime": row.get("datetime"),
            "sender": row.get("sender"),
            "message": str(row["message"])[:260],
            "positive_terms": pos,
            "negative_terms": neg,
            "lexicon_score": score,
            "sentiment_label": label
        })
    return pd.DataFrame(rows)

def _language_summary(texts):
    # Optional language detection; if langdetect is not installed, return an explicit fallback.
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 42
        counts = Counter()
        for text in texts:
            sample = str(text).strip()
            if len(sample) >= 20:
                try:
                    counts[detect(sample)] += 1
                except Exception:
                    counts["undetermined"] += 1
        if not counts:
            counts["too_short_to_detect"] = len(texts)
        return pd.DataFrame(counts.most_common(), columns=["language_code", "messages"])
    except ImportError:
        return pd.DataFrame([{
            "language_code": "not_run (install langdetect)",
            "messages": len(texts)
        }])

def run_stage7(df: pd.DataFrame, n_topics: int = 5) -> dict:
    """Run all Stage 7 analyses on the currently filtered message dataframe."""
    if df is None or df.empty:
        raise ValueError("No messages available for Stage 7 analysis.")

    work = df.copy().reset_index(drop=True)
    text_mask = work["message_type"].eq("Text")
    text_df = work.loc[text_mask].copy().reset_index(drop=True)
    text_df["nlp_text"] = text_df["message"].fillna("").astype(str).map(clean_for_nlp)
    text_df = text_df[text_df["nlp_text"].str.len() > 0].reset_index(drop=True)
    texts = text_df["nlp_text"].tolist()

    topic_records, assignment_frames = [], []
    topic_error = None
    if len(texts) >= 3:
        try:
            n_topics = max(2, min(int(n_topics), 10, len(texts)))
            cv, count_matrix = _vectorizer_and_matrix(texts, "count")
            tfv, tfidf_matrix = _vectorizer_and_matrix(texts, "tfidf")
            if count_matrix.shape[1] >= 2 and tfidf_matrix.shape[1] >= 2:
                lda = LatentDirichletAllocation(
                    n_components=min(n_topics, count_matrix.shape[1]),
                    random_state=42, learning_method="batch", max_iter=30
                )
                lda_doc = lda.fit_transform(count_matrix)
                recs, assigns = _topic_records(
                    "LDA", lda_doc, lda.components_, cv.get_feature_names_out(), text_df
                )
                topic_records.extend(recs)
                assignment_frames.extend(assigns)

                nmf_components = min(n_topics, tfidf_matrix.shape[1], len(texts))
                nmf = NMF(
                    n_components=nmf_components, random_state=42,
                    init="nndsvda", max_iter=500
                )
                nmf_doc = nmf.fit_transform(tfidf_matrix)
                recs, assigns = _topic_records(
                    "NMF", nmf_doc, nmf.components_, tfv.get_feature_names_out(), text_df
                )
                topic_records.extend(recs)
                assignment_frames.extend(assigns)
            else:
                topic_error = "Not enough distinct terms for topic modelling."
        except Exception as exc:
            topic_error = f"Topic modelling could not run: {type(exc).__name__}: {exc}"
    else:
        topic_error = "At least three non-empty text messages are needed."

    topics = pd.DataFrame(topic_records)
    assignments = pd.DataFrame(assignment_frames)

    # Topic evolution: keep LDA and NMF separate, and report both counts and
    # within-day percentages. Grouped bars avoid implying a continuous trend
    # between sparse daily observations.
    evolution = pd.DataFrame()
    evolution_pct = pd.DataFrame()
    participant_topics = pd.DataFrame()
    if not assignments.empty:
        mapped = assignments.merge(
            text_df.reset_index().rename(columns={"index": "row_index"}),
            on="row_index", how="left"
        )
        if "date" in mapped.columns:
            evolution = (
                mapped.groupby(["date", "model", "theme"], dropna=False)
                .size().reset_index(name="messages")
                .sort_values(["model", "date", "theme"])
            )
            daily_totals = mapped.groupby(["date", "model"]).size().rename("daily_model_messages").reset_index()
            evolution_pct = evolution.merge(daily_totals, on=["date", "model"], how="left")
            evolution_pct["message_share_pct"] = (
                100 * evolution_pct["messages"] / evolution_pct["daily_model_messages"].clip(lower=1)
            ).round(2)
        participant_topics = (
            mapped.groupby(["sender", "model", "theme"], dropna=False)
            .size().reset_index(name="messages")
            .sort_values("messages", ascending=False)
        )

    if not evolution.empty:
        evolution_fig = px.bar(
            evolution, x="date", y="messages", color="theme", facet_col="model",
            barmode="group", title="Daily topic activity — compare LDA and NMF separately",
            labels={"date": "Date", "messages": "Messages assigned", "theme": "Discovered theme", "model": "Model"},
            template="plotly_white", text="messages"
        )
        evolution_fig.update_traces(textposition="outside", cliponaxis=False)
        evolution_fig.update_layout(legend_title_text="Theme", margin={"t": 90, "b": 60})
        evolution_fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        evolution_pct_fig = px.bar(
            evolution_pct, x="date", y="message_share_pct", color="theme", facet_col="model",
            barmode="stack", title="Daily topic mix — percentage of messages assigned by each model",
            labels={"date": "Date", "message_share_pct": "Share of that model's daily assignments (%)", "theme": "Discovered theme", "model": "Model"},
            template="plotly_white"
        )
        evolution_pct_fig.update_layout(legend_title_text="Theme", yaxis_range=[0, 100], margin={"t": 90, "b": 60})
        evolution_pct_fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    else:
        evolution_fig = _safe_empty_fig("Topic activity (not enough date/topic data)")
        evolution_pct_fig = _safe_empty_fig("Topic mix (not enough date/topic data)")

    if not participant_topics.empty:
        participant_topic_fig = px.bar(
            participant_topics, x="sender", y="messages", color="theme",
            facet_col="model", barmode="stack",
            title="Participant contributions by topic", template="plotly_white"
        )
    else:
        participant_topic_fig = _safe_empty_fig("Participant–topic analysis unavailable")

    if not topics.empty:
        topics["display_theme"] = topics["model"] + " — " + topics["theme"]
        topic_fig = px.bar(
            topics, x="display_theme", y="prevalence_pct", color="model",
            text="prevalence_pct", barmode="group",
            title="Topic prevalence (dominant-topic assignment)",
            labels={"display_theme": "Discovered theme", "prevalence_pct": "Messages (%)"},
            template="plotly_white"
        )
        topic_fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        topic_fig.update_layout(xaxis_tickangle=-35)
    else:
        topic_fig = _safe_empty_fig("Topic prevalence unavailable")

    unigram = _top_terms(texts, (1, 1), 25)
    bigram = _top_terms(texts, (2, 2), 25)
    trigram = _top_terms(texts, (3, 3), 25)
    ngram_summary, ngram_participants, ngram_fig, phrase_messages, ngram_participant_fig = _advanced_ngram_analysis(text_df)
    emoji = _emoji_table(text_df["message"].tolist())
    sentiment = _sentiment_table(text_df)
    if not sentiment.empty:
        sentiment_counts = (
            sentiment["sentiment_label"].value_counts()
            .rename_axis("label").reset_index(name="messages")
        )
        sentiment_fig = px.bar(
            sentiment_counts, x="label", y="messages",
            title="Lexicon-based wording indicators", template="plotly_white"
        )
    else:
        sentiment_counts = pd.DataFrame(columns=["label", "messages"])
        sentiment_fig = _safe_empty_fig("Sentiment indicators unavailable")

    question_rows = []
    for _, row in text_df.iterrows():
        msg = str(row["message"])
        if "?" in msg:
            question_rows.append({
                "datetime": row.get("datetime"),
                "sender": row.get("sender"),
                "message": msg[:300]
            })
    questions = pd.DataFrame(question_rows, columns=["datetime", "sender", "message"])
    language = _language_summary(text_df["message"].tolist())

    # Topic representative messages in a separate, readable table.
    representatives = topics[[
        "model", "topic_id", "theme", "message_count",
        "prevalence_pct", "keywords", "representative_messages"
    ]].copy() if not topics.empty else pd.DataFrame()

    return {
        "topics": topics,
        "assignments": assignments,
        "representatives": representatives,
        "evolution": evolution,
        "participant_topics": participant_topics,
        "topic_fig": topic_fig,
        "evolution_fig": evolution_fig,
        "evolution_pct": evolution_pct,
        "evolution_pct_fig": evolution_pct_fig,
        "participant_topic_fig": participant_topic_fig,
        "unigrams": unigram,
        "bigrams": bigram,
        "trigrams": trigram,
        "ngram_summary": ngram_summary,
        "ngram_participants": ngram_participants,
        "ngram_fig": ngram_fig,
        "ngram_participant_fig": ngram_participant_fig,
        "phrase_messages": phrase_messages,
        "emoji": emoji,
        "sentiment": sentiment,
        "sentiment_counts": sentiment_counts,
        "sentiment_fig": sentiment_fig,
        "questions": questions,
        "language": language,
        "topic_error": topic_error,
        "text_message_count": len(text_df)
    }
