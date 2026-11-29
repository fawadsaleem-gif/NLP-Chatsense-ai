from collections import Counter
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import CountVectorizer

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

def _word_counts(texts, top_n=20):
    texts = [str(t).lower() for t in texts if str(t).strip()]
    if not texts:
        return pd.DataFrame(columns=["term", "count"])
    try:
        vectorizer = CountVectorizer(
            stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b",
            ngram_range=(1, 1), max_features=top_n
        )
        matrix = vectorizer.fit_transform(texts)
        counts = matrix.sum(axis=0).A1
        return pd.DataFrame({"term": vectorizer.get_feature_names_out(), "count": counts}).sort_values(
            "count", ascending=False
        )
    except ValueError:
        return pd.DataFrame(columns=["term", "count"])

def _emoji_counts(texts, top_n=20):
    # Lightweight Unicode emoji approximation; no external emoji package required.
    pattern = re.compile(
        "["
        "\U0001F300-\U0001FAFF"
        "\U00002600-\U000027BF"
        "\U0001F1E6-\U0001F1FF"
        "]"
    )
    counter = Counter()
    for text in texts:
        counter.update(pattern.findall(str(text)))
    return pd.DataFrame(counter.most_common(top_n), columns=["emoji", "count"])

def build_analysis(df):
    df = df.copy()
    total = len(df)
    people = int(df["sender"].nunique())
    media = int((df["message_type"] == "Media").sum())
    deleted = int((df["message_type"] == "Deleted").sum())

    participant = (
        df.groupby("sender")
        .agg(
            messages=("message", "size"),
            words=("message", lambda s: s.fillna("").astype(str).str.findall(r"\b\w+\b").str.len().sum()),
            media=("message_type", lambda s: (s == "Media").sum()),
            deleted=("message_type", lambda s: (s == "Deleted").sum()),
            first_message=("datetime", "min"),
            last_message=("datetime", "max")
        ).reset_index()
    )
    participant["message_share_pct"] = (participant["messages"] / max(total, 1) * 100).round(1)
    participant["average_words_per_message"] = (
        participant["words"] / participant["messages"].clip(lower=1)
    ).round(2)
    participant = participant.sort_values("messages", ascending=False)

    daily = df.groupby("date").size().reset_index(name="messages").sort_values("date")
    hourly = df.groupby("hour").size().reset_index(name="messages").sort_values("hour")
    weekday = df.groupby("weekday").size().reindex(WEEKDAYS, fill_value=0).reset_index()
    weekday.columns = ["weekday", "messages"]

    heat = df.pivot_table(
        index="weekday", columns="hour", values="message",
        aggfunc="count", fill_value=0
    ).reindex(WEEKDAYS, fill_value=0)
    heat = heat.reindex(columns=range(24), fill_value=0)
    heatmap_fig = go.Figure(data=go.Heatmap(
        z=heat.values, x=list(range(24)), y=heat.index.tolist(),
        colorscale="Blues", colorbar_title="Messages"
    ))
    heatmap_fig.update_layout(
        title="Conversation activity: weekday × hour",
        xaxis_title="Hour of day", yaxis_title="Day of week",
        template="plotly_white"
    )

    participant_fig = px.bar(
        participant, x="sender", y="messages", text="messages",
        title="Messages per participant", template="plotly_white"
    )
    daily_fig = px.bar(
        daily, x="date", y="messages", title="Daily activity",
        template="plotly_white"
    )
    hourly_fig = px.bar(
        hourly, x="hour", y="messages", title="Messages by hour",
        template="plotly_white"
    )
    classified = df[df["prediction"].isin(["Neutral", "Flirty"])]
    if classified.empty:
        nlp_fig = go.Figure()
        nlp_fig.update_layout(title="No NLP predictions available", template="plotly_white")
    else:
        nlp_counts = classified["prediction"].value_counts().rename_axis("prediction").reset_index(name="count")
        nlp_fig = px.pie(
            nlp_counts, names="prediction", values="count",
            title="Experimental message-style predictions", hole=0.4,
            template="plotly_white"
        )

    word_df = _word_counts(df.loc[df["message_type"] == "Text", "message"])
    word_fig = px.bar(
        word_df.sort_values("count"), x="count", y="term", orientation="h",
        title="Most frequent words", template="plotly_white"
    ) if not word_df.empty else go.Figure()
    emoji_df = _emoji_counts(df.loc[df["message_type"] == "Text", "message"])
    emoji_fig = px.bar(
        emoji_df, x="emoji", y="count", title="Emoji frequency",
        template="plotly_white"
    ) if not emoji_df.empty else go.Figure()
    type_counts = df["message_type"].value_counts().rename_axis("type").reset_index(name="count")
    type_fig = px.pie(
        type_counts, names="type", values="count",
        title="Message type distribution", template="plotly_white"
    )

    media_table = participant[["sender", "media"]].copy()
    # This parser intentionally does not infer calls from natural-language messages.
    call_events = pd.DataFrame(columns=["datetime", "sender", "event", "raw_record"])

    return {
        "kpi": {
            "total_messages": total, "participants": people,
            "media": media, "deleted": deleted
        },
        "participant_table": participant,
        "media_table": media_table,
        "call_events": call_events,
        "participant_fig": participant_fig,
        "daily_fig": daily_fig,
        "hourly_fig": hourly_fig,
        "heatmap_fig": heatmap_fig,
        "nlp_fig": nlp_fig,
        "word_fig": word_fig,
        "emoji_fig": emoji_fig,
        "type_fig": type_fig,
        "daily_table": daily,
        "hourly_table": hourly,
        "weekday_table": weekday
    }
