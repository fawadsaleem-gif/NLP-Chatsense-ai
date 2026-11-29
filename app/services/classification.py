import joblib

MEDIA_MARKERS = (
    "<Media omitted>", "image omitted", "video omitted",
    "audio omitted", "sticker omitted", "GIF omitted"
)
DELETED_MARKERS = (
    "This message was deleted", "You deleted this message",
    "This message was deleted."
)

def load_model(model_path):
    if not model_path.exists():
        return None, "Not found — NLP predictions unavailable"
    try:
        bundle = joblib.load(model_path)
        pipeline = bundle.get("pipeline") if isinstance(bundle, dict) else bundle
        if pipeline is None:
            return None, "Model file loaded but pipeline key was not found"
        return pipeline, "Loaded successfully"
    except Exception as exc:
        return None, f"Could not load model: {exc}"

def classify_messages(df, model=None):
    out = df.copy()
    out["message_type"] = "Text"
    out["prediction"] = "Not classified"
    text = out["message"].fillna("").astype(str)

    media_mask = text.apply(
        lambda value: any(marker.lower() in value.lower() for marker in MEDIA_MARKERS)
    )
    deleted_mask = text.apply(
        lambda value: any(marker.lower() in value.lower() for marker in DELETED_MARKERS)
    )
    out.loc[media_mask, "message_type"] = "Media"
    out.loc[deleted_mask, "message_type"] = "Deleted"

    eligible = (
        (out["message_type"] == "Text")
        & text.str.strip().ne("")
        & ~text.str.contains(r"^(?:\w+ )?joined using this group link", case=False, regex=True)
    )
    if model is not None and eligible.any():
        raw = model.predict(text.loc[eligible].tolist())
        mapping = {0: "Neutral", 1: "Flirty"}
        labels = [mapping.get(int(value), str(value)) for value in raw]
        out.loc[eligible, "prediction"] = labels
    return out
