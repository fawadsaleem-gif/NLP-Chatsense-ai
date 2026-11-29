from pathlib import Path
import tempfile
import plotly.io as pio

def build_html_report(df, analysis):
    # Create a self-contained downloadable HTML summary.
    charts = [
        analysis["participant_fig"], analysis["daily_fig"],
        analysis["hourly_fig"], analysis["heatmap_fig"],
        analysis["nlp_fig"], analysis["word_fig"],
        analysis["emoji_fig"], analysis["type_fig"]
    ]
    fragments = []
    for index, fig in enumerate(charts):
        if fig is not None:
            fragments.append(pio.to_html(
                fig, full_html=False, include_plotlyjs="cdn" if index == 0 else False
            ))
    table_html = analysis["participant_table"].to_html(index=False, border=0)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>ChatSense AI Report</title>
<style>body{{font-family:Arial,sans-serif;max-width:1200px;margin:40px auto;padding:0 20px;color:#202938}}
h1{{color:#3446a8}}table{{border-collapse:collapse}}td,th{{padding:8px 12px;border:1px solid #ddd}}
.notice{{background:#fff6dc;padding:14px;border-left:4px solid #d99b16}}</style></head>
<body><h1>ChatSense AI — Conversation Report</h1>
<p>Messages analysed: {len(df)} | Participants: {df['sender'].nunique()}</p>
<div class="notice"><b>Interpretation note:</b> NLP labels are experimental text-style predictions
from a synthetic dataset and are not evidence of intent. Media counts are placeholders.
Call events are not inferred from ordinary text.</div>
<h2>Participant statistics</h2>{table_html}
{''.join(fragments)}
</body></html>"""
    path = Path(tempfile.gettempdir()) / "chatsense_analysis_report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)
