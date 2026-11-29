import re
from datetime import datetime
import pandas as pd

# Common Android WhatsApp export: 28/11/2026, 09:02 - Name: message
PATTERN = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}),\s*"
    r"(\d{1,2}:\d{2}(?::\d{2})?)\s*-\s*(.*?):\s?(.*)$"
)

DATE_FORMATS = (
    "%d/%m/%y %H:%M", "%d/%m/%Y %H:%M",
    "%d/%m/%y %H:%M:%S", "%d/%m/%Y %H:%M:%S"
)

def parse_whatsapp_chat(file_path):
    records, current = [], None
    with open(file_path, "r", encoding="utf-8-sig") as stream:
        for raw in stream:
            line = raw.rstrip("\r\n")
            match = PATTERN.match(line)
            if match:
                if current:
                    records.append(current)
                date_s, time_s, sender, message = match.groups()
                dt = None
                for fmt in DATE_FORMATS:
                    try:
                        dt = datetime.strptime(f"{date_s} {time_s}", fmt)
                        break
                    except ValueError:
                        pass
                if dt is None:
                    current = None
                    continue
                current = {"datetime": dt, "sender": sender.strip(), "message": message}
            elif current is not None and line:
                current["message"] += "\n" + line
    if current:
        records.append(current)
    if not records:
        raise ValueError(
            "No messages parsed. This initial parser expects a common "
            "day/month WhatsApp Android TXT export. iPhone and other locale "
            "formats may need a parser adjustment."
        )
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["datetime"]).dt.date
    df["hour"] = pd.to_datetime(df["datetime"]).dt.hour
    df["weekday"] = pd.to_datetime(df["datetime"]).dt.day_name()
    return df
