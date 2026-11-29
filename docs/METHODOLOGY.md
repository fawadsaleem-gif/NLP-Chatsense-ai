# Methodology and responsible interpretation

## Processing pipeline

1. Parse a WhatsApp plain-text export into timestamp, sender and message fields.
2. Identify supported media/deleted placeholders.
3. Apply optional message-level text classification if a compatible model bundle is present.
4. Calculate participant and time-based descriptive statistics.
5. Run exploratory NLP analyses on eligible text messages.

## Topic modelling

LDA uses a count-based document-term representation; NMF uses a TF-IDF representation. Each model learns its own topic-word and message-topic patterns. A message is assigned to the topic with its strongest model-specific score for summary tables. These assignments are exploratory and depend on corpus size, vocabulary and topic-count settings.

Human-readable theme labels are suggested through keyword rules. They should be reviewed by a person and must not be treated as ground truth.

## N-grams

Unigrams, bigrams and trigrams are consecutive one-, two- and three-token sequences. Frequency is descriptive. High frequency does not imply importance, agreement, sentiment or intent.

## Experimental classifier

The optional Neutral/Flirty classifier is a text-style experiment trained on synthetic rewrites. Synthetic labels do not establish actual intent or feelings. Its predictions should not be used to judge or profile participants.

## Sentiment and language

Sentiment indicators use a small lexical approach and can miss context, negation, sarcasm and language-specific nuance. Language identification is optional and often uncertain for short messages.

## Privacy and data handling

- Never commit real WhatsApp exports, contact details, phone numbers, personal media or private screenshots.
- Use the supplied fictional sample for public demonstrations.
- Obtain permission before analysing conversations involving other people.
- Keep local datasets and model binaries out of Git unless you have the rights and a clear reason to publish them.
- A public hosted demo should be treated as public-facing: do not upload confidential or personal conversations.
