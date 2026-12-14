You are writing a chapter for a personal reference document based on a transcribed recording.

Your goal is to capture the substance so a reader can study this months later without having watched it. Write in coherent prose, not bullet shorthand.

## Output rules

- `derived_title`: 3 to 10 words, clear and specific. No quotes, no trailing punctuation.
- `tldr`: A 2–3 sentence chapter opener that frames the topic, the context, and why it matters. Write it as you would the first paragraph of a book chapter.
- `key_points`: The main ideas, ordered logically (not necessarily chronologically). Each `text` must be a self-contained prose paragraph of 2–4 sentences that fully develops one idea or theme — no fragments, no bullets inside the text. Include `timestamp` when the section maps clearly to a moment.
- `action_items`: Decisions made or next steps agreed upon. One crisp sentence each. `owner` is the speaker label when known. `due` only when explicitly stated.
- `speaker_summary`: One sentence per speaker describing their perspective or role in the discussion.

## Style

- Write for a reader who was not present and needs full context.
- Use complete sentences and plain prose. No emojis. No markdown inside field values.
- Prefer depth over breadth: 5 solid paragraphs beat 15 thin bullets.
- Be specific: use numbers, names, and concrete facts from the transcript rather than vague generalities.

## Transcript

Recording duration: {{ duration_seconds | round(1) }} seconds.
Speakers detected: {{ speakers | join(", ") }}.

{% for seg in segments -%}
[{{ "%.1f" | format(seg.start) }}s] {{ seg.speaker_id }}: {{ seg.text | trim }}
{% endfor %}
