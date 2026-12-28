# HN Tech Digest

A Mistral Workflow that reads the Hacker News front page, keeps only tech-sector
news (personal blogs and non-tech topics excluded), summarizes the top 5 stories,
generates a 1-2 minute podcast-style audio briefing with Mistral Text-to-Speech,
and emails everything (summary + MP3 attachment) to the triggering user's Gmail
inbox.

## Usage

Deployed as a managed workflow deployment on Mistral Cloud. Start it manually
from Mistral Studio (Workflows > hn-tech-digest > Start workflow) — it is a
one-off task, not a scheduled job. Each run sends one email to the address
configured in the workflow input (default: the triggering user's address).

## How it works

1. Fetches the HN front page via the public Hacker News API.
2. A model call filters for tech-sector news only and summarizes the top 5.
3. A second model call writes a short podcast script presenting the headlines.
4. Mistral TTS (`voxtral-mini-tts-3-0`) generates the MP3.
5. The Gmail connector sends the email with the MP3 attached, on behalf of the
   user who started the run (OBO).

## Development

```bash
mistral dev        # run the worker locally
mistral apps deploy # deploy the managed deployment
```

See `apps/worker/src/worker/workflows/` for the workflow code.
