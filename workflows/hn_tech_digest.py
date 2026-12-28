"""HN Tech Digest workflow.

Reads the Hacker News front page, keeps only tech-sector news, summarizes the top
stories, generates a 1-2 minute podcast-style audio briefing with Mistral TTS, and
sends the summary plus the MP3 to the triggering user's Gmail inbox (on behalf of).
"""

import asyncio
import base64
import json
from datetime import UTC, datetime, timedelta

import mistralai.workflows as workflows
from mistralai.workflows import Depends, WorkflowError
from mistralai.workflows.client import get_mistral_client
from mistralai.workflows.core.auth import RunAs
from mistralai.workflows.plugins.mistralai.connectors import (
    ConnectorClient,
    connector,
    uses_connectors,
)
from pydantic import BaseModel, Field

gmail_slot = connector("gmail")

HN_API_BASE = "https://hacker-news.firebaseio.com/v0"
FRONT_PAGE_STORY_COUNT = 15
CHAT_MODEL = "mistral-medium-latest"
TTS_MODEL = "voxtral-mini-tts-3-0"
DEFAULT_VOICE_ID = "gb_jane_neutral"
MISTRAL_API_RUN_AS = RunAs.DEPLOYMENT
MAX_AUDIO_B64_CHARS = 4_000_000


class HNDigestInput(BaseModel):
    recipient: str = "william.belaidi@mistral.ai"
    max_stories: int = Field(default=5, ge=1, le=10)
    voice_id: str = DEFAULT_VOICE_ID
    dry_run: bool = False


class HNStory(BaseModel):
    title: str
    url: str | None = None
    score: int = 0
    author: str = ""
    comments: int = 0


class FrontPage(BaseModel):
    stories: list[HNStory]
    fetched_at: str


class StoryDigest(BaseModel):
    title: str
    url: str | None = None
    summary: str


class DigestSelection(BaseModel):
    stories: list[StoryDigest]


class HNDigestOutput(BaseModel):
    recipient: str
    sent: bool
    story_count: int
    stories: list[StoryDigest]
    subject: str
    body: str
    audio_bytes: int
    note: str = ""


def parse_hn_item(data: dict) -> HNStory | None:
    if data.get("type") != "story" or not data.get("title"):
        return None
    return HNStory(
        title=data["title"],
        url=data.get("url"),
        score=data.get("score") or 0,
        author=data.get("by") or "",
        comments=data.get("descendants") or 0,
    )


def build_selection_prompt(stories: list[HNStory], max_stories: int) -> str:
    listing = json.dumps(
        [
            {
                "title": s.title,
                "url": s.url,
                "score": s.score,
                "author": s.author,
                "comments": s.comments,
            }
            for s in stories
        ],
        indent=2,
    )
    return f"""You are the editor of a daily tech news digest for a technology professional.

Here are the current Hacker News front-page stories (title, URL, score, author, comment count):
{listing}

Rules:
- Keep ONLY genuine technology-sector news: software, hardware, AI/ML, cybersecurity, programming, startups and tech business, tech policy, space and science engineering.
- EXCLUDE personal blogs and personal essays, non-tech topics (general politics, world news, entertainment, sports, finance unrelated to tech), and stories whose title carries no tech signal.
- Select at most {max_stories} stories: the most important and interesting for a tech professional.
- For each selected story, write a faithful two-sentence summary in English based ONLY on the information given above (title, URL/domain, score). Never invent facts, quotes or details that are not present. If a title is ambiguous, describe only what the story appears to be about.
- Copy each selected story's title EXACTLY as given in the list.

Return ONLY a JSON object of the form:
{{"stories": [{{"title": "<exact title>", "url": "<url or null>", "summary": "<two sentences>"}}]}}"""


def parse_selection(content: str, stories: list[HNStory]) -> DigestSelection:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    data = json.loads(text)
    selection = DigestSelection.model_validate(data)
    by_title = {s.title.strip(): s for s in stories}
    kept = []
    for digest in selection.stories:
        source = by_title.get(digest.title.strip())
        if source is None:
            continue
        kept.append(StoryDigest(title=source.title, url=source.url, summary=digest.summary))
    return DigestSelection(stories=kept)


def build_script_prompt(digests: list[StoryDigest]) -> str:
    listing = json.dumps([{"title": d.title, "summary": d.summary} for d in digests], indent=2)
    return f"""Write a podcast-style audio briefing script in English presenting today's top tech headlines.

Stories:
{listing}

Requirements:
- 170 to 230 words total (about 1 to 2 minutes spoken).
- Sound like a professional daily tech podcast host: warm, energetic, concise.
- One-line intro mentioning this is the Hacker News tech digest, then one or two sentences per story in the given order, then a one-line outro.
- Plain spoken text only: no markdown, no bullet points, no stage directions, no sound-effect cues, no emoji.
- Do not invent facts beyond the summaries provided.

Return ONLY the script text."""


def build_shorten_prompt(script: str) -> str:
    return f"""Shorten this podcast script to about 90-110 words while keeping every story title and the intro/outro structure. Return only the shortened script text.

{script}"""


def build_email(stories: list[StoryDigest], fetched_at: str) -> tuple[str, str, str]:
    subject = f"HN Tech Digest — {fetched_at} — top {len(stories)} tech stories"
    lines = ["Here are today's top tech stories from Hacker News:", ""]
    html_items = []
    for index, story in enumerate(stories, start=1):
        lines.append(f"{index}. {story.title}")
        lines.append(f"   {story.summary}")
        if story.url:
            lines.append(f"   {story.url}")
        lines.append("")
        link = f'<br><a href="{story.url}">{story.url}</a>' if story.url else ""
        html_items.append(f"<li><strong>{story.title}</strong><br>{story.summary}{link}</li>")
    lines.append("The audio briefing is attached as hn-tech-digest.mp3.")
    body = "\n".join(lines)
    html_body = (
        "<p>Here are today's top tech stories from Hacker News:</p>"
        f"<ol>{''.join(html_items)}</ol>"
        "<p>The audio briefing is attached as hn-tech-digest.mp3.</p>"
    )
    return subject, body, html_body


def audio_too_large(audio_b64: str) -> bool:
    return len(audio_b64) > MAX_AUDIO_B64_CHARS


@workflows.activity(name="fetch-hn-front-page", start_to_close_timeout=timedelta(seconds=60))
async def fetch_front_page(limit: int = FRONT_PAGE_STORY_COUNT) -> FrontPage:
    import httpx

    async with httpx.AsyncClient(timeout=30) as http:
        ids_response = await http.get(f"{HN_API_BASE}/topstories.json")
        ids_response.raise_for_status()
        story_ids = ids_response.json()[:limit]
        item_responses = await asyncio.gather(
            *[http.get(f"{HN_API_BASE}/item/{story_id}.json") for story_id in story_ids]
        )
    stories = []
    for response in item_responses:
        response.raise_for_status()
        story = parse_hn_item(response.json())
        if story is not None:
            stories.append(story)
    fetched_at = datetime.now(UTC).date().isoformat()
    return FrontPage(stories=stories, fetched_at=fetched_at)


@workflows.activity(name="select-tech-stories", start_to_close_timeout=timedelta(seconds=120))
async def select_and_summarize(stories: list[HNStory], max_stories: int) -> DigestSelection:
    client = get_mistral_client(run_as=MISTRAL_API_RUN_AS)
    response = await client.chat.complete_async(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": build_selection_prompt(stories, max_stories)}],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or ""
    return parse_selection(content, stories)


@workflows.activity(name="write-podcast-script", start_to_close_timeout=timedelta(seconds=120))
async def write_podcast_script(digests: list[StoryDigest]) -> str:
    client = get_mistral_client(run_as=MISTRAL_API_RUN_AS)
    response = await client.chat.complete_async(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": build_script_prompt(digests)}],
    )
    return (response.choices[0].message.content or "").strip()


@workflows.activity(name="shorten-podcast-script", start_to_close_timeout=timedelta(seconds=120))
async def shorten_podcast_script(script: str) -> str:
    client = get_mistral_client(run_as=MISTRAL_API_RUN_AS)
    response = await client.chat.complete_async(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": build_shorten_prompt(script)}],
    )
    return (response.choices[0].message.content or "").strip()


@workflows.activity(name="synthesize-podcast-audio", start_to_close_timeout=timedelta(seconds=180))
async def synthesize_speech(script: str, voice_id: str) -> str:
    client = get_mistral_client(run_as=MISTRAL_API_RUN_AS)
    response = await client.audio.speech.complete_async(
        model=TTS_MODEL,
        input=script,
        voice_id=voice_id,
        response_format="mp3",
    )
    return response.audio_data


@workflows.activity(
    name="send-digest-email",
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy_max_attempts=1,
)
async def send_digest_email(
    recipient: str,
    subject: str,
    body: str,
    html_body: str,
    audio_b64: str,
    gmail: ConnectorClient = Depends(gmail_slot),
) -> None:
    await gmail.call_tool(
        tool_name="send_email",
        arguments={
            "to": [recipient],
            "subject": subject,
            "body": body,
            "htmlBody": html_body,
            "attachments": [
                {
                    "filename": "hn-tech-digest.mp3",
                    "mimeType": "audio/mpeg",
                    "content": audio_b64,
                }
            ],
        },
    )


@workflows.workflow.define(name="hn-tech-digest", on_behalf_of=True)
@uses_connectors(gmail_slot)
class HNTechDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: HNDigestInput) -> HNDigestOutput:
        front_page = await fetch_front_page()
        selection = await select_and_summarize(front_page.stories, input.max_stories)
        if not selection.stories:
            return HNDigestOutput(
                recipient=input.recipient,
                sent=False,
                story_count=0,
                stories=[],
                subject="",
                body="",
                audio_bytes=0,
                note="No tech-sector stories found on the HN front page; no email sent.",
            )
        script = await write_podcast_script(selection.stories)
        audio_b64 = await synthesize_speech(script, input.voice_id)
        if audio_too_large(audio_b64):
            script = await shorten_podcast_script(script)
            audio_b64 = await synthesize_speech(script, input.voice_id)
        if audio_too_large(audio_b64):
            raise WorkflowError(
                "Generated audio exceeds Gmail's 3 MB attachment limit even after shortening."
            )
        subject, body, html_body = build_email(selection.stories, front_page.fetched_at)
        audio_bytes = len(base64.b64decode(audio_b64))
        if input.dry_run:
            return HNDigestOutput(
                recipient=input.recipient,
                sent=False,
                story_count=len(selection.stories),
                stories=selection.stories,
                subject=subject,
                body=body,
                audio_bytes=audio_bytes,
                note="dry_run=true: email not sent.",
            )
        await send_digest_email(input.recipient, subject, body, html_body, audio_b64)
        return HNDigestOutput(
            recipient=input.recipient,
            sent=True,
            story_count=len(selection.stories),
            stories=selection.stories,
            subject=subject,
            body=body,
            audio_bytes=audio_bytes,
        )
