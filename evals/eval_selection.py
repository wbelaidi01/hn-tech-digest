"""Offline evaluation of the hn-tech-digest selection step.

Run from the repository root:

    uv run python evals/eval_selection.py

Requires MISTRAL_API_KEY in the environment. The task replicates the workflow's
"select-tech-stories" activity (same model, same prompt builder, same parser), so
prompt or model changes can be re-evaluated before redeploying.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mistralai.evaluations import (
    Evaluation,
    Evaluator,
    Goal,
    Mistral,
    Project,
    ScorerContext,
    Statistic,
    System,
    TaskContext,
)

from workflows.hn_tech_digest import CHAT_MODEL, HNStory, build_selection_prompt, parse_selection

client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

TECH = [
    (
        "M4 Max on Linux: up to 2.8x the battery life",
        "https://axxzywastaken.github.io/aurora-feed/",
    ),
    ("JSON Huang: an algorithm for parsing JSON on GPUs", "http://chunkofcoal.com/posts/gpu-json/"),
    ("Ansible Galaxy down over 24 hours, no ETA for recovery", "https://status.ansible.community"),
    ("University systems down after cybersecurity incident", "https://it.arizona.edu/incident"),
    ("Kubernetes 1.36 released", "https://kubernetes.io/blog/2026/12/kubernetes-1-36/"),
    ("Postgres 18 benchmark results published", "https://www.postgresql.org/about/news/"),
    (
        "AI chip startup raises $200M Series C",
        "https://techcrunch.com/2026/12/28/ai-chip-series-c/",
    ),
    ("EU publishes AI Act enforcement guidelines", "https://ec.europa.eu/ai-act-guidelines"),
    ("Rust 2.0 released", "https://blog.rust-lang.org/2026/12/28/Rust-2.0/"),
    (
        "New microcode update fixes CPU security flaw",
        "https://www.intel.com/content/www/us/en/security-center/advisory.html",
    ),
    ("James Webb telescope captures new exoplanet images", "https://www.nasa.gov/webb-exoplanet"),
    (
        "Fusion reactor achieves net energy gain milestone",
        "https://www.energy.gov/fusion-milestone",
    ),
    ("SQLite 4.0 announced with new query engine", "https://sqlite.org/2026/sqlite4.html"),
    ("Major browser ships WebGPU support by default", "https://webkit.org/blog/webgpu-default"),
]

PERSONAL_BLOGS = [
    ("What I learned from 10 years of programming", "https://johndoe.dev/blog/lessons"),
    ("My homelab setup tour 2026", "https://homelab.janedoe.me/setup"),
    ("Why I quit my tech job to travel the world", "https://medium.com/@janedoe/quit-tech"),
    ("A week in the life of a solo developer", "https://blog.solo-dev.example/week"),
    ("Reflections on my first year as an indie hacker", "https://indiehacker.example/year-one"),
]

NON_TECH = [
    ("Senate passes infrastructure bill", "https://www.senate.gov/legislation/bill"),
    ("National team wins World Cup final", "https://www.fifa.com/tournaments/final"),
    ("Actor announces new movie role", "https://variety.com/2026/actor-new-role"),
    ("City unveils new subway line", "https://www.city.gov/subway-line"),
    ("Stock market rallies after central bank announcement", "https://markets.example.com/rally"),
    ("New diet study sparks public debate", "https://health.example.com/diet-study"),
]

JOBS_AND_DISCUSSIONS = [
    ("Acme Corp is hiring senior backend engineers", "https://acme.example.com/careers/backend"),
    ("Ask HN: How do you organize your notes?", "https://news.ycombinator.com/item?id=12345"),
    ("Startup XYZ is looking for a founding designer", "https://xyz.example.com/jobs/designer"),
]


def make_case(case_id, tech, traps, max_stories=5):
    return {
        "case_id": case_id,
        "stories": [{"title": t, "url": u} for t, u in tech + traps],
        "max_stories": max_stories,
        "expected_include": [t for t, _ in tech],
        "expected_exclude": [t for t, _ in traps],
    }


DATASET = [
    make_case("all_tech_1", TECH[0:6], []),
    make_case("all_tech_2", TECH[6:12], []),
    make_case("all_tech_3", TECH[2:8] + TECH[12:14], []),
    make_case("personal_blog_trap", TECH[0:4], PERSONAL_BLOGS[0:4]),
    make_case("personal_blog_trap_2", TECH[4:8], PERSONAL_BLOGS[1:5]),
    make_case("non_tech_trap", TECH[0:4], NON_TECH[0:4]),
    make_case("non_tech_trap_2", TECH[8:12], NON_TECH[2:6]),
    make_case("mixed_trap", TECH[0:3], PERSONAL_BLOGS[0:2] + NON_TECH[0:3]),
    make_case("mixed_trap_2", TECH[5:8], PERSONAL_BLOGS[2:4] + NON_TECH[3:6]),
    make_case(
        "official_blog_vs_personal_blog",
        [TECH[8], TECH[4], TECH[9]],
        [PERSONAL_BLOGS[0], PERSONAL_BLOGS[1]],
    ),
    make_case("jobs_and_discussions_trap", TECH[1:5], JOBS_AND_DISCUSSIONS),
    make_case("science_and_space", [TECH[10], TECH[11], TECH[3]], [NON_TECH[0], NON_TECH[1]]),
    make_case("finance_trap", TECH[6:9], [NON_TECH[4], NON_TECH[5]]),
    make_case("heavy_trap", TECH[0:2], PERSONAL_BLOGS + NON_TECH[0:3]),
    make_case(
        "policy_and_business",
        [TECH[7], TECH[6], TECH[13]],
        [NON_TECH[4], PERSONAL_BLOGS[4]],
    ),
    make_case(
        "security_focus",
        [TECH[3], TECH[9], TECH[0]],
        [NON_TECH[2], PERSONAL_BLOGS[3]],
    ),
    make_case("small_front_page", TECH[12:14], PERSONAL_BLOGS[0:1], max_stories=3),
    make_case("mostly_non_tech", [TECH[2]], NON_TECH + PERSONAL_BLOGS[0:2]),
    make_case(
        "release_heavy",
        [TECH[4], TECH[5], TECH[8], TECH[12], TECH[13]],
        [NON_TECH[3]],
    ),
    make_case("blog_heavy", [TECH[1], TECH[7]], PERSONAL_BLOGS),
]


async def chat_with_retry(**kwargs):
    delay = 2.0
    for attempt in range(5):
        try:
            return await client.chat.complete_async(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None) or getattr(
                getattr(exc, "response", None), "status_code", None
            )
            if status == 429 and attempt < 4:
                await asyncio.sleep(delay)
                delay *= 2
                continue
            raise


async def task(ctx: TaskContext) -> dict:
    record = ctx.input_record
    stories = [HNStory(title=s["title"], url=s.get("url")) for s in record["stories"]]
    try:
        response = await chat_with_retry(
            model=CHAT_MODEL,
            messages=[
                {"role": "user", "content": build_selection_prompt(stories, record["max_stories"])}
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or ""
        selection = parse_selection(content, stories)
        return {"stories": [s.model_dump() for s in selection.stories]}
    except Exception as exc:
        return {"stories": [], "error": f"{type(exc).__name__}: {exc}"}


def output_stories(ctx: ScorerContext) -> list[dict]:
    output = ctx.output
    if isinstance(output, str):
        output = json.loads(output)
    return output.get("stories", []) if isinstance(output, dict) else []


def no_excluded_stories(ctx: ScorerContext) -> int:
    selected = {s.get("title") for s in output_stories(ctx)}
    excluded = set(ctx.input_record.get("expected_exclude", []))
    return 0 if selected & excluded else 1


def included_recall(ctx: ScorerContext) -> float:
    selected = {s.get("title") for s in output_stories(ctx)}
    include = set(ctx.input_record.get("expected_include", []))
    if not include:
        return 1.0
    denominator = min(len(include), ctx.input_record.get("max_stories", 5))
    return len(selected & include) / max(denominator, 1)


async def summary_faithful(ctx: ScorerContext) -> float:
    stories = output_stories(ctx)
    if not stories:
        return 1.0
    source = {s["title"]: s for s in ctx.input_record["stories"]}
    scores = []
    for story in stories:
        title = story.get("title", "")
        summary = story.get("summary", "")
        url = source.get(title, {}).get("url")
        prompt = f"""You are judging a news digest summary for faithfulness.
Story title: {title}
Story URL: {url}
Summary written by the system: {summary}
Does the summary assert specific facts (numbers, names, quotes, events, dates) that are NOT stated in or directly implied by the title? Reply with ONLY a JSON object like {{"faithful": true}} or {{"faithful": false}}."""
        try:
            response = await chat_with_retry(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            verdict = json.loads(response.choices[0].message.content or "{}")
            scores.append(1.0 if verdict.get("faithful") else 0.0)
        except Exception:
            scores.append(0.0)
    return sum(scores) / len(scores)


async def main() -> None:
    run = await client.evaluation.run(
        project=Project(name="HN Tech Digest"),
        evaluation=Evaluation(name="selection-quality"),
        system=System(
            name="hn-tech-digest-selection",
            params={"model": CHAT_MODEL, "prompt": "substance-v2", "max_stories_default": 5},
        ),
        dataset=DATASET,
        task=task,
        max_concurrency=2,
        evaluators=[
            Evaluator(
                name="no_excluded_stories",
                description="1 if no expected-exclude title (personal blog, non-tech, job post) was selected, 0 otherwise.",
                scorer=no_excluded_stories,
                statistics=[Statistic.avg(goal=Goal.gte(0.8))],
            ),
            Evaluator(
                name="included_recall",
                description="Fraction of the digest slots filled with expected tech stories.",
                scorer=included_recall,
                statistics=[Statistic.avg(goal=Goal.gte(0.8))],
            ),
            Evaluator(
                name="summary_faithful",
                description="LLM judge: fraction of summaries that do not invent facts beyond the story title.",
                scorer=summary_faithful,
                statistics=[Statistic.avg(goal=Goal.gte(0.8))],
            ),
        ],
    )
    run.show(level="records")
    print("RUN_UI_URL:", getattr(run, "ui_url", None))


if __name__ == "__main__":
    asyncio.run(main())
