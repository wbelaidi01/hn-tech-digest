import json

import mistralai.workflows as workflows
import pytest

from workflows.hn_tech_digest import (
    DEFAULT_VOICE_ID,
    MAX_AUDIO_B64_CHARS,
    HNDigestInput,
    HNStory,
    HNTechDigestWorkflow,
    StoryDigest,
    audio_too_large,
    build_email,
    build_script_prompt,
    build_selection_prompt,
    parse_hn_item,
    parse_selection,
)


def make_story(title: str, url: str | None = "https://example.com/article") -> HNStory:
    return HNStory(title=title, url=url, score=100, author="pg", comments=42)


class TestParseHnItem:
    def test_keeps_story_with_title(self):
        story = parse_hn_item(
            {"type": "story", "title": "New CPU announced", "url": "https://x.com", "score": 5}
        )
        assert story is not None
        assert story.title == "New CPU announced"
        assert story.score == 5

    def test_drops_non_story_items(self):
        assert parse_hn_item({"type": "job", "title": "Hiring"}) is None
        assert parse_hn_item({"type": "poll", "title": "Poll"}) is None

    def test_drops_story_without_title(self):
        assert parse_hn_item({"type": "story"}) is None

    def test_defaults_missing_fields(self):
        story = parse_hn_item({"type": "story", "title": "T"})
        assert story is not None
        assert story.url is None
        assert story.score == 0
        assert story.author == ""
        assert story.comments == 0


class TestParseSelection:
    def stories(self) -> list[HNStory]:
        return [
            make_story("Rust 2.0 released", "https://rust-lang.org"),
            make_story("My weekend hiking photos", "https://blog.example.com/hiking"),
        ]

    def test_parses_clean_json_and_matches_titles(self):
        content = json.dumps(
            {
                "stories": [
                    {
                        "title": "Rust 2.0 released",
                        "url": "https://invented.example.com",
                        "summary": "A summary.",
                    }
                ]
            }
        )
        selection = parse_selection(content, self.stories())
        assert len(selection.stories) == 1
        assert selection.stories[0].url == "https://rust-lang.org"

    def test_parses_code_fenced_json(self):
        content = (
            "```json\n"
            + json.dumps({"stories": [{"title": "Rust 2.0 released", "summary": "S."}]})
            + "\n```"
        )
        selection = parse_selection(content, self.stories())
        assert len(selection.stories) == 1

    def test_drops_hallucinated_titles(self):
        content = json.dumps(
            {
                "stories": [
                    {"title": "Story that does not exist", "summary": "Invented."},
                    {"title": "Rust 2.0 released", "summary": "Real."},
                ]
            }
        )
        selection = parse_selection(content, self.stories())
        assert [s.title for s in selection.stories] == ["Rust 2.0 released"]

    def test_returns_empty_when_everything_is_hallucinated(self):
        content = json.dumps({"stories": [{"title": "Nope", "summary": "Invented."}]})
        selection = parse_selection(content, self.stories())
        assert selection.stories == []

    def test_raises_on_invalid_json(self):
        with pytest.raises(json.JSONDecodeError):
            parse_selection("not json at all", self.stories())


class TestPrompts:
    def test_selection_prompt_lists_stories_and_exclusion_rules(self):
        prompt = build_selection_prompt([make_story("AI chip unveiled")], max_stories=5)
        assert "AI chip unveiled" in prompt
        assert "EXCLUDE personal blogs" in prompt
        assert "at most 5 stories" in prompt
        assert "EXACTLY" in prompt

    def test_selection_prompt_carries_no_engagement_metrics(self):
        prompt = build_selection_prompt([make_story("AI chip unveiled")], max_stories=5)
        assert '"score"' not in prompt
        assert '"comments"' not in prompt
        assert '"author"' not in prompt

    def test_script_prompt_has_length_and_style_rules(self):
        prompt = build_script_prompt([StoryDigest(title="AI chip unveiled", summary="A new chip.")])
        assert "170 to 230 words" in prompt
        assert "no markdown" in prompt
        assert "AI chip unveiled" in prompt


class TestBuildEmail:
    def test_subject_body_and_html(self):
        stories = [
            StoryDigest(title="Rust 2.0 released", url="https://rust-lang.org", summary="S1."),
            StoryDigest(title="AI chip unveiled", url=None, summary="S2."),
        ]
        subject, body, html = build_email(stories, "2026-09-17")
        assert "2026-09-17" in subject
        assert "top 2 tech stories" in subject
        assert "1. Rust 2.0 released" in body
        assert "https://rust-lang.org" in body
        assert "hn-tech-digest.mp3" in body
        assert "<ol>" in html
        assert "AI chip unveiled" in html


class TestAudioSizeGuard:
    def test_boundary(self):
        assert audio_too_large("a" * MAX_AUDIO_B64_CHARS) is False
        assert audio_too_large("a" * (MAX_AUDIO_B64_CHARS + 1)) is True


class TestWorkflowDefinition:
    def test_name_and_on_behalf_of(self):
        definition = workflows.get_workflow_definition(HNTechDigestWorkflow)
        assert definition.name == "hn-tech-digest"
        assert definition.on_behalf_of is True

    def test_input_defaults(self):
        input_model = HNDigestInput()
        assert input_model.recipient == "william.belaidi@mistral.ai"
        assert input_model.max_stories == 5
        assert input_model.voice_id == DEFAULT_VOICE_ID
        assert input_model.dry_run is False

    def test_max_stories_bounds(self):
        with pytest.raises(ValueError):
            HNDigestInput(max_stories=0)
        with pytest.raises(ValueError):
            HNDigestInput(max_stories=11)
