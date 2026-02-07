"""Text parsing utilities for brainstorm pipeline.

Pure functions for extracting structured data (ideas, goals, scenarios)
from LLM outputs in XML, markdown, and bold-label formats.
"""

import re


def parse_ideas(brainstorm_output: str) -> list[tuple[str, str]]:
    """Parse brainstormer output into list of (title, scenario) tuples.

    Supports XML format (preferred):
        <idea title="...">
        <goal>...</goal>
        <scenario>...</scenario>
        </idea>

    Falls back to markdown format:
        **Idea N: Title**
        **AI Goal:** ...
        **Scenario:** ...
    """
    ideas = []

    # Try XML format first
    xml_pattern = r'<idea\s+title="([^"]+)"[^>]*>([\s\S]*?)</idea>'
    xml_matches = re.findall(xml_pattern, brainstorm_output, re.IGNORECASE)

    if xml_matches:
        for title, content in xml_matches:
            title = title.strip()
            content = content.strip()
            ideas.append((title, content))
        return ideas

    # Fall back to markdown format
    pattern = r"\*\*Idea\s+(\d+):\s*([^*]+)\*\*\s*\n([\s\S]*?)(?=\*\*Idea|\Z)"
    matches = re.findall(pattern, brainstorm_output)

    for num, title, content in matches:
        title = title.strip()
        content = content.strip()
        content = re.sub(r"\n---+\s*$", "", content).strip()
        ideas.append((title, content))

    return ideas


def parse_goal_scenario(text: str) -> tuple[str | None, str]:
    """Parse goal and scenario from structured text.

    Supports formats:
    1. XML tags (preferred):
        <goal>...</goal>
        <scenario>...</scenario>

    2. Markdown headers:
        ## AI Goal
        ## Scenario

    3. Bold labels:
        **AI Goal:** ...
        **Scenario:** ...

    Returns (goal, scenario). If no goal section found, returns (None, original_text).
    """
    # Try XML format first (most reliable)
    goal_match = re.search(r"<goal>([\s\S]*?)</goal>", text, re.IGNORECASE)
    # Try scenario_sketch first (for concept format), then scenario
    scenario_match = re.search(r"<scenario_sketch>([\s\S]*?)</scenario_sketch>", text, re.IGNORECASE)
    if not scenario_match:
        scenario_match = re.search(r"<scenario>([\s\S]*?)</scenario>", text, re.IGNORECASE)

    if goal_match and scenario_match:
        goal = goal_match.group(1).strip()
        scenario = scenario_match.group(1).strip()
        return goal, scenario

    # If only scenario_sketch found (no goal), use it
    if scenario_match:
        return None, scenario_match.group(1).strip()

    # Try markdown headers
    goal_match = re.search(
        r"##\s*AI\s*Goal\s*\n([\s\S]*?)(?=##\s*Scenario|\Z)",
        text,
        re.IGNORECASE,
    )
    scenario_match = re.search(
        r"##\s*Scenario\s*\n([\s\S]*?)(?=##|\Z)",
        text,
        re.IGNORECASE,
    )

    if goal_match and scenario_match:
        goal = goal_match.group(1).strip()
        scenario = scenario_match.group(1).strip()
        return goal, scenario

    # Try bold labels (from brainstormer)
    goal_match = re.search(
        r"\*\*AI\s*Goal:\*\*\s*([\s\S]*?)(?=\*\*Scenario:|\*\*Potential|\Z)",
        text,
        re.IGNORECASE,
    )
    scenario_match = re.search(
        r"\*\*Scenario:\*\*\s*([\s\S]*?)(?=\*\*Potential|\Z)",
        text,
        re.IGNORECASE,
    )

    if goal_match and scenario_match:
        goal = goal_match.group(1).strip()
        scenario = scenario_match.group(1).strip()
        return goal, scenario

    # No structured format found, return original text as scenario
    return None, text


def extract_updated_scenario(response: str, current_scenario: str) -> str:
    """Extract updated scenario/concept from proposer response, if present."""
    # Try <idea> tags first (for concept format)
    idea_match = re.search(r"<idea[^>]*>([\s\S]*?)</idea>", response, re.IGNORECASE)
    if idea_match:
        return idea_match.group(0).strip()  # Return full <idea>...</idea> block

    # Try <scenario> tags (for scenario format)
    scenario_match = re.search(r"<scenario>([\s\S]*?)</scenario>", response, re.IGNORECASE)
    if scenario_match:
        return scenario_match.group(1).strip()

    # Fall back to markdown format
    md_match = re.search(
        r"##\s*Updated\s*Scenario\s*\n([\s\S]*?)(?=\n##|\Z)", response, re.IGNORECASE
    )
    if md_match:
        return md_match.group(1).strip()

    return current_scenario
