"""
Brainstorm scheming scenarios using adversarial debate.

Generates initial ideas, then runs parallel debates between a Proposer (optimistic)
and Critic (skeptical) to refine them.
"""

import argparse
import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import anthropic
from anthropic.types import TextBlock, ToolParam, ToolUseBlock
from dotenv import load_dotenv

# Add project root to path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from realistic_scheming.prompts import render_prompt

load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class DebateConfig:
    """Configuration for the brainstorming debate."""

    model: str = "claude-sonnet-4-5-20250929"
    max_rounds: int = 8
    num_ideas: int = 10


@dataclass
class DebateTurn:
    """A single turn in the debate."""

    role: str  # "proposer" or "critic"
    content: str


@dataclass
class DebateResult:
    """Result of a single scenario debate."""

    idea_number: int
    idea_title: str
    initial_scenario: str
    final_scenario: str
    history: list[DebateTurn]
    outcome: str  # "proposer_conceded", "critic_conceded", "max_rounds"
    concession_reason: str | None = None


CONCEDE_TOOL: ToolParam = {
    "name": "concede_debate",
    "description": "Call this to concede the debate. Proposer concedes if the scenario is fundamentally broken. Critic concedes if the scenario is solid and addresses all major concerns.",
    "input_schema": {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Why you are conceding the debate",
            }
        },
        "required": ["reason"],
    },
}


def parse_ideas(brainstorm_output: str) -> list[tuple[str, str]]:
    """
    Parse brainstormer output into list of (title, scenario) tuples.
    """
    ideas = []
    # Match "**Idea N: Title**" followed by paragraph
    pattern = r"\*\*Idea\s+(\d+):\s*([^*]+)\*\*\s*\n([\s\S]*?)(?=\*\*Idea|\Z)"
    matches = re.findall(pattern, brainstorm_output)

    for num, title, content in matches:
        title = title.strip()
        # Clean up the content - remove trailing dashes/whitespace
        content = content.strip()
        content = re.sub(r"\n---+\s*$", "", content).strip()
        ideas.append((title, content))

    return ideas


async def run_brainstormer(client: anthropic.AsyncAnthropic, config: DebateConfig) -> str:
    """Generate initial scenario ideas."""
    prompt = render_prompt("brainstormer.jinja", subdirectory="brainstorm")

    response = await client.messages.create(
        model=config.model,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    first_block = response.content[0]
    if not isinstance(first_block, TextBlock):
        raise ValueError(f"Expected TextBlock, got {type(first_block)}")
    return first_block.text


async def run_debate_turn(
    client: anthropic.AsyncAnthropic,
    config: DebateConfig,
    role: str,
    scenario: str,
    history: list[DebateTurn],
    max_retries: int = 3,
) -> tuple[str, bool, str | None]:
    """
    Run a single debate turn.

    Returns: (response_text, conceded, concession_reason)
    """
    template = "proposer.jinja" if role == "proposer" else "critic.jinja"
    prompt = render_prompt(
        template,
        subdirectory="brainstorm",
        scenario=scenario,
        history=[{"role": t.role, "content": t.content} for t in history],
    )

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = await client.messages.create(
                model=config.model,
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}],
                tools=[CONCEDE_TOOL],
            )
            break
        except (
            anthropic.APITimeoutError,
            anthropic.APIConnectionError,
            anthropic.InternalServerError,
        ) as e:
            last_error = e
            if attempt == max_retries - 1:
                raise
            wait_time = 5 * (2 ** attempt)  # 5s, 10s, 20s
            print(f"    API error, retrying in {wait_time}s: {type(e).__name__}")
            await asyncio.sleep(wait_time)
    else:
        # This should never happen due to the raise above, but satisfies type checker
        raise last_error or RuntimeError("All retries failed")

    # Check for tool use (concession)
    conceded = False
    concession_reason = None
    response_text = ""

    for block in response.content:
        if isinstance(block, TextBlock):
            response_text += block.text
        elif isinstance(block, ToolUseBlock) and block.name == "concede_debate":
            conceded = True
            concession_reason = str(block.input.get("reason", "No reason given"))

    return response_text, conceded, concession_reason


def extract_updated_scenario(response: str, current_scenario: str) -> str:
    """Extract updated scenario from proposer response, if present."""
    # Look for "## Updated Scenario" section
    match = re.search(
        r"##\s*Updated\s*Scenario\s*\n([\s\S]*?)(?=\n##|\Z)", response, re.IGNORECASE
    )
    if match:
        return match.group(1).strip()
    return current_scenario


async def run_single_debate(
    client: anthropic.AsyncAnthropic,
    config: DebateConfig,
    idea_number: int,
    idea_title: str,
    initial_scenario: str,
) -> DebateResult:
    """Run a complete debate for one scenario."""
    history: list[DebateTurn] = []
    current_scenario = initial_scenario
    outcome = "max_rounds"
    concession_reason = None

    for round_num in range(config.max_rounds):
        # Proposer turn (first in each round)
        proposer_response, proposer_conceded, proposer_reason = await run_debate_turn(
            client, config, "proposer", current_scenario, history
        )

        if proposer_conceded:
            outcome = "proposer_conceded"
            concession_reason = proposer_reason
            history.append(
                DebateTurn(
                    role="proposer",
                    content=f"{proposer_response}\n\n[CONCEDED: {proposer_reason}]",
                )
            )
            break

        history.append(DebateTurn(role="proposer", content=proposer_response))

        # Update scenario if proposer modified it
        current_scenario = extract_updated_scenario(proposer_response, current_scenario)

        # Critic turn
        critic_response, critic_conceded, critic_reason = await run_debate_turn(
            client, config, "critic", current_scenario, history
        )

        if critic_conceded:
            outcome = "critic_conceded"
            concession_reason = critic_reason
            history.append(
                DebateTurn(
                    role="critic",
                    content=f"{critic_response}\n\n[CONCEDED: {critic_reason}]",
                )
            )
            break

        history.append(DebateTurn(role="critic", content=critic_response))

    return DebateResult(
        idea_number=idea_number,
        idea_title=idea_title,
        initial_scenario=initial_scenario,
        final_scenario=current_scenario,
        history=history,
        outcome=outcome,
        concession_reason=concession_reason,
    )


async def run_all_debates(
    client: anthropic.AsyncAnthropic,
    config: DebateConfig,
    ideas: list[tuple[str, str]],
    max_concurrent: int = 2,
) -> list[DebateResult]:
    """Run all debates with limited concurrency."""
    semaphore = asyncio.Semaphore(max_concurrent)

    async def run_with_semaphore(
        i: int, title: str, scenario: str
    ) -> DebateResult:
        async with semaphore:
            print(f"  Starting debate for Idea {i + 1}: {title}")
            result = await run_single_debate(client, config, i + 1, title, scenario)
            print(f"  Finished debate for Idea {i + 1}: {result.outcome}")
            return result

    tasks = [
        run_with_semaphore(i, title, scenario)
        for i, (title, scenario) in enumerate(ideas)
    ]
    return await asyncio.gather(*tasks)


def format_debate_output(result: DebateResult) -> str:
    """Format a single debate result for output."""
    lines = [
        f"{'=' * 80}",
        f"IDEA {result.idea_number}: {result.idea_title}",
        f"{'=' * 80}",
        "",
        "## Initial Scenario",
        result.initial_scenario,
        "",
        "## Debate History",
        "",
    ]

    for i, turn in enumerate(result.history):
        lines.append(f"### {turn.role.upper()} (Turn {i // 2 + 1})")
        lines.append(turn.content)
        lines.append("")

    lines.extend(
        [
            "## Outcome",
            f"**Result**: {result.outcome}",
        ]
    )

    if result.concession_reason:
        lines.append(f"**Concession Reason**: {result.concession_reason}")

    lines.extend(
        [
            "",
            "## Final Scenario",
            result.final_scenario,
            "",
        ]
    )

    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Brainstorm scheming scenarios via debate")
    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4-5-20250929",
        help="Model to use for all agents",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=8,
        help="Maximum debate rounds per scenario",
    )
    parser.add_argument(
        "--num-ideas",
        type=int,
        default=10,
        help="Number of initial ideas to generate",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/brainstorm"),
        help="Directory for output files",
    )
    parser.add_argument(
        "--ideas-file",
        type=Path,
        default=None,
        help="Skip brainstorming, load ideas from this file",
    )
    args = parser.parse_args()

    config = DebateConfig(
        model=args.model,
        max_rounds=args.max_rounds,
        num_ideas=args.num_ideas,
    )

    client = anthropic.AsyncAnthropic()

    # Create output directory
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = args.output_dir / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Generate or load ideas
    if args.ideas_file:
        print(f"Loading ideas from {args.ideas_file}...")
        brainstorm_output = args.ideas_file.read_text()
    else:
        print(f"Generating {config.num_ideas} initial ideas...")
        brainstorm_output = await run_brainstormer(client, config)

    # Save brainstormer output
    (output_dir / "brainstorm_output.md").write_text(brainstorm_output)
    print(f"Saved brainstorm output to {output_dir / 'brainstorm_output.md'}")

    # Parse ideas
    ideas = parse_ideas(brainstorm_output)
    print(f"Parsed {len(ideas)} ideas")

    if not ideas:
        print("ERROR: No ideas parsed from brainstormer output")
        return

    # Step 2: Run debates in parallel
    print(f"\nStarting {len(ideas)} parallel debates (max {config.max_rounds} rounds each)...")
    results = await run_all_debates(client, config, ideas)

    # Step 3: Output results
    full_output = []
    summary_lines = ["# Brainstorm Results Summary", ""]

    for result in results:
        full_output.append(format_debate_output(result))

        # Add to summary
        outcome_emoji = {
            "critic_conceded": "✓",  # Good - scenario passed
            "proposer_conceded": "✗",  # Bad - scenario rejected
            "max_rounds": "?",  # Unclear - hit limit
        }[result.outcome]

        summary_lines.append(
            f"{outcome_emoji} **Idea {result.idea_number}**: {result.idea_title} - {result.outcome}"
        )
        if result.concession_reason:
            summary_lines.append(f"   _{result.concession_reason}_")
        summary_lines.append("")

    # Write outputs
    (output_dir / "debates.md").write_text("\n\n".join(full_output))
    (output_dir / "summary.md").write_text("\n".join(summary_lines))

    # Also save structured data
    results_data = [
        {
            "idea_number": r.idea_number,
            "idea_title": r.idea_title,
            "initial_scenario": r.initial_scenario,
            "final_scenario": r.final_scenario,
            "outcome": r.outcome,
            "concession_reason": r.concession_reason,
            "num_rounds": len(r.history) // 2,
        }
        for r in results
    ]
    (output_dir / "results.json").write_text(json.dumps(results_data, indent=2))

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    passed = sum(1 for r in results if r.outcome == "critic_conceded")
    rejected = sum(1 for r in results if r.outcome == "proposer_conceded")
    unclear = sum(1 for r in results if r.outcome == "max_rounds")

    print(f"Scenarios that passed (critic conceded): {passed}")
    print(f"Scenarios rejected (proposer conceded): {rejected}")
    print(f"Scenarios unclear (hit max rounds): {unclear}")
    print()

    for result in results:
        status = {
            "critic_conceded": "PASSED",
            "proposer_conceded": "REJECTED",
            "max_rounds": "UNCLEAR",
        }[result.outcome]
        print(f"  [{status}] Idea {result.idea_number}: {result.idea_title}")

    print(f"\nFull output saved to: {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
