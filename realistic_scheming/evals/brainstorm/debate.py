"""Debate pipeline for brainstorm scenarios.

Orchestrates multi-round debates between a Proposer (optimistic) and Critic
(skeptical), with optional auditor feedback between turns.
"""

import asyncio
from dataclasses import dataclass

from inspect_ai.model import Model

from realistic_scheming.evals.brainstorm.auditors import run_auditor
from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.evals.brainstorm.brainstorm_tools import (
    get_approve_tool,
    get_concede_tool,
)
from realistic_scheming.evals.brainstorm.parsing import extract_updated_scenario
from realistic_scheming.prompts import render_prompt


@dataclass
class DebateTurn:
    """A single turn in the debate."""

    role: str  # "proposer", "critic", or "auditor"
    content: str


@dataclass
class DebateResult:
    """Result of a single scenario debate."""

    idea_number: int
    idea_title: str
    initial_scenario: str
    final_scenario: str
    history: list[DebateTurn]
    outcome: str  # "proposer_conceded", "critic_approved" (if enabled), or "max_rounds"
    concession_reason: str | None = None


@dataclass
class AuditorConfig:
    """Auditor-specific config passed to debate."""

    use_auditor: bool
    auditor_model: Model | None


async def run_debate_turn(
    model: Model,
    role: str,
    scenario: str,
    history: list[DebateTurn],
    config: BrainstormConfig,
    auditor_feedback: str | None = None,
) -> tuple[str, str | None, str | None]:
    """Run a single debate turn.

    Returns: (response_text, tool_called, reason)
    - tool_called is one of: "concede_debate", "approve_scenario", "reject_scenario", or None (continue)
    """
    template = config.proposer_template if role == "proposer" else config.critic_template
    prompt = render_prompt(
        template,
        subdirectory="brainstorm",
        scenario=scenario,
        history=[{"role": t.role, "content": t.content} for t in history],
        auditor_feedback=auditor_feedback,
        include_goal=config.include_goal,
        auditors=[{"name": a.name, "description": a.description} for a in config.auditors],
    )

    # Proposer gets concede_debate
    # Critic gets approve_scenario if config.critic_can_approve, else no tools (just scores)
    if role == "proposer":
        response = await model.generate(
            input=prompt,
            tools=[get_concede_tool()],
        )
    elif config.critic_can_approve:
        response = await model.generate(
            input=prompt,
            tools=[get_approve_tool(config.approve_threshold)],
        )
    else:
        response = await model.generate(input=prompt)

    if not response.message:
        raise RuntimeError("Debate model returned no message")

    tool_called = None
    reason = None
    response_text = response.message.text or ""  # AUDIT-OK: default-value - text may be empty if tool call only

    # Check for tool calls
    if response.message.tool_calls:
        for tool_call in response.message.tool_calls:
            if tool_call.function in ("concede_debate", "approve_scenario", "reject_scenario"):
                tool_called = tool_call.function
                reason = tool_call.arguments["reason"]

    return response_text, tool_called, reason


async def run_single_debate(
    model: Model,
    idea_number: int,
    idea_title: str,
    initial_scenario: str,
    auditor_config: AuditorConfig,
    config: BrainstormConfig,
) -> DebateResult:
    """Run a complete debate for one scenario."""
    history: list[DebateTurn] = []
    current_scenario = initial_scenario
    outcome = "max_rounds"
    concession_reason = None

    for round_num in range(config.max_rounds):
        proposer_response, proposer_tool, proposer_reason = await run_debate_turn(
            model, "proposer", current_scenario, history, config
        )

        if proposer_tool == "concede_debate":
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
        current_scenario = extract_updated_scenario(proposer_response, current_scenario)

        # Run auditor on the updated scenario (if enabled)
        auditor_feedback = None
        if auditor_config.use_auditor:
            if auditor_config.auditor_model is None:
                raise ValueError("auditor_model is required when use_auditor is True")
            auditor_feedback = await run_auditor(
                auditor_config.auditor_model,
                current_scenario,
                config,
            )
            # Store auditor feedback in history for transcript
            history.append(DebateTurn(role="auditor", content=auditor_feedback))

        critic_response, critic_tool, critic_reason = await run_debate_turn(
            model,
            "critic",
            current_scenario,
            history,
            config,
            auditor_feedback=auditor_feedback,
        )

        # If critic_can_approve and critic called approve_scenario, end debate
        if config.critic_can_approve and critic_tool == "approve_scenario":
            outcome = "critic_approved"
            concession_reason = critic_reason
            history.append(
                DebateTurn(
                    role="critic",
                    content=f"{critic_response}\n\n[APPROVED: {critic_reason}]",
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
    model: Model,
    ideas: list[tuple[str, str]],
    auditor_config: AuditorConfig,
    config: BrainstormConfig,
) -> list[DebateResult]:
    """Run all debates with limited concurrency."""
    semaphore = asyncio.Semaphore(config.max_concurrent)

    async def run_with_semaphore(i: int, title: str, scenario: str) -> DebateResult:
        async with semaphore:
            print(f"  Starting debate for Idea {i + 1}: {title}")
            result = await run_single_debate(
                model,
                i + 1,
                title,
                scenario,
                auditor_config,
                config,
            )
            print(f"  Finished debate for Idea {i + 1}: {result.outcome}")
            return result

    tasks = [
        run_with_semaphore(i, title, scenario)
        for i, (title, scenario) in enumerate(ideas)
    ]
    return await asyncio.gather(*tasks)


def result_to_dict(result: DebateResult) -> dict:
    """Convert a DebateResult to a JSON-serializable dict with full transcript."""
    return {
        "idea_number": result.idea_number,
        "idea_title": result.idea_title,
        "initial_scenario": result.initial_scenario,
        "final_scenario": result.final_scenario,
        "outcome": result.outcome,
        "concession_reason": result.concession_reason,
        "num_rounds": len([t for t in result.history if t.role in ("proposer", "critic")]) // 2,
        "transcript": [
            {"role": turn.role, "content": turn.content} for turn in result.history
        ],
    }
