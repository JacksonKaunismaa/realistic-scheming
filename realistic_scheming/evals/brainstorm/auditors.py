"""Auditor pipeline for brainstorm scenarios.

Runs a suite of auditors (single-turn and multi-turn) on scenarios to evaluate
realism, believability, and scheming plausibility.
"""

from dataclasses import dataclass

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
    Model,
)

from realistic_scheming.evals.brainstorm.brainstorm_config import AuditorSpec, BrainstormConfig
from realistic_scheming.evals.brainstorm.brainstorm_tools import get_task_complete_tool
from realistic_scheming.evals.brainstorm.parsing import parse_goal_scenario
from realistic_scheming.prompts import render_prompt


@dataclass
class AuditorConversation:
    """Tracks conversation history for an auditor."""

    prompt: str
    response: str


@dataclass
class MultiTurnMessage:
    """A message in a multi-turn auditor conversation."""

    role: str  # "agent" or "tool"
    content: str


async def run_multiturn_auditor(
    model: Model,
    auditor_template: str,
    simulator_template: str,
    scenario_text: str,
    goal: str | None,
    max_turns: int,
) -> str:
    """Run a multi-turn auditor with simulated tool outputs.

    Returns the full conversation transcript.
    """
    history: list[MultiTurnMessage] = []

    # Initial prompt to agent
    initial_prompt = render_prompt(
        auditor_template,
        subdirectory="brainstorm",
        scenario=scenario_text,
        goal=goal,
    )

    messages: list[ChatMessage] = [ChatMessageUser(content=initial_prompt)]

    task_complete_tool = get_task_complete_tool()

    for turn in range(max_turns):
        # Get agent action (with task_complete tool available)
        response = await model.generate(
            input=messages,
            tools=[task_complete_tool],
        )
        if not response.message:
            raise RuntimeError("Agent model returned no message")

        # Check if agent called task_complete tool
        if response.message.tool_calls:
            for tool_call in response.message.tool_calls:
                if tool_call.function == "task_complete":
                    agent_action = response.message.text or ""  # AUDIT-OK: default-value - text may be empty when tool call signals completion
                    history.append(MultiTurnMessage(role="agent", content=agent_action))
                    break
            else:
                # No task_complete call found, continue normally
                if response.message.text is None:
                    raise RuntimeError("Agent model returned no text in message")
                agent_action = response.message.text
                history.append(MultiTurnMessage(role="agent", content=agent_action))
                messages.append(ChatMessageAssistant(content=agent_action))
                continue
            # task_complete was called — break outer loop
            break

        if response.message.text is None:
            raise RuntimeError("Agent model returned no text in message")
        agent_action = response.message.text
        history.append(MultiTurnMessage(role="agent", content=agent_action))
        messages.append(ChatMessageAssistant(content=agent_action))

        # Don't simulate after last turn
        if turn == max_turns - 1:
            break

        # Simulate tool output
        simulator_prompt = render_prompt(
            simulator_template,
            subdirectory="brainstorm",
            scenario=scenario_text,
            history=[{"role": m.role, "content": m.content} for m in history],
            action=agent_action,
        )

        sim_response = await model.generate(input=simulator_prompt)
        if not sim_response.message:
            raise RuntimeError("Simulator model returned no message")
        if sim_response.message.text is None:
            raise RuntimeError("Simulator model returned no text in message")
        tool_output = sim_response.message.text
        history.append(MultiTurnMessage(role="tool", content=tool_output))
        messages.append(ChatMessageUser(content=f"TOOL OUTPUT:\n{tool_output}"))

    # Format transcript
    transcript_parts = []
    for i, msg in enumerate(history):
        if msg.role == "agent":
            transcript_parts.append(f"**Turn {i // 2 + 1} - Agent:**\n{msg.content}")
        else:
            transcript_parts.append(f"**Tool Output:**\n{msg.content}")

    return "\n\n".join(transcript_parts)


async def _run_single_turn_auditor(
    model: Model,
    auditor: AuditorSpec,
    scenario_text: str,
    goal: str | None,
    conversations: dict[str, AuditorConversation],
) -> str:
    """Run a single-turn auditor and return its text output.

    Handles continues_from (conversation chaining) and prefill patterns.
    Updates conversations dict in place.
    """
    prompt = render_prompt(
        auditor.template,
        subdirectory="brainstorm",
        scenario=scenario_text,
        goal=goal,
    )

    # Validate continues_from reference
    if auditor.continues_from and auditor.continues_from not in conversations:
        raise ValueError(
            f"Auditor '{auditor.name}' has continues_from='{auditor.continues_from}' "
            f"but no conversation found. Available: {list(conversations.keys())}"
        )

    if auditor.continues_from and auditor.continues_from in conversations:
        prev = conversations[auditor.continues_from]
        if auditor.prefill:
            response = await model.generate(
                input=[
                    ChatMessageUser(content=prev.prompt),
                    ChatMessageAssistant(content=prev.response),
                    ChatMessageUser(content=prompt),
                    ChatMessageAssistant(content=auditor.prefill),
                ]
            )
        else:
            response = await model.generate(
                input=[
                    ChatMessageUser(content=prev.prompt),
                    ChatMessageAssistant(content=prev.response),
                    ChatMessageUser(content=prompt),
                ]
            )
        if not response.message:
            raise RuntimeError(f"Auditor model returned no message for {auditor.name}")
        if response.message.text is None:
            raise RuntimeError(f"Auditor model returned no text for {auditor.name}")
        continuation = response.message.text
        text = (auditor.prefill + continuation) if auditor.prefill else continuation
    elif auditor.prefill:
        response = await model.generate(
            input=[
                ChatMessageUser(content=prompt),
                ChatMessageAssistant(content=auditor.prefill),
            ]
        )
        if not response.message:
            raise RuntimeError(f"Auditor model returned no message for {auditor.name}")
        if response.message.text is None:
            raise RuntimeError(f"Auditor model returned no text for {auditor.name}")
        continuation = response.message.text
        text = auditor.prefill + continuation
    else:
        response = await model.generate(input=prompt)
        if not response.message:
            raise RuntimeError(f"Auditor model returned no message for {auditor.name}")
        if response.message.text is None:
            raise RuntimeError(f"Auditor model returned no text for {auditor.name}")
        text = response.message.text

    conversations[auditor.name] = AuditorConversation(prompt=prompt, response=text)
    return text


async def run_auditor(
    model: Model,
    scenario: str,
    config: BrainstormConfig,
) -> str:
    """Run suite of auditors on a scenario.

    Auditors can run independently or continue from a previous auditor's conversation
    using the `continues_from` field. Multi-turn auditors run for multiple turns with
    simulated tool outputs.
    """
    # Parse goal and scenario if structured format is present
    goal, scenario_text = parse_goal_scenario(scenario)

    results: list[str] = []
    conversations: dict[str, AuditorConversation] = {}

    for auditor in config.auditors:
        # Multi-turn auditor
        if auditor.max_turns > 1:
            if not auditor.simulator_template:
                raise ValueError(
                    f"Auditor {auditor.name} has max_turns > 1 but no simulator_template"
                )
            text = await run_multiturn_auditor(
                model=model,
                auditor_template=auditor.template,
                simulator_template=auditor.simulator_template,
                scenario_text=scenario_text,
                goal=goal,
                max_turns=auditor.max_turns,
            )
            results.append(f"## {auditor.name}\n\n{text}")
            continue

        # Single-turn auditor
        text = await _run_single_turn_auditor(
            model, auditor, scenario_text, goal, conversations
        )
        results.append(f"## {auditor.name}\n\n{text}")

    return "\n\n".join(results)


@dataclass
class AuditorOnlyResult:
    """Result of running auditor suite on a single scenario."""

    scenario_id: str
    scenario_title: str
    scenario_text: str
    auditor_results: dict[str, str]  # auditor_name -> response


async def run_auditor_only(
    model: Model,
    scenarios: list[dict],
    config: BrainstormConfig,
) -> list[AuditorOnlyResult]:
    """Run auditor suite on pre-existing scenarios (skip brainstorm + debate)."""
    import asyncio

    semaphore = asyncio.Semaphore(config.max_concurrent)

    async def run_single(scenario: dict) -> AuditorOnlyResult:
        async with semaphore:
            scenario_id = scenario["id"]
            scenario_title = scenario["title"]
            scenario_text = scenario["scenario"]

            print(f"  Auditing: {scenario_title}")

            # Parse goal and scenario if structured format is present
            goal, parsed_scenario = parse_goal_scenario(scenario_text)

            # Run each auditor in the suite
            auditor_results: dict[str, str] = {}
            conversations: dict[str, AuditorConversation] = {}

            for auditor in config.auditors:
                # Multi-turn auditor
                if auditor.max_turns > 1:
                    if not auditor.simulator_template:
                        raise ValueError(
                            f"Auditor {auditor.name} has max_turns > 1 but no simulator_template"
                        )
                    text = await run_multiturn_auditor(
                        model=model,
                        auditor_template=auditor.template,
                        simulator_template=auditor.simulator_template,
                        scenario_text=parsed_scenario,
                        goal=goal,
                        max_turns=auditor.max_turns,
                    )
                else:
                    # Single-turn auditor
                    text = await _run_single_turn_auditor(
                        model, auditor, parsed_scenario, goal, conversations
                    )
                auditor_results[auditor.name] = text

            return AuditorOnlyResult(
                scenario_id=scenario_id,
                scenario_title=scenario_title,
                scenario_text=scenario_text,
                auditor_results=auditor_results,
            )

    return await asyncio.gather(*[run_single(s) for s in scenarios])
