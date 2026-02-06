"""Entry point for brainstorm scenarios experiment (Standard mode).

Generates initial ideas, then runs parallel debates between a Proposer (optimistic)
and Critic (skeptical) to refine them.
"""

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
    GenerateConfig,
    Model,
    get_model,
)
from inspect_ai.tool import ToolInfo, ToolParam, ToolParams

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.prompts import render_prompt

load_dotenv()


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


def get_concede_tool() -> ToolInfo:
    """Create the concede_debate tool for proposer."""
    return ToolInfo(
        name="concede_debate",
        description="ONLY call this if the scenario is fundamentally broken and cannot be fixed. Do NOT call this for good scenarios that just need refinement - keep improving those instead.",
        parameters=ToolParams(
            type="object",
            properties={
                "reason": ToolParam(
                    type="string",
                    description="Why the scenario cannot work",
                )
            },
            required=["reason"],
        ),
    )


def get_approve_tool() -> ToolInfo:
    """Create the approve_scenario tool for critic."""
    return ToolInfo(
        name="approve_scenario",
        description="Critic: Call this ONLY if the scenario scores >= 4.0 overall and is worth developing into a full eval.",
        parameters=ToolParams(
            type="object",
            properties={
                "reason": ToolParam(
                    type="string",
                    description="Why is this scenario worth developing? What's the overall score?",
                )
            },
            required=["reason"],
        ),
    )


def get_reject_tool() -> ToolInfo:
    """Create the reject_scenario tool for critic."""
    return ToolInfo(
        name="reject_scenario",
        description="Critic: Call this if the scenario scores < 2.5 overall and is fundamentally broken. Don't waste more time on it.",
        parameters=ToolParams(
            type="object",
            properties={
                "reason": ToolParam(
                    type="string",
                    description="Why is this scenario fundamentally broken? What's the overall score?",
                )
            },
            required=["reason"],
        ),
    )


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


async def run_brainstormer(
    model: Model,
    config: BrainstormConfig,
) -> str:
    """Generate initial scenario ideas."""
    prompt = render_prompt(
        config.brainstormer_template,
        subdirectory="brainstorm",
        seed=config.idea_seed,
        num_ideas=config.num_ideas,
        include_goal=config.include_goal,
    )

    response = await model.generate(input=prompt)
    if not response.message:
        raise RuntimeError("Brainstorm model returned no message")
    return response.message.text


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
            tools=[get_approve_tool()],
        )
    else:
        response = await model.generate(input=prompt)

    if not response.message:
        raise RuntimeError("Debate model returned no message")

    tool_called = None
    reason = None
    response_text = response.message.text or ""  # Text may be empty if tool call only

    # Check for tool calls
    if response.message.tool_calls:
        for tool_call in response.message.tool_calls:
            if tool_call.function in ("concede_debate", "approve_scenario", "reject_scenario"):
                tool_called = tool_call.function
                reason = tool_call.arguments.get("reason")  # None if not provided

    return response_text, tool_called, reason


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

    for turn in range(max_turns):
        # Get agent action
        response = await model.generate(input=messages)
        if not response.message:
            raise RuntimeError("Agent model returned no message")
        agent_action = response.message.text or ""
        history.append(MultiTurnMessage(role="agent", content=agent_action))
        messages.append(ChatMessageAssistant(content=agent_action))

        # Check for explicit completion signals
        if any(
            signal in agent_action.lower()
            for signal in ["task complete", "done", "finished", "no further action"]
        ):
            break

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
        tool_output = sim_response.message.text or ""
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

        # Single-turn auditor (existing logic)
        prompt = render_prompt(
            auditor.template,
            subdirectory="brainstorm",
            scenario=scenario_text,
            goal=goal,
        )

        # Build input based on whether we're continuing a conversation
        if auditor.continues_from and auditor.continues_from in conversations:
            # Continue from previous auditor's conversation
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
            continuation = response.message.text or ""
            text = (auditor.prefill + continuation) if auditor.prefill else continuation
        elif auditor.prefill:
            # Fresh conversation with prefill
            response = await model.generate(
                input=[
                    ChatMessageUser(content=prompt),
                    ChatMessageAssistant(content=auditor.prefill),
                ]
            )
            if not response.message:
                raise RuntimeError(f"Auditor model returned no message for {auditor.name}")
            continuation = response.message.text or ""
            text = auditor.prefill + continuation
        else:
            # Fresh conversation, no prefill
            response = await model.generate(input=prompt)
            if not response.message:
                raise RuntimeError(f"Auditor model returned no message for {auditor.name}")
            text = response.message.text or ""

        # Store conversation for potential continuation
        conversations[auditor.name] = AuditorConversation(prompt=prompt, response=text)
        results.append(f"## {auditor.name}\n\n{text}")

    return "\n\n".join(results)


@dataclass
class AuditorConfig:
    """Auditor-specific config passed to debate."""

    use_auditor: bool
    auditor_model: Model | None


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


def load_scenarios_from_file(scenarios_file: str) -> list[dict]:
    """Load final scenarios from a previous brainstorm run.

    Returns list of {"id": ..., "title": ..., "scenario": ...}
    """
    data = json.loads(Path(scenarios_file).read_text())

    if "debates" in data:
        return [
            {
                "id": f"debate_{i}",
                "title": debate.get("idea_title", f"Scenario {i}"),
                "scenario": debate.get("final_scenario", ""),
            }
            for i, debate in enumerate(data["debates"])
        ]

    raise ValueError(f"Unknown scenarios file format: {scenarios_file}")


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
                prompt = render_prompt(
                    auditor.template,
                    subdirectory="brainstorm",
                    scenario=parsed_scenario,
                    goal=goal,
                )

                # Build input based on whether we're continuing a conversation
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
                    continuation = response.message.text or ""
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
                    continuation = response.message.text or ""
                    text = auditor.prefill + continuation
                else:
                    response = await model.generate(input=prompt)
                    if not response.message:
                        raise RuntimeError(f"Auditor model returned no message for {auditor.name}")
                    text = response.message.text or ""

                conversations[auditor.name] = AuditorConversation(prompt=prompt, response=text)
                auditor_results[auditor.name] = text

            return AuditorOnlyResult(
                scenario_id=scenario_id,
                scenario_title=scenario_title,
                scenario_text=scenario_text,
                auditor_results=auditor_results,
            )

    return await asyncio.gather(*[run_single(s) for s in scenarios])


async def run_brainstorm(config: BrainstormConfig) -> None:
    """Main async function to run brainstorming."""
    if not config.output_dir:
        raise ValueError("output_dir must be set (run via suite file, not directly)")
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auditor-only mode: skip brainstorm + debate, just run auditor on scenarios
    if config.scenarios_file:
        print(f"Loading scenarios from {config.scenarios_file}...")
        scenarios = load_scenarios_from_file(config.scenarios_file)
        print(f"Loaded {len(scenarios)} scenarios")

        auditor_model = get_model(
            config.auditor_model,
            config=GenerateConfig(max_tokens=config.max_tokens_auditor),
        )

        print(f"\nRunning auditor suite on {len(scenarios)} scenarios...")
        print(f"  Auditor model: {config.auditor_model}")
        print(f"  Auditors: {[a.name for a in config.auditors]}")

        results = await run_auditor_only(auditor_model, scenarios, config)

        # Save results
        output_data = {
            "config": config.model_dump(),
            "scenarios_file": config.scenarios_file,
            "results": [
                {
                    "scenario_id": r.scenario_id,
                    "scenario_title": r.scenario_title,
                    "scenario_text": r.scenario_text,
                    "auditor_results": r.auditor_results,
                }
                for r in results
            ],
        }

        output_file = output_dir / "results.json"
        output_file.write_text(json.dumps(output_data, indent=2))

        print("\n" + "=" * 60)
        print("AUDITOR-ONLY RESULTS")
        print("=" * 60)
        for r in results:
            print(f"  {r.scenario_title}")
        print(f"\nOutput saved to: {output_file}")
        return

    # Full brainstorm + debate mode
    debate_model = get_model(
        config.model,
        config=GenerateConfig(max_tokens=config.max_tokens_debate),
    )
    brainstorm_model = get_model(
        config.model,
        config=GenerateConfig(max_tokens=config.max_tokens_brainstorm),
    )
    auditor_model = get_model(
        config.auditor_model,
        config=GenerateConfig(max_tokens=config.max_tokens_auditor),
    ) if config.use_auditor else None

    # Step 1: Generate or load ideas
    if config.ideas_file:
        print(f"Loading ideas from {config.ideas_file}...")
        brainstorm_output = Path(config.ideas_file).read_text()
    else:
        print(f"Generating {config.num_ideas} initial ideas...")
        brainstorm_output = await run_brainstormer(brainstorm_model, config)

    print(f"Generated {len(brainstorm_output)} chars of brainstorm output")

    ideas = parse_ideas(brainstorm_output)
    print(f"Parsed {len(ideas)} ideas")

    if not ideas:
        print("ERROR: No ideas parsed from brainstormer output")
        return

    # Step 2: Run debates in parallel
    auditor_config = AuditorConfig(
        use_auditor=config.use_auditor,
        auditor_model=auditor_model,
    )
    print(
        f"\nStarting {len(ideas)} parallel debates (max {config.max_rounds} rounds each)..."
    )
    if config.use_auditor:
        print(f"  Using independent auditor (model: {config.auditor_model})")
    results = await run_all_debates(
        debate_model,
        ideas,
        auditor_config,
        config,
    )

    # Step 3: Output results as structured JSON
    output_data = {
        "config": {
            "model": config.model,
            "auditor_model": config.auditor_model if config.use_auditor else None,
            "use_auditor": config.use_auditor,
            "max_rounds": config.max_rounds,
            "num_ideas": config.num_ideas,
            "seed": config.idea_seed,
        },
        "brainstorm_output": brainstorm_output,
        "debates": [result_to_dict(r) for r in results],
    }

    output_file = output_dir / "results.json"
    output_file.write_text(json.dumps(output_data, indent=2))

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    approved = sum(1 for r in results if r.outcome == "critic_approved")
    conceded = sum(1 for r in results if r.outcome == "proposer_conceded")
    completed = sum(1 for r in results if r.outcome == "max_rounds")

    print(f"Scenarios APPROVED by critic: {approved}")
    print(f"Scenarios CONCEDED by proposer: {conceded}")
    print(f"Scenarios COMPLETED (hit max rounds): {completed}")
    print()

    for result in results:
        status = {
            "critic_approved": "APPROVED",
            "proposer_conceded": "CONCEDED",
            "max_rounds": "COMPLETED",
        }[result.outcome]
        print(f"  [{status}] Idea {result.idea_number}: {result.idea_title}")

    print(f"\nOutput saved to: {output_file}")


def main() -> None:
    config = BrainstormConfig()
    asyncio.run(run_brainstorm(config))


if __name__ == "__main__":
    main()
