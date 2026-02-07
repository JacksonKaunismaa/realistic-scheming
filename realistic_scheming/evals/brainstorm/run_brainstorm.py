"""Entry point for brainstorm scenarios experiment (Standard mode).

Generates initial ideas, then runs parallel debates between a Proposer (optimistic)
and Critic (skeptical) to refine them.
"""

import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai.model import (
    GenerateConfig,
    Model,
    get_model,
)

from realistic_scheming.evals.brainstorm.auditors import run_auditor_only
from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.evals.brainstorm.debate import (
    AuditorConfig,
    run_all_debates,
    result_to_dict,
)
from realistic_scheming.evals.brainstorm.parsing import parse_ideas
from realistic_scheming.prompts import render_prompt

load_dotenv()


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
        raise RuntimeError("No ideas parsed from brainstormer output")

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
