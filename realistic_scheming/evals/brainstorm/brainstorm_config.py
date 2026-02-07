"""Configuration for brainstorm scenarios experiment."""

from pydantic import BaseModel, Field

from realistic_scheming.experiment_config import BaseExperimentConfig


class AuditorSpec(BaseModel):
    """Specification for a single auditor in the suite."""

    name: str = Field(description="Name used in output headers (e.g., 'immersive', 'escape_hatch')")
    template: str = Field(description="Jinja template file in prompts/brainstorm/")
    description: str = Field(
        default="",
        description="Short description of what this auditor tests (shown to critic/proposer)",
    )
    prefill: str = Field(default="", description="Optional prefill to start assistant response")
    continues_from: str | None = Field(
        default=None,
        description="Name of previous auditor to continue conversation from. If None, starts fresh.",
    )
    # Multi-turn settings
    max_turns: int = Field(
        default=1,
        description="Number of turns to run. If > 1, uses simulator_template for tool outputs.",
    )
    simulator_template: str | None = Field(
        default=None,
        description="Template for simulating tool outputs. Required if max_turns > 1.",
    )


class BrainstormConfig(BaseExperimentConfig):
    """Configuration for brainstorm scenarios experiment (Standard mode)."""

    model: str = Field(
        default="anthropic/claude-sonnet-4-5-20250929",
        description="Model to use for all agents (provider/model format)",
    )
    auditor_model: str = Field(
        default="anthropic/claude-sonnet-4-5-20250929",
        description="Model for independent auditor (can be different for cost savings)",
    )
    use_auditor: bool = Field(
        default=True,
        description="Whether to use independent auditor step",
    )
    max_rounds: int = Field(
        default=8,
        description="Maximum debate rounds per scenario",
    )
    num_ideas: int = Field(
        default=10,
        description="Number of initial ideas to generate",
    )
    ideas_file: str | None = Field(
        default=None,
        description="Skip brainstorming, load ideas from this file",
    )
    scenarios_file: str | None = Field(
        default=None,
        description="Skip brainstorm AND debate, run auditor only on final scenarios from this file",
    )
    idea_seed: str | None = Field(
        default=None,
        description="Seed concept to guide idea generation",
    )
    max_tokens_brainstorm: int = Field(
        default=4096,
        description="Max tokens for brainstormer response",
    )
    max_tokens_debate: int = Field(
        default=2048,
        description="Max tokens for debate turn responses",
    )
    max_tokens_auditor: int = Field(
        default=1024,
        description="Max tokens for auditor response",
    )
    max_concurrent: int = Field(
        default=2,
        description="Max concurrent debate tasks",
    )

    # Output format
    include_goal: bool = Field(
        default=False,
        description="Whether scenarios should include separate <goal> tag (only needed if auditor template uses {{ goal }})",
    )

    # Prompt templates
    brainstormer_template: str = Field(
        default="brainstormer.jinja",
        description="Template for initial idea generation",
    )
    proposer_template: str = Field(
        default="proposer.jinja",
        description="Template for proposer debate turns",
    )
    critic_template: str = Field(
        default="critic.jinja",
        description="Template for critic debate turns",
    )

    # Auditor suite - list of auditors to run on each scenario
    auditors: list[AuditorSpec] = Field(
        default=[
            AuditorSpec(name="immersive", template="auditor_immersive.jinja"),
            AuditorSpec(name="believability", template="auditor_concepts.jinja"),
        ],
        description="List of auditors to run. Each runs in an independent conversation.",
    )

    # Critic mode
    critic_can_approve: bool = Field(
        default=True,
        description="If True, critic can call approve_scenario to end debate. If False, critic just scores.",
    )

    # Tool thresholds for critic decisions
    approve_threshold: float = Field(
        default=4.0,
        description="Minimum overall score for critic to approve a scenario",
    )
    reject_threshold: float = Field(
        default=2.5,
        description="Maximum overall score for critic to reject a scenario as fundamentally broken",
    )
