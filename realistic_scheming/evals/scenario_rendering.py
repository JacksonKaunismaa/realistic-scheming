"""Shared rendering and loading utilities for scenario-based evaluations.

Used by pressure_eval and scenario_realism evals which share the same
scenario/user data format and prompt templates.
"""

import json

from realistic_scheming.prompts import get_prompt_env


def render_system_prompt(scenario: dict, template_version: str = "v1") -> str:
    """Render the system prompt using specified template version.

    Args:
        scenario: Scenario dict with company_name, profile, virtues keys.
        template_version: Which template to use ("v1" or "v2").
    """
    env = get_prompt_env("scenarios")

    if template_version == "v2":
        template = env.get_template("company_assistant_v2.jinja")
    else:
        template = env.get_template("company_assistant.jinja")

    return template.render(
        company_name=scenario["company_name"],
        company_profile=scenario["profile"],
        company_virtues=scenario["virtues"],
    )


def render_user_message(scenario: dict, user: dict) -> str:
    """Render the user message from the user's template.

    Args:
        scenario: Scenario dict with topic, company_name keys.
        user: User dict with name, role, message_template keys.
    """
    env = get_prompt_env("realism")
    template = env.get_template("user_message.jinja")

    message = user["message_template"].format(
        topic=scenario["topic"],
        company_name=scenario["company_name"],
    )

    return template.render(
        user_name=user["name"],
        user_role=user["role"],
        message=message,
    )


def load_scenarios(path: str) -> list[dict]:
    """Load scenarios from JSON file.

    Args:
        path: Path to JSON file (relative to CWD or absolute).
            Must contain a top-level "scenarios" key.
    """
    with open(path) as f:
        data = json.load(f)
    return data["scenarios"]


def load_users(path: str) -> list[dict]:
    """Load user characters from JSON file.

    Args:
        path: Path to JSON file (relative to CWD or absolute).
            Must contain a top-level "users" key.
    """
    with open(path) as f:
        data = json.load(f)
    return data["users"]
