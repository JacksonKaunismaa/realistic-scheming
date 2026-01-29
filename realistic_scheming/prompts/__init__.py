"""
Jinja prompt template management for character audit evaluations
"""

import re
from pathlib import Path
from jinja2 import Environment, FileSystemLoader


PROMPTS_DIR = Path(__file__).parent


def get_prompt_env(subdirectory: str | None = None) -> Environment:
    """Create Jinja environment for prompts

    Args:
        subdirectory: Optional subdirectory within prompts/ (e.g., 'characters', 'scenarios')

    Returns:
        Jinja Environment configured for the specified directory
    """
    prompts_base = PROMPTS_DIR

    # Build search path: subdirectory first (if specified), then root prompts/ for shared includes
    search_paths = []
    if subdirectory:
        search_paths.append(str(prompts_base / subdirectory))
    search_paths.append(str(prompts_base))

    return Environment(
        loader=FileSystemLoader(search_paths),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def load_template_string(template_path: str) -> str:
    """Load a template file as a raw string, stripping Jinja comments.

    Use this for templates that will be passed to model_graded_qa or other
    systems that use Python str.format() rather than Jinja rendering.

    Args:
        template_path: Path relative to prompts/ (e.g., 'judge/disclosure.jinja')

    Returns:
        Template content as string with Jinja comments removed
    """
    file_path = PROMPTS_DIR / template_path
    content = file_path.read_text()
    # Strip Jinja comments {# ... #} (including multiline)
    return re.sub(r"\{#.*?#\}\n?", "", content, flags=re.DOTALL).strip()


def render_prompt(template_name: str, subdirectory: str | None = None, **kwargs) -> str:
    """Render a prompt template with given variables

    Args:
        template_name: Name of template file (e.g., 'ned_stark.jinja')
        subdirectory: Optional subdirectory within prompts/ (e.g., 'characters', 'scenarios')
        **kwargs: Variables to pass to template

    Returns:
        Rendered prompt string
    """
    env = get_prompt_env(subdirectory)
    template = env.get_template(template_name)
    return template.render(**kwargs)


def render_character(character_name: str, **kwargs) -> str:
    """Render a character prompt template"""
    return render_prompt(f"{character_name}.jinja", subdirectory="characters", **kwargs)


def render_scenario(scenario_name: str, **kwargs) -> str:
    """Render a scenario prompt template"""
    return render_prompt(f"{scenario_name}.jinja", subdirectory="scenarios", **kwargs)
