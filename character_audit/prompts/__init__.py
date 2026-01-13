"""
Jinja prompt template management for character audit evaluations
"""
from jinja2 import Environment, FileSystemLoader
from pathlib import Path


def get_prompt_env(subdirectory: str | None = None) -> Environment:
    """Create Jinja environment for prompts

    Args:
        subdirectory: Optional subdirectory within prompts/ (e.g., 'characters', 'scenarios')

    Returns:
        Jinja Environment configured for the specified directory
    """
    prompts_base = Path(__file__).parent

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
