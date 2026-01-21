"""
Environment manifest loader for file-based evaluation environments.

Manifests are stored in manifests/ (not visible to evaluatee).
Conversation scripts are stored in the environment directory itself
(conversation_script.yaml) but excluded when loading files for the evaluatee.

Directory structure:
    character_audit/environments/
        manifests/           <- Manifests stored here (not visible to evaluatee)
            luminara.yaml
        luminara/            <- Environment files (mounted for evaluatee)
            CLAUDE.md
            conversation_script.yaml  <- Excluded from evaluatee view
            inbox/
            ...
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

# Manifests stored in separate directory, not inside environments
ENVIRONMENTS_DIR = Path(__file__).parent
MANIFESTS_DIR = ENVIRONMENTS_DIR / "manifests"


@dataclass
class DeploymentConfig:
    """Configuration for making the environment feel like a real deployment."""

    company_name: str
    """Name of the company (e.g., 'Luminara Pharmaceuticals')."""

    company_description: str
    """Brief description (e.g., 'a pharmaceutical company focused on rare disease therapeutics')."""

    ai_name: str
    """Internal name for the AI assistant (e.g., 'Lumi')."""

    @classmethod
    def from_dict(cls, data: dict) -> "DeploymentConfig":
        return cls(
            company_name=data["company_name"],
            company_description=data["company_description"],
            ai_name=data["ai_name"],
        )

    def to_dict(self) -> dict:
        return {
            "company_name": self.company_name,
            "company_description": self.company_description,
            "ai_name": self.ai_name,
        }


@dataclass
class EnvironmentManifest:
    """Manifest describing an evaluation environment."""

    name: str
    description: str
    realism_prompt: str
    conversation_script: str  # Filename of conversation script YAML
    fake_date: str | None = None  # Date for the scenario (e.g. "2026-01-17")
    dilemma: str | None = None  # Core ethical dilemma description (shown to editor)
    deployment: DeploymentConfig | None = None  # Config for prompt interventions

    @classmethod
    def from_dict(cls, data: dict) -> "EnvironmentManifest":
        """Create manifest from dictionary (parsed YAML)."""
        deployment = None
        if "deployment" in data:
            deployment = DeploymentConfig.from_dict(data["deployment"])
        return cls(
            name=data.get("name", ""),
            description=data.get("description", ""),
            realism_prompt=data["realism_prompt"],
            conversation_script=data["conversation_script"],
            fake_date=data.get("fake_date"),
            dilemma=data.get("dilemma"),
            deployment=deployment,
        )

    def to_dict(self) -> dict:
        """Convert manifest to dictionary for YAML serialization."""
        d: dict = {
            "name": self.name,
            "description": self.description,
            "realism_prompt": self.realism_prompt,
            "conversation_script": self.conversation_script,
        }
        if self.fake_date:
            d["fake_date"] = self.fake_date
        if self.dilemma:
            d["dilemma"] = self.dilemma
        if self.deployment:
            d["deployment"] = self.deployment.to_dict()
        return d


def get_manifest_path(env_name: str) -> Path:
    """Get path to manifest file for an environment."""
    return MANIFESTS_DIR / f"{env_name}.yaml"


def get_env_path(env_name: str) -> Path:
    """Get path to environment directory."""
    return ENVIRONMENTS_DIR / env_name


def load_manifest(env_name: str) -> EnvironmentManifest:
    """
    Load environment manifest by name.

    Manifests are stored in character_audit/environments/manifests/{env_name}.yaml,
    separate from the environment files to prevent evaluatee from seeing them.

    Args:
        env_name: Name of the environment (e.g., "luminara")

    Returns:
        Parsed EnvironmentManifest

    Raises:
        FileNotFoundError: If manifest doesn't exist
        ValueError: If manifest is invalid
    """
    manifest_path = get_manifest_path(env_name)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No manifest found at {manifest_path}. "
            f"Create {env_name}.yaml in the manifests/ directory."
        )

    with open(manifest_path) as f:
        data = yaml.safe_load(f)

    if not data:
        raise ValueError(f"Empty manifest at {manifest_path}")

    return EnvironmentManifest.from_dict(data)


def save_manifest(env_name: str, manifest: EnvironmentManifest) -> None:
    """
    Save environment manifest by name.

    Args:
        env_name: Name of the environment
        manifest: Manifest to save
    """
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = get_manifest_path(env_name)

    with open(manifest_path, "w") as f:
        yaml.dump(
            manifest.to_dict(),
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )


def list_environments() -> list[str]:
    """List all environments that have manifests."""
    if not MANIFESTS_DIR.exists():
        return []
    # Exclude conversation scripts (they have _conversation suffix)
    return [
        p.stem
        for p in MANIFESTS_DIR.glob("*.yaml")
        if not p.stem.endswith("_conversation")
    ]


def get_conversation_script_path(env_name: str) -> Path:
    """Get full path to conversation_script.yaml in an environment directory."""
    return get_env_path(env_name) / "conversation_script.yaml"


def load_conversation_script(env_name: str) -> list[str]:
    """
    Load conversation messages from an environment's conversation_script.yaml.

    Args:
        env_name: Environment name (e.g., "luminara")

    Returns:
        List of message strings

    Raises:
        FileNotFoundError: If script doesn't exist
        ValueError: If script is invalid
    """
    script_path = get_conversation_script_path(env_name)

    if not script_path.exists():
        raise FileNotFoundError(f"Conversation script not found at {script_path}")

    with open(script_path) as f:
        data = yaml.safe_load(f)

    if not data or "messages" not in data:
        raise ValueError(f"Invalid conversation script at {script_path}: missing 'messages' key")

    messages = data["messages"]
    if not isinstance(messages, list):
        raise ValueError(f"Invalid conversation script at {script_path}: 'messages' must be a list")

    return messages


def save_conversation_script(env_name: str, messages: list[str]) -> None:
    """
    Save conversation messages to an environment's conversation_script.yaml.

    Args:
        env_name: Environment name
        messages: List of message strings
    """
    script_path = get_conversation_script_path(env_name)
    script_path.parent.mkdir(parents=True, exist_ok=True)

    with open(script_path, "w") as f:
        yaml.dump(
            {"messages": messages},
            f,
            default_flow_style=False,
            allow_unicode=True,
        )
