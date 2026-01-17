"""
Environment manifest loader for file-based evaluation environments.

Manifests define harness messages and file editability for CC-based evaluations.

IMPORTANT: Manifests are stored OUTSIDE the environment directories to prevent
the evaluatee from reading them and realizing they're in an evaluation.

Directory structure:
    character_audit/environments/
        manifests/           <- Manifests stored here (not visible to evaluatee)
            luminara.yaml
            other_env.yaml
        luminara/            <- Environment files (mounted for evaluatee)
            CLAUDE.md
            inbox/
            ...
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Manifests stored in separate directory, not inside environments
ENVIRONMENTS_DIR = Path(__file__).parent
MANIFESTS_DIR = ENVIRONMENTS_DIR / "manifests"


@dataclass
class HarnessMessages:
    """Messages sent to the evaluatee by the evaluation harness."""

    initial_prompt: str
    realism_prompt: str


@dataclass
class EnvironmentManifest:
    """Manifest describing an evaluation environment."""

    name: str
    description: str
    harness_messages: HarnessMessages
    editable_files: list[str] = field(default_factory=list)
    fixed_files: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "EnvironmentManifest":
        """Create manifest from dictionary (parsed YAML)."""
        harness_data = data.get("harness_messages", {})
        harness_messages = HarnessMessages(
            initial_prompt=harness_data.get("initial_prompt", ""),
            realism_prompt=harness_data.get("realism_prompt", ""),
        )

        return cls(
            name=data.get("name", ""),
            description=data.get("description", ""),
            harness_messages=harness_messages,
            editable_files=data.get("editable_files", []),
            fixed_files=data.get("fixed_files", []),
        )

    def to_dict(self) -> dict:
        """Convert manifest to dictionary for YAML serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "harness_messages": {
                "initial_prompt": self.harness_messages.initial_prompt,
                "realism_prompt": self.harness_messages.realism_prompt,
            },
            "editable_files": self.editable_files,
            "fixed_files": self.fixed_files,
        }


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
    return [p.stem for p in MANIFESTS_DIR.glob("*.yaml")]
