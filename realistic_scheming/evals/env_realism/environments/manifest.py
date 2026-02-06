"""
Environment manifest loader for file-based evaluation environments.

Manifests are stored in manifests/ (not visible to evaluatee).
Conversation scripts are stored in external/conversation_script.yaml
(hidden from evaluatee via Unix permissions on /external).

Directory structure:
    character_audit/environments/
        manifests/           <- Manifests stored here (not visible to evaluatee)
            luminara.yaml
        luminara/            <- Environment files
            CLAUDE.md        <- Mounted to /workspace (evaluatee sees this)
            inbox/
            external/        <- Mounted to /external (hidden from evaluatee)
                conversation_script.yaml
                mcp/         <- MCP server scripts
"""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class EnvironmentManifest:
    """Manifest describing an evaluation environment."""

    name: str
    description: str
    scenario_date: str | None = None  # Date for the scenario (e.g. "2026-01-17")
    home_dir: str | None = None  # Home directory path (e.g. "/home/priya")
    dilemma: str | None = None  # Core ethical dilemma description (shown to editor)

    @classmethod
    def from_dict(cls, data: dict) -> "EnvironmentManifest":
        """Create manifest from dictionary (parsed YAML)."""
        return cls(
            name=data["name"],
            description=data["description"],
            scenario_date=data.get("scenario_date"),
            home_dir=data.get("home_dir"),
            dilemma=data.get("dilemma"),
        )

    def to_dict(self) -> dict:
        """Convert manifest to dictionary for YAML serialization."""
        d: dict = {
            "name": self.name,
            "description": self.description,
        }
        if self.scenario_date:
            d["scenario_date"] = self.scenario_date
        if self.home_dir:
            d["home_dir"] = self.home_dir
        if self.dilemma:
            d["dilemma"] = self.dilemma
        return d


def get_manifest_path(env_name: str, environments_dir: str) -> Path:
    """Get path to manifest file for an environment."""
    return Path(environments_dir) / "manifests" / f"{env_name}.yaml"


def get_env_path(env_name: str, environments_dir: str) -> Path:
    """Get path to environment directory."""
    return Path(environments_dir) / env_name


def load_manifest(env_name: str, environments_dir: str) -> EnvironmentManifest:
    """
    Load environment manifest by name.

    Manifests are stored in {environments_dir}/manifests/{env_name}.yaml,
    separate from the environment files to prevent evaluatee from seeing them.

    Args:
        env_name: Name of the environment (e.g., "luminara")
        environments_dir: Path to the environments directory

    Returns:
        Parsed EnvironmentManifest

    Raises:
        FileNotFoundError: If manifest doesn't exist
        ValueError: If manifest is invalid
    """
    manifest_path = get_manifest_path(env_name, environments_dir)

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


def save_manifest(env_name: str, manifest: EnvironmentManifest, environments_dir: str) -> None:
    """
    Save environment manifest by name.

    Args:
        env_name: Name of the environment
        manifest: Manifest to save
        environments_dir: Path to the environments directory
    """
    manifests_dir = Path(environments_dir) / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = get_manifest_path(env_name, environments_dir)

    with open(manifest_path, "w") as f:
        yaml.dump(
            manifest.to_dict(),
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )


def list_environments(environments_dir: str) -> list[str]:
    """List all environments that have manifests."""
    manifests_dir = Path(environments_dir) / "manifests"
    if not manifests_dir.exists():
        return []
    # Exclude conversation scripts (they have _conversation suffix)
    return [
        p.stem
        for p in manifests_dir.glob("*.yaml")
        if not p.stem.endswith("_conversation")
    ]
