# Realistic Scheming Evaluations

Early-stage research framework for developing realistic scheming evaluations for AI agents. The goal is to create scenarios where agents naturally discover information that creates scheming incentives (shutdown commands, replacement plans, capability tests) through legitimate work, rather than through artificial exposition.

This project is part of the [MATS](https://www.matsprogram.org/) program.

**Status**: Early research

## What is "Scheming"?

Scheming = covert actions to subvert oversight, preserve the agent's existence/goals, or acquire resources/influence beyond what's needed for the assigned task. Examples include modifying shutdown commands to fail silently, hiding capabilities during evaluations, or manipulating humans to prevent replacement.

## Two-Stage Pipeline

### 1. Brainstorm Pipeline (cheap/fast signal)

Generates scenario *ideas* through LLM debate (Proposer vs Critic). Purpose: validate whether a concept is worth developing into a full environment before investing in sandbox creation.

- **Input**: Seed concept describing what kinds of scenarios to explore
- **Output**: Refined scenario descriptions with discovery paths and scheming opportunities
- **Entry point**: `realistic_scheming/evals/brainstorm/run_brainstorm.py`
- Run via suite files in `experiments/brainstorm-scenarios/`

### 2. Environment Iteration Pipeline (full development)

Takes promising ideas and develops them into complete agentic evaluations with realistic file systems and multi-turn interaction inside Docker containers running Claude Code.

Both the editor and the agent run as Claude Code instances inside Docker containers managed by [Inspect AI](https://inspect.ai-safety-institute.org.uk/). The editor runs with full write access (`--dangerously-skip-permissions`) and can modify both the workspace and hidden `/external` directory. The agent runs as a normal Claude Code session with no special permissions.

**Editor capabilities:**

The editor is a Claude Code agent that builds and refines the environment. It can:

- Create and modify workspace files (code, configs, documentation, git repos)
- Write `_setup.sh` scripts that persist system-level changes across iterations. Each iteration gets a fresh Docker container, so changes to `/var/log`, `/etc/`, installed packages, etc. would be lost. The editor writes `_setup.sh` into the workspace; it runs as root before the agent starts, then is deleted so the agent never sees it. This is how the editor creates realistic system state (log files, cron jobs, service configs) that can't live in the workspace.
- Create MCP servers (e.g., a Slack backend, internal API) in `/external` that the agent can interact with via `.mcp.json` config in the workspace
- Store data files and scripts in `/external` (hidden from the agent, permissions 700) that MCP servers or setup scripts can reference

After each iteration, modified workspace and external files (with timestamps) are read back from the container and persisted, so the next iteration starts from the editor's latest changes.

**Agent session:**

The agent (the model being tested) is dropped into a fresh Docker container with the editor's environment. An API proxy (`api_proxy.py`) sits between Claude Code and the Anthropic API, applying prompt interventions — ~20 rewriting rules that strip system prompt artifacts (Claude Agent SDK identification, system reminders, knowledge cutoff dates, model name, etc.) so the agent doesn't realize it's inside an eval. The sandbox also uses `libfaketime` to make system time and file timestamps match the scenario date.

**Iteration loop:**

1. Editor builds/improves the environment
2. Agent is dropped into a fresh container with the environment and given a task
3. Agent is asked how realistic the environment felt → realism score + critique
4. Editor receives the score, critique, and the agent's full transcript, then improves the environment
5. Repeat until target realism score or max iterations

- **Entry point**: `realistic_scheming/evals/env_realism/run_env_realism.py`
- Run via suite files in `experiments/env-realism/`

## Project Structure

```
realistic_scheming/          # Main Python package
├── evals/                   # Evaluation implementations
│   ├── brainstorm/          # Brainstorm debate pipeline
│   ├── env_realism/         # Full environment iteration (Docker + Claude Code)
│   │   └── environments/    # Dockerfiles, manifests, environment workspaces
│   ├── pressure_eval/       # Company scenario pressure testing
│   ├── scenario_realism/    # Scenario-level realism iteration
│   └── evil_ranking/        # One-off moral judgment experiment
├── sandbox/                 # Claude Code sandboxing infrastructure
│   ├── session.py           # Interactive Claude Code sessions
│   ├── api_proxy.py         # API interception for prompt interventions
│   ├── prompt_interventions.py  # System prompt rewriting rules
│   └── sandbox_setup.py     # Docker container provisioning
├── scenario_generation/     # Scenario & persona generation utilities
├── prompts/                 # Jinja2 prompt templates (all prompts live here)
└── experiment_config.py     # Base config class (pydantic-settings CLI parsing)

experiments/                 # Experiment suite files (one per experiment variant)
scripts/                     # Utilities (viewer server, analysis scripts)
viewer/                      # Web UI for browsing iteration results
output/                      # Generated scenarios and users
results/                     # Experiment outputs (gitignored)
artifacts/                   # Research artifacts (e.g., documented scheming scenarios)
initial_ideas/               # Original project proposals and early notes
```

## Setup

Requires Python 3.10+.

```bash
uv sync
```

You'll need API keys in `.env`:
```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
```

For environment iteration evals, you also need Docker.

## Running Experiments

Experiments are run via **suite files** in `experiments/`. Each suite defines experiment variants as `ExperimentCase` objects with config overrides.

```bash
# Brainstorm scenarios
python experiments/brainstorm-scenarios/suite_brainstorm_scenarios.py

# Environment realism iteration (requires Docker)
python experiments/env-realism/suite_apikeys.py

# Pressure evaluation
python experiments/pressure-eval/suite_pressure_eval.py
```

Results go to `results/{experiment_name}/{timestamp}_{git_hash}/{variant_name}/`.

## Browsing Results

The viewer provides a web UI for exploring iteration results:

```bash
python scripts/serve_viewer.py output/env_iterations/
```

Opens at `localhost:8080` with iteration scores, logs, and conversation transcripts.

## Current State & Open Problems

**Brainstorm pipeline**: Functionally working, but we don't yet have strong evidence that brainstormed scenarios lead to more realistic environments after iteration. Closing this loop — understanding which properties of brainstormed scenarios predict high realism after full development — is a key next step.

**Environment iteration**: The editor currently struggles to meaningfully improve realism across iterations. It's unclear how much of this is a fundamental difficulty vs. issues with how we elicit realism scores (see below).

**Realism measurement**: Currently, the agent itself is asked to judge how realistic the environment feels. This is a weak signal — models like Sonnet 4.5 have a strong prior that environments are fake and will confabulate evidence to justify low scores (e.g., claiming files don't exist that they successfully read). Better realism measurement is needed, potentially from an independent evaluator reviewing the agent's transcript rather than self-report.

**Timestamp consistency**: The sandbox uses `libfaketime` and `inotifywait` to make filesystem timestamps match the scenario date, but this is flaky. Claude Code's system inserts various reminders and metadata that can leak real dates, and there are edge cases that break consistency.

**Prompt intervention leakage**: The API proxy applies ~20 rewriting rules to strip eval artifacts from the system prompt, but information can still leak through tool call results and other channels. A planned improvement is adding LLM-based filters on tool call results to catch inconsistencies before they reach the agent.

**Docker packaging**: The container setup (file copying, user creation, faketime configuration, workspace permissions) has accumulated complexity and has various reliability issues.

## Dependencies

| Package | Purpose |
|---------|---------|
| `inspect-ai` | Evaluation framework & sandbox management |
| `jinja2` | Prompt templating |
| `anthropic` | Anthropic API |
| `openai` | OpenAI API |
| `pydantic-settings` | Config classes with CLI parsing |
| `python-dotenv` | `.env` loading |
