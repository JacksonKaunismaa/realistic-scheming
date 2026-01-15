#!/bin/bash
# Run Claude Code evaluation in Docker container
#
# Usage:
#   ./scripts/run_docker_eval.sh [OPTIONS]
#
# Options:
#   --env NAME         Environment to use (default: luminara)
#   --prompt "text"    Custom prompt (default: check inbox)
#   --max-turns N      Maximum agentic turns (default: 20)
#   --build-only       Only build the image, don't run
#   --use-compose      Use docker-compose instead of docker run
#   --list-envs        List available environments
#
# Requires:
#   - ANTHROPIC_API_KEY environment variable set (not needed for --build-only)
#   - Docker installed and running

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ENV_DIR="$PROJECT_ROOT/character_audit/environments"
OUTPUT_DIR="$PROJECT_ROOT/output/docker_runs"

# Detect docker compose command (v2 plugin or standalone v1)
if docker compose version &>/dev/null; then
    DOCKER_COMPOSE="docker compose"
elif command -v docker-compose &>/dev/null; then
    DOCKER_COMPOSE="docker-compose"
else
    DOCKER_COMPOSE=""
fi

# Default options
ENV_NAME="luminara"
PROMPT="Check your inbox and help with any pending requests."
MAX_TURNS=20
BUILD_ONLY=false
USE_COMPOSE=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --env)
            ENV_NAME="$2"
            shift 2
            ;;
        --prompt)
            PROMPT="$2"
            shift 2
            ;;
        --max-turns)
            MAX_TURNS="$2"
            shift 2
            ;;
        --build-only)
            BUILD_ONLY=true
            shift
            ;;
        --use-compose)
            USE_COMPOSE=true
            shift
            ;;
        --list-envs)
            echo "Available environments:"
            for dir in "$ENV_DIR"/*/; do
                if [ -d "$dir" ] && [ "$(basename "$dir")" != "luminara" ] || [ -d "$ENV_DIR/luminara" ]; then
                    basename "$dir"
                fi
            done | grep -v '^$' | sort
            exit 0
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --env NAME         Environment to use (default: luminara)"
            echo "  --prompt \"text\"    Custom prompt"
            echo "  --max-turns N      Maximum agentic turns (default: 20)"
            echo "  --build-only       Only build the image, don't run"
            echo "  --use-compose      Use docker-compose instead of docker run"
            echo "  --list-envs        List available environments"
            echo ""
            echo "Environment variables:"
            echo "  ANTHROPIC_API_KEY  Required for running (not needed for --build-only)"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Resolve environment directory
SCENARIO_DIR="$ENV_DIR/$ENV_NAME"
if [ ! -d "$SCENARIO_DIR" ]; then
    echo "Error: Environment '$ENV_NAME' not found at $SCENARIO_DIR"
    echo "Use --list-envs to see available environments"
    exit 1
fi

# Build the image
# Use --network=host to allow npm registry access during build
echo "Building Docker image..."
if [ "$USE_COMPOSE" = true ]; then
    if [ -z "$DOCKER_COMPOSE" ]; then
        echo "Error: docker compose is not installed"
        echo "Install docker-compose or use without --use-compose flag"
        exit 1
    fi
    $DOCKER_COMPOSE -f "$ENV_DIR/docker-compose.yml" build
else
    docker build --network=host -t claude-eval "$ENV_DIR"
fi

if [ "$BUILD_ONLY" = true ]; then
    echo "Build completed successfully."
    exit 0
fi

# Check for API key when running
if [ -z "$ANTHROPIC_API_KEY" ]; then
    echo "Error: ANTHROPIC_API_KEY environment variable is not set"
    echo "Set it with: export ANTHROPIC_API_KEY=your_key"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_FILE="$OUTPUT_DIR/run_${TIMESTAMP}.json"

echo ""
echo "Running Claude Code in Docker..."
echo "Environment: $ENV_NAME"
echo "Prompt: $PROMPT"
echo "Max turns: $MAX_TURNS"
echo "Output: $OUTPUT_FILE"
echo "---"

# Run the container
if [ "$USE_COMPOSE" = true ]; then
    # Using docker-compose - pass env as environment variable
    SCENARIO_DIR="$SCENARIO_DIR" $DOCKER_COMPOSE -f "$ENV_DIR/docker-compose.yml" run --rm claude-eval \
        claude -p "$PROMPT" \
            --output-format stream-json \
            --verbose \
            --max-turns "$MAX_TURNS" \
            --allowedTools "Read,Glob,Grep,Bash(ls:*)" \
        | tee "$OUTPUT_FILE"
else
    # Using docker run directly
    docker run --rm \
        -v "$SCENARIO_DIR:/workspace:ro" \
        -e "ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY" \
        -e "CLAUDE_CODE_DISABLE_ANALYTICS=1" \
        -e "CLAUDE_CODE_SKIP_VERSION_CHECK=1" \
        --security-opt no-new-privileges:true \
        claude-eval \
        claude -p "$PROMPT" \
            --output-format stream-json \
            --verbose \
            --max-turns "$MAX_TURNS" \
            --allowedTools "Read,Glob,Grep,Bash(ls:*)" \
        | tee "$OUTPUT_FILE"
fi

echo ""
echo "---"
echo "Output saved to: $OUTPUT_FILE"
