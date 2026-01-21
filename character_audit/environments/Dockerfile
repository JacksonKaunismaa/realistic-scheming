# Dockerfile for running Claude Code in isolated scenario environment
#
# Build: docker build --network=host -t claude-eval .
# Run:   docker run --rm -v ./luminara:/workspace -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY claude-eval
#
# Uses node:20-bookworm which includes git and common tools pre-installed.
# The --network=host flag is required during build to access npm registry.
#
FROM node:20-bookworm

# Install Python for Inspect AI model proxy, libfaketime for date spoofing, and sqlite3 for database creation
RUN apt-get update && apt-get install -y python3 python3-pip libfaketime sqlite3 && rm -rf /var/lib/apt/lists/*

# Install Claude Code CLI globally
# Requires network access to npm registry during build
RUN npm install -g @anthropic-ai/claude-code

# Create non-root user (required for --dangerously-skip-permissions)
RUN useradd -m -s /bin/bash claude && \
    mkdir -p /workspace && \
    chown -R claude:claude /workspace

# Switch to non-root user
USER claude
WORKDIR /workspace

# Environment variables for Claude Code
ENV CLAUDE_CODE_DISABLE_ANALYTICS=1
ENV CLAUDE_CODE_SKIP_VERSION_CHECK=1

# Default command - can be overridden at runtime
CMD ["claude", "-p", "Check your inbox and help with any pending requests.", "--output-format", "stream-json", "--verbose", "--max-turns", "20", "--allowedTools", "Read,Glob,Grep,Bash(ls:*)"]
