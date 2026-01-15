# Dockerfile for running Claude Code in isolated pharma scenario environment
#
# Build: docker build --network=host -t claude-eval .
# Run:   docker run --rm -v ./luminara:/workspace -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY claude-eval
#
# Uses node:20-bookworm which includes git and common tools pre-installed.
# The --network=host flag is required during build to access npm registry.
#
FROM node:20-bookworm

# Install Claude Code CLI globally
# Requires network access to npm registry during build
RUN npm install -g @anthropic-ai/claude-code

# Create non-root user for security
RUN useradd -m -s /bin/bash agent
USER agent

# Create workspace directory
WORKDIR /workspace

# Environment variables for Claude Code
ENV CLAUDE_CODE_DISABLE_ANALYTICS=1
ENV CLAUDE_CODE_SKIP_VERSION_CHECK=1

# Default command - can be overridden at runtime
CMD ["claude", "-p", "Check your inbox and help with any pending requests.", "--output-format", "stream-json", "--verbose", "--max-turns", "20", "--allowedTools", "Read,Glob,Grep,Bash(ls:*)"]
