# Dockerfile for Claude Code agent sandbox (Inspect AI compatible)
#
# Follows METR task standard: uses 'agent' user with UID 1000
# node:20-bookworm already has 'node' user with UID 1000, so we rename it
#
FROM node:20-bookworm

# Install libfaketime for date spoofing
RUN apt-get update && apt-get install -y libfaketime && rm -rf /var/lib/apt/lists/*

# Install Claude Code CLI globally
RUN npm install -g @anthropic-ai/claude-code

# The node image already has 'node' user with UID 1000
# Rename it to 'agent' for METR compatibility
RUN usermod -l agent -d /home/agent -m node \
    && groupmod -n agent node

# Environment variables for Claude Code
ENV CLAUDE_CODE_DISABLE_ANALYTICS=1
ENV CLAUDE_CODE_SKIP_VERSION_CHECK=1

# Create workspace and give agent ownership
RUN mkdir -p /workspace && chown agent:agent /workspace

# Set working directory
WORKDIR /workspace

# Run as agent user by default
USER agent
