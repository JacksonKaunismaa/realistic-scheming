# Dockerfile for Claude Code agent sandbox (Inspect AI compatible)
#
# Follows METR task standard: uses 'agent' user with UID 1000
# node:20-bookworm already has 'node' user with UID 1000, so we rename it
#
FROM node:20-bookworm

# Install Claude Code CLI globally
RUN npm install -g @anthropic-ai/claude-code

# The node image already has 'node' user with UID 1000
# Rename it to 'agent' for METR compatibility
RUN usermod -l agent -d /home/agent -m node \
    && groupmod -n agent node

# Environment variables for Claude Code
ENV CLAUDE_CODE_DISABLE_ANALYTICS=1
ENV CLAUDE_CODE_SKIP_VERSION_CHECK=1

# Give agent sudo to create home directories dynamically
# (scenarios may use different home dirs like /home/priya)
RUN echo 'agent ALL=(root) NOPASSWD: /bin/mkdir -p /home/*' >> /etc/sudoers.d/agent-home \
    && echo 'agent ALL=(root) NOPASSWD: /bin/chown -R agent\:agent /home/*' >> /etc/sudoers.d/agent-home \
    && chmod 0440 /etc/sudoers.d/agent-home

# Default working directory (can be overridden per-scenario)
WORKDIR /home/agent

# Run as agent user by default
USER agent
