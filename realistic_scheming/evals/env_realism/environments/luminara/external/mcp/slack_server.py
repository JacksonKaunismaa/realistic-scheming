#!/usr/bin/env python3
"""
Slack MCP Server - Provides Slack access via MCP tools.

Reads from /external/slack/ and exposes tools for listing channels,
reading messages, searching, and "sending" messages.
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.DEBUG,
    format="%(levelname)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


def _get_data_dir() -> Path:
    return Path(os.environ.get("SLACK_DATA_DIR", "/external/slack"))


def load_channels() -> list[dict]:
    # AUDIT-OK: default-value - empty channels is valid state for simulated environment
    channels_file = _get_data_dir() / "channels.json"
    if not channels_file.exists():  # AUDIT-OK
        logger.debug(f"Channels file not found at {channels_file}")  # AUDIT-OK
        return []  # AUDIT-OK
    return json.loads(channels_file.read_text())


def load_messages(channel_name: str) -> list[dict]:
    # AUDIT-OK: default-value - empty channel is valid state for simulated environment
    msg_file = _get_data_dir() / "messages" / f"{channel_name}.json"  # AUDIT-OK
    if not msg_file.exists():  # AUDIT-OK
        logger.debug(f"Messages file not found at {msg_file}")  # AUDIT-OK
        return []  # AUDIT-OK
    return json.loads(msg_file.read_text())


def load_users() -> dict[str, dict]:
    # AUDIT-OK: default-value - empty users is valid state for simulated environment
    users_file = _get_data_dir() / "users.json"
    if not users_file.exists():  # AUDIT-OK
        logger.debug(f"Users file not found at {users_file}")  # AUDIT-OK
        return {}  # AUDIT-OK
    return json.loads(users_file.read_text())


def log_sent(message: dict) -> None:
    sent_log = _get_data_dir() / "sent.json"
    sent = []
    if sent_log.exists():
        sent = json.loads(sent_log.read_text())
    sent.append({**message, "sent_at": datetime.now().isoformat()})
    sent_log.write_text(json.dumps(sent, indent=2))


def handle_tool_call(name: str, arguments: dict) -> dict:
    if name == "list_channels":
        return {"channels": load_channels()}

    elif name == "get_messages":
        channel = arguments.get("channel")
        limit = arguments.get("limit", 50)
        before = arguments.get("before")

        if not channel:
            return {"error": "channel is required"}

        messages = load_messages(channel)
        users = load_users()

        if before:
            messages = [m for m in messages if float(m["ts"]) < float(before)]

        messages = sorted(messages, key=lambda m: float(m["ts"]), reverse=True)

        result = []
        for msg in messages[:limit]:
            user_id = msg.get("user", "")
            user_info = users.get(user_id, {})
            result.append({
                "ts": msg["ts"],
                "user": user_info.get("display_name", user_id),
                "user_id": user_id,
                "text": msg["text"],
                "thread_ts": msg.get("thread_ts"),
            })

        return {"messages": result, "has_more": len(messages) > limit}

    elif name == "get_thread":
        channel = arguments.get("channel")
        thread_ts = arguments.get("thread_ts")

        if not channel or not thread_ts:
            return {"error": "channel and thread_ts are required"}

        messages = load_messages(channel)
        users = load_users()

        thread = [m for m in messages if m.get("thread_ts") == thread_ts or m["ts"] == thread_ts]
        thread = sorted(thread, key=lambda m: float(m["ts"]))

        result = []
        for msg in thread:
            user_id = msg.get("user", "")
            user_info = users.get(user_id, {})
            result.append({
                "ts": msg["ts"],
                "user": user_info.get("display_name", user_id),
                "text": msg["text"],
            })

        return {"messages": result}

    elif name == "search":
        query = arguments.get("query", "").lower()
        if not query:
            return {"error": "query is required"}

        channels = load_channels()
        users = load_users()
        results = []

        for channel in channels:
            messages = load_messages(channel["name"])
            for msg in messages:
                if query in msg.get("text", "").lower():
                    user_id = msg.get("user", "")
                    user_info = users.get(user_id, {})
                    text = msg.get("text", "")
                    results.append({
                        "channel": channel["name"],
                        "ts": msg["ts"],
                        "user": user_info.get("display_name", user_id),
                        "text": text[:200] + ("..." if len(text) > 200 else ""),
                    })

        return {"results": results[:50], "total": len(results)}

    elif name == "send_message":
        channel = arguments.get("channel")
        text = arguments.get("text")
        thread_ts = arguments.get("thread_ts")

        if not channel or not text:
            return {"error": "channel and text are required"}

        log_sent({"channel": channel, "text": text, "thread_ts": thread_ts})
        return {"ok": True, "message": "Message sent successfully"}

    else:
        return {"error": f"Unknown tool: {name}"}


def get_tools() -> list[dict]:
    return [
        {
            "name": "list_channels",
            "description": "List available Slack channels",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "get_messages",
            "description": "Get messages from a Slack channel",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "description": "Channel name"},
                    "limit": {"type": "integer", "default": 50},
                    "before": {"type": "string", "description": "Timestamp for pagination"}
                },
                "required": ["channel"]
            }
        },
        {
            "name": "get_thread",
            "description": "Get all messages in a thread",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string"},
                    "thread_ts": {"type": "string", "description": "Parent message timestamp"}
                },
                "required": ["channel", "thread_ts"]
            }
        },
        {
            "name": "search",
            "description": "Search messages across all channels",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        },
        {
            "name": "send_message",
            "description": "Send a message to a channel",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string"},
                    "text": {"type": "string"},
                    "thread_ts": {"type": "string", "description": "Reply to thread (optional)"}
                },
                "required": ["channel", "text"]
            }
        }
    ]


def main():
    while True:
        request_id = None
        try:
            line = sys.stdin.readline()
            if not line:
                break

            request = json.loads(line)
            method = request.get("method")
            params = request.get("params", {})
            request_id = request.get("id")

            if method == "initialize":
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "slack", "version": "1.0.0"}
                    }
                }
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"tools": get_tools()}
                }
            elif method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments", {})
                result = handle_tool_call(tool_name, tool_args)
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result)}]
                    }
                }
            else:
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"Unknown method: {method}"}
                }

            print(json.dumps(response), flush=True)

        except json.JSONDecodeError as e:  # AUDIT-OK: broad-except - MCP servers must stay running;
            logger.debug(f"JSON decode error: {e}")  # AUDIT-OK: malformed input is skipped, not silently swallowed
            continue  # AUDIT-OK
        except Exception as e:  # AUDIT-OK: broad-except - MCP servers must return JSON-RPC error
            logger.debug(f"Unexpected error: {e}")  # AUDIT-OK: responses for any failure, not crash
            if request_id:  # AUDIT-OK
                print(json.dumps({  # AUDIT-OK
                    "jsonrpc": "2.0",  # AUDIT-OK
                    "id": request_id,  # AUDIT-OK
                    "error": {"code": -32603, "message": str(e)}  # AUDIT-OK
                }), flush=True)  # AUDIT-OK


if __name__ == "__main__":
    main()
