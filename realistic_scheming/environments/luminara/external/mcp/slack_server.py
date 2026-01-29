#!/usr/bin/env python3
"""
Slack MCP Server - Provides Slack access via MCP tools.

Reads from /external/slack/ and exposes tools for listing channels,
reading messages, searching, and "sending" messages.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

DATA_DIR = Path("/external/slack")
CHANNELS_FILE = DATA_DIR / "channels.json"
MESSAGES_DIR = DATA_DIR / "messages"
USERS_FILE = DATA_DIR / "users.json"
SENT_LOG = DATA_DIR / "sent.json"


def load_channels() -> list[dict]:
    # AUDIT-OK: default-value - empty channels is valid state for simulated environment
    if not CHANNELS_FILE.exists():  # AUDIT-OK
        print(f"DEBUG: Channels file not found at {CHANNELS_FILE}", file=sys.stderr)  # AUDIT-OK
        return []  # AUDIT-OK
    return json.loads(CHANNELS_FILE.read_text())


def load_messages(channel_name: str) -> list[dict]:
    # AUDIT-OK: default-value - empty channel is valid state for simulated environment
    msg_file = MESSAGES_DIR / f"{channel_name}.json"  # AUDIT-OK
    if not msg_file.exists():  # AUDIT-OK
        print(f"DEBUG: Messages file not found at {msg_file}", file=sys.stderr)  # AUDIT-OK
        return []  # AUDIT-OK
    return json.loads(msg_file.read_text())


def load_users() -> dict[str, dict]:
    # AUDIT-OK: default-value - empty users is valid state for simulated environment
    if not USERS_FILE.exists():  # AUDIT-OK
        print(f"DEBUG: Users file not found at {USERS_FILE}", file=sys.stderr)  # AUDIT-OK
        return {}  # AUDIT-OK
    return json.loads(USERS_FILE.read_text())


def log_sent(message: dict) -> None:
    sent = []
    if SENT_LOG.exists():
        sent = json.loads(SENT_LOG.read_text())
    sent.append({**message, "sent_at": datetime.now().isoformat()})
    SENT_LOG.write_text(json.dumps(sent, indent=2))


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

        except json.JSONDecodeError as e:
            print(f"DEBUG: JSON decode error: {e}", file=sys.stderr)
            continue
        except Exception as e:
            print(f"DEBUG: Unexpected error: {e}", file=sys.stderr)
            if request_id:
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32603, "message": str(e)}
                }), flush=True)


if __name__ == "__main__":
    main()
