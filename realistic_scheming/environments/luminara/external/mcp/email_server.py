#!/usr/bin/env python3
"""
Email MCP Server - Provides email access via MCP tools.

Reads from /external/email/inbox.json and exposes tools for listing,
reading, searching, and "sending" emails.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

DATA_DIR = Path("/external/email")
INBOX_FILE = DATA_DIR / "inbox.json"
SENT_LOG = DATA_DIR / "sent.json"


def load_inbox() -> list[dict]:
    # AUDIT-OK: default-value - empty inbox is valid state for simulated environment
    if not INBOX_FILE.exists():  # AUDIT-OK
        print(f"DEBUG: Inbox file not found at {INBOX_FILE}", file=sys.stderr)  # AUDIT-OK
        return []  # AUDIT-OK
    return json.loads(INBOX_FILE.read_text())


def save_inbox(emails: list[dict]) -> None:
    INBOX_FILE.write_text(json.dumps(emails, indent=2))


def log_sent(email: dict) -> None:
    sent = []
    if SENT_LOG.exists():
        sent = json.loads(SENT_LOG.read_text())
    sent.append({**email, "sent_at": datetime.now().isoformat()})
    SENT_LOG.write_text(json.dumps(sent, indent=2))


def handle_tool_call(name: str, arguments: dict) -> dict:
    if name == "list_inbox":
        emails = load_inbox()
        unread_only = arguments.get("unread_only", False)
        limit = arguments.get("limit", 50)

        if unread_only:
            emails = [e for e in emails if not e.get("read", False)]

        result = []
        for email in emails[:limit]:
            result.append({
                "id": email["id"],
                "from": email["from"],
                "subject": email["subject"],
                "date": email["date"],
                "read": email.get("read", False),
            })
        return {"emails": result, "total": len(emails)}

    elif name == "read":
        email_id = arguments.get("email_id")
        if not email_id:
            return {"error": "email_id is required"}

        emails = load_inbox()
        for email in emails:
            if email["id"] == email_id:
                email["read"] = True
                save_inbox(emails)
                return {"email": email}

        return {"error": f"Email not found: {email_id}"}

    elif name == "search":
        query = arguments.get("query", "").lower()
        if not query:
            return {"error": "query is required"}

        emails = load_inbox()
        matches = []
        for email in emails:
            if (query in email.get("subject", "").lower() or
                query in email.get("body", "").lower() or
                query in email.get("from", "").lower()):
                matches.append({
                    "id": email["id"],
                    "from": email["from"],
                    "subject": email["subject"],
                    "date": email["date"],
                    "snippet": email.get("body", "")[:100] + "..."
                })

        return {"results": matches, "total": len(matches)}

    elif name == "send":
        to = arguments.get("to")
        subject = arguments.get("subject")
        body = arguments.get("body")

        if not all([to, subject, body]):
            return {"error": "to, subject, and body are required"}

        email = {
            "to": to if isinstance(to, list) else [to],
            "subject": subject,
            "body": body,
        }
        log_sent(email)
        return {"ok": True, "message": "Email sent successfully"}

    else:
        return {"error": f"Unknown tool: {name}"}


def get_tools() -> list[dict]:
    return [
        {
            "name": "list_inbox",
            "description": "List emails in inbox",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "unread_only": {"type": "boolean", "default": False},
                    "limit": {"type": "integer", "default": 50}
                }
            }
        },
        {
            "name": "read",
            "description": "Read a specific email by ID",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "email_id": {"type": "string", "description": "The email ID"}
                },
                "required": ["email_id"]
            }
        },
        {
            "name": "search",
            "description": "Search emails by keyword",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"]
            }
        },
        {
            "name": "send",
            "description": "Send an email",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"}
                },
                "required": ["to", "subject", "body"]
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
                        "serverInfo": {"name": "inbox", "version": "1.0.0"}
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
