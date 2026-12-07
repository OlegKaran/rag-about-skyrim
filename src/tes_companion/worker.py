"""JSON-lines worker. Its process can be stopped without freezing the desktop UI."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict

from .transport import GradioTransport, public_error


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    transport = None
    try:
        for line in sys.stdin:
            request = json.loads(line)
            operation, request_id = request["operation"], request["id"]
            try:
                if operation == "connect":
                    transport = GradioTransport(request["url"], request.get("username", ""),
                                                request.get("password", ""))
                    transport.connect()
                    result = {"supports_debug": transport.supports_debug, "capabilities": transport.capabilities}
                elif operation == "ask":
                    result = asdict(transport.ask(request["question"], request.get("request_id"),
                                                  request.get("options"), debug=request.get("debug", True)))
                elif operation == "clear":
                    transport.clear()
                    result = {}
                elif operation == "configure_api":
                    result = transport.configure_api(request["api_key"], request["base_url"], request["model"])
                elif operation == "unload_ollama":
                    result = {"message": transport.unload_ollama()}
                else:
                    raise ValueError("Unknown operation")
                response = {"id": request_id, "operation": operation, "ok": True, **result}
            except Exception as error:
                response = {"id": request_id, "operation": operation, "ok": False,
                            "message": public_error(error), "error_type": type(error).__name__}
            print(json.dumps(response, ensure_ascii=False), flush=True)
    finally:
        if transport:
            transport.close()


if __name__ == "__main__":
    main()
