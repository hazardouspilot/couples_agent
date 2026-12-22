#!/usr/bin/env python3
"""
Web app for the couples agent: each partner on their own phone or laptop,
one shared session. Run: python server.py, then open http://localhost:8080.

To reach it from both phones, serve it through Tailscale (see README):
it gives an HTTPS address that only your own devices can open.
"""

import os

import uvicorn
from dotenv import load_dotenv


def main():
    load_dotenv()
    # 127.0.0.1 by default: only this laptop (and Tailscale serve, which
    # proxies to localhost) can connect. Set HOST=0.0.0.0 to open it to
    # your home network instead.
    uvicorn.run("app.web.server:create_app", factory=True,
                host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8080")))


if __name__ == "__main__":
    main()
