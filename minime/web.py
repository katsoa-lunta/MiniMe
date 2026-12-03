"""可选极简本地 Web 界面：只绑 127.0.0.1，供本机把玩玩具权重。

故意不用任何框架：http.server 足够，少一个依赖少一个供应链风险。
"""

from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from .infer import generate, load_weights

_PAGE = """<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>MiniMe 本地把玩</title></head>
<body>
<h1>MiniMe · 本地把玩（玩具权重）</h1>
<p>只绑定 127.0.0.1，不对外开放。生成是确定性的玩具输出，不代表真实模型效果。</p>
<form method="post" action="/generate">
  <label>用户输入：<input name="prompt" size="60"></label>
  <button type="submit">生成</button>
</form>
{result}
</body>
</html>
"""


def _render(result: str = "") -> bytes:
    block = ""
    if result:
        block = f"<h2>分身回复</h2><p>{html.escape(result)}</p>"
    return _PAGE.format(result=block).encode("utf-8")


def serve(weights_path: str, port: int = 8765) -> None:
    weights = load_weights(weights_path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(_render())

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = parse_qs(self.rfile.read(length).decode("utf-8"))
            prompt = body.get("prompt", [""])[0]
            result = generate(weights, prompt) if prompt else ""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(_render(result))

        def log_message(self, _format: str, *_args: object) -> None:
            # 本地自用工具不刷日志，避免对话内容落进终端历史。
            pass

    # 只绑回环地址：本工具是单机自用，绝不允许局域网可达。
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"MiniMe 本地界面已启动：http://127.0.0.1:{port} （Ctrl+C 停止）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
