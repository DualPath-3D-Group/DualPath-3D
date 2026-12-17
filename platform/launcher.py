#!/usr/bin/env python3
"""DualPath-3D 结果浏览器：在本机起一个静态服务并打开浏览器。
数据与网格全部离线（读取同目录的 data.js / viewer_data.js），不需要网络。
"""
import http.server, socketserver, webbrowser, os, threading

PORT = 8765
os.chdir(os.path.dirname(os.path.abspath(__file__)))
handler = http.server.SimpleHTTPRequestHandler
httpd = socketserver.TCPServer(("127.0.0.1", PORT), handler)
print(f"DualPath-3D 平台已启动：http://127.0.0.1:{PORT}/index.html  (Ctrl+C 退出)")
threading.Timer(0.8, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}/index.html")).start()
httpd.serve_forever()
