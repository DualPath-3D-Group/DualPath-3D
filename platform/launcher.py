# -*- coding: utf-8 -*-
"""DualPath-3D 一体化演示平台 · Windows 启动器。

用默认浏览器打开同目录下的 platform/index.html。
可用 PyInstaller 打包成单文件 exe：
    pyinstaller --onefile --noconsole --name DualPath3D演示 platform\launcher.py
"""
import os
import sys
import webbrowser


def main():
    frozen = getattr(sys, "frozen", False)
    # 打包后 exe 位于仓库根目录，脚本态位于 platform/ 下
    base = os.path.dirname(os.path.abspath(sys.executable if frozen else __file__))
    # 兼容两种位置：仓库根 / platform 子目录
    candidates = [
        os.path.join(base, "platform", "index.html"),
        os.path.join(base, "index.html"),
    ]
    target = next((p for p in candidates if os.path.exists(p)), candidates[0])
    url = "file:///" + os.path.abspath(target).replace("\\", "/")
    webbrowser.open(url)


if __name__ == "__main__":
    main()
