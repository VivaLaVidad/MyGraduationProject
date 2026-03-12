@echo off
echo ==========================================
echo       正在启动 AI 旅游规划系统...
echo       请勿关闭此窗口
echo ==========================================

REM 打开前端页面（使用系统默认浏览器打开 index.html）
start "" "index.html"

REM 使用虚拟环境中的 python 解释器运行后端 Flask
".\.venv\Scripts\python.exe" app.py

pause
