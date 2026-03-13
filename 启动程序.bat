@echo off
echo ==========================================
echo       正在启动 AI 旅游规划系统...
echo ==========================================

REM 先启动后端 Flask（在新窗口中运行，可以看到日志）
echo [1/2] 正在启动后端服务...
start "AI旅游规划-后端服务" ".\.venv\Scripts\python.exe" app.py

REM 等待5秒让后端启动
echo [2/2] 等待后端启动（5秒）...
timeout /t 5 /nobreak >nul

REM 打开前端页面
echo [完成] 正在打开前端页面...
start "" "index.html"

echo.
echo ==========================================
echo   系统已启动！
echo   - 后端地址: http://127.0.0.1:5000
echo   - 前端已在浏览器中打开
echo   - 后端日志在另一个窗口中显示
echo   关闭后端窗口将停止服务
echo ==========================================
echo.
echo 按任意键关闭此窗口...
pause >nul
