#!/usr/bin/env bash
# Dùng làm $BROWSER cho colab-mcp.
# colab-mcp luôn mở notebook nháp empty.ipynb (tài khoản Google mặc định) với
# token kết nối ở phần sau dấu #. Script này giữ nguyên token đó nhưng mở
# notebook trong COLAB_NOTEBOOK_URL (có thể kèm ?authuser=N) thay cho notebook nháp.
set -euo pipefail

url="$1"
if [[ -n "${COLAB_NOTEBOOK_URL:-}" && "$url" == *"#"*"mcpProxyToken="* ]]; then
  url="${COLAB_NOTEBOOK_URL%%#*}#${url#*#}"
fi

# stdout của server MCP là kênh JSON-RPC: không để trình duyệt ghi vào đó.
exec xdg-open "$url" >/dev/null 2>&1
