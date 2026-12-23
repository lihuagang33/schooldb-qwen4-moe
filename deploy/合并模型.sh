#!/bin/bash
# 合并分卷并校验（Linux/Mac）
set -e
cd "$(dirname "$0")"
FILE=schooldb-q4_k_m.gguf
rm -f "$FILE"
cat "${FILE}".part-* > "$FILE"
ls -lh "$FILE"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "${FILE}.sha256" || echo "[警告] 校验不一致，文件可能损坏"
else
    shasum -a 256 "$FILE"
fi
echo "合并完成，接下来运行 ./start_service.sh"
