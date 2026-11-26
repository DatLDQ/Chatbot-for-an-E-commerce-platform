#!/usr/bin/env bash
# Xoa HAN chat_history.db, raw_files/ (giao trinh co ban quyen) va data/ khoi
# TOAN BO lich su git. Chay MOT LAN tren may cua ban, sau khi da merge nhanh saas.
# Yeu cau: pip install git-filter-repo
# CANH BAO: viet lai lich su -> phai force push; ai da clone repo can clone lai.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
REMOTE_URL=$(git remote get-url origin)
git filter-repo --force --invert-paths \
  --path chat_history.db --path raw_files --path data --path cache_answers.json
git remote add origin "$REMOTE_URL"   # filter-repo go remote de tranh push nham
echo "Xong. Kiem tra lai roi chay: git push --force --all origin && git push --force --tags origin"
