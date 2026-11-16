#!/bin/bash
cd /home/user_name/code/apps/python/llm-models
SKIP_A=1 nohup ./stage2-gpu.sh </dev/null >/dev/null 2>&1 & disown
tail -f "$(ls -t runs/stage2-*.log | head -1)"
