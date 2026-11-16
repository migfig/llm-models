#!/bin/bash
.venv/bin/python -m serve.server   --checkpoint runs/20261104-capstone/checkpoints/final-000030518.pt   --variant capstone --port 8100   --request-log runs/serve-requests.jsonl
