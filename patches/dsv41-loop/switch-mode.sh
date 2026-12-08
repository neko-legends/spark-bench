#!/usr/bin/env bash
# Toggle spark-ds41f:1126-looped mode across all 4 Sparks (~97s warm restart).
# Usage: switch-mode.sh {stock-t1|t1-lora|t2-r5a|t3-v41} [v41-flash-1017-uncensored|v41-flash-1017]
set -euo pipefail
MODE="${1:-stock-t1}"
MODEL="${2:-v41-flash-1017-uncensored}"
CFG="$HOME/projects/spark-ds41f-1126/config/cluster.local.json"

python3 - "$CFG" "$MODE" "$MODEL" << "PY"
import json, sys
cfg_path, mode, model = sys.argv[1:4]
d = json.load(open(cfg_path))
d["model"] = model
env = d["environment"]
for k in ("DSV41_LOOP_ADAPTER_DIR", "DSV41_LOOP_DEPTH", "DSV41_LOOP_CD_OMEGA", "DSV41_LOOP_CD_REF"):
    env.pop(k, None)
if mode == "stock-t1":
    pass
elif mode == "t1-lora":
    env["DSV41_LOOP_ADAPTER_DIR"] = "/adapters/v41-000060"
    env["DSV41_LOOP_DEPTH"] = "1"
    env["DSV41_LOOP_CD_OMEGA"] = "0.0"
elif mode == "t2-r5a":
    env["DSV41_LOOP_ADAPTER_DIR"] = "/adapters/r5a-000300"
    env["DSV41_LOOP_DEPTH"] = "2"
    env["DSV41_LOOP_CD_OMEGA"] = "0.0"
elif mode == "t3-v41":
    env["DSV41_LOOP_ADAPTER_DIR"] = "/adapters/v41-000060"
    env["DSV41_LOOP_DEPTH"] = "3"
    env["DSV41_LOOP_CD_OMEGA"] = "0.3"
else:
    raise SystemExit(f"Unknown mode: {mode} (expected stock-t1|t1-lora|t2-r5a|t3-v41)")
with open(cfg_path, "w") as f:
    json.dump(d, f, indent=2)
    f.write("\n")
print(f"Configured mode={mode} model={model}")
PY

for h in 192.168.2.2 192.168.2.3 192.168.2.4; do
  scp -q "$CFG" "$h:~/projects/spark-ds41f-1126/config/cluster.local.json"
done
cd ~/projects/spark-ds41f-1126
bin/spark --cluster-config config/cluster.local.json cluster start --apply --replace --change-shape --unqualified-shape
