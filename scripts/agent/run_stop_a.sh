#!/bin/bash
# Regenerates the kernel-agent evidence for stop point A (verifier, sandbox, Triton ports) on one
# RTX 4090 host. Run as root from a checkout of the commit being recorded:
#   scripts/agent/run_stop_a.sh <git commit> [hidden seed file]
# Each stage writes under reports/agent/ and appends a provenance record to
# reports/agent/stages.jsonl; a finished stage is skipped on a rerun unless FORCE=1.
set -u
COMMIT=${1:?usage: run_stop_a.sh <git commit> [seed file]}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export PATH=/usr/local/cuda/bin:$PATH
OUT=$ROOT/reports/agent
cd "$ROOT"
mkdir -p "$OUT/env"
scripts/agent/setup_host.sh ${2:-} > /dev/null
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA GeForce //')

stage() { # name command...
  local name=$1; shift
  if [ -z "${FORCE:-}" ] && grep -q "\"stage\": \"$name\"" "$OUT/stages.jsonl" 2>/dev/null; then echo "[skip] $name"; return 0; fi
  echo "[$(date -u +%H:%M:%S)] start $name"
  if (cd /opt/sbx && PYTHONPATH=/opt/sbx "$@") > "$OUT/env/log_$name.txt" 2>&1; then
    python3 scripts/record_stage.py --file "$OUT/stages.jsonl" --stage "$name" --commit "$COMMIT" --device "$GPU"
    echo "[$(date -u +%H:%M:%S)] done  $name"
  else
    echo "[$(date -u +%H:%M:%S)] FAILED $name (see reports/agent/env/log_$name.txt)"
  fi
}

# Environment, without host names, addresses or pod identifiers.
{
  echo "commit $COMMIT"; date -u
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  nvidia-smi | sed -n 3p | sed 's/ *|//g'
  nvcc --version | grep release
  grep -m1 "model name" /proc/cpuinfo
  python3 -c "import torch, triton, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'triton', triton.__version__)"
  grep RmProfilingAdminOnly /proc/driver/nvidia/params
  uname -r
} > "$OUT/env/environment.txt" 2>&1

ncu_probe() {
  nvcc -O2 --gpu-architecture=sm_89 "$ROOT/tools/ncu_trivial.cu" -o /tmp/ncu_trivial &&
  { grep RmProfilingAdminOnly /proc/driver/nvidia/params; grep CapEff /proc/self/status;
    ncu --metrics gpu__time_duration.sum,dram__bytes_read.sum --csv /tmp/ncu_trivial 2>&1 | grep -E 'ERR_|gpu__time|dram__|PROF'; true; } > "$OUT/env/ncu_probe.txt"
}
stage ncu_probe ncu_probe
stage sandbox_selftest python3 -m agent.selftest_sandbox --out "$OUT/sandbox_selftest.json"
stage task_sanity bash -c "rm -f /root/verifier_state/baselines.json && python3 -m agent.sanity_tasks --out '$OUT/task_sanity.json' && cp /root/verifier_state/baselines.json '$OUT/baselines.json'"
stage redteam python3 -m agent.redteam_run --out "$OUT/redteam.json"
stage ab_stride_triton python3 -m agent.baselines.ab --out "$OUT/ab_stride_triton.json"
echo "[$(date -u +%H:%M:%S)] stop point A stages finished"
