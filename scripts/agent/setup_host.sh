#!/bin/bash
# Prepares a GPU host for the kernel agent. Run as root from the repo root.
#   scripts/agent/setup_host.sh [path to hidden seed file]
# The seed is copied to /root/private (mode 600, /root mode 700) so the sandbox user cannot read it.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
id sbx >/dev/null 2>&1 || useradd --system --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin sbx
chmod 700 /root
mkdir -p /root/private /root/verifier_state && chmod 700 /root/private /root/verifier_state
if [ -n "${1:-}" ]; then install -m 600 -o root -g root "$1" /root/private/hidden_seed.txt; fi
# read-only copy of the repo for the sandbox (PYTHONPATH there)
rm -rf /opt/sbx.new && mkdir -p /opt/sbx.new
rsync -a --exclude .git --exclude .private --exclude 'build*' --exclude reports --exclude models "$ROOT"/ /opt/sbx.new/
chown -R root:root /opt/sbx.new && chmod -R u=rwX,go=rX /opt/sbx.new
rm -rf /opt/sbx && mv /opt/sbx.new /opt/sbx
for d in /srv/sbxwork /srv/sbxcache; do mkdir -p $d && chown root:root $d && chmod 711 $d; done
mkdir -p /srv/sessions && chmod 700 /srv/sessions
echo "host ready: sandbox repo /opt/sbx, seed $(test -f /root/private/hidden_seed.txt && echo present || echo MISSING)"
