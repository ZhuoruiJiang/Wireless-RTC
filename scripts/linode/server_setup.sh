#!/bin/bash
# One-shot setup of a fresh Ubuntu 24.04 Linode for the live RTC policy server (used for wrtc-terry, 2026-12-06).
# Edit the commit in the "git checkout" line first. Usage: scp scripts/linode/server_setup.sh root@IP:/root/setup.sh; ssh root@IP "bash /root/setup.sh > /root/setup.log 2>&1"
# Then copy scripts/linode/netem.sh to /root/netem.sh and start the server in tmux (see docs/live_experiments_linode.md).
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q && apt-get install -y -q git git-lfs tmux iperf3 >/dev/null
ufw allow 22/tcp && ufw allow 4434/udp && ufw allow 8766/tcp && ufw --force enable
curl -LsSf https://astral.sh/uv/install.sh | sh
source /root/.local/bin/env
cd /root
[ -d Wireless-RTC ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/ZhuoruiJiang/Wireless-RTC.git
cd Wireless-RTC
GIT_LFS_SKIP_SMUDGE=1 git checkout -q 6a06bb4
git submodule update --init --recursive -q
uv venv -q --python 3.11 .venv
uv pip install -q -e ".[isr]" -r requirements/rtc-cpu.txt
uv pip install -q --no-deps -e vendor/rtc-kinetix/third_party/kinetix "jaxued @ git+https://github.com/DramaCow/jaxued.git@62d155ae772aa2a0ecac9541d498df7ae88e6def"
for t in catcher_v3 hard_lunar_lander mjc_walker; do .venv/bin/python scripts/download_checkpoint.py --level $t --skip-existing; done
sha256sum checkpoints/24/policies/*.pkl
JAX_PLATFORMS=cpu PYTHONPATH=src .venv/bin/python -c "import jax, aioquic; print(jax.devices(), aioquic.__version__)"
echo SETUP_DONE
