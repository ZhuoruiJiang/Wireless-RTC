#!/bin/bash
# Usage: netem.sh clear|status|delayN|lossN   e.g. delay15, delay45, loss1, loss3
# Applies netem only to the experiment ports (UDP 4434, TCP 8766), both directions (ingress via ifb0).
set -e
IF=eth0
clear_all() {
  tc qdisc del dev $IF root 2>/dev/null || true
  tc qdisc del dev $IF ingress 2>/dev/null || true
  tc qdisc del dev ifb0 root 2>/dev/null || true
}
case "$1" in
  clear)   clear_all; echo cleared; exit 0 ;;
  status)  tc qdisc show dev $IF; tc qdisc show dev ifb0 2>/dev/null; exit 0 ;;
  delay[0-9]*) NETEM="delay ${1#delay}ms" ;;
  loss[0-9]*) NETEM="loss random ${1#loss}%" ;;
  *) echo "usage: $0 clear|status|delayN (one-way ms)|lossN (percent)"; exit 1 ;;
esac
clear_all
modprobe ifb numifbs=1
ip link show ifb0 >/dev/null 2>&1 || ip link add ifb0 type ifb
ip link set ifb0 up
tc qdisc add dev $IF root handle 1: prio bands 4 priomap 1 2 2 2 1 2 0 0 1 1 1 1 1 1 1 1
tc qdisc add dev $IF parent 1:4 handle 40: netem $NETEM
tc filter add dev $IF parent 1: protocol ip u32 match ip protocol 17 0xff match ip sport 4434 0xffff flowid 1:4
tc filter add dev $IF parent 1: protocol ip u32 match ip protocol 6  0xff match ip sport 8766 0xffff flowid 1:4
tc qdisc add dev $IF handle ffff: ingress
tc filter add dev $IF parent ffff: protocol ip u32 match ip protocol 17 0xff match ip dport 4434 0xffff action mirred egress redirect dev ifb0
tc filter add dev $IF parent ffff: protocol ip u32 match ip protocol 6  0xff match ip dport 8766 0xffff action mirred egress redirect dev ifb0
tc qdisc add dev ifb0 root netem $NETEM
echo "applied: $NETEM"
