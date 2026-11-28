#!/usr/bin/env bash
# Fase 2 — Sobe a interface CAN virtual vcan0 (SocketCAN).
# Requer privilégios de root (carrega módulo de kernel). Rode UMA vez por boot:
#   sudo bash scripts/setup_vcan.sh
# Verifique com: ip -details link show vcan0
set -euo pipefail
CH="${1:-vcan0}"
modprobe vcan
if ip link show "$CH" >/dev/null 2>&1; then
  echo "$CH já existe"
else
  ip link add dev "$CH" type vcan
fi
ip link set up "$CH"
echo "Interface $CH ativa:"
ip -brief link show "$CH"
