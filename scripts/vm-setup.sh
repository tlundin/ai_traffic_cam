#!/usr/bin/env bash
# Provision the yolo VM (Ubuntu 24.04): NVIDIA driver + system packages.
# Run as a sudo-capable user. Reboot after this completes.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

sudo apt-get update
sudo apt-get install -y qemu-guest-agent ffmpeg git python3-venv python3-pip ubuntu-drivers-common
sudo systemctl enable --now qemu-guest-agent || true

# Headless (server) NVIDIA driver, recommended version for this GPU
sudo ubuntu-drivers install --gpgpu

echo "Setup done. Reboot required for the NVIDIA driver."
