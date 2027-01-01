#!/usr/bin/env bash
# Installs the torchvulkan build toolchain inside the cibuildwheel manylinux
# container (AlmaLinux 9 / manylinux_2_34): the Vulkan headers + loader from
# AppStream and the Slang compiler (slangc). The Slang download is pinned by
# SHA-256; update the hash with the version.
#
# The install paths here MUST match the SLANG_DIR / PATH entries in
# [tool.cibuildwheel.linux].environment in pyproject.toml.
set -euo pipefail

SLANG_VERSION="2026.10.2"
SLANG_SHA256="ff3db135c2e896da9241a092c3fcf489bfa9f3809467559f07abf3840c9d3f31"

# LunarG prunes old SDKs, and its Linux SDK stopped shipping the loader FindVulkan requires
dnf install -y wget unzip vulkan-headers vulkan-loader-devel

wget -q -O /tmp/slang.zip \
  "https://github.com/shader-slang/slang/releases/download/v${SLANG_VERSION}/slang-${SLANG_VERSION}-linux-x86_64.zip"
echo "${SLANG_SHA256}  /tmp/slang.zip" | sha256sum -c -
mkdir -p /opt/slang
unzip -q /tmp/slang.zip -d /opt/slang

test -f /usr/include/vulkan/vulkan.h
test -x /opt/slang/bin/slangc
