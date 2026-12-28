#!/usr/bin/env bash
# Backwards-compatible entry point for the native Lake target.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
exec lake --wfail build qorderdual
