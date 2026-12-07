#!/usr/bin/env bash
# `hf download` with the arguments given, tried up to five times: a dropped connection ends a try, and the next resumes it.
set -euo pipefail
for pause in 5 15 30 60; do
  if hf download "$@"; then exit; fi
  sleep "$pause"
done
exec hf download "$@"
