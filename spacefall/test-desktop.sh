#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
swiftc DesktopSmoke.swift Desktop.swift Planner.swift Vision.swift -o build/fixture
build/fixture &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
sleep 1
build/fixture "$pid"
