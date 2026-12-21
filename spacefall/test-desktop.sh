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
kill "$pid"
build/fixture &
pid=$!
sleep 1
swiftc -D AGENT_TEST Playback.swift Ink.swift Vision.swift Planner.swift Desktop.swift Voice.swift Agent.swift Spacefall.swift LoopSmoke.swift -o build/loop
build/loop "$pid"
