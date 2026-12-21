#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
swiftc PlaybackSmoke.swift Playback.swift Desktop.swift Planner.swift Vision.swift -o build/playback-test
build/playback-test "$@"
