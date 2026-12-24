#!/bin/bash
set -eu
cd "$(dirname "$0")"
app="$PWD/build/Telos Spacefall.app"
mkdir -p "$app/Contents/MacOS"
swiftc -O Playback.swift Ink.swift Vision.swift Planner.swift Desktop.swift Voice.swift Agent.swift Spacefall.swift -o "$app/Contents/MacOS/Spacefall"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>local.telos.spacefall</string>
<key>CFBundleExecutable</key><string>Spacefall</string>
<key>NSMicrophoneUsageDescription</key><string>Dictate Spacefall commands on this Mac.</string>
<key>NSSpeechRecognitionUsageDescription</key><string>Transcribe commands using on-device speech recognition.</string>
<key>CFBundleName</key><string>Telos Spacefall</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>27.0</string>
</dict></plist>
PLIST
codesign --force --sign - "$app"
