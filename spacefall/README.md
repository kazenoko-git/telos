# Telos Spacefall

Run `bash build.sh` and `open "build/Telos Spacefall.app"` on macOS 27 with AFM 3 Core Advanced installed. The build is locally ad hoc signed. macOS may require granting permissions again after rebuilding.

1. Use the ellipsis menu to open Accessibility settings. Add and enable Telos Spacefall if you want to operate other apps.
2. Focus a target app, then return to the floating bar. Check the app name in the header. Type a request or use the microphone for local dictation, then submit. Try “Open Calculator”.
3. Review each proposed action. **SET replaces the entire field.** Allow once executes that step and asks AFM to reassess. Escape cancels pending work. The microphone interrupts planning so you can redirect. Already executed actions remain in effect.
4. The ellipsis menu also supports visual questions about a pasted image or selected window. Remove the attachment to resume Mac commands. Watch samples a window between inferences and may miss transient changes.

When you submit a Mac command the app reads a bounded selection of accessibility labels and values from the last active app's focused window. Avoid sensitive windows. It skips secure text fields but other controls can contain private data. Recent context stays in memory until cleared via the menu or the process exits. Speech requires microphone and speech permission and an available on-device recognizer. Window capture requires screen recording permission.

AFM can choose incorrect actions and describe results incorrectly. The loop pauses after six approved steps. Clicks use native press actions, text replacement uses writable accessibility values, and scrolling uses scrollbar actions. Custom canvases and some web content expose limited controls. The outline marks a proposed control. This build does not support arbitrary mouse coordinates, keyboard shortcuts, continuous conversation or persistent cross-launch memory.

Run `bash test-desktop.sh` from a trusted terminal to exercise the disposable window. For synthetic planner checks run `mkdir -p build && swiftc Vision.swift Planner.swift AgentSmoke.swift -o build/agent-test && build/agent-test`.
