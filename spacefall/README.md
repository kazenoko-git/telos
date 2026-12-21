# Telos Spacefall

Run `bash build.sh` and `open "build/Telos Spacefall.app"` on macOS 27 with AFM 3 Core Advanced installed. The build is locally ad hoc signed. macOS may require granting permissions again after rebuilding.

1. Use the ellipsis menu to open Accessibility settings. Add and enable Telos Spacefall if you want to operate other apps.
2. Focus a target app, then return to the floating bar. Check the app name in the header. Type a request or use the microphone for local dictation, then submit. Try “Open Calculator”.
3. Submitting runs actions immediately. **SET replaces the entire field.** Stop or Escape in Spacefall cancels pending work. The microphone interrupts planning so you can redirect. Already executed actions remain in effect.
4. The ellipsis menu also supports visual questions about a pasted image or selected window. Remove the attachment to resume Mac commands. Watch samples a window between inferences and may miss transient changes.

When you submit a Mac command the app reads a bounded selection of accessibility labels and values from the last active app's focused window. Avoid sensitive windows. It skips secure text fields but other controls can contain private data. Recent context stays in memory until cleared via the menu or the process exits. Speech requires microphone and speech permission and an available on-device recognizer. Window capture requires screen recording permission.

AFM can choose incorrect actions and describe results incorrectly. The loop stops at six steps, repeated actions, unsupported requests or certain sensitive button labels. English keyword checks are best effort and cannot guarantee safety. Use a disposable window first. Clicks use native press actions, text replacement uses writable accessibility values, and scrolling uses scrollbar actions. Custom canvases and some web content expose limited controls. The outline marks the current control. This build does not support arbitrary mouse coordinates, keyboard shortcuts, continuous conversation or persistent cross-launch memory.

Run `bash test-desktop.sh` from a trusted terminal to exercise the disposable window. For synthetic planner checks run `mkdir -p build && swiftc Vision.swift Planner.swift AgentSmoke.swift -o build/agent-test && build/agent-test`.

## Screen ink

- “Write on my screen: Remember the demo” uses literal text.
- “Draw a diagram of the water cycle” asks AFM for a short flow diagram.
- “Circle the Continue button” and “Underline the Name field” use the focused app’s accessible controls. Remove any image attachment first.
- Choose Erase or press Escape in Spacefall to dismiss the overlay. Starting another command also clears it.

The overlay ignores mouse clicks. Notes use a handwriting font. Arrows and marks animate. Positions are fixed until cleared, so moving the target window can misalign them. With an attachment, drawing requests generate a note or flow diagram from the image. Arbitrary pixel pointing and LaTeX typesetting are not implemented.
