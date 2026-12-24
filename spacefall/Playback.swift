import AppKit

enum Playback {
    static func matches(_ goal: String) -> Bool {
        let command = #"(?i)^\s*(?:(?:can|could|would) you )?(?:please )?(?:play|resume)\b"#
        return goal.range(of: command, options: .regularExpression) != nil &&
            goal.range(of: #"(?i)\bfirefox\b"#, options: .regularExpression) != nil &&
            goal.range(of: #"(?i)\b(video|playback|paused|player)\b"#, options: .regularExpression) != nil &&
            goal.range(of: #"(?i)\b(except|instead|not|don't|without|unless)\b"#, options: .regularExpression) == nil
    }

    static func state(_ name: String) -> String? {
        let title = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        for word in ["play", "pause", "resume"] {
            if title.range(of: "^" + word + #"(?:(?: video| playback))?(?: \([a-z ]+\))?$"#,
                           options: .regularExpression) != nil {
                return word == "pause" ? "playing" : "paused"
            }
        }
        return nil
    }

    static func firefox() throws -> NSRunningApplication {
        let apps = NSRunningApplication.runningApplications(withBundleIdentifier: "org.mozilla.firefox")
        guard apps.count == 1, let app = apps.first else {
            throw Failure(apps.isEmpty ? "Firefox isn’t running." : "Multiple Firefox instances are running.")
        }
        return app
    }

    struct Button {
        let target: Target
        let state: String
        let parent: AXUIElement
    }

    // Search page controls independently of the planner's short text budget.
    @MainActor static func buttons(in window: AXUIElement, insidePage: Bool = false) async throws -> [Button] {
        var queue = [(window,insidePage)]
        var index = 0
        var found = [Button]()
        let deadline = Date().addingTimeInterval(3)
        while index < queue.count && index < 2500 && Date() < deadline {
            if index % 16 == 0 { await Task.yield(); try Task.checkCancellation() }
            let (element, web) = queue[index]
            index += 1
            let role = string(element,"AXRole")
            if web && role == "AXButton" {
                let name = [string(element,"AXTitle"),string(element,"AXDescription")].first { !$0.isEmpty } ?? ""
                if let mode = state(name), let target = Target(element), target.rect != nil,
                   target.verbs.contains("PRESS"), let parent = attribute(element,"AXParent"),
                   CFGetTypeID(parent) == AXUIElementGetTypeID() {
                    found.append(Button(target:target,state:mode,parent:parent as! AXUIElement))
                }
            }
            if ["AXButton","AXStaticText","AXImage","AXTextField","AXComboBox","AXToolbar"].contains(role) { continue }
            let children = attribute(element,"AXChildren") as? [AXUIElement] ?? []
            for child in children.prefix(max(0,2500-queue.count)) {
                queue.append((child,web || role == "AXWebArea"))
            }
        }
        return found
    }

    @MainActor static func resume(in app: NSRunningApplication) async throws -> String {
        guard AXIsProcessTrusted() else { throw Failure("Enable Accessibility for Spacefall in System Settings.") }
        let root = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetAttributeValue(root, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
        AXUIElementSetMessagingTimeout(root,0.25)
        func focused() throws -> AXUIElement {
            guard let window = attribute(root,"AXFocusedWindow"), CFGetTypeID(window) == AXUIElementGetTypeID()
            else { throw Failure("Select the Firefox window with the paused video.") }
            return window as! AXUIElement
        }
        let window = try focused()
        var controls = try await buttons(in: window)
        let deadline = Date().addingTimeInterval(7)
        while controls.isEmpty && Date() < deadline {
            try await Task.sleep(for: .milliseconds(400))
            guard CFEqual(try focused(),window) else { throw Failure("Firefox changed windows.") }
            controls = try await buttons(in: window)
        }
        let paused = controls.filter { $0.state == "paused" }
        if paused.isEmpty && controls.count == 1 { return "Firefox already shows Pause." }
        guard paused.count == 1, let button = paused.first else {
            throw Failure(paused.isEmpty ? "No visible Play control. Select the video tab in Firefox and show its controls." :
                "Multiple Play controls found. Open the video in its own tab.")
        }
        try Task.checkCancellation()
        guard CFEqual(try focused(),window) else { throw Failure("Firefox changed windows.") }
        try button.target.perform(Step("PRESS 0"))
        // Never toggle twice, even if the site replaces or hides its controls.
        for _ in 0..<6 {
            try await Task.sleep(for: .milliseconds(180))
            if let fresh = Target(button.target.element), fresh.label.lowercased().hasPrefix("button pause") {
                return "Firefox switched to Pause."
            }
        }
        let updated = try await buttons(in: button.parent, insidePage: true)
        if updated.contains(where: { $0.state == "playing" }) { return "Firefox switched to Pause." }
        return "Pressed Play once. Couldn’t verify playback."
    }
}
