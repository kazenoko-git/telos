import AppKit

@MainActor extension ScreenModel {
    func dictate() {
        if listening { voice.stop(); listening = false; return }
        stop()
        listening = true
        let prefix = question.isEmpty ? "" : question + " "
        Task { [self] in
            do {
                try await voice.start { [weak self] in self?.question = prefix + $0 } finish: { [weak self] message in
                    self?.status = message
                    self?.listening = false
                }
            } catch { listening = false; status = error.localizedDescription }
        }
    }

    func submit() {
        guard job == nil else { return }
        voice.stop()
        listening = false
        outline.hide()
        if frame != nil || source != nil { run(false); return }
        guard !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        answer = ""
        if !goal.isEmpty { history = String((history + "\nPrevious request: " + goal).suffix(1600)) }
        goal = question
        question = ""
        steps = 0
        plan()
    }

    func plan() {
        status = "Thinking…"
        job = Task { @MainActor [self] in
            defer { if !Task.isCancelled { job = nil; outline.hide() } }
            do {
                var seen = Set<String>()
                while steps < 6 {
                    try Task.checkCancellation()
                    outline.hide()
                    status = "Thinking…"
                    let title = try await advance(seen: seen)
                    guard let title else { return }
                    seen.insert(title)
                    history += "\nExecuted: " + title
                    steps += 1
                    try await Task.sleep(for: .milliseconds(550))
                }
                status = "Stopped after six actions."
            } catch {
                if !Task.isCancelled { status = error.localizedDescription }
            }
        }
    }

    func advance(seen: Set<String>) async throws -> String? {
        var screen: Desktop?
        if let app = active, AXIsProcessTrusted(), !app.isTerminated {
            screen = try? Desktop(app)
        }
        let context = screen?.context ?? "No controls available. Apps can still be opened."
        let step = try await Planner.next(goal: goal, context: context, history: history)
        try Task.checkCancellation()
        status = ""
        if step.verb == "ANSWER" {
            answer = step.text
            history = String((history + "\nUser: \(goal)\nAnswer: \(answer)").suffix(1600))
            if !AXIsProcessTrusted() { status = "Enable Accessibility for Spacefall to read and control apps." }
            return nil
        }
        if step.verb != "SHOW" {
            try step.checkIntent(goal)
        }
        if step.verb == "OPEN" {
            let folders = ["/System/Applications","/System/Applications/Utilities","/Applications",
                           NSHomeDirectory() + "/Applications"]
            let apps = folders.flatMap { (try? FileManager.default.contentsOfDirectory(
                at: URL(fileURLWithPath: $0), includingPropertiesForKeys: nil)) ?? [] }
            guard let url = apps.first(where: { $0.pathExtension == "app" &&
                $0.deletingPathExtension().lastPathComponent.caseInsensitiveCompare(step.text) == .orderedSame }),
                Bundle(url: url)?.bundleIdentifier != Bundle.main.bundleIdentifier
            else { throw Failure("Couldn't find \(step.text) in Applications.") }
            let title = "Open \(url.deletingPathExtension().lastPathComponent)"
            guard !seen.contains(title) else { status = "Already opened."; return nil }
            status = title
            let app = try await NSWorkspace.shared.openApplication(at: url, configuration: .init())
            try Task.checkCancellation()
            active = app
            return title
        }
        guard let desktop = screen, desktop.targets.indices.contains(step.index) else {
            throw Failure("No matching control. Check Accessibility and focus the target app.")
        }
        try desktop.validate()
        let target = desktop.targets[step.index]
        guard target.verbs.contains(step.verb) else { throw Failure("This control doesn't support that action.") }
        if let rect = target.rect { outline.show(rect) }
        if step.verb == "SHOW" {
            answer = target.label
            try await Task.sleep(for: .seconds(4))
            outline.hide()
            return nil
        }
        let action = ["SET":"Replace text in","PRESS":"Click","DOWN":"Scroll down in","UP":"Scroll up in"][step.verb]!
        let suffix = step.verb == "SET" ? " with “\(step.text)”" : ""
        let title = "\(desktop.app.localizedName ?? "") · \(action) \(target.label)\(suffix)"
        guard !seen.contains(title) else { status = "Stopped a repeated action."; return nil }
        status = title
        try await Task.sleep(for: .milliseconds(250))
        guard active == desktop.app else { throw Failure("Active app changed. Ask again.") }
        try desktop.validate()
        try step.checkIntent(goal, control: target.label)
        try target.perform(step)
        return title
    }
}
