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
        erase()
        if ["erase", "clear drawing", "erase drawing", "clear annotations"].contains(question.lowercased()) {
            question = ""
            status = ""
            return
        }
        if (frame != nil || source != nil) && !Playback.matches(question) { run(false); return }
        guard !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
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
                if Playback.matches(goal) {
                    status = "Finding Play in Firefox…"
                    let message = try await Playback.resume(in: Playback.firefox())
                    try Task.checkCancellation()
                    status = ""
                    try reply(message)
                    return
                }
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
        let mark = Ink.requested(goal)
        let anchored = goal.range(of: #"(?i)\b(circle|underline|highlight|point at|point to|label)\b"#, options: .regularExpression) != nil
        if mark && !anchored {
            try Vision.check()
            let text: String
            if let range = goal.range(of: #"(?i)^write on (my |the )?screen[: ]+"#,options:.regularExpression) {
                text = String(goal[range.upperBound...])
            } else {
                text = try await Ink.content(goal, context: context, image: nil)
            }
            try Task.checkCancellation()
            try reply(text)
            status = ""
            return nil
        }
        let step: Step
        if mark {
            guard let screen else { throw Failure("Focus an accessible window to mark a control.") }
            let matches = screen.targets.indices.filter { index in
                let label = screen.targets[index].label.split(separator: " ", maxSplits: 1)
                return label.count == 2 && label[1].count > 1 &&
                    goal.localizedCaseInsensitiveContains(String(label[1]))
            }
            if matches.count == 1 {
                step = try Step("SHOW \(matches[0])")
            } else {
                let names = screen.targets.enumerated().map { "\($0.offset) \($0.element.label)" }.joined(separator: "\n")
                step = try await Planner.locate(goal: goal, labels: names)
            }
        } else {
            step = try await Planner.next(goal: goal, context: context, history: history)
        }
        try Task.checkCancellation()
        status = ""
        if step.verb == "ANSWER" {
            try reply(step.text)
            history = String((history + "\nUser: \(goal)\nAnswer: \(step.text)").suffix(1600))
            if !AXIsProcessTrusted() && active != nil && step.text.localizedCaseInsensitiveContains("control") { status = "Enable Accessibility for Spacefall to read and control apps." }
            return nil
        }
        if mark && step.verb != "SHOW" { throw Failure("Could not locate that control to annotate.") }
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
        if step.verb == "SHOW" {
            guard active == desktop.app, let rect = target.rect else { throw Failure("No visible target.") }
            let label = target.label.split(separator: " ", maxSplits: 1).last.map(String.init) ?? target.label
            try ink.draw(String(label.prefix(65)), at: rect, underline: goal.localizedCaseInsensitiveContains("underline"))
            drawing = true
            return nil
        }
        if let rect = target.rect { outline.show(rect) }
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
