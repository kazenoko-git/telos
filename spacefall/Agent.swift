import AppKit

struct Proposal {
    let title: String
    let perform: @MainActor () async throws -> Void
}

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
        proposal = nil
        answer = ""
        if !goal.isEmpty { history = String((history + "\nPrevious request: " + goal).suffix(1600)) }
        goal = question
        question = ""
        steps = 0
        plan()
    }

    func plan(approved: Proposal? = nil) {
        status = approved == nil ? "Thinking…" : "Working…"
        proposal = nil
        outline.hide()
        job = Task { @MainActor [self] in
            defer { if !Task.isCancelled { job = nil } }
            do {
                if let approved {
                    try await approved.perform()
                    try Task.checkCancellation()
                    history += "\nExecuted: " + approved.title
                    steps += 1
                    try await Task.sleep(for: .milliseconds(550))
                }
                guard steps < 6 else { throw Failure("Paused after six actions. Ask to continue.") }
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
                    return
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
                    proposal = Proposal(title: "Open \(url.deletingPathExtension().lastPathComponent)") { [weak self] in
                        let app = try await NSWorkspace.shared.openApplication(at: url, configuration: .init())
                        try Task.checkCancellation()
                        self?.active = app
                    }
                    return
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
                    return
                }
                let action = ["SET":"Replace text in","PRESS":"Click","DOWN":"Scroll down in","UP":"Scroll up in"][step.verb]!
                let suffix = step.verb == "SET" ? " with “\(step.text)”" : ""
                let title = "\(desktop.app.localizedName ?? "") · \(action) \(target.label)\(suffix)"
                proposal = Proposal(title: title) { [weak self] in
                    guard self?.active == desktop.app else { throw Failure("Active app changed. Ask again.") }
                    try desktop.validate()
                    try target.perform(step)
                }
            } catch {
                if !Task.isCancelled { status = error.localizedDescription }
            }
        }
    }
}
