import AppKit

@main struct LoopSmoke {
    @MainActor static func main() async throws {
        _ = NSApplication.shared
        guard let pid = CommandLine.arguments.dropFirst().first.flatMap(Int32.init),
              let app = NSRunningApplication(processIdentifier: pid),
              app.executableURL?.lastPathComponent == "fixture",
              try Desktop(app).context.contains("Continue fixture") else { throw Failure("Fixture required") }
        let model = ScreenModel()
        let long = String(repeating: "A long reply → with Unicode and line breaks.\n", count: 45)
        try model.reply(long)
        precondition(model.pages.count > 1 && model.pages.joined() == long)
        model.turn(1)
        precondition(model.page == 1)
        model.erase()
        precondition(!model.drawing && model.pages.isEmpty)
        model.active = app
        model.question = "Circle the Continue fixture button"
        model.submit()
        await model.job?.value
        print("Annotation", model.drawing, model.status)
        fflush(stdout); precondition(model.drawing && model.steps == 0)
        model.reset()
        model.question = "Click Continue fixture"
        model.submit()
        await model.job?.value
        print("Executed", model.steps, model.status)
        let after = try Desktop(app)
        fflush(stdout); precondition(model.steps == 1 && after.context.contains("Pressed"))
        precondition((try? Step("PRESS 1").checkIntent("Click Send", control: "Button Send")) == nil)
        precondition((try? Step("PRESS 1").checkIntent("Circle the button")) == nil)
        print("PASS")
    }
}
