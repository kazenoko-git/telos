import AppKit

@main struct DesktopSmoke {
    @MainActor static func main() async throws {
        if let pid = CommandLine.arguments.dropFirst().first.flatMap(Int32.init),
           let app = NSRunningApplication(processIdentifier: pid) {
            let screen = try Desktop(app)
            print(screen.context)
            guard let field = screen.targets.first(where: { $0.verbs.contains("SET") && $0.value == "Spacefall fixture" }),
                  let button = screen.targets.first(where: { $0.label.contains("Continue fixture") })
            else { throw Failure("Missing fixture") }
            try screen.validate()
            try field.perform(Step("SET 0 Luna"))
            precondition(string(field.element,"AXValue") == "Luna")
            precondition((try? field.perform(Step("SET 0 Unexpected"))) == nil)
            let next = try await Planner.next(goal: "Click Continue fixture", context: screen.context, history: "")
            guard next.verb == "PRESS", screen.targets.indices.contains(next.index),
                  CFEqual(screen.targets[next.index].element, button.element) else {
                throw Failure("AFM chose the wrong fixture control: \(next)")
            }
            try button.perform(next)
            try await Task.sleep(for: .milliseconds(350))
            precondition(string(field.element,"AXValue") == "Pressed")
            print("PASS")
            return
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let window = NSWindow(contentRect: CGRect(x: 80,y: 80,width: 330,height: 120),styleMask: [.titled],backing: .buffered,defer: false)
        window.title = "Spacefall fixture"
        let field = NSTextField(string: "Spacefall fixture")
        field.frame = CGRect(x: 20,y: 70,width: 280,height: 24)
        let button = NSButton(title: "Continue fixture",target: nil,action: nil)
        let handler = Handler(field)
        button.target = handler
        button.action = #selector(Handler.clicked)
        button.frame = CGRect(x: 20,y: 15,width: 180,height: 32)
        window.contentView?.addSubview(field)
        window.contentView?.addSubview(button)
        window.makeKeyAndOrderFront(nil)
        app.activate(ignoringOtherApps: true)
        withExtendedLifetime((handler,window)) { app.run() }
    }
}
class Handler: NSObject {
    let field: NSTextField
    init(_ field: NSTextField) { self.field = field }
    @objc func clicked() { field.stringValue = "Pressed" }
}
