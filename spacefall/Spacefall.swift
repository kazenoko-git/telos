import SwiftUI
import Combine
import ScreenCaptureKit

#if !AGENT_TEST
@main struct Spacefall: App {
    var body: some Scene {
        Window("Telos Spacefall", id: "main") {
            Panel().onAppear { NSApp.activate(ignoringOtherApps: true) }
        }
        .windowStyle(.hiddenTitleBar)
        .windowLevel(.floating)
        .windowResizability(.contentSize)
        .windowBackgroundDragBehavior(.enabled)
        .defaultPosition(.center)
    }
}

#endif

struct Panel: View {
    @StateObject private var model = ScreenModel()
    var attached: Bool { model.frame != nil || model.source != nil }
    var busy: Bool { model.job != nil }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 7) {
                Image(systemName: "sparkle").foregroundStyle(.mint)
                Text("Spacefall").fontWeight(.semibold)
                Spacer()
                if !attached {
                    Text(model.active?.localizedName ?? "On this Mac").foregroundStyle(.secondary)
                        .lineLimit(1).help("The last active app supplies controls when you submit a command.")
                }
                if model.pages.count > 1 {
                    Button { model.turn(-1) } label: { Image(systemName:"chevron.left") }
                        .disabled(model.page == 0).help("Previous page")
                    Text("\(model.page + 1)/\(model.pages.count)").monospacedDigit()
                    Button { model.turn(1) } label: { Image(systemName:"chevron.right") }
                        .disabled(model.page + 1 == model.pages.count).help("Next page")
                }
                if !model.pages.isEmpty {
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(model.pages.joined(), forType: .string)
                    } label: { Image(systemName:"doc.on.doc") }.buttonStyle(.plain).help("Copy reply")
                }
                if model.drawing {
                    Button("Erase", systemImage: "eraser") { model.erase() }
                        .buttonStyle(.plain).help("Clear drawing")
                }
                Menu {
                    Button("Choose window for visual questions…") { model.listWindows() }
                    Button("Paste image") { model.paste() }.keyboardShortcut("v", modifiers: [.command,.shift])
                    Divider()
                    Button("Clear session") { model.reset() }
                    Button("Accessibility settings…") {
                        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
                    }
                    Text("AFM 3 Core Advanced · Local")
                } label: { Image(systemName: "ellipsis.circle") }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                .disabled(busy || model.listening)
            }.font(.callout).padding(.leading, 70)
            if attached {
                HStack {
                    if let frame = model.frame {
                        Image(decorative: frame, scale: 1).resizable().scaledToFit().frame(maxWidth: 105,maxHeight: 68)
                    }
                    Text(model.source.map(model.label) ?? "Clipboard image").lineLimit(1)
                    Spacer()
                    if model.source != nil && !busy {
                        Button("Watch") { model.run(true) }.disabled(model.listening)
                    }
                    Button { model.reset(keepQuestion: true) } label: { Image(systemName:"xmark.circle.fill") }
                        .buttonStyle(.plain).help("Remove attachment")
                }
            }
            if !model.status.isEmpty || model.listening {
                Text(model.listening ? "Listening on this Mac…" : model.status)
                    .font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
            }
            HStack(spacing: 12) {
                Image(systemName: "waveform").font(.title2.weight(.medium))
                    .foregroundStyle(LinearGradient(colors: [.mint,.cyan,.indigo],startPoint:.leading,endPoint:.trailing))
                    .symbolEffect(.variableColor, isActive: model.listening || busy)
                TextField(attached ? "Ask about this image" : "What should I do?", text: $model.question, axis:.vertical)
                    .font(.system(size: 17)).textFieldStyle(.plain).lineLimit(1...4)
                    .onSubmit { model.submit() }
                    .onKeyPress(.return) { model.submit(); return .handled }
                Button { model.dictate() } label: {
                    Image(systemName: model.listening ? "mic.fill" : "mic").font(.title3)
                        .foregroundStyle(model.listening ? Color.red : Color.primary)
                }.buttonStyle(.plain).help("Dictate or interrupt")
                Button { if busy { model.stop() } else { model.submit() } } label: {
                    Image(systemName: busy ? "stop.circle.fill" : "arrow.up.circle.fill").font(.system(size: 29))
                }.buttonStyle(.plain).disabled(!busy && !attached && model.question.isEmpty)
                    .help(busy ? "Stop" : "Submit")
            }.padding(.horizontal, 14).padding(.vertical, 10)
                .background(.primary.opacity(0.06),in: RoundedRectangle(cornerRadius: 20))
        }
        .padding(.horizontal,14).padding(.bottom,14).padding(.top,8).frame(width: 472)
        .containerBackground(.ultraThinMaterial, for: .window)
        .ignoresSafeArea(.container,edges:.top)
        .padding(.bottom, -32) // Hidden title bar still contributes to the scene fitting height.
        .onExitCommand { model.stop() }
        .onDisappear { model.stop() }
        .onReceive(NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.didActivateApplicationNotification)) { note in
            if let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
               app.activationPolicy == .regular, app.processIdentifier != ProcessInfo.processInfo.processIdentifier {
                model.active = app
            }
        }
        .sheet(isPresented: $model.choosing) {
            VStack(alignment: .leading) {
                Text("Share one window").font(.title2.bold())
                Text("Spacefall reads this window when you ask or watch.")
                List(model.windows, id: \.windowID) { window in
                    Button(model.label(window)) {
                        model.reset(keepQuestion: true)
                        model.source = window
                        model.status = ""
                        model.choosing = false
                    }.buttonStyle(.link)
                }
                Button("Cancel") { model.choosing = false }
            }.padding().frame(width: 460, height: 400)
        }
    }

}

@MainActor final class ScreenModel: ObservableObject {
    @Published var active: NSRunningApplication?
    @Published var listening = false
    let outline = Outline()
    let ink = Ink()
    @Published var drawing = false

    @Published private(set) var pages = [String]()
    @Published private(set) var page = 0
    private var replyScreen: NSScreen?

    func reply(_ text: String) throws {
        guard let screen = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) })
            ?? NSScreen.main else { throw Failure("No screen available.") }
        let parts = ink.pages(text, on: screen)
        guard let first = parts.first else { throw Failure("Empty reply.") }
        try ink.draw(first, replyScreen: screen)
        replyScreen = screen
        page = 0
        pages = parts
        drawing = true
    }

    func turn(_ delta: Int) {
        let next = page + delta
        guard pages.indices.contains(next) else { return }
        do {
            try ink.draw(pages[next], replyScreen: replyScreen)
            page = next
        } catch { status = error.localizedDescription }
    }

    func erase() {
        pages = []
        page = 0
        replyScreen = nil
        ink.clear()
        drawing = false
    }
    let voice = Voice()
    var history = ""
    var steps = 0
    var goal = ""
    @Published var windows: [SCWindow] = []
    @Published var source: SCWindow?
    @Published var frame: CGImage?
    @Published var question = ""
    @Published var status = ""
    @Published var job: Task<Void, Never>?
    @Published var watching = false
    @Published var choosing = false
    func label(_ w: SCWindow) -> String {
        "\(w.owningApplication?.applicationName ?? "App")  ·  \(w.title ?? "")"
    }

    func reset(keepQuestion: Bool = false) {
        stop()
        history = ""
        goal = ""
        source = nil
        frame = nil
        if !keepQuestion { question = "" }
        windows = []
        status = ""
    }

    func paste() {
        guard let image = NSImage(pasteboard: .general)?.cgImage(forProposedRect: nil, context: nil, hints: nil)
        else { status = "Copy an image first."; return }
        reset(keepQuestion: true)
        frame = image
        status = ""
    }

    func listWindows() {
        status = ""
        job = Task { @MainActor in
            defer { if !Task.isCancelled { job = nil } }
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
                try Task.checkCancellation()
                windows = content.windows.filter {
                    $0.windowLayer == 0 && $0.owningApplication?.processID != ProcessInfo.processInfo.processIdentifier
                    && $0.frame.width > 80 && $0.frame.height > 80
                }
                choosing = !windows.isEmpty
                if windows.isEmpty { status = "No other windows available." }
            } catch {
                if !Task.isCancelled { status = "Check Screen Recording permission or paste an image. \(error.localizedDescription)" }
            }
        }
    }

    func stop() {
        voice.stop()
        listening = false
        outline.hide()
        erase()
        job?.cancel()
        job = nil
        watching = false
        status = ""
    }

    func run(_ watch: Bool) {
        erase()
        watching = watch
        job = Task { @MainActor in
            defer { if !Task.isCancelled { job = nil; watching = false } }
            var last = [UInt8]()
            var prior = ""
            do {
                try Vision.check()
                repeat {
                    try Task.checkCancellation()
                    if let source {
                        let filter = SCContentFilter(desktopIndependentWindow: source)
                        let config = SCStreamConfiguration()
                        let size = filter.contentRect.size
                        let scale = min(2, 1600 / max(1, size.width, size.height))
                        config.width = max(1, Int(size.width * scale))
                        config.height = max(1, Int(size.height * scale))
                        config.showsCursor = false
                        let shot = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
                        try Task.checkCancellation()
                        frame = shot
                    }
                    guard let frame else { return }
                    let sig = Vision.signature(frame)
                    if Vision.changed(last, sig) {
                        status = "Reading locally…"
                        let fallback = prior.isEmpty ? "Summarize this image." : "What changed since the prior observation?"
                        if !watch && Ink.requested(question) {
                            let text = try await Ink.content(question, context: "", image: frame)
                            try Task.checkCancellation()
                            try reply(text)
                            status = ""
                            return
                        }
                        let result = try await Vision.answer(frame, question: question.isEmpty ? fallback : question, previous: prior)
                        try Task.checkCancellation()
                        try reply(result)
                        prior = result
                        last = sig
                    }
                    status = watch ? "Watching for changes every 3 seconds…" : ""
                    if watch { try await Task.sleep(for: .seconds(3)) }
                } while watch
            } catch {
                if !Task.isCancelled { status = error.localizedDescription }
            }
        }
    }
}
