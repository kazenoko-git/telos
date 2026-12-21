import SwiftUI
import Combine
import ScreenCaptureKit

@main struct Spacefall: App {
    var body: some Scene {
        Window("Telos Spacefall", id: "main") {
            Panel().onAppear { NSApp.activate(ignoringOtherApps: true) }
        }.defaultSize(width: 540, height: 650)
    }
}

struct Panel: View {
    @StateObject private var model = ScreenModel()
    let mint = Color(red: 0.52, green: 0.97, blue: 0.8)

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Image(systemName: "sparkles").foregroundStyle(mint)
                Text("Spacefall").font(.title.bold())
                Spacer()
                Text("TELOS   /   ON DEVICE").font(.caption.monospaced()).foregroundStyle(mint)
            }
            HStack {
                Button("Choose window…") { model.listWindows() }
                Button("Paste image") { model.paste() }.keyboardShortcut("v", modifiers: [.command,.shift])
                Spacer()
                Button("Clear") { model.reset() }
            }.disabled(model.job != nil)
            ZStack {
                RoundedRectangle(cornerRadius: 16).fill(.black.opacity(0.4))
                if let frame = model.frame {
                    Image(decorative: frame, scale: 1).resizable().scaledToFit().padding(8)
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "rectangle.dashed").font(.largeTitle)
                        Text("No screen shared")
                    }.foregroundStyle(.secondary)
                }
            }.frame(height: 205)
            Text(model.source.map(model.label) ?? (model.frame == nil ? "No source" : "Clipboard image"))
                .lineLimit(1).font(.caption.monospaced())
            TextField("What’s happening here?", text: $model.question)
                .textFieldStyle(.roundedBorder).disabled(model.job != nil)
                .onSubmit { if model.job == nil && (model.frame != nil || model.source != nil) { model.run(false) } }
            HStack {
                if model.job != nil {
                    ProgressView().controlSize(.small)
                    Button(model.watching ? "Stop watching" : "Cancel") { model.stop() }
                } else {
                    Button("Ask Spacefall") { model.run(false) }.buttonStyle(.borderedProminent)
                        .tint(mint).foregroundStyle(.black).disabled(model.frame == nil && model.source == nil)
                    Button("Watch changes") { model.run(true) }.disabled(model.source == nil)
                }
                Spacer()
                Text("AFM 3 Core Advanced").font(.caption).foregroundStyle(.secondary)
            }
            Text(model.status).font(.callout).foregroundStyle(mint).textSelection(.enabled)
            ScrollView {
                Text(model.answer).frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
            }.frame(minHeight: 95)
        }
        .padding(24).frame(minWidth: 480, minHeight: 610)
        .background(LinearGradient(colors: [Color(red: 0.12, green: 0.16, blue: 0.22), .black],
                                   startPoint: .topLeading, endPoint: .bottomTrailing))
        .preferredColorScheme(.dark)
        .onDisappear { model.stop() }
        .sheet(isPresented: $model.choosing) {
            VStack(alignment: .leading) {
                Text("Share one window").font(.title2.bold())
                Text("Spacefall reads this window when you ask or watch.")
                List(model.windows, id: \.windowID) { window in
                    Button(model.label(window)) {
                        model.reset()
                        model.source = window
                        model.status = "Ready. Ask a question or start watching."
                        model.choosing = false
                    }.buttonStyle(.link)
                }
                Button("Cancel") { model.choosing = false }
            }.padding().frame(width: 460, height: 400)
        }
    }

}

@MainActor final class ScreenModel: ObservableObject {
    @Published var windows: [SCWindow] = []
    @Published var source: SCWindow?
    @Published var frame: CGImage?
    @Published var question = ""
    @Published var answer = ""
    @Published var status = "Choose a window or paste an image."
    @Published var job: Task<Void, Never>?
    @Published var watching = false
    @Published var choosing = false
    func label(_ w: SCWindow) -> String {
        "\(w.owningApplication?.applicationName ?? "App")  ·  \(w.title ?? "")"
    }

    func reset() {
        source = nil
        frame = nil
        answer = ""
        question = ""
        windows = []
        status = "Choose a window or paste an image."
    }

    func paste() {
        guard let image = NSImage(pasteboard: .general)?.cgImage(forProposedRect: nil, context: nil, hints: nil)
        else { status = "Copy an image first."; return }
        reset()
        frame = image
        status = "Image ready. Ask a question."
    }

    func listWindows() {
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
        job?.cancel()
        job = nil
        watching = false
        status = "Stopped."
    }

    func run(_ watch: Bool) {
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
                        let result = try await Vision.answer(frame, question: question.isEmpty ? fallback : question, previous: prior)
                        try Task.checkCancellation()
                        answer = result
                        prior = result
                        last = sig
                    }
                    status = watch ? "Watching for changes every 3 seconds…" : "Done."
                    if watch { try await Task.sleep(for: .seconds(3)) }
                } while watch
            } catch {
                if !Task.isCancelled { status = error.localizedDescription }
            }
        }
    }
}
