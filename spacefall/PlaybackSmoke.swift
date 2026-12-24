import AppKit

@main struct PlaybackSmoke {
    @MainActor static func main() async throws {
        precondition(Playback.matches("Play the video that is paused on firefox"))
        precondition(Playback.matches("Please resume the paused video in Firefox."))
        precondition(!Playback.matches("Why doesn't Firefox play the video?"))
        precondition(!Playback.matches("Play the video on Safari"))
        precondition(Playback.state("Play (k)") == "paused")
        precondition(Playback.state("Play all") == nil)
        precondition(Playback.state("Pause (k)") == "playing")
        guard CommandLine.arguments.contains("--live") else { print("PASS"); return }
        let app = try Playback.firefox()
        let root = AXUIElementCreateApplication(app.processIdentifier)
        guard let window = attribute(root,"AXFocusedWindow") else { throw Failure("No Firefox window") }
        let buttons = try await Playback.buttons(in: window as! AXUIElement)
        print("Firefox player controls:", buttons.map(\.state))
        precondition(!buttons.isEmpty)
    }
}
