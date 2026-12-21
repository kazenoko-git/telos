import AppKit
import ApplicationServices

func attribute(_ element: AXUIElement, _ key: String) -> CFTypeRef? {
    var result: CFTypeRef?
    AXUIElementCopyAttributeValue(element, key as CFString, &result)
    return result
}

func string(_ element: AXUIElement, _ key: String) -> String {
    attribute(element, key) as? String ?? ""
}

struct Target {
    let element: AXUIElement
    let label: String
    let verbs: [String]
    let value: String
    init?(_ e: AXUIElement) {
        let role = string(e,"AXRole")
        guard !role.isEmpty, string(e,"AXSubrole") != "AXSecureTextField" else { return nil }
        element = e
        var actions: CFArray?
        AXUIElementCopyActionNames(e, &actions)
        var options = ["SHOW"]
        if (actions as? [String])?.contains("AXPress") == true { options.append("PRESS") }
        var writable = DarwinBoolean(false)
        if ["AXTextArea","AXTextField","AXComboBox"].contains(role),
           AXUIElementIsAttributeSettable(e, "AXValue" as CFString, &writable) == .success,
           writable.boolValue { options.append("SET") }
        if role == "AXScrollArea", attribute(e,"AXVerticalScrollBar") != nil { options += ["UP","DOWN"] }
        value = string(e,"AXValue")
        let name = ["AXTitle","AXDescription","AXPlaceholderValue"].lazy.map { string(e,$0) }
            .first { !$0.isEmpty } ?? ""
        guard options.count > 1 || !name.isEmpty || !value.isEmpty else { return nil }
        verbs = options
        label = "\(role.dropFirst(2)) \(name.prefix(65)) \(value.prefix(120))"
            .replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespaces)
    }

    var rect: CGRect? {
        guard let pos = attribute(element,"AXPosition"), let size = attribute(element,"AXSize"),
              CFGetTypeID(pos) == AXValueGetTypeID(), CFGetTypeID(size) == AXValueGetTypeID() else { return nil }
        var p = CGPoint.zero, s = CGSize.zero
        guard AXValueGetValue(pos as! AXValue,.cgPoint,&p), AXValueGetValue(size as! AXValue,.cgSize,&s),
              s.width > 0, s.height > 0 else { return nil }
        return CGRect(origin: p, size: s)
    }

    func perform(_ step: Step) throws {
        guard verbs.contains(step.verb), let fresh = Target(element), fresh.label == label,
              fresh.value == value, fresh.verbs.contains(step.verb) else {
            throw Failure("The control changed. Ask again.")
        }
        let result: AXError
        switch step.verb {
        case "PRESS": result = AXUIElementPerformAction(element,"AXPress" as CFString)
        case "SET": result = AXUIElementSetAttributeValue(element,"AXValue" as CFString,step.text as CFString)
        case "UP","DOWN":
            guard let raw = attribute(element,"AXVerticalScrollBar"), CFGetTypeID(raw) == AXUIElementGetTypeID()
            else { throw Failure("No vertical scrollbar.") }
            let bar = raw as! AXUIElement
            let action = step.verb == "UP" ? "AXDecrement" : "AXIncrement"
            result = AXUIElementPerformAction(bar,action as CFString)
        default: throw Failure("Unsupported control.")
        }
        guard result == .success else { throw Failure("This app declined the action (\(result.rawValue)).") }
    }
}

struct Desktop {
    let app: NSRunningApplication
    let window: AXUIElement
    var targets = [Target]()
    var context: String

    init(_ app: NSRunningApplication) throws {
        self.app = app
        let root = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetMessagingTimeout(root, 0.25)
        guard let raw = attribute(root,"AXFocusedWindow"), CFGetTypeID(raw) == AXUIElementGetTypeID()
        else { throw Failure("No accessible window. Focus a window or use + to share an image.") }
        window = raw as! AXUIElement
        context = "\(app.localizedName ?? "") — \(string(window,"AXTitle"))\n"
        var queue = [window]
        var i = 0
        let deadline = Date().addingTimeInterval(1.5)
        while i < queue.count && i < 220 && context.count < 6100 && Date() < deadline {
            let e = queue[i]
            i += 1
            if string(e,"AXSubrole") == "AXSecureTextField" { continue }
            if let t = Target(e) {
                context += "\(targets.count) \(t.verbs.joined(separator: " ")) \(t.label)\n"
                targets.append(t)
            }
            if let children = attribute(e,"AXChildren") as? [AXUIElement] {
                queue += children.prefix(max(0, 220 - queue.count))
            }
        }
    }

    func validate() throws {
        let root = AXUIElementCreateApplication(app.processIdentifier)
        guard !app.isTerminated, let current = attribute(root,"AXFocusedWindow"), CFEqual(current,window)
        else { throw Failure("Window changed. Ask again.") }
    }
}

@MainActor final class Outline {
    private var panel: NSPanel?
    func hide() { panel?.orderOut(nil); panel = nil }
    func show(_ rect: CGRect) {
        hide()
        let y = (NSScreen.screens.first?.frame.height ?? 0) - rect.maxY
        let bounds = CGRect(x: rect.minX, y: y, width: rect.width, height: rect.height).insetBy(dx: -5,dy: -5)
        let p = NSPanel(contentRect: bounds, styleMask: [.borderless,.nonactivatingPanel], backing: .buffered, defer: false)
        p.backgroundColor = .clear
        p.isOpaque = false
        p.ignoresMouseEvents = true
        p.level = .floating
        p.hidesOnDeactivate = false
        p.contentView?.wantsLayer = true
        p.contentView?.layer?.cornerRadius = 9
        p.contentView?.layer?.borderWidth = 3
        p.contentView?.layer?.borderColor = NSColor.systemMint.cgColor
        p.orderFrontRegardless()
        panel = p
    }
}
