import AppKit

@main struct Smoke {
    static func main() async throws {
        let ctx = CGContext(data: nil, width: 640, height: 400, bitsPerComponent: 8,
            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(CGColor.white)
        ctx.fill(CGRect(x: 0, y: 0, width: 640, height: 400))
        let blank = Vision.signature(ctx.makeImage()!)
        ctx.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        ctx.fillEllipse(in: CGRect(x: 200, y: 80, width: 240, height: 240))
        let image = ctx.makeImage()!
        let sig = Vision.signature(image)
        precondition(Vision.changed(blank, sig) && !Vision.changed(sig, sig))
        let result = try await Vision.answer(image, question: "What color and shape is centered here?", previous: "")
        print(result)
        precondition(result.lowercased().contains("red") && result.lowercased().contains("circle"))
    }
}
