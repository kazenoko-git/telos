import Speech
import AVFoundation

@MainActor final class Voice {
    private let engine = AVAudioEngine()
    private var task: SFSpeechRecognitionTask?
    private var generation = UUID()

    func stop() {
        generation = UUID()
        if task != nil {
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
            task?.cancel()
            task = nil
        }
    }

    func start(update: @escaping (String) -> Void, finish: @escaping (String) -> Void) async throws {
        stop()
        let id = generation
        let auth = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
        }
        guard generation == id else { return }
        guard auth == .authorized, await AVCaptureDevice.requestAccess(for: .audio) else {
            throw Failure("Allow microphone and speech recognition in System Settings.")
        }
        guard generation == id else { return }
        guard let recognizer = SFSpeechRecognizer(), recognizer.isAvailable,
              recognizer.supportsOnDeviceRecognition else {
            throw Failure("On-device dictation is unavailable for this language.")
        }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw Failure("No microphone available.") }
        try input.__installTap(onBus: 0, bufferSize: 1024, format: format, error: ()) { buffer, _ in
            request.append(buffer)
        }
        task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            let text = result?.bestTranscription.formattedString
            let done = result?.isFinal == true || error != nil
            let message = error?.localizedDescription ?? ""
            Task { @MainActor in
                guard let self, self.generation == id else { return }
                if let text { update(text) }
                if done { self.stop(); finish(message) }
            }
        }
        do { try engine.start() } catch { stop(); throw error }
    }
}
