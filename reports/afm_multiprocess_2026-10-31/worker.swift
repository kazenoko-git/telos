import Foundation
import FoundationModels
func emit(_ value: [String: Any]) {
 let data = try! JSONSerialization.data(withJSONObject:value,options:[.sortedKeys])
 print(String(decoding:data,as:UTF8.self));fflush(stdout)
}
func benchTime() -> Double { ProcessInfo.processInfo.systemUptime }
@main struct Worker {
 static func main() async {
  let model = SystemLanguageModel()
  let session = LanguageModelSession(model:model,instructions:"Provide the requested content directly.")
  let id = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "0"
  emit(["event":"ready","pid":ProcessInfo.processInfo.processIdentifier,"variant":model.variant.displayName,"contextSize":model.contextSize,"lowPower":ProcessInfo.processInfo.isLowPowerModeEnabled])
  guard readLine() == "go" else { return }
  emit(["event":"start","time":benchTime()])
  var tokens=0
  do {
   let prompt="Explain how a hash table works, including collisions and resizing. Write a detailed technical explanation of at least 600 words. Example identifier: sample_\(id)."
   for try await snap in session.streamResponse(to:prompt,options:GenerationOptions(temperature:0,maximumResponseTokens:192)) {
    let count=snap.usage.output.totalTokenCount
    if count > tokens && !snap.content.isEmpty { emit(["event":"chunk","time":benchTime(),"tokens":count]) }
    tokens=count
   }
   emit(["event":"end","time":benchTime(),"tokens":tokens,"thermal":ProcessInfo.processInfo.thermalState.rawValue,"variant":model.variant.displayName])
  } catch { emit(["event":"error","time":benchTime(),"tokens":tokens,"error":String(reflecting:error)]) }
 }
}
