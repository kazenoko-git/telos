import Foundation
import FoundationModels
actor Barrier {
 let target: Int
 var waiting: [CheckedContinuation<Void, Never>] = []
 init(_ n: Int) { target = n }
 func arrive() async {
  await withCheckedContinuation { continuation in
   waiting.append(continuation)
   if waiting.count == target { let all = waiting; waiting = []; for c in all { c.resume() } }
  }
 }
}
struct Result: Codable, Sendable {
 let id: Int; let tokens: Int; let elapsed: Double; let ttft: Double?; let decodeTokensPerSecond: Double?; let error: String?
}
struct Batch: Codable {
 let concurrency: Int; let variant: String; let contextSize: Int; let lowPower: Bool; let thermal: Int
 let wallSeconds: Double; let aggregateTokensPerSecond: Double; let results: [Result]
}
func now() -> Double { ProcessInfo.processInfo.systemUptime }
@main struct Benchmark {
 static func main() async {
  let n = Int(CommandLine.arguments.dropFirst().first ?? "1") ?? 1
  let model = SystemLanguageModel.default
  let gate = Barrier(n)
  let start = now()
  let results = await withTaskGroup(of: Result.self, returning: [Result].self) { group in
   for id in 0..<n {
    group.addTask {
     let session = LanguageModelSession(model: model, instructions: "Provide the requested content directly.")
     await gate.arrive()
     let began = now()
     var first: Double? = nil
     var firstCount = 0
     var tokens = 0
     do {
      let prompt = "Explain how a hash table works, including collisions and resizing. Write a detailed technical explanation of at least 600 words. Example identifier: sample_\(id)."
      for try await snap in session.streamResponse(to: prompt, options: GenerationOptions(temperature: 0, maximumResponseTokens: 192)) {
       let count = snap.usage.output.totalTokenCount
       if first == nil && !snap.content.isEmpty { first = now(); firstCount = count }
       tokens = count
      }
      let end = now()
      return Result(id: id, tokens: tokens, elapsed: end-began, ttft: first.map{$0-began}, decodeTokensPerSecond: first.flatMap { end > $0 ? Double(max(0,tokens-firstCount))/(end-$0) : nil }, error: nil)
     } catch {
      return Result(id:id,tokens:tokens,elapsed:now()-began,ttft:first.map{$0-began},decodeTokensPerSecond:nil,error:String(reflecting:error))
     }
    }
   }
   var all:[Result] = []
   for await r in group { all.append(r) }
   return all.sorted{$0.id < $1.id}
  }
  let wall = now()-start
  let batch = Batch(concurrency:n,variant:model.variant.displayName,contextSize:model.contextSize,lowPower:ProcessInfo.processInfo.isLowPowerModeEnabled,thermal:ProcessInfo.processInfo.thermalState.rawValue,wallSeconds:wall,aggregateTokensPerSecond:Double(results.reduce(0){$0+$1.tokens})/wall,results:results)
  if let data = try? JSONEncoder().encode(batch) { print(String(decoding:data,as:UTF8.self)) }
 }
}
