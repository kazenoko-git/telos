import AppKit
@main struct AgentSmoke {
    static func main() async throws {
        for bad in ["RUN ls", "PRESS -1", "SET 2", "PRESS 1 extra"] {
            precondition((try? Step(bad)) == nil)
        }
        let context = "Demo window\n0 PRESS Cancel\n1 SET Name\n2 PRESS Continue\n3 DOWN UP Results"
        for (goal, expected) in [("Click Continue","PRESS 2"),("Enter Luna in Name","SET 1 Luna"),("Open Calculator","OPEN Calculator"),("Show me where Cancel is","SHOW 0")] {
            guard let step = try? await Planner.next(goal: goal, context: context, history: "") else { continue }
            let match = step == (try Step(expected))
            print(goal, step, match)
        }
    }
}
