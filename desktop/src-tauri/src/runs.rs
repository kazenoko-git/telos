// Saved run records: one small JSON file per run under the workspace, written by the frontend.
use serde_json::Value;
use std::{fs, path::PathBuf};

const MAX_RECORD_BYTES: usize = 512 * 1024;
const MAX_LISTED: usize = 200;

fn runs_dir() -> Result<PathBuf, String> {
    let dir = crate::tools::workspace()?.join(".telos").join("runs");
    fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
    Ok(dir)
}

// Ids become file names, so allow only a short, safe alphabet.
fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len()) && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

#[tauri::command]
pub fn save_run(record: Value) -> Result<(), String> {
    let id = record
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| valid_id(id))
        .ok_or("Run records need a short id of letters, digits and dashes.")?
        .to_owned();
    let text = serde_json::to_string(&record).map_err(|error| error.to_string())?;
    if text.len() > MAX_RECORD_BYTES {
        return Err("Run record is too large to save.".into());
    }
    let dir = runs_dir()?;
    // Write then rename so a crash never leaves a half-written record.
    let partial = dir.join(format!("{id}.json.partial"));
    fs::write(&partial, text).map_err(|error| error.to_string())?;
    fs::rename(&partial, dir.join(format!("{id}.json"))).map_err(|error| error.to_string())
}

#[tauri::command]
pub fn list_runs() -> Result<Vec<Value>, String> {
    let mut runs: Vec<Value> = fs::read_dir(runs_dir()?)
        .map_err(|error| error.to_string())?
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .filter_map(|entry| fs::read_to_string(entry.path()).ok())
        .filter_map(|text| serde_json::from_str::<Value>(&text).ok())
        .filter(Value::is_object)
        .collect();
    let started = |run: &Value| run.get("started").and_then(Value::as_f64).unwrap_or(0.0);
    runs.sort_by(|a, b| started(b).total_cmp(&started(a)));
    runs.truncate(MAX_LISTED);
    Ok(runs)
}

#[cfg(test)]
mod tests {
    use super::valid_id;

    #[test]
    fn ids_cannot_escape_the_runs_folder() {
        assert!(valid_id("run-1798033259416-ab12"));
        for bad in ["", "../x", "a/b", "a.json", "a b", &"x".repeat(65)] {
            assert!(!valid_id(bad), "{bad:?} should be rejected");
        }
    }
}
