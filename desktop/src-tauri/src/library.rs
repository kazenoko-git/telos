// The Library: what the user has made in the workspace, found by a bounded scan.
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

const MAX_DEPTH: usize = 5;
const MAX_ENTRIES: usize = 20_000;
const MAX_ITEMS: usize = 500;
// Folders that hold tooling, caches or Blueprint scratch weights rather than user work.
const SKIPPED: [&str; 5] = ["node_modules", "__pycache__", "target", "venv", "site-packages"];

fn modified(meta: &fs::Metadata) -> u64 {
    meta.modified().ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |since| since.as_millis() as u64)
}

fn is_checkpoint_file(name: &str) -> bool {
    name == "checkpoint_final.pt" || name == "model.safetensors"
        || (name.starts_with("checkpoint_step_") && name.ends_with(".pt") && !name.ends_with(".resume.pt"))
}

fn file_kind(name: &str) -> Option<&'static str> {
    let lower = name.to_ascii_lowercase();
    let (stem, ext) = lower.rsplit_once('.')?;
    match ext {
        "bin" => Some("tokens"),
        "jsonl" => Some("jsonl"),
        "txt" => Some("text"),
        "yaml" | "yml" => Some("config"),
        "json" if ["eval", "result", "report", "benchmark"].iter().any(|word| stem.contains(word)) => Some("results"),
        _ => None,
    }
}

fn item(kind: &str, path: &Path, bytes: u64, modified: u64) -> Value {
    json!({
        "kind": kind,
        "path": path.to_string_lossy(),
        "name": path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default(),
        "bytes": bytes,
        "modified": modified,
    })
}

// What the tools need to know before offering a checkpoint: its objective, and whether
// it was a practice run on random tokens, which saves no tokenizer.
fn describe_checkpoint(dir: &Path, found: &mut Value) {
    let config = dir.join("config.json");
    let small = config.metadata().is_ok_and(|meta| meta.len() < 1 << 20);
    let Some(config) = small.then(|| fs::read(&config).ok()).flatten()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok()) else { return };
    if let Some(paradigm) = config["paradigm"].as_str() { found["paradigm"] = json!(paradigm); }
    if config["data"]["synthetic"] == json!(true) { found["practice"] = json!(true); }
}

fn scan(dir: &Path, depth: usize, seen: &mut usize, items: &mut Vec<Value>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut checkpoint: Option<(u64, u64)> = None;
    let mut folders = Vec::new();
    for entry in entries.flatten() {
        *seen += 1;
        if *seen > MAX_ENTRIES { return; }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') { continue; }
        // Do not follow links: they can leave the workspace or loop.
        let Ok(meta) = entry.path().symlink_metadata() else { continue };
        if meta.is_dir() {
            if !SKIPPED.contains(&name.as_str()) && !name.starts_with("blueprint-") { folders.push(entry.path()); }
        } else if meta.is_file() {
            if is_checkpoint_file(&name) {
                let (bytes, time) = checkpoint.unwrap_or((0, 0));
                checkpoint = Some((bytes + meta.len(), time.max(modified(&meta))));
            } else if let Some(kind) = file_kind(&name) {
                if meta.len() > 0 { items.push(item(kind, &entry.path(), meta.len(), modified(&meta))); }
            }
        }
    }
    // A checkpoint is the folder: Generate, Serve, Evaluate and Post-train all accept it.
    if let Some((bytes, time)) = checkpoint {
        let mut found = item("checkpoint", dir, bytes, time);
        describe_checkpoint(dir, &mut found);
        items.push(found);
    }
    if depth < MAX_DEPTH {
        for folder in folders { scan(&folder, depth + 1, seen, items); }
    }
}

pub fn index(root: &Path) -> Vec<Value> {
    let mut items = Vec::new();
    let mut seen = 0;
    scan(root, 0, &mut seen, &mut items);
    items.sort_by_key(|item| std::cmp::Reverse(item["modified"].as_u64().unwrap_or(0)));
    items.truncate(MAX_ITEMS);
    items
}

#[tauri::command]
pub async fn list_library() -> Result<Value, String> {
    let root = crate::tools::workspace()?;
    tauri::async_runtime::spawn_blocking(move || json!({
        "workspace": root.to_string_lossy(),
        "items": index(&root),
    })).await.map_err(|error| error.to_string())
}

// What is at each path, read before a run so the form can say what is missing in plain words:
// "missing", "file" or "folder", plus "model" for a folder that holds saved weights.
fn path_kind(root: &Path, path: &str) -> &'static str {
    let expanded = match path.strip_prefix("~/") {
        Some(rest) => std::env::var_os("HOME").map_or_else(|| Path::new(path).to_path_buf(), |home| Path::new(&home).join(rest)),
        None => root.join(path),
    };
    match fs::metadata(&expanded) {
        Ok(meta) if meta.is_dir() => {
            let weights = fs::read_dir(&expanded).into_iter().flatten().flatten()
                .any(|entry| is_checkpoint_file(&entry.file_name().to_string_lossy()));
            if weights { "model" } else { "folder" }
        }
        Ok(_) => "file",
        Err(_) => "missing",
    }
}

#[tauri::command]
pub fn path_kinds(paths: Vec<String>) -> Result<Vec<&'static str>, String> {
    let root = crate::tools::workspace()?;
    Ok(paths.iter().take(32).map(|path| path_kind(&root, path.trim())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_checkpoint_folders_and_data_files() {
        let root = std::env::temp_dir().join(format!("telos-library-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("checkpoints/run")).unwrap();
        fs::create_dir_all(root.join("blueprint-x")).unwrap();
        fs::create_dir_all(root.join(".telos")).unwrap();
        fs::write(root.join("checkpoints/run/checkpoint_final.pt"), b"w").unwrap();
        fs::write(root.join("checkpoints/run/config.json"), br#"{"paradigm":"ar","data":{"synthetic":true}}"#).unwrap();
        fs::write(root.join("checkpoints/run/checkpoint_final.resume.pt"), b"r").unwrap();
        fs::write(root.join("data.bin"), b"tokens").unwrap();
        fs::write(root.join("sft.jsonl"), b"{}").unwrap();
        fs::write(root.join("evaluation.json"), b"{}").unwrap();
        fs::write(root.join("notes.json"), b"{}").unwrap();
        fs::write(root.join("blueprint-x/weights.pt"), b"w").unwrap();
        fs::write(root.join(".telos/hidden.bin"), b"x").unwrap();
        let mut kinds: Vec<String> = index(&root).iter()
            .map(|item| format!("{}:{}", item["kind"].as_str().unwrap(), item["name"].as_str().unwrap()))
            .collect();
        kinds.sort();
        assert_eq!(kinds, ["checkpoint:run", "jsonl:sft.jsonl", "results:evaluation.json", "tokens:data.bin"]);
        let run = index(&root).into_iter().find(|item| item["kind"] == "checkpoint").unwrap();
        assert_eq!((run["paradigm"].as_str(), run["practice"].as_bool()), (Some("ar"), Some(true)));
        let kinds: Vec<_> = ["checkpoints/run", "data.bin", "checkpoints", "nothing.bin"].iter().map(|p| path_kind(&root, p)).collect();
        assert_eq!(kinds, ["model", "file", "folder", "missing"]);
        fs::remove_dir_all(&root).unwrap();
    }
}
