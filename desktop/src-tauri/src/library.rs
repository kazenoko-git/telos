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
        // A Hugging Face model in shards, and the changes a fine-tune saves beside its base.
        || name == "model.safetensors.index.json" || name == "model.adapter.safetensors"
        || (name.starts_with("model-") && name.ends_with(".safetensors"))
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
    // A Hugging Face model: its family and shape, and the repository it was downloaded from.
    if let Some(family) = config["model_type"].as_str().filter(|family| *family != "telos") {
        found["family"] = json!(family);
        for (key, value) in [("layers", &config["num_hidden_layers"]), ("width", &config["hidden_size"])] {
            if value.is_u64() { found[key] = value.clone(); }
        }
        if config["posttrain"].is_object() { found["adapter"] = json!(true); }
    }
    let marker = dir.join("telos-download.json");
    if let Some(repo) = fs::read(&marker).ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .and_then(|marker| marker["repo"].as_str().map(str::to_owned)) {
        found["name"] = json!(repo.rsplit('/').next().unwrap_or(&repo));
        found["hub"] = json!(repo);
    }
    if config["data"]["synthetic"] == json!(true) { found["practice"] = json!(true); }
    // Where it came from, for the line under its name in the Playground: the data it trained on,
    // what it was fine-tuned from, and whether that is one of the Hub's test models with random weights.
    let stem = |path: &str| Path::new(path).file_stem().map(|stem| stem.to_string_lossy().into_owned());
    if let Some(data) = config["data"]["train_path"].as_str().and_then(stem) { found["trainedOn"] = json!(data); }
    let mut origin = found["hub"].as_str().unwrap_or_default().to_owned();
    if let Some(source) = config["posttrain"]["source_checkpoint"].as_str() {
        let folder = Path::new(source).parent().and_then(Path::file_name)
            .map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
        found["tuned"] = json!({ "method": config["posttrain"]["method"], "steps": config["posttrain"]["step"],
                                 "base": folder.split_once("--").map_or(folder.as_str(), |(_, name)| name),
                                 "basePath": Path::new(source).parent().map(|dir| dir.to_string_lossy()) });
        origin = folder.replacen("--", "/", 1);
    }
    let fixture = ["trl-internal-testing/", "hf-internal-testing/"].iter().any(|owner| origin.starts_with(owner))
        || config["hidden_size"].as_u64().is_some_and(|width| width < 64);
    if fixture { found["testModel"] = json!(true); }
    // The shape and training length, for the picker's preview.
    for (key, value) in [("layers", &config["model"]["n_layers"]), ("width", &config["model"]["d_model"]),
                         ("vocab", &config["model"]["vocab_size"]), ("steps", &config["training"]["max_steps"])] {
        if value.is_u64() { found[key] = value.clone(); }
    }
}

// A token file's sidecar says how many tokens it holds; text shows its first line.
fn describe_file(path: &Path, kind: &str, found: &mut Value) {
    if kind == "tokens" {
        let meta = path.with_extension("bin.json");
        let small = meta.metadata().is_ok_and(|meta| meta.len() < 1 << 16);
        if let Some(info) = small.then(|| fs::read(&meta).ok()).flatten()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok()) {
            for key in ["total_tokens", "vocab_size"] {
                if info[key].is_u64() { found[key] = info[key].clone(); }
            }
        }
    } else if kind == "text" || kind == "jsonl" {
        use std::io::Read;
        let mut head = vec![0u8; if kind == "jsonl" { 8192 } else { 240 }];
        let read = fs::File::open(path).and_then(|mut file| file.read(&mut head)).unwrap_or(0);
        let text = String::from_utf8_lossy(&head[..read]);
        if let Some(line) = text.lines().map(str::trim).find(|line| !line.is_empty()) {
            let example = (kind == "jsonl").then(|| serde_json::from_str::<Value>(line).ok()).flatten()
                .and_then(|row| example_preview(&row));
            found["example"] = json!(example.is_some());
            found["preview"] = json!(example.unwrap_or_else(|| line.chars().take(90).collect()));
        }
    }
}

// A training example as a person reads it: "Q: What colour is the sky? → Blue".
fn example_preview(row: &Value) -> Option<String> {
    let said = |value: &Value| value.as_str().map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "));
    let field = |keys: &[&str]| keys.iter().find_map(|key| said(&row[*key]).filter(|text| !text.is_empty()));
    // A prompt already written as "Q: … A:" loses those labels, so they are not said twice.
    let bare = |text: String| {
        let text = text.trim();
        let text = ["Q:", "Question:"].iter().find_map(|label| text.strip_prefix(label)).unwrap_or(text).trim();
        ["A:", "Answer:"].iter().find_map(|label| text.strip_suffix(label)).unwrap_or(text).trim().to_string()
    };
    let (asked, answer) = if let Some(turns) = row["messages"].as_array() {
        let by = |role: &str| turns.iter().find(|turn| turn["role"] == role).and_then(|turn| said(&turn["content"]));
        (by("user"), by("assistant"))
    } else {
        (field(&["prompt", "instruction", "question", "input"]), field(&["response", "completion", "chosen", "answer", "output"]))
    };
    let clip = |text: String, most: usize| if text.chars().count() > most {
        format!("{}…", text.chars().take(most - 1).collect::<String>().trim_end())
    } else { text };
    match (asked.map(bare).filter(|text| !text.is_empty()), answer) {
        (Some(asked), Some(answer)) => Some(format!("Q: {} → {}", clip(asked, 60), clip(answer, 40))),
        (Some(asked), None) => Some(format!("Q: {}", clip(asked, 90))),
        _ => field(&["text"]).map(|text| clip(text, 90)),
    }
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
                if meta.len() > 0 {
                    let mut found = item(kind, &entry.path(), meta.len(), modified(&meta));
                    describe_file(&entry.path(), kind, &mut found);
                    items.push(found);
                }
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

fn clip(value: &Value, limit: usize) -> Value {
    value.as_str().map_or_else(|| value.clone(), |text| {
        let mut chars = text.chars();
        let head: String = chars.by_ref().take(limit).collect();
        json!(if chars.next().is_some() { head + "…" } else { head })
    })
}

// A scores file, cut down to what the result panel shows: each track's summary and its first
// answers, so a 512-question file never crosses to the page whole.
fn results_summary(found: &Value) -> Value {
    // A comparison is written already clipped for showing; only the number of cases is capped.
    if found["schema"] == "telos.desktop.comparison.v1" {
        let mut shown = found.clone();
        if let Some(cases) = shown["cases"].as_object_mut() {
            for rows in cases.values_mut() {
                if let Some(rows) = rows.as_array_mut() { rows.truncate(200); }
            }
        }
        return shown;
    }
    let mut tracks = serde_json::Map::new();
    for (name, track) in found["tracks"].as_object().into_iter().flatten() {
        let records: Vec<Value> = track["records"].as_array().into_iter().flatten().take(6).map(|record| json!({
            "case": record["case_id"], "category": record["category"],
            "prompt": clip(&record["prompt"], 600), "answer": clip(&record["raw_completion"], 240),
            "correct": record["grade"]["answer_correct"], "outcome": record["grade"]["outcome"],
        })).collect();
        tracks.insert(name.clone(), json!({ "summary": track["summary"], "records": records }));
    }
    // Other suites keep their top-level numbers and words.
    let scalars: serde_json::Map<String, Value> = found.as_object().into_iter().flatten()
        .filter(|(_, value)| value.is_number() || value.is_string() || value.is_boolean())
        .take(40).map(|(key, value)| (key.clone(), clip(value, 200))).collect();
    json!({ "suite": found["suite"], "note": found["display_note"], "tracks": tracks, "values": scalars })
}

#[tauri::command]
pub async fn read_results(path: String) -> Result<Value, String> {
    let root = crate::tools::workspace()?;
    tauri::async_runtime::spawn_blocking(move || {
        let path = root.join(path.trim());
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") { return Err("Scores are saved as .json".into()); }
        let meta = fs::metadata(&path).map_err(|_| "The scores file is not there any more.".to_string())?;
        if meta.len() > 64 << 20 { return Err("The scores file is too large to show.".into()); }
        let found: Value = serde_json::from_slice(&fs::read(&path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        Ok(results_summary(&found))
    }).await.map_err(|error| error.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_downloaded_hub_models() {
        let root = std::env::temp_dir().join(format!("telos-library-hub-{}", std::process::id()));
        let model = root.join("models/Qwen--Qwen3-0.6B");
        fs::create_dir_all(&model).unwrap();
        fs::write(model.join("config.json"), br#"{"model_type":"qwen3","num_hidden_layers":28,"hidden_size":1024}"#).unwrap();
        fs::write(model.join("model.safetensors.index.json"), b"{}").unwrap();
        fs::write(model.join("model-00001-of-00002.safetensors"), b"abc").unwrap();
        fs::write(model.join("model-00002-of-00002.safetensors"), b"de").unwrap();
        fs::write(model.join("telos-download.json"), br#"{"repo":"Qwen/Qwen3-0.6B"}"#).unwrap();
        let found = index(&root).into_iter().find(|item| item["kind"] == "checkpoint").unwrap();
        fs::remove_dir_all(&root).unwrap();
        assert_eq!((found["family"].as_str(), found["hub"].as_str(), found["layers"].as_u64()),
                   (Some("qwen3"), Some("Qwen/Qwen3-0.6B"), Some(28)));
        assert_eq!((found["bytes"].as_u64(), found["name"].as_str()), (Some(7), Some("Qwen3-0.6B")));
    }

    #[test]
    fn says_where_a_model_came_from() {
        let root = std::env::temp_dir().join(format!("telos-library-origin-{}", std::process::id()));
        let trained = root.join("checkpoints/ar-12m");
        let tuned = root.join("adapters/sft-tiny");
        for dir in [&trained, &tuned] { fs::create_dir_all(dir).unwrap(); }
        fs::write(trained.join("config.json"), br#"{"model":{"d_model":192},"training":{"max_steps":100},
            "data":{"train_path":"/w/data/tiny-shakespeare.bin"}}"#).unwrap();
        fs::write(trained.join("model.safetensors"), b"x").unwrap();
        fs::write(tuned.join("config.json"), br#"{"model_type":"llama","hidden_size":8,
            "posttrain":{"method":"sft","step":10,"source_checkpoint":"models/trl-internal-testing--tiny-Llama/model.safetensors"}}"#).unwrap();
        fs::write(tuned.join("model.adapter.safetensors"), b"x").unwrap();
        let items = index(&root);
        fs::remove_dir_all(&root).unwrap();
        let named = |name: &str| items.iter().find(|item| item["name"] == name).unwrap().clone();
        let (trained, tuned) = (named("ar-12m"), named("sft-tiny"));
        assert_eq!((trained["trainedOn"].as_str(), trained["steps"].as_u64(), trained["testModel"].as_bool()),
                   (Some("tiny-shakespeare"), Some(100), None));
        assert_eq!((tuned["tuned"]["base"].as_str(), tuned["tuned"]["steps"].as_u64(), tuned["testModel"].as_bool()),
                   (Some("tiny-Llama"), Some(10), Some(true)));
    }

    #[test]
    fn finds_checkpoint_folders_and_data_files() {
        let root = std::env::temp_dir().join(format!("telos-library-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("checkpoints/run")).unwrap();
        fs::create_dir_all(root.join("blueprint-x")).unwrap();
        fs::create_dir_all(root.join(".telos")).unwrap();
        fs::write(root.join("checkpoints/run/checkpoint_final.pt"), b"w").unwrap();
        fs::write(root.join("checkpoints/run/config.json"), br#"{"paradigm":"ar","data":{"synthetic":true},"model":{"n_layers":2,"d_model":64}}"#).unwrap();
        fs::write(root.join("checkpoints/run/checkpoint_final.resume.pt"), b"r").unwrap();
        fs::write(root.join("data.bin"), b"tokens").unwrap();
        fs::write(root.join("data.bin.json"), br#"{"total_tokens":3,"vocab_size":256}"#).unwrap();
        fs::write(root.join("story.txt"), b"\n  Once upon a time\nthe end").unwrap();
        fs::write(root.join("sft.jsonl"), b"{\"prompt\": \"What colour is the\\nsky?\", \"response\": \"Blue.\"}\n{}").unwrap();
        fs::write(root.join("evaluation.json"), b"{}").unwrap();
        fs::write(root.join("notes.json"), b"{}").unwrap();
        fs::write(root.join("blueprint-x/weights.pt"), b"w").unwrap();
        fs::write(root.join(".telos/hidden.bin"), b"x").unwrap();
        let mut kinds: Vec<String> = index(&root).iter()
            .map(|item| format!("{}:{}", item["kind"].as_str().unwrap(), item["name"].as_str().unwrap()))
            .collect();
        kinds.sort();
        assert_eq!(kinds, ["checkpoint:run", "jsonl:sft.jsonl", "results:evaluation.json", "text:story.txt", "tokens:data.bin"]);
        let found = index(&root);
        let by_name = |name: &str| found.iter().find(|item| item["name"] == name).unwrap().clone();
        assert_eq!((by_name("run")["layers"].as_u64(), by_name("run")["width"].as_u64()), (Some(2), Some(64)));
        assert_eq!(by_name("data.bin")["total_tokens"].as_u64(), Some(3));
        assert_eq!(by_name("story.txt")["preview"].as_str(), Some("Once upon a time"));
        assert_eq!(by_name("sft.jsonl")["preview"].as_str(), Some("Q: What colour is the sky? → Blue."));
        let chat = json!({"messages": [{"role": "system", "content": "Be kind"}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "x".repeat(80)}]});
        assert_eq!(example_preview(&chat).unwrap(), format!("Q: Hi → {}…", "x".repeat(39)));
        assert_eq!(example_preview(&json!({"prompt": "Q: Sky colour?\nA:", "response": "Blue"})).unwrap(), "Q: Sky colour? → Blue");
        let run = index(&root).into_iter().find(|item| item["kind"] == "checkpoint").unwrap();
        assert_eq!((run["paradigm"].as_str(), run["practice"].as_bool()), (Some("ar"), Some(true)));
        let kinds: Vec<_> = ["checkpoints/run", "data.bin", "checkpoints", "nothing.bin"].iter().map(|p| path_kind(&root, p)).collect();
        assert_eq!(kinds, ["model", "file", "folder", "missing"]);
        let scores = json!({"suite": "document512", "tracks": {"direct_qa": {"summary": {"correct": 1, "attempted": 2},
            "records": [{"case_id": "a", "prompt": "x".repeat(700), "raw_completion": "4", "grade": {"answer_correct": true, "outcome": "correct"}}]}}});
        let compared = json!({"schema": "telos.desktop.comparison.v1", "cases": {"gsm8k": (0..300).map(|i| json!({"id": i})).collect::<Vec<_>>()}});
        assert_eq!(results_summary(&compared)["cases"]["gsm8k"].as_array().unwrap().len(), 200);
        let shown = results_summary(&scores);
        assert_eq!(shown["tracks"]["direct_qa"]["summary"]["correct"], 1);
        assert_eq!(shown["tracks"]["direct_qa"]["records"][0]["correct"], true);
        assert_eq!(shown["tracks"]["direct_qa"]["records"][0]["prompt"].as_str().unwrap().chars().count(), 601);
        fs::remove_dir_all(&root).unwrap();
    }
}
