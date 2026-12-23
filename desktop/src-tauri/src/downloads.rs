// Models downloading from the Hugging Face Hub, beside any running task: each one is a
// `telos.desktop_models download` process whose JSON progress lines go to its own log.
use crate::tools::workspace;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    env,
    fs::{self, File},
    io::Read,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::Mutex,
};
use tauri::State;

struct Download {
    child: Child,
    log: PathBuf,
}

#[derive(Default)]
pub struct Downloads(Mutex<HashMap<String, Download>>);

fn failure(error: impl ToString) -> String {
    error.to_string()
}

// Owner/name, the only shape the Hub gives a model.
pub fn repo_name(repo: &str) -> bool {
    let parts: Vec<_> = repo.split('/').collect();
    parts.len() == 2
        && parts.iter().all(|part| {
            !part.is_empty() && *part != "." && *part != ".."
                && part.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        })
}

// The last progress line a download wrote, with its process's fate.
fn state(download: &mut Download) -> Value {
    let mut text = String::new();
    let _ = File::open(&download.log).and_then(|mut file| file.read_to_string(&mut text));
    let last = text.lines().rev().find_map(|line| serde_json::from_str::<Value>(line).ok());
    let mut found = last.unwrap_or_else(|| json!({"state": "starting"}));
    match download.child.try_wait() {
        Ok(Some(status)) if !status.success() && found["state"] != "failed" => {
            let reason = text.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or("The download stopped.");
            found = json!({"state": "failed", "error": reason});
        }
        Ok(Some(_)) => {}
        Ok(None) if found["state"] == "done" => found["state"] = json!("downloading"),
        _ => {}
    }
    found
}

#[tauri::command]
pub fn model_download(action: String, repo: Option<String>, downloads: State<Downloads>) -> Result<Value, String> {
    let mut active = downloads.0.lock().map_err(failure)?;
    match action.as_str() {
        "start" => {
            let repo = repo.ok_or("Choose a model to download")?;
            if !repo_name(&repo) {
                return Err("Give a model as owner/name".into());
            }
            if let Some(download) = active.get_mut(&repo) {
                if download.child.try_wait().map_err(failure)?.is_none() {
                    return Ok(state(download));
                }
            }
            let workspace = workspace()?;
            let logs = workspace.join(".telos").join("downloads");
            fs::create_dir_all(&logs).map_err(failure)?;
            let log = logs.join(format!("{}.log", repo.replace('/', "--")));
            let file = File::create(&log).map_err(failure)?;
            let python = env::var_os("TELOS_PYTHON").unwrap_or_else(|| "python3".into());
            let child = Command::new(python)
                .args(["-m", "telos.desktop_models", "download", &repo])
                .current_dir(workspace)
                .env("PYTHONUNBUFFERED", "1")
                .stdin(Stdio::null())
                .stdout(file.try_clone().map_err(failure)?)
                .stderr(file)
                .spawn()
                .map_err(failure)?;
            active.insert(repo.clone(), Download { child, log });
            Ok(json!({"state": "starting", "repo": repo}))
        }
        "status" => Ok(Value::Object(
            active.iter_mut().map(|(repo, download)| (repo.clone(), state(download))).collect(),
        )),
        "cancel" => {
            let repo = repo.ok_or("Choose a download to cancel")?;
            if let Some(mut download) = active.remove(&repo) {
                let _ = download.child.kill();
                let _ = download.child.wait();
            }
            Ok(json!({"state": "cancelled"}))
        }
        _ => Err("Unknown download action".into()),
    }
}

// Downloads stop with the app; a half-written folder resumes on the next try.
pub fn on_exit(downloads: &Downloads) {
    if let Ok(mut active) = downloads.0.lock() {
        for (_, mut download) in active.drain() {
            let _ = download.child.kill();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_owner_and_name() {
        assert!(super::repo_name("Qwen/Qwen3-0.6B"));
        for repo in ["Qwen", "a/b/c", "../x", "a/..", "a/b;rm", "a/", " a/b"] {
            assert!(!super::repo_name(repo), "{repo}");
        }
    }
}
