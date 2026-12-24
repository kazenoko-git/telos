//! The Playground's model worker: one Python process that keeps models loaded.
//! Requests go to its stdin as JSON lines; its events come back over a channel to the page.

use serde_json::Value;
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::ipc::Channel;

#[derive(Default)]
pub struct Playground {
    worker: Mutex<Option<(Child, ChildStdin)>>,
    // The page listening now; a reloaded page takes over from the old one.
    listener: Arc<Mutex<Option<Channel<Value>>>>,
}

impl Drop for Playground {
    fn drop(&mut self) {
        if let Ok(mut worker) = self.worker.lock() {
            if let Some((mut child, _)) = worker.take() {
                let _ = child.kill();
            }
        }
    }
}

/// The app is closing: end the worker now, since state is not dropped on exit.
pub fn on_exit(playground: &Playground) {
    if let Ok(mut worker) = playground.worker.lock() {
        if let Some((mut child, _)) = worker.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn start(listener: Arc<Mutex<Option<Channel<Value>>>>) -> Result<(Child, ChildStdin), String> {
    let python = env::var_os("TELOS_PYTHON").unwrap_or_else(|| "python3".into());
    let mut command = Command::new(python);
    command
        .args(["-m", "telos.desktop_playground"])
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if let Some(workspace) = env::var_os("TELOS_WORKSPACE") {
        command.current_dir(workspace);
    }
    let mut child = command
        .spawn()
        .map_err(|error| format!("Could not start the Playground: {error}"))?;
    let stdin = child.stdin.take().ok_or("The Playground has no input")?;
    let stdout = child.stdout.take().ok_or("The Playground has no output")?;
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
            if let Some(channel) = listener.lock().ok().and_then(|current| current.clone()) {
                let _ = channel.send(event);
            }
        }
        // The worker ended: tell the page, which starts a new one on its next request.
        if let Some(channel) = listener.lock().ok().and_then(|current| current.clone()) {
            let _ = channel.send(serde_json::json!({ "event": "ended" }));
        }
    });
    Ok((child, stdin))
}

#[tauri::command]
pub fn playground_listen(state: tauri::State<'_, Playground>, on_event: Channel<Value>) {
    if let Ok(mut current) = state.listener.lock() {
        *current = Some(on_event);
    }
}

#[tauri::command]
pub fn playground_send(state: tauri::State<'_, Playground>, request: Value) -> Result<(), String> {
    let mut worker = state.worker.lock().map_err(|error| error.to_string())?;
    let running = matches!(worker.as_mut().map(|(child, _)| child.try_wait()), Some(Ok(None)));
    if !running {
        *worker = Some(start(state.listener.clone())?);
    }
    let (_, stdin) = worker.as_mut().unwrap();
    let line = format!("{request}\n");
    stdin
        .write_all(line.as_bytes())
        .and_then(|()| stdin.flush())
        .map_err(|error| format!("The Playground stopped: {error}"))
}
