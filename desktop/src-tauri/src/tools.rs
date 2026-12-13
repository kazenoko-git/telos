use serde_json::{json, Value};
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    process::{Child, Command, ExitStatus, Stdio},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;

#[derive(Default)]
pub struct ToolSession(Mutex<Option<Task>>);

struct Task {
    child: Child,
    log: PathBuf,
    name: String,
    exit: Option<ExitStatus>,
    stopping: bool,
}

fn failure(error: impl ToString) -> String {
    error.to_string()
}

fn workspace() -> Result<PathBuf, String> {
    env::var_os("TELOS_WORKSPACE")
        .map(PathBuf::from)
        .map_or_else(|| env::current_dir().map_err(failure), Ok)
}

fn terminate(task: &mut Task) -> Result<(), String> {
    if task.exit.is_some() || task.stopping {
        return Ok(());
    }
    task.exit = task.child.try_wait().map_err(failure)?;
    if task.exit.is_some() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let result = unsafe { libc::kill(-(task.child.id() as i32), libc::SIGINT) };
        if result != 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ESRCH) {
                return Err(error.to_string());
            }
        }
    }
    #[cfg(not(unix))]
    task.child.kill().map_err(failure)?;
    task.stopping = true;
    Ok(())
}

#[tauri::command]
pub fn start_tool(name: String, fields: Value, session: State<ToolSession>) -> Result<(), String> {
    let mut active = session.0.lock().map_err(failure)?;
    if let Some(task) = active.as_mut() {
        task.exit = task.child.try_wait().map_err(failure)?;
        if task.exit.is_none() {
            return Err("Stop the current task before starting another.".into());
        }
    }
    let workspace = workspace()?;
    let logs = workspace.join(".telos").join("desktop-tools");
    fs::create_dir_all(&logs).map_err(failure)?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(failure)?
        .as_nanos();
    let path = logs.join(format!("{stamp}.log"));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(failure)?;
    let python = env::var_os("TELOS_PYTHON").unwrap_or_else(|| "python3".into());
    let mut command = Command::new(python);
    command
        .args(["-m", "telos.desktop_tools", &name, &fields.to_string()])
        .current_dir(workspace)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(file.try_clone().map_err(failure)?)
        .stderr(file);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let child = command.spawn().map_err(failure)?;
    *active = Some(Task {
        child,
        log: path,
        name,
        exit: None,
        stopping: false,
    });
    Ok(())
}

#[tauri::command]
pub fn tool_status(
    session: State<ToolSession>,
    known_length: Option<u64>,
) -> Result<Value, String> {
    let mut active = session.0.lock().map_err(failure)?;
    let Some(task) = active.as_mut() else {
        return Ok(Value::Null);
    };
    if task.exit.is_none() {
        task.exit = task.child.try_wait().map_err(failure)?;
    }
    let mut file = File::open(&task.log).map_err(failure)?;
    let length = file.metadata().map_err(failure)?.len();
    // The child only appends. Always read the final snapshot after exit.
    if task.exit.is_none() && !task.stopping && known_length == Some(length) {
        return Ok(json!({"name":task.name, "unchanged":true}));
    }
    let offset = length.saturating_sub(90_000);
    file.seek(SeekFrom::Start(offset)).map_err(failure)?;
    let mut bytes = Vec::new();
    file.take(90_000).read_to_end(&mut bytes).map_err(failure)?;
    let status = match task.exit {
        None if task.stopping => "Stopping",
        None => "Running",
        Some(_) if task.stopping => "Stopped",
        Some(exit) if exit.success() => "Complete",
        Some(_) => "Failed",
    };
    Ok(
        json!({"name":task.name,"status":status,"output":String::from_utf8_lossy(&bytes),
        "log":task.log, "length":length, "truncated": offset > 0}),
    )
}

#[tauri::command]
pub fn stop_tool(session: State<ToolSession>) -> Result<(), String> {
    if let Some(task) = session.0.lock().map_err(failure)?.as_mut() {
        terminate(task)?;
    }
    Ok(())
}

#[tauri::command]
pub async fn pick_tool_path(app: AppHandle, folder: bool) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let dialog = app.dialog().file();
        let selected = if folder {
            dialog.blocking_pick_folder()
        } else {
            dialog.blocking_pick_file()
        };
        selected
            .map(|path| {
                path.into_path()
                    .map(|path| path.to_string_lossy().into_owned())
                    .map_err(failure)
            })
            .transpose()
    })
    .await
    .map_err(failure)?
}

pub fn on_exit(app: &AppHandle) {
    let _ = stop_tool(app.state::<ToolSession>());
}
