use serde_json::{json, Value};
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;

#[derive(Default)]
pub struct ToolSession(Arc<Mutex<Option<Task>>>, Arc<Mutex<Option<Budget>>>);

struct Budget {
    rate: f64,
    limit: f64,
    remaining: Duration,
}

impl Budget {
    fn new(rate: f64, limit: f64) -> Result<Self, String> {
        let seconds = limit / rate * 3600.;
        if !(rate > 0. && limit > 0. && (1.0..=31_536_000.).contains(&seconds)) {
            return Err("Enter positive USD values covering one second to one year.".into());
        }
        Ok(Self {
            rate,
            limit,
            remaining: Duration::from_secs_f64(seconds),
        })
    }

    fn check(&self) -> Result<(), String> {
        if self.remaining < Duration::from_secs(1) {
            return Err("Research budget exhausted. Set a new budget before launching.".into());
        }
        Ok(())
    }
}

// Always lock the task before the shared budget. Charge across successive tools.
fn refresh(task: &mut Task) -> Result<(), String> {
    if task.exit.is_some() {
        return Ok(());
    }
    task.exit = task.child.try_wait().map_err(failure)?;
    let shared = task.budget.clone();
    let mut guard = shared.lock().map_err(failure)?;
    if let Some(budget) = guard.as_mut() {
        let now = Instant::now();
        budget.remaining = budget.remaining.saturating_sub(now - task.charged);
        task.charged = now;
        if task.exit.is_none() && budget.remaining <= Duration::from_millis(100) {
            budget.remaining = Duration::ZERO;
            force_stop(task)?;
        }
    }
    Ok(())
}

// How long a stopped tool gets to finish cleanly before it is ended for good.
const GRACE: Duration = Duration::from_secs(5);

// End the tool and everything it started (trials, tunnels): they share its process group.
fn kill_group(task: &mut Task) -> Result<(), String> {
    #[cfg(unix)]
    if unsafe { libc::kill(-(task.child.id() as i32), libc::SIGKILL) } != 0 {
        task.child.kill().map_err(failure)?;
    }
    #[cfg(not(unix))]
    task.child.kill().map_err(failure)?;
    task.stopping = true;
    Ok(())
}

fn force_stop(task: &mut Task) -> Result<(), String> {
    kill_group(task)?;
    task.exhausted = true;
    Ok(())
}

// An interrupt can go unanswered (a batch-size trial, a server closing connections),
// so a tool still running after the grace period is ended without asking again.
fn escalate(active: Arc<Mutex<Option<Task>>>, log: PathBuf) {
    let _ = std::thread::Builder::new().spawn(move || loop {
        std::thread::sleep(Duration::from_millis(100));
        let mut guard = active.lock().unwrap_or_else(|e| e.into_inner());
        let Some(task) = guard.as_mut().filter(|t| t.log == log) else {
            return;
        };
        if task.exit.is_none() {
            task.exit = task.child.try_wait().ok().flatten();
        }
        if task.exit.is_some() {
            return;
        }
        if task.stop_asked.is_some_and(|at| at.elapsed() >= GRACE) {
            let _ = kill_group(task);
        }
    });
}

#[tauri::command]
pub fn research_budget(
    session: State<ToolSession>,
    action: String,
    rate: Option<f64>,
    limit: Option<f64>,
) -> Result<Value, String> {
    let mut active = session.0.lock().map_err(failure)?;
    if let Some(task) = active.as_mut() {
        refresh(task)?;
        if action != "status" && task.exit.is_none() {
            return Err("Wait for the active tool to finish before changing the budget.".into());
        }
    }
    let mut guard = session.1.lock().map_err(failure)?;
    match action.as_str() {
        "set" => {
            *guard = Some(Budget::new(
                rate.unwrap_or_default(),
                limit.unwrap_or_default(),
            )?)
        }
        "clear" => *guard = None,
        "status" => (),
        _ => return Err("Unknown budget action".into()),
    }
    Ok(guard
        .as_ref()
        .map(|b| json!({"rate":b.rate,"limit":b.limit,"seconds":b.remaining.as_secs_f64()}))
        .unwrap_or(Value::Null))
}

struct Task {
    child: Child,
    log: PathBuf,
    name: String,
    exit: Option<ExitStatus>,
    stopping: bool,
    stop_asked: Option<Instant>,
    exhausted: bool,
    charged: Instant,
    budget: Arc<Mutex<Option<Budget>>>,
}

fn failure(error: impl ToString) -> String {
    error.to_string()
}

pub(crate) fn workspace() -> Result<PathBuf, String> {
    env::var_os("TELOS_WORKSPACE")
        .map(PathBuf::from)
        .map_or_else(|| env::current_dir().map_err(failure), Ok)
}

// Start under the launch lock so a failed watchdog spawn cannot leave an unguarded child.
fn watch(active: Arc<Mutex<Option<Task>>>, log: PathBuf) -> Result<(), String> {
    std::thread::Builder::new()
        .spawn(move || loop {
            {
                let mut guard = active.lock().unwrap_or_else(|e| e.into_inner());
                let Some(task) = guard.as_mut().filter(|t| t.log == log) else {
                    return;
                };
                if refresh(task).is_err() {
                    let _ = force_stop(task);
                }
                if task.exit.is_some() {
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        })
        .map_err(failure)?;
    Ok(())
}

fn terminate(task: &mut Task) -> Result<(), String> {
    if task.exit.is_some() || task.stopping {
        return Ok(());
    }
    refresh(task)?;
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
    task.stop_asked = Some(Instant::now());
    Ok(())
}

#[tauri::command]
pub fn start_tool(name: String, fields: Value, session: State<ToolSession>) -> Result<(), String> {
    let mut active = session.0.lock().map_err(failure)?;
    if let Some(task) = active.as_mut() {
        refresh(task)?;
        if task.exit.is_none() {
            return Err("Stop the current task before starting another.".into());
        }
    }
    let capped = if let Some(b) = session.1.lock().map_err(failure)?.as_ref() {
        b.check()?;
        true
    } else {
        false
    };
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
    let project = name == "project";
    command.args(["-m", "telos.desktop_tools", &name]);
    if project {
        // Large block graphs exceed the OS command-line limit.
        command.arg("-").stdin(Stdio::piped());
    } else {
        command.arg(fields.to_string()).stdin(Stdio::null());
    }
    command
        .current_dir(workspace)
        .env("PYTHONUNBUFFERED", "1")
        .stdout(file.try_clone().map_err(failure)?)
        .stderr(file);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    if capped {
        watch(session.0.clone(), path.clone())?;
    }
    let charged = Instant::now();
    let mut child = command.spawn().map_err(failure)?;
    if let Some(mut input) = child.stdin.take() {
        if let Err(error) = input.write_all(fields.to_string().as_bytes()) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(failure(error));
        }
    }
    *active = Some(Task {
        child,
        log: path,
        name,
        exit: None,
        stopping: false,
        stop_asked: None,
        exhausted: false,
        charged,
        budget: session.1.clone(),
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
        refresh(task)?;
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
        Some(_) if task.exhausted => "Budget exhausted",
        Some(_) if task.stopping => "Stopped",
        Some(exit) if exit.success() => "Complete",
        Some(_) => "Failed",
    };
    // Seconds left before a stopping tool is ended for good.
    let ends_in = match (task.exit, task.stop_asked) {
        (None, Some(at)) => Some(GRACE.saturating_sub(at.elapsed()).as_secs_f64().ceil()),
        _ => None,
    };
    Ok(
        json!({"name":task.name,"status":status,"output":String::from_utf8_lossy(&bytes),
        "log":task.log, "length":length, "truncated": offset > 0, "endsIn": ends_in}),
    )
}

#[tauri::command]
pub fn stop_tool(session: State<ToolSession>, now: Option<bool>) -> Result<(), String> {
    let mut active = session.0.lock().map_err(failure)?;
    let Some(task) = active.as_mut() else {
        return Ok(());
    };
    refresh(task)?;
    if task.exit.is_some() {
        return Ok(());
    }
    if now == Some(true) {
        return kill_group(task);
    }
    if task.stop_asked.is_none() {
        terminate(task)?;
        escalate(session.0.clone(), task.log.clone());
    }
    Ok(())
}

/// Whether a tool is running, so quitting can ask first. Names it for the question.
pub fn running(app: &AppHandle) -> Option<String> {
    let session = app.state::<ToolSession>();
    let mut active = session.0.lock().ok()?;
    let task = active.as_mut()?;
    let _ = refresh(task);
    task.exit.is_none().then(|| task.name.clone())
}

/// Whether a program already answers on this local port. Binding is not enough: on macOS a
/// server on every address (0.0.0.0) still lets another bind 127.0.0.1, and both then answer.
#[tauri::command]
pub fn port_answers(port: u16) -> bool {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    std::net::TcpStream::connect_timeout(&address, Duration::from_millis(250)).is_ok()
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
    let session = app.state::<ToolSession>();
    let Ok(mut active) = session.0.lock() else {
        return;
    };
    let Some(task) = active.as_mut() else {
        return;
    };
    if task.exit.is_some() {
        return;
    }
    // Ask it to finish, wait out the grace period, then end it, so nothing outlives the app.
    let _ = terminate(task);
    let asked = Instant::now();
    while asked.elapsed() < GRACE {
        if task.child.try_wait().ok().flatten().is_some() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = kill_group(task);
    let _ = task.child.wait();
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;
    #[test]
    fn budget_kills_without_frontend_polling() {
        assert!(Budget::new(0., 1.).is_err());
        assert!(Budget::new(10., -1.).is_err());
        let budget = Arc::new(Mutex::new(Some(Budget::new(3600., 1.).unwrap())));
        let log = PathBuf::from("test");
        let child = Command::new("sleep")
            .arg("10")
            .process_group(0)
            .spawn()
            .unwrap();
        let task = Task {
            child,
            log: log.clone(),
            name: "test".into(),
            exit: None,
            stopping: false,
            stop_asked: None,
            charged: Instant::now(),
            budget: budget.clone(),
            exhausted: false,
        };
        let active = Arc::new(Mutex::new(Some(task)));
        watch(active.clone(), log).unwrap();
        std::thread::sleep(Duration::from_millis(1500));
        let mut guard = active.lock().unwrap();
        let task = guard.as_mut().unwrap();
        assert!(task.exhausted && !task.exit.unwrap().success());
        assert!(budget.lock().unwrap().as_ref().unwrap().check().is_err());
    }

    // Skydive's run ignored Stop during startup: a process (and its child) that
    // ignores the interrupt is still ended after the grace period.
    #[test]
    fn stop_ends_a_tool_that_ignores_the_interrupt() {
        let child = Command::new("sh")
            .args(["-c", "trap '' INT; sleep 60 & echo $! > \"$0\"; wait", "/tmp/telos-stop-test-pid"])
            .process_group(0)
            .spawn()
            .unwrap();
        let log = PathBuf::from("stop-test");
        let task = Task {
            child,
            log: log.clone(),
            name: "test".into(),
            exit: None,
            stopping: false,
            stop_asked: None,
            charged: Instant::now(),
            budget: Arc::new(Mutex::new(None)),
            exhausted: false,
        };
        let active = Arc::new(Mutex::new(Some(task)));
        std::thread::sleep(Duration::from_millis(300));
        terminate(active.lock().unwrap().as_mut().unwrap()).unwrap();
        escalate(active.clone(), log);
        std::thread::sleep(Duration::from_secs(2));
        assert!(active.lock().unwrap().as_ref().unwrap().exit.is_none(), "ended before the grace period");
        std::thread::sleep(GRACE);
        assert!(active.lock().unwrap().as_ref().unwrap().exit.is_some(), "still running after Stop");
        let grandchild: i32 = fs::read_to_string("/tmp/telos-stop-test-pid").unwrap().trim().parse().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        assert_ne!(unsafe { libc::kill(grandchild, 0) }, 0, "its child outlived it");
    }
}

// Retain the chosen file handle, never accept arbitrary read paths from the webview.
#[derive(Default)]
pub struct LogWatch(Mutex<Option<(String, File)>>);

#[tauri::command]
pub async fn research_log(app: AppHandle, action: String) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<LogWatch>();
        if action == "open" {
            let Some(path) = app
                .dialog()
                .file()
                .add_filter("Run log", &["log", "jsonl", "txt"])
                .blocking_pick_file()
            else {
                return Ok(Value::Null);
            };
            let path = path.into_path().map_err(failure)?;
            if !path.is_file() {
                return Err("Select a regular log file.".into());
            }
            let file = File::open(&path).map_err(failure)?;
            *state.0.lock().map_err(failure)? = Some((
                path.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string(),
                file,
            ));
        }
        let mut watch = state.0.lock().map_err(failure)?;
        if action == "close" {
            *watch = None;
        }
        let Some((name, file)) = watch.as_mut() else {
            return Ok(Value::Null);
        };
        let length = file.metadata().map_err(failure)?.len();
        file.seek(SeekFrom::Start(length.saturating_sub(90000)))
            .map_err(failure)?;
        let mut bytes = Vec::new();
        file.take(90000).read_to_end(&mut bytes).map_err(failure)?;
        Ok(json!({"name":name,"status":"Following file","output":String::from_utf8_lossy(&bytes)}))
    })
    .await
    .map_err(failure)?
}
