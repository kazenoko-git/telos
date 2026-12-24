use serde_json::{json, Value};
use std::{
    env, fs,
    io::Write,
    process::{Command, Stdio},
};
use tauri::{AppHandle, Manager};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons};

mod downloads;
mod library;
mod playground;
mod runs;
mod tools;

fn run_python(args: &[&str], input: Option<&str>) -> Result<Value, String> {
    let python = env::var_os("TELOS_PYTHON").unwrap_or_else(|| "python3".into());
    let mut command = Command::new(python);
    command
        .arg("-m")
        .args(args)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(workspace) = env::var_os("TELOS_WORKSPACE") {
        command.current_dir(workspace);
    }
    let mut child = command
        .spawn()
        .map_err(|error| format!("Could not start Télos Python: {error}"))?;
    if let Some(content) = input {
        child
            .stdin
            .take()
            .unwrap()
            .write_all(content.as_bytes())
            .map_err(|error| error.to_string())?;
    }
    let output = child
        .wait_with_output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(older_python(String::from_utf8_lossy(&output.stderr).trim().to_owned()));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|error| format!("Invalid response from Télos Python: {error}"))
}

/// A Python that answers "Unknown … action" runs an older copy of Télos than this app, such as
/// the runtime installed beside an older app. Say that, and which Python it was, before the traceback.
fn older_python(error: String) -> String {
    if !error.contains("Unknown") || !error.contains("action") {
        return error;
    }
    let python = env::var_os("TELOS_PYTHON").map_or_else(|| "python3".into(), |p| p.to_string_lossy().into_owned());
    format!(
        "The Python this app found runs an older copy of Télos that does not know this step: {python}. \
         Update that runtime, or open the app with TELOS_PYTHON set to the Python you develop with.\n\n{error}"
    )
}

#[derive(Default)]
struct AssistantKeys(std::sync::Mutex<std::collections::HashMap<String, String>>);

#[tauri::command]
fn set_assistant_key(
    keys: tauri::State<AssistantKeys>,
    provider: String,
    key: String,
) -> Result<(), String> {
    let mut session = keys.0.lock().map_err(|_| "Session unavailable")?;
    if key.is_empty() {
        session.remove(&provider);
    } else {
        session.insert(provider, key);
    }
    Ok(())
}

#[tauri::command]
async fn ask_research(
    mut request: Value,
    keys: tauri::State<'_, AssistantKeys>,
) -> Result<Value, String> {
    let provider = request["provider"].as_str().ok_or("Missing provider")?;
    let secret = keys
        .0
        .lock()
        .map_err(|_| "Session unavailable")?
        .get(provider)
        .cloned();
    request["key"] = serde_json::json!(secret);
    static BUSY: std::sync::Mutex<()> = std::sync::Mutex::new(());
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = BUSY
            .try_lock()
            .map_err(|_| "Another question is being answered.".to_string())?;
        run_python(&["telos.desktop_assistant"], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn hardware_advice(request: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.desktop_research"], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn studio() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(|| run_python(&["telos.desktop_schema"], None))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn inspect(source: String, trusted: bool) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let args = if trusted {
            vec!["telos", "blueprint", "inspect", "-", "--trusted-python"]
        } else {
            vec!["telos", "blueprint", "inspect", "-"]
        };
        run_python(&args, Some(&source))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn run_blueprint(request: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.blueprint_runner"], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn hub(request: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.desktop_hub"], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn hub_models(request: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.desktop_models", "search"], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn tool_options(name: String, skip: String) -> Result<Value, String> {
    if !["pretrain", "posttrain", "dataprep", "serve", "bench", "test"].contains(&name.as_str()) {
        return Err("This tool has no engine options".into());
    }
    tauri::async_runtime::spawn_blocking(move || run_python(&["telos.desktop_options", &name, &skip], None))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn eval_suites() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(|| run_python(&["telos.desktop_eval", "suites"], None))
        .await
        .map_err(|error| error.to_string())?
}

// The Blueprint models in the workspace, with the kind each one is, for Evaluation.
#[tauri::command]
async fn blueprint_models() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(|| run_python(&["telos.desktop_blueprint_eval", "list"], None))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn examples(action: String, request: Value) -> Result<Value, String> {
    if !["check", "fits", "save", "hub_match", "hub_save", "hub_suggested"].contains(&action.as_str()) {
        return Err("Unknown examples action".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.desktop_finetune", &action], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

// Your own tests: read a file or a Hub dataset, write a test, list the tests in the workspace.
#[tauri::command]
async fn own_tests(action: String, request: Value) -> Result<Value, String> {
    if !["read", "make", "hub_read", "hub_make", "suggested", "list"].contains(&action.as_str()) {
        return Err("Unknown test action".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.desktop_owntest", &action], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

// Your own texts to measure: read a file, or save a text as a test in the workspace.
// One pick of Spot the real one, saved with the comparison it belongs to.
#[tauri::command]
async fn spot_pick(request: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.desktop_generator_eval", "spot"], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn own_texts(action: String, request: Value) -> Result<Value, String> {
    if !["read", "make"].contains(&action.as_str()) {
        return Err("Unknown text action".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.desktop_perplexity", &action], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

// A dataset's or model's page on Hugging Face, where its terms are accepted. Nothing else opens.
fn hub_page(url: &str) -> bool {
    let rest = url.strip_prefix("https://huggingface.co/");
    let rest = rest.map(|rest| rest.strip_prefix("datasets/").unwrap_or(rest));
    // Site pages share the owner/name shape; none of them is a model.
    rest.is_some_and(|rest| downloads::repo_name(rest)
        && !["spaces", "api", "settings", "organizations", "docs", "login", "join"].contains(&rest.split('/').next().unwrap_or("")))
}

#[tauri::command]
fn open_hub_page(url: String) -> Result<(), String> {
    if !hub_page(&url) {
        return Err("Only Hugging Face dataset and model pages open from here.".into());
    }
    #[cfg(target_os = "macos")]
    let mut command = Command::new("open");
    #[cfg(target_os = "windows")]
    let mut command = Command::new("explorer");
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let mut command = Command::new("xdg-open");
    command.arg(&url).spawn().map(|_| ()).map_err(|error| error.to_string())
}

#[tauri::command]
async fn provider_action(request: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        run_python(&["telos.desktop_connections"], Some(&request.to_string()))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn hosting(action: String, fields: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        run_python(
            &["telos.desktop_hosting", &action],
            Some(&fields.to_string()),
        )
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn confirm_hosting(app: AppHandle, message: String) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || {
        app.dialog()
            .message(message)
            .title("Télos Hosting")
            .buttons(MessageDialogButtons::OkCancel)
            .blocking_show()
    })
    .await
    .map_err(|error| error.to_string())
}

#[tauri::command]
async fn confirm_python(app: AppHandle) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || {
        app.dialog()
            .message("Run the blueprint’s local Python code?")
            .title("Execute Python")
            .buttons(MessageDialogButtons::OkCancel)
            .blocking_show()
    })
    .await
    .map_err(|error| error.to_string())
}

#[tauri::command]
async fn open_blueprint(app: AppHandle) -> Result<Option<Value>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let selected = app.dialog().file().add_filter("Architecture blueprint", &["json", "py"]).blocking_pick_file();
        let Some(selected) = selected else { return Ok(None) };
        let path = selected.into_path().map_err(|error| error.to_string())?;
        if fs::metadata(&path).map_err(|error| error.to_string())?.len() > 4 * 1024 * 1024 {
            return Err("Blueprint source exceeds 4 MiB".into());
        }
        let source = fs::read_to_string(&path).map_err(|error| error.to_string())?;
        Ok(Some(json!({"source": source, "name": path.file_name().unwrap_or_default().to_string_lossy(), "python": path.extension().is_some_and(|ext| ext == "py")})))
    }).await.map_err(|error| error.to_string())?
}

#[tauri::command]
async fn save_blueprint(app: AppHandle, source: String, python: bool) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let ext = if python { "py" } else { "json" };
        let selected = app
            .dialog()
            .file()
            .add_filter("Architecture blueprint", &[ext])
            .set_file_name(format!("architecture.{ext}"))
            .blocking_save_file();
        let Some(selected) = selected else {
            return Ok(false);
        };
        let path = selected.into_path().map_err(|error| error.to_string())?;
        fs::write(path, source).map_err(|error| error.to_string())?;
        Ok(true)
    })
    .await
    .map_err(|error| error.to_string())?
}

// Finder must never probe a developer checkout under Desktop or Documents.
// Explicit CLI launches can still select their own interpreter and workspace.
#[cfg(target_os = "macos")]
fn configure_local_bundle() {
    let Some(home) = env::var_os("HOME") else {
        return;
    };
    let support = std::path::PathBuf::from(home).join("Library/Application Support/Telos Desktop");
    if env::var_os("TELOS_WORKSPACE").is_none() {
        let workspace = support.join("Workspace");
        let _ = std::fs::create_dir_all(&workspace);
        env::set_var("TELOS_WORKSPACE", workspace);
    }
    if env::var_os("TELOS_PYTHON").is_none() {
        let python = support.join("runtime/bin/python");
        if python.is_file() {
            env::set_var("TELOS_PYTHON", python);
            env::set_var("PYTHONSAFEPATH", "1");
            env::set_var("PYTHONNOUSERSITE", "1");
            env::remove_var("PYTHONPATH");
        }
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    configure_local_bundle();
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AssistantKeys::default())
        .manage(tools::ToolSession::default())
        .manage(tools::LogWatch::default())
        .manage(playground::Playground::default())
        .manage(downloads::Downloads::default())
        .setup(|app| {
            #[cfg(target_os = "macos")]
            ask_before_quitting(app.handle())?;
            if let Some(window) = app.get_webview_window("main") {
                window.show()?;
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            studio,
            inspect,
            run_blueprint,
            confirm_python,
            hosting,
            provider_action,
            confirm_hosting,
            open_blueprint,
            save_blueprint,
            set_assistant_key,
            ask_research,
            hardware_advice,
            tools::research_budget,
            tools::research_log,
            tools::start_tool,
            tools::tool_status,
            tools::stop_tool,
            tools::port_answers,
            tools::pick_tool_path,
            runs::save_run,
            hub,
            hub_models,
            downloads::model_download,
            examples,
            own_tests,
            own_texts,
            eval_suites,
            blueprint_models,
            spot_pick,
            tool_options,
            playground::playground_listen,
            playground::playground_send,
            open_hub_page,
            library::list_library,
            library::path_kinds,
            library::read_results,
            runs::list_runs
        ])
        .build(tauri::generate_context!())
        .expect("could not launch Télos Desktop")
        .run(|app, event| match event {
            // Cmd-Q, Quit or closing the window, not the app's own exit below.
            tauri::RunEvent::ExitRequested { code: None, api, .. } => {
                if let Some(name) = tools::running(app) {
                    api.prevent_exit();
                    confirm_quit(app.clone(), name);
                }
            }
            tauri::RunEvent::Exit => {
                tools::on_exit(app);
                downloads::on_exit(&app.state::<downloads::Downloads>());
                playground::on_exit(&app.state::<playground::Playground>());
            }
            _ => {}
        });
}

// macOS's own Quit ends the app without asking it first, so a running tool could not be
// kept. The app menu's Quit (and Cmd-Q) is replaced by one that asks while something runs.
#[cfg(target_os = "macos")]
fn ask_before_quitting(app: &tauri::AppHandle) -> tauri::Result<()> {
    use tauri::menu::{Menu, MenuItem, MenuItemKind};
    let menu = Menu::default(app)?;
    if let Some(MenuItemKind::Submenu(first)) = menu.items()?.into_iter().next() {
        if let Some(quit) = first.items()?.into_iter().last() {
            first.remove(&quit)?;
        }
        let name = app.package_info().name.clone();
        first.append(&MenuItem::with_id(app, "quit", format!("Quit {name}"), true, Some("CmdOrCtrl+Q"))?)?;
    }
    app.set_menu(menu)?;
    app.on_menu_event(|app, event| {
        if event.id() == "quit" {
            match tools::running(app) {
                Some(name) => confirm_quit(app.clone(), name),
                None => app.exit(0),
            }
        }
    });
    Ok(())
}

// Quitting would end a running tool, so say which and let the person keep it.
fn confirm_quit(app: tauri::AppHandle, name: String) {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
    let what = match name.as_str() {
        "pretrain" | "posttrain" | "project" | "finetune" => "Training is running.",
        "serve" => "A model is being served.",
        _ => "A task is running.",
    };
    app.clone()
        .dialog()
        .message(format!("{what} Quitting stops it."))
        .title("Stop it and quit?")
        .kind(MessageDialogKind::Warning)
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Stop and quit".into(),
            "Keep running".into(),
        ))
        .show(move |quit| {
            if quit {
                // Exit runs tools::on_exit, which waits for the tool to end.
                app.exit(0);
            }
        });
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_dataset_and_model_pages_open() {
        assert!(super::hub_page("https://huggingface.co/datasets/roneneldan/TinyStories"));
        assert!(super::hub_page("https://huggingface.co/Qwen/Qwen3-0.6B"));
        assert!(!super::hub_page("https://huggingface.co/spaces/a"));
        assert!(!super::hub_page("https://huggingface.co/settings/tokens"));
        for url in ["https://huggingface.co/datasets/a", "https://evil.com/datasets/a/b", "https://huggingface.co/datasets/a/b/../c",
                    "https://huggingface.co/datasets/a/b;rm", "file:///etc/passwd"] {
            assert!(!super::hub_page(url), "{url}");
        }
    }
}
