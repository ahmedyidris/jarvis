#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpStream;
use std::time::Duration;
use tauri::Manager;

#[tauri::command]
fn jarvis_local_reachable() -> bool {
    TcpStream::connect_timeout(
        &"127.0.0.1:8765".parse().unwrap(),
        Duration::from_millis(400),
    )
    .is_ok()
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![jarvis_local_reachable])
        .setup(|app| {
            if let Some(win) = app.get_webview_window("main") {
                let reachable = jarvis_local_reachable();
                let target = if reachable {
                    "http://127.0.0.1:8765/companion"
                } else {
                    "http://127.0.0.1:8765/"
                };
                if reachable {
                    if let Ok(parsed) = target.parse() {
                        let _ = win.navigate(parsed);
                    }
                }
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Jarvis Tauri application");
}
