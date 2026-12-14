#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::State;

struct EngineState {
    child: Mutex<Option<Child>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HardwareReport {
    os: String,
    arch: String,
    cpu_cores: usize,
    ram_total_mb: u64,
    ram_available_mb: u64,
    profile_tier: String,
    recommended_model: String,
    recommended_context: u32,
    engine_reachable: bool,
    companion_url: String,
    jarvis_root: Option<String>,
}

fn detect_ram_mb() -> (u64, u64) {
    if let Ok(content) = fs::read_to_string("/proc/meminfo") {
        let mut total = 0u64;
        let mut avail = 0u64;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    total = kb / 1024;
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    avail = kb / 1024;
                }
            }
        }
        if total > 0 {
            return (total, if avail > 0 { avail } else { total });
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                let mb = bytes / (1024 * 1024);
                return (mb, mb);
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = Command::new("wmic")
            .args(["OS", "get", "TotalVisibleMemorySize,FreePhysicalMemory", "/value"])
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut total = 0u64;
            let mut free = 0u64;
            for line in text.lines() {
                if let Some(v) = line.strip_prefix("TotalVisibleMemorySize=") {
                    total = v.trim().parse::<u64>().unwrap_or(0) / 1024;
                } else if let Some(v) = line.strip_prefix("FreePhysicalMemory=") {
                    free = v.trim().parse::<u64>().unwrap_or(0) / 1024;
                }
            }
            if total > 0 {
                return (total, if free > 0 { free } else { total });
            }
        }
    }
    (4096, 2048)
}

fn select_profile(avail_mb: u64) -> (&'static str, &'static str, u32) {
    if avail_mb >= 10240 {
        ("heavy", "Qwen 7B / 8B (Q4_K_M)", 4096)
    } else if avail_mb >= 5120 {
        ("standard", "Artemis 4B / Phi-4-mini (Q4_K_M)", 4096)
    } else if avail_mb >= 3072 {
        ("light", "Phi-4-mini / Qwen 3B (Q4_K_M, reduced ctx)", 2048)
    } else {
        ("ultra_light", "Qwen 1.5B / SmolLM2 (Q4_K_M) + Cloud Fallback", 2048)
    }
}

fn resolve_jarvis_root() -> Option<PathBuf> {
    if let Ok(dir) = env::var("JARVIS_HOME") {
        let p = PathBuf::from(dir);
        if p.join("jarvis").is_dir() {
            return Some(p);
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for candidate in [cwd.clone(), cwd.parent().map(Path::to_path_buf).unwrap_or_default()] {
            if candidate.join("jarvis").is_dir() {
                return Some(candidate);
            }
        }
    }
    if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE")) {
        let p = PathBuf::from(home).join("jarvis");
        if p.join("jarvis").is_dir() {
            return Some(p);
        }
    }
    None
}

fn is_port_open(addr: &str) -> bool {
    if let Ok(mut addrs) = addr.to_socket_addrs() {
        if let Some(sock) = addrs.next() {
            return TcpStream::connect_timeout(&sock, Duration::from_millis(350)).is_ok();
        }
    }
    false
}

#[tauri::command]
fn probe_system() -> HardwareReport {
    let (total_mb, avail_mb) = detect_ram_mb();
    let (tier, model, ctx) = select_profile(avail_mb);
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let root = resolve_jarvis_root().map(|p| p.display().to_string());
    let reachable = is_port_open("127.0.0.1:8765");

    HardwareReport {
        os: env::consts::OS.to_string(),
        arch: env::consts::ARCH.to_string(),
        cpu_cores: cores,
        ram_total_mb: total_mb,
        ram_available_mb: avail_mb,
        profile_tier: tier.to_string(),
        recommended_model: model.to_string(),
        recommended_context: ctx,
        engine_reachable: reachable,
        companion_url: "http://127.0.0.1:8765/companion".to_string(),
        jarvis_root: root,
    }
}

#[tauri::command]
fn start_local_engine(state: State<EngineState>) -> Result<String, String> {
    if is_port_open("127.0.0.1:8765") {
        return Ok("already_running".to_string());
    }
    let root = resolve_jarvis_root()
        .ok_or_else(|| "Jarvis runtime directory not found (set JARVIS_HOME or install bundle)".to_string())?;

    let mut guard = state.child.lock().map_err(|e| e.to_string())?;
    let launcher = root.join("jarvis-dashboard");
    let child = if launcher.is_file() && cfg!(unix) {
        Command::new("bash")
            .arg(&launcher)
            .arg("start")
            .current_dir(&root)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to launch jarvis-dashboard: {e}"))?
    } else {
        let py = env::var("JARVIS_PYTHON").unwrap_or_else(|_| {
            if cfg!(windows) { "python".to_string() } else { "python3".to_string() }
        });
        Command::new(py)
            .args(["-m", "jarvis.web_dashboard"])
            .current_dir(&root)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn python dashboard: {e}"))?
    };

    *guard = Some(child);
    Ok("starting".to_string())
}

fn main() {
    tauri::Builder::default()
        .manage(EngineState {
            child: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![probe_system, start_local_engine])
        .run(tauri::generate_context!())
        .expect("error while running Jarvis Companion");
}
