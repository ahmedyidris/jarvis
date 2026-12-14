#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CloudProviderState {
    provider: String,
    connected: bool,
    backup_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ApprovalItem {
    id: String,
    action: String,
    target: String,
    status: String, // "pending" | "approved" | "rejected"
    created_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompanionState {
    offline_first: bool,
    require_login: bool,
    providers: Vec<CloudProviderState>,
    approvals: Vec<ApprovalItem>,
}

impl Default for CompanionState {
    fn default() -> Self {
        Self {
            offline_first: true,
            require_login: false,
            providers: vec![
                CloudProviderState { provider: "google".into(), connected: false, backup_enabled: false },
                CloudProviderState { provider: "apple".into(), connected: false, backup_enabled: false },
                CloudProviderState { provider: "microsoft".into(), connected: false, backup_enabled: false },
            ],
            approvals: vec![ApprovalItem {
                id: "init-external-sync".into(),
                action: "external_request".into(),
                target: "Outbound network / cloud sync".into(),
                status: "pending".into(),
                created_at: now_ts(),
            }],
        }
    }
}

fn now_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn state_file_path() -> PathBuf {
    let base = env::var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|_| env::var("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|_| PathBuf::from("."));
    base.join("jarvis").join("companion_state.json")
}

fn load_companion_state() -> CompanionState {
    let p = state_file_path();
    if let Ok(raw) = fs::read_to_string(&p) {
        if let Ok(parsed) = serde_json::from_str::<CompanionState>(&raw) {
            return parsed;
        }
    }
    let def = CompanionState::default();
    let _ = save_companion_state(&def);
    def
}

fn save_companion_state(st: &CompanionState) -> Result<(), String> {
    let p = state_file_path();
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(st).map_err(|e| e.to_string())?;
    fs::write(&p, json).map_err(|e| e.to_string())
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
        ("ultra_light", "Qwen 1.5B / SmolLM2 (Q4_K_M) + Optional Cloud", 2048)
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

#[tauri::command]
fn get_companion_state() -> CompanionState {
    load_companion_state()
}

#[tauri::command]
fn set_provider_pref(provider: String, connected: bool, backup_enabled: bool) -> Result<CompanionState, String> {
    let mut st = load_companion_state();
    let mut found = false;
    for p in &mut st.providers {
        if p.provider == provider {
            p.connected = connected;
            p.backup_enabled = if connected { backup_enabled } else { false };
            found = true;
        }
    }
    if !found {
        return Err(format!("unknown provider: {provider}"));
    }
    save_companion_state(&st)?;
    Ok(st)
}

#[tauri::command]
fn queue_approval(action: String, target: String) -> Result<CompanionState, String> {
    let mut st = load_companion_state();
    let id = format!("appr-{}", now_ts());
    st.approvals.insert(0, ApprovalItem {
        id,
        action,
        target,
        status: "pending".into(),
        created_at: now_ts(),
    });
    save_companion_state(&st)?;
    Ok(st)
}

#[tauri::command]
fn resolve_approval(id: String, approve: bool) -> Result<CompanionState, String> {
    let mut st = load_companion_state();
    for item in &mut st.approvals {
        if item.id == id {
            item.status = if approve { "approved".into() } else { "rejected".into() };
        }
    }
    save_companion_state(&st)?;
    Ok(st)
}

fn main() {
    tauri::Builder::default()
        .manage(EngineState {
            child: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![
            probe_system,
            start_local_engine,
            get_companion_state,
            set_provider_pref,
            queue_approval,
            resolve_approval
        ])
        .run(tauri::generate_context!())
        .expect("error while running Jarvis Companion");
}
