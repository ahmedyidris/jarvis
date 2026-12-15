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
    mic_child: Mutex<Option<Child>>,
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
    ollama_reachable: bool,
    companion_url: String,
    jarvis_root: Option<String>,
    ollama_enabled: bool,
    configured_model: Option<String>,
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

fn config_dir() -> PathBuf {
    env::var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|_| env::var("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("jarvis")
}

fn read_brain_config() -> (bool, Option<String>) {
    let cfg_path = config_dir().join("config.json");
    if let Ok(raw) = fs::read_to_string(cfg_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            let enabled = v["brain"]["ollama_enabled"].as_bool().unwrap_or(false);
            let model = v["brain"]["ollama_model"].as_str().map(|s| s.to_string());
            return (enabled, model);
        }
    }
    (false, None)
}

fn state_file_path() -> PathBuf {
    config_dir().join("companion_state.json")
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

fn has_approved_action(st: &CompanionState, action: &str) -> bool {
    st.approvals.iter().any(|a| a.action == action && a.status == "approved")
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

fn select_profile(avail_mb: u64, configured_model: Option<&str>) -> (&'static str, String, u32) {
    if let Some(m) = configured_model {
        if !m.trim().is_empty() {
            let tier = if avail_mb >= 10240 {
                "heavy"
            } else if avail_mb >= 5120 {
                "standard"
            } else if avail_mb >= 3072 {
                "light"
            } else {
                "ultra_light"
            };
            let ctx = if avail_mb >= 5120 { 4096 } else { 2048 };
            return (tier, format!("{m} (configured)"), ctx);
        }
    }
    if avail_mb >= 10240 {
        ("heavy", "Qwen 7B / 8B (Q4_K_M)".to_string(), 4096)
    } else if avail_mb >= 5120 {
        ("standard", "Artemis 4B / Phi-4-mini (Q4_K_M)".to_string(), 4096)
    } else if avail_mb >= 3072 {
        ("light", "Phi-4-mini / Qwen 3B (Q4_K_M, reduced ctx)".to_string(), 2048)
    } else {
        ("ultra_light", "Qwen 1.5B / SmolLM2 (Q4_K_M) + Optional Cloud".to_string(), 2048)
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
    let (ollama_enabled, configured_model) = read_brain_config();
    let (tier, model, ctx) = select_profile(avail_mb, configured_model.as_deref());
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let root = resolve_jarvis_root().map(|p| p.display().to_string());
    let reachable = is_port_open("127.0.0.1:8765");
    let ollama_reachable = is_port_open("127.0.0.1:11434");

    HardwareReport {
        os: env::consts::OS.to_string(),
        arch: env::consts::ARCH.to_string(),
        cpu_cores: cores,
        ram_total_mb: total_mb,
        ram_available_mb: avail_mb,
        profile_tier: tier.to_string(),
        recommended_model: model,
        recommended_context: ctx,
        engine_reachable: reachable,
        ollama_reachable,
        companion_url: "http://127.0.0.1:8765/companion".to_string(),
        jarvis_root: root,
        ollama_enabled,
        configured_model,
    }
}

#[tauri::command]
fn get_engine_status(state: State<EngineState>) -> Result<String, String> {
    let mut guard = state.child.lock().map_err(|e| e.to_string())?;
    let managed_running = if let Some(child) = guard.as_mut() {
        match child.try_wait() {
            Ok(Some(_)) => {
                *guard = None;
                false
            }
            Ok(None) => true,
            Err(_) => false,
        }
    } else {
        false
    };
    let port_open = is_port_open("127.0.0.1:8765");
    if port_open {
        Ok("reachable".to_string())
    } else if managed_running {
        Ok("starting".to_string())
    } else {
        Ok("stopped".to_string())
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
fn stop_local_engine(state: State<EngineState>) -> Result<String, String> {
    let mut guard = state.child.lock().map_err(|e| e.to_string())?;
    if let Some(mut child) = guard.take() {
        let _ = child.kill();
        let _ = child.wait();
        return Ok("stopped".to_string());
    }
    Ok("not_managed".to_string())
}

#[tauri::command]
fn get_companion_state() -> CompanionState {
    load_companion_state()
}

#[tauri::command]
fn set_offline_first(enabled: bool) -> Result<CompanionState, String> {
    let mut st = load_companion_state();
    st.offline_first = enabled;
    save_companion_state(&st)?;
    Ok(st)
}

#[tauri::command]
fn set_provider_pref(provider: String, connected: bool, backup_enabled: bool) -> Result<CompanionState, String> {
    let mut st = load_companion_state();
    if connected || backup_enabled {
        if !has_approved_action(&st, "external_request") {
            return Err("Approval required: approve 'external_request' in the queue before enabling cloud/external sync.".to_string());
        }
    }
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
    let id = format!("appr-{}-{}", action, now_ts());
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

#[tauri::command]
fn clear_resolved_approvals() -> Result<CompanionState, String> {
    let mut st = load_companion_state();
    st.approvals.retain(|a| a.status == "pending");
    save_companion_state(&st)?;
    Ok(st)
}

#[tauri::command]
fn get_dashboard_token() -> String {
    if let Ok(tok) = std::env::var("JARVIS_DASHBOARD_TOKEN") {
        let t = tok.trim().to_string();
        if !t.is_empty() {
            return t;
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let env_path = PathBuf::from(home).join(".config/jarvis/.env");
        if let Ok(content) = std::fs::read_to_string(env_path) {
            for line in content.lines() {
                let s = line.trim();
                if s.starts_with('#') {
                    continue;
                }
                if let Some(rest) = s.strip_prefix("JARVIS_DASHBOARD_TOKEN=") {
                    return rest.trim().trim_matches('"').trim_matches('\'').to_string();
                }
            }
        }
    }
    String::new()
}

#[tauri::command]
fn start_native_mic(state: State<EngineState>) -> Result<String, String> {
    let mut guard = state.mic_child.lock().map_err(|e| e.to_string())?;
    if let Some(existing) = guard.as_mut() {
        match existing.try_wait() {
            Ok(None) => return Ok("already_recording".to_string()),
            _ => {
                *guard = None;
            }
        }
    }

    let wav_path = "/tmp/jarvis_mic.wav";
    let _ = std::fs::remove_file(wav_path);

    let child = if Command::new("parecord")
        .args(["--format=s16le", "--rate=16000", "--channels=1", "--file-format=wav", wav_path])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .is_ok()
    {
        Command::new("parecord")
            .args(["--format=s16le", "--rate=16000", "--channels=1", "--file-format=wav", wav_path])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("parecord failed: {e}"))?
    } else {
        Command::new("arecord")
            .args(["-f", "S16_LE", "-r", "16000", "-c", "1", wav_path])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("arecord failed: {e}"))?
    };

    *guard = Some(child);
    Ok("recording".to_string())
}

fn encode_base64_std(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

#[tauri::command]
fn stop_native_mic(state: State<EngineState>) -> Result<String, String> {
    let mut guard = state.mic_child.lock().map_err(|e| e.to_string())?;
    if let Some(mut child) = guard.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    std::thread::sleep(Duration::from_millis(120));
    let wav_path = "/tmp/jarvis_mic.wav";
    let bytes = std::fs::read(wav_path).map_err(|e| format!("Failed reading recorded audio: {e}"))?;
    let _ = std::fs::remove_file(wav_path);
    if bytes.len() < 64 {
        return Err("Recorded audio clip was empty".to_string());
    }
    Ok(encode_base64_std(&bytes))
}

fn main() {
    tauri::Builder::default()
        .manage(EngineState {
            child: Mutex::new(None),
            mic_child: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![
            probe_system,
            get_engine_status,
            start_local_engine,
            stop_local_engine,
            get_companion_state,
            set_offline_first,
            set_provider_pref,
            queue_approval,
            resolve_approval,
            clear_resolved_approvals,
            get_dashboard_token,
            start_native_mic,
            stop_native_mic
        ])
        .run(tauri::generate_context!())
        .expect("error while running Jarvis Companion");
}
