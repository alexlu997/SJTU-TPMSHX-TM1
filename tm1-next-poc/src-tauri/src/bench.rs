use crate::engine::{home, Reply};
use serde_json::{json, Value};
use std::{
    fs,
    mem::size_of,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::Instant,
};
use windows_sys::Win32::{
    Graphics::Gdi::{EnumDisplaySettingsW, DEVMODEW, ENUM_CURRENT_SETTINGS},
    System::{
        Diagnostics::ToolHelp::*,
        ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
        Threading::{GetCurrentProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION},
    },
};

static START: OnceLock<Instant> = OnceLock::new();
static SPANS: Mutex<Vec<Value>> = Mutex::new(Vec::new());
pub fn init() {
    if !crate::self_check() && std::env::args_os().any(|a| a == "--benchmark") {
        START.set(Instant::now()).unwrap()
    }
}
pub fn enabled() -> bool {
    START.get().is_some()
}
pub fn mark(name: &str, start: Instant) {
    if enabled() {
        SPANS
            .lock()
            .unwrap()
            .push(json!({"name":name,"ms":start.elapsed().as_secs_f64()*1000.}));
    }
}
pub fn mode() -> &'static str {
    if std::env::args_os().any(|a| a == "--job") {
        "job"
    } else if std::env::args_os().any(|a| a == "--diamond") {
        "diamond"
    } else if std::env::args_os().any(|a| a == "--scene") {
        "scene"
    } else {
        "startup"
    }
}
// Read only a completed, operator-selected job. Never attach a Worker to the original store.
pub fn import(session: &Path) -> Reply<Option<Value>> {
    if !enabled() || mode() != "job" {
        return Ok(None);
    }
    let mut args = std::env::args_os();
    let path = args
        .find(|a| a == "--job")
        .and_then(|_| args.next())
        .map(PathBuf::from)
        .ok_or("缺少基准任务路径")?;
    copy_job(session, &path).map(Some)
}
fn copy_job(session: &Path, path: &Path) -> Reply<Value> {
    let dir = path.parent().ok_or("基准任务路径无效")?;
    let read = |name: &str| fs::read(dir.join(name)).map_err(|e| e.to_string());
    let raw = read("job.json")?;
    let record: Value = serde_json::from_slice(&raw).map_err(|_| "基准任务无效")?;
    let terminal: Value =
        serde_json::from_slice(&read("terminal.json")?).map_err(|_| "任务未完成")?;
    if path.file_name().is_none_or(|n| n != "job.json")
        || record["route"] != "run.full"
        || record["format"] != "tm1_job_v1"
        || terminal["state"] != "completed"
        || !record["job_id"].is_string()
    {
        return Err("需要已完成的完整求解任务".into());
    }
    let events = read("events.jsonl")?;
    let last = events
        .strip_suffix(b"\n")
        .and_then(|lines| lines.rsplit(|b| *b == b'\n').next())
        .ok_or("基准日志已截断")?;
    let event: Value = serde_json::from_slice(last).map_err(|_| "基准日志无效")?;
    if event["type"] != "state"
        || event["job_id"] != record["job_id"]
        || event["data"]["state"] != "completed"
        || event["data"]["outputs"] != terminal["outputs"]
        || event["data"]["summary"] != terminal["summary"]
        || !terminal["outputs"]["result"].is_string()
        || !terminal["outputs"]["metrics"].is_string()
    {
        return Err("基准日志与结果身份不符".into());
    }
    let dst = session.join("jobs/replay");
    fs::create_dir_all(&dst).map_err(|e| e.to_string())?;
    fs::write(dst.join("job.json"), raw).map_err(|e| e.to_string())?;
    fs::write(dst.join("events.jsonl"), events).map_err(|e| e.to_string())?;
    Ok(record)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_checks_the_terminal_event_before_copying() {
        let base = home().join(format!("tmp/replay-test-{}", std::process::id()));
        let src = base.join("source");
        let dst = base.join("session");
        fs::create_dir_all(base.parent().unwrap()).unwrap();
        fs::create_dir(&base).unwrap();
        fs::create_dir(&src).unwrap();
        let job = src.join("job.json");
        let log = src.join("events.jsonl");
        let record = json!({"format":"tm1_job_v1","route":"run.full","job_id":"run"});
        let terminal = json!({"state":"completed","outputs":{"result":"results.h5","metrics":"metrics.json"},"summary":{"converged":true}});
        fs::write(&job, record.to_string()).unwrap();
        fs::write(src.join("terminal.json"), terminal.to_string()).unwrap();
        let event = |id: &str| json!({"type":"state","job_id":id,"data":terminal}).to_string();
        fs::write(&log, event("run")).unwrap();
        assert!(copy_job(&dst, &job).is_err());
        fs::write(&log, event("stale") + "\n").unwrap();
        assert!(copy_job(&dst, &job).is_err());
        assert!(!dst.exists());
        fs::write(&log, event("run") + "\n").unwrap();
        assert_eq!(copy_job(&dst, &job).unwrap(), record);
        assert_eq!(
            fs::read(dst.join("jobs/replay/events.jsonl")).unwrap(),
            fs::read(log).unwrap()
        );
        fs::remove_dir_all(base).unwrap();
    }
}
fn rss(handle: RawHandle) -> Option<usize> {
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    (unsafe {
        GetProcessMemoryInfo(
            handle,
            &mut counters,
            size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        )
    } != 0)
        .then_some(counters.WorkingSetSize)
}
// Keep per-PID working sets. Shared pages make their sum unsuitable as total memory.
fn webview_rss() -> Option<Vec<Value>> {
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snapshot == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
            return None;
        }
        let snapshot = OwnedHandle::from_raw_handle(snapshot);
        let mut p = PROCESSENTRY32W {
            dwSize: size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        let mut more = Process32FirstW(snapshot.as_raw_handle(), &mut p);
        let mut pairs = Vec::new();
        while more != 0 {
            if String::from_utf16_lossy(&p.szExeFile)
                .trim_end_matches('\0')
                .eq_ignore_ascii_case("msedgewebview2.exe")
            {
                pairs.push((p.th32ProcessID, p.th32ParentProcessID));
            }
            more = Process32NextW(snapshot.as_raw_handle(), &mut p);
        }
        let mut known = vec![std::process::id()];
        let mut rows = Vec::new();
        while let Some(i) = pairs.iter().position(|(_, parent)| known.contains(parent)) {
            let (pid, parent) = pairs.swap_remove(i);
            known.push(pid);
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            let bytes = if h.is_null() {
                None
            } else {
                rss(OwnedHandle::from_raw_handle(h).as_raw_handle())
            };
            rows.push(json!({"pid":pid,"parent":parent,"rss":bytes}));
        }
        Some(rows)
    }
}
pub fn sample(worker: RawHandle, pid: u32) -> Reply<Value> {
    let ms = START.get().ok_or("未启动性能测试")?.elapsed().as_secs_f64() * 1000.;
    Ok(
        json!({"sinceMainMs":ms,"spans":std::mem::take(&mut *SPANS.lock().unwrap()),"desktopPid":std::process::id(),"workerPid":pid,"desktopRss":rss(unsafe{GetCurrentProcess()}),"workerRss":rss(worker),"webview":webview_rss()}),
    )
}
#[tauri::command]
pub fn bench_monitor(window: tauri::WebviewWindow) -> Reply<Value> {
    if !enabled() {
        return Err("未启动性能测试".into());
    }
    let monitor = window
        .current_monitor()
        .map_err(|e| e.to_string())?
        .ok_or("未检测到显示器")?;
    let name = monitor
        .name()
        .map(|s| s.encode_utf16().chain([0]).collect::<Vec<_>>());
    let mut settings = DEVMODEW {
        dmSize: size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    let hz = name.and_then(|s| {
        (unsafe { EnumDisplaySettingsW(s.as_ptr(), ENUM_CURRENT_SETTINGS, &mut settings) } != 0
            && settings.dmDisplayFrequency > 1)
            .then_some(settings.dmDisplayFrequency)
    });
    Ok(
        json!({"name":monitor.name(),"hz":hz,"scale":monitor.scale_factor(),"size":monitor.size(),"mode":mode()}),
    )
}
#[tauri::command]
pub fn record_bench(app: tauri::AppHandle, report: Value) -> Reply<()> {
    if !enabled() {
        return Err("未启动性能测试".into());
    }
    let file = home().join(format!("benchmark-{}.json", std::process::id()));
    fs::write(file, report.to_string()).map_err(|e| e.to_string())?;
    app.exit(if report["passed"] == true { 0 } else { 1 });
    Ok(())
}
