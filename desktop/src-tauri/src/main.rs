#![cfg_attr(not(test), windows_subsystem = "windows")]
mod bench;
mod block;
mod engine;
mod mesh;
mod tree;
use engine::{fixture, home, Inputs, Reply, Worker};
use serde_json::{json, Value};
use tauri::{ipc::Response, Manager, State, WebviewUrl, WebviewWindowBuilder};
use tokio::sync::Mutex;

use std::time::Duration;
use tokio::{
    sync::{MappedMutexGuard, MutexGuard},
    time::timeout,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    MessageBoxW, IDYES, MB_DEFBUTTON2, MB_ICONWARNING, MB_YESNO,
};
#[derive(Default)]
struct Session {
    worker: Mutex<Option<Worker>>,
    watch: tree::Watch,
}
impl Session {
    async fn current(&self, generation: u32) -> Reply<MappedMutexGuard<'_, Worker>> {
        let guard = self.worker.lock().await;
        MutexGuard::try_map(guard, |slot| {
            slot.as_mut()
                .and_then(|w| (w.generation == generation && w.alive()).then_some(w))
        })
        .map_err(|_| engine::OFFLINE.into())
    }
    async fn stop(&self, grace: Duration) {
        let result = timeout(grace, async {
            let mut guard = self.worker.lock().await;
            if let Some(mut worker) = guard.take() {
                worker.shutdown().await;
            } else if let Ok(pin) = block::Pinned::new(home().join("exchange")) {
                pin.reclaim()
            }
        })
        .await;
        if result.is_err() {
            self.watch.stop();
            let _ = timeout(Duration::from_secs(2), async {
                let mut guard = self.worker.lock().await;
                drop(guard.take());
                if let Ok(pin) = block::Pinned::new(home().join("exchange")) {
                    pin.reclaim()
                }
            })
            .await;
        }
    }
}
// Check idle Workers even if WebView2 throttles background timers. An in-flight RPC handles EOF itself.
async fn monitor(app: tauri::AppHandle, generation: u32) {
    loop {
        tokio::time::sleep(Duration::from_millis(250)).await;
        let session = app.state::<Session>();
        let Ok(mut slot) = session.worker.try_lock() else {
            continue;
        };
        let Some(w) = slot.as_mut() else { return };
        if w.generation != generation {
            return;
        }
        if !w.alive() {
            slot.take();
            drop(slot);
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.eval(format!(
                    "window.dispatchEvent(new CustomEvent('tm1-exited',{{detail:{generation}}}))"
                ));
            }
            return;
        }
    }
}
#[tauri::command]
async fn bench_sample(generation: u32, session: State<'_, Session>) -> Reply<Value> {
    session.current(generation).await?.sample()
}
#[tauri::command]
async fn bench_replay(generation: u32, session: State<'_, Session>) -> Reply<Value> {
    session.current(generation).await?.replay().await
}

#[tauri::command]
async fn connect(app: tauri::AppHandle, session: State<'_, Session>) -> Reply<Value> {
    let mut service = session.worker.lock().await;
    if !service.as_mut().is_some_and(Worker::alive) {
        service.take();
        let worker = Worker::start(&session.watch).await?;
        tauri::async_runtime::spawn(monitor(app, worker.generation));
        *service = Some(worker);
    }
    Ok(
        json!({"generation":service.as_ref().unwrap().generation,"hello":service.as_ref().unwrap().hello, "cases":[fixture(0)?,fixture(1)?,fixture(2)?,fixture(3)?]}),
    )
}
#[tauri::command]
async fn simulate(input: Inputs, generation: u32, session: State<'_, Session>) -> Reply<Value> {
    session.current(generation).await?.start_run(input).await
}
#[tauri::command]
async fn job(action: String, generation: u32, session: State<'_, Session>) -> Reply<Value> {
    session.current(generation).await?.control(&action).await
}
#[tauri::command]
async fn preview(
    input: Inputs,
    suggest: bool,
    generation: u32,
    session: State<'_, Session>,
) -> Reply<Value> {
    session
        .current(generation)
        .await?
        .preview(input, suggest)
        .await
}
#[tauri::command]
async fn describe(id: String, generation: u32, session: State<'_, Session>) -> Reply<Value> {
    session.current(generation).await?.describe(&id).await
}
#[tauri::command]
async fn fields(
    id: String,
    discard: bool,
    generation: u32,
    session: State<'_, Session>,
) -> Reply<Response> {
    let raw = session
        .current(generation)
        .await?
        .consume(&id, discard)
        .await?;
    Ok(Response::new(raw))
}
#[tauri::command]
async fn describe_mesh(
    request: engine::MeshRequest,
    phase: String,
    detail: String,
    generation: u32,
    session: State<'_, Session>,
) -> Reply<Value> {
    session
        .current(generation)
        .await?
        .describe_mesh(request, phase, detail)
        .await
}
#[tauri::command]
async fn mesh_bytes(
    id: String,
    discard: bool,
    generation: u32,
    session: State<'_, Session>,
) -> Reply<Response> {
    let raw = session
        .current(generation)
        .await?
        .consume_mesh(&id, discard)
        .await?;
    Ok(Response::new(raw))
}
#[tauri::command]
async fn show_files(
    job_id: Option<String>,
    generation: u32,
    session: State<'_, Session>,
) -> Reply<()> {
    session
        .current(generation)
        .await?
        .show_files(job_id.as_deref())
}
fn self_check() -> bool {
    std::env::args_os().any(|a| a == "--self-check")
}
#[tauri::command]
async fn probe_transport() -> Reply<Response> {
    if !self_check() {
        return Err("仅用于传输测试".into());
    }
    let mut raw = Vec::with_capacity(24_000_000);
    for i in 0..3_000_000 {
        raw.extend_from_slice(&(i as f64).to_le_bytes());
    }
    Ok(Response::new(raw))
}
#[tauri::command]
fn record_check(app: tauri::AppHandle, report: Value) -> Reply<()> {
    if !self_check() {
        return Err("仅用于界面测试".into());
    }
    std::fs::write(home().join("self-check.json"), report.to_string())
        .map_err(|e| e.to_string())?;
    app.exit(if report["passed"] == true { 0 } else { 1 });
    Ok(())
}
fn main() {
    bench::init();
    let app = tauri::Builder::default()
        .manage(Session::default())
        .invoke_handler(tauri::generate_handler![
            connect,
            bench_sample,
            bench_replay,
            bench::bench_monitor,
            bench::record_bench,
            simulate,
            preview,
            describe,
            job,
            fields,
            describe_mesh,
            mesh_bytes,
            show_files,
            probe_transport,
            record_check
        ])
        .setup(|app| {
            let data = home().join("webview");
            std::fs::create_dir_all(&data)?;
            let builder =
                WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()));
            let builder = if self_check() {
                builder
                    .visible(false)
                    .initialization_script("window.__TM1_SELF_CHECK__=true;")
            } else if bench::enabled() {
                builder.initialization_script("window.__TM1_BENCH__=true;")
            } else {
                builder
            };
            builder
                .title("TM1 Next  ·  桌面验证版")
                .inner_size(1300., 760.)
                .min_inner_size(940., 610.)
                .prevent_overflow()
                .center()
                .data_directory(data)
                .always_on_top(bench::enabled())
                .focused(bench::enabled())
                .build()?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("TM1 startup failed");
    app.run(|app, event| {
        let session = app.state::<Session>();
        match event {
            tauri::RunEvent::WindowEvent{event:tauri::WindowEvent::CloseRequested{api,..},..}=>{
                let confirm=session.worker.try_lock().map_or(true,|slot|slot.as_ref().is_some_and(Worker::needs_confirmation));
                if confirm && !self_check() {
                    let message="计算服务正在工作或任务已暂停。关闭将停止当前会话，不能在本版中跨会话恢复。已保存的结果不会删除。是否关闭？\0".encode_utf16().collect::<Vec<_>>();
                    let owner=app.get_webview_window("main").and_then(|w|w.hwnd().ok()).map_or(std::ptr::null_mut(),|h|h.0);
                    if unsafe{MessageBoxW(owner,message.as_ptr(),windows_sys::w!("关闭工作台"),MB_YESNO|MB_ICONWARNING|MB_DEFBUTTON2)}!=IDYES {api.prevent_close()}
                }
            },
            tauri::RunEvent::Exit=>tauri::async_runtime::block_on(session.stop(Duration::from_secs(9))),
            _=>{}
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[tokio::test]
    async fn busy_session_has_a_shutdown_deadline() {
        let session = Session::default();
        let lock = session.worker.lock().await;
        timeout(
            Duration::from_secs(4),
            session.stop(Duration::from_millis(10)),
        )
        .await
        .unwrap();
        drop(lock);
        assert!(session.current(1).await.is_err());
    }
    async fn terminal(worker: &mut Worker) -> Value {
        for _ in 0..450 {
            tokio::time::sleep(Duration::from_millis(200)).await;
            let s = worker.control("status").await.unwrap();
            if !matches!(s["state"].as_str(), Some("submitted" | "running")) {
                return s;
            }
        }
        panic!("worker did not finish")
    }
    fn example(dim: u8) -> Inputs {
        let cfg = fixture(dim - 2).unwrap();
        serde_json::from_value(json!({"preset":dim-2,"tpms":cfg["geometry"]["tpms"],"nx":cfg["solver"]["Nx"],"ny":cfg["solver"]["Ny"],"nz":cfg["solver"]["Nz"],"ta":cfg["fluid_A"]["T_in_K"],"tb":cfg["fluid_B"]["T_in_K"],
        "ua":cfg["fluid_A"]["u_mps"],"ub":cfg["fluid_B"]["u_mps"],"cell":cfg["geometry"]["L_cell_mm"],"wall":cfg["geometry"]["t_wall_mm"]})).unwrap()
    }
    #[tokio::test]
    #[ignore = "requires a configured Python interpreter and published native libraries"]
    async fn real_engine() {
        let mut service = Worker::start(&tree::Watch::default()).await.unwrap();
        for d in 2..=5 {
            assert_eq!(
                service.preview(example(d), false).await.unwrap()["ports"]
                    .as_array()
                    .unwrap()
                    .len(),
                4
            );
            assert!(service.preview(example(d), true).await.unwrap()["Nx"].is_number());
        }
        // Shanghai Diamond high exceeds the former three-million-triangle cap.
        let mut input = example(5);
        input.tpms = "Diamond".into();
        let high = service
            .describe_mesh(
                engine::MeshRequest::Config { input },
                "S".into(),
                "high".into(),
            )
            .await
            .unwrap();
        let high_id = high["resource_id"].as_str().unwrap();
        assert!((3_000_001..=4_000_000).contains(&high["triangle_count"].as_u64().unwrap()));
        let payload = service.consume_mesh(high_id, false).await.unwrap();
        assert_eq!(high["byte_length"], payload.len());
        drop(payload);
        let mut invalid = example(2);
        invalid.wall = invalid.cell;
        assert!(service.start_run(invalid).await.is_err());
        service.start_run(example(2)).await.unwrap();
        assert!(service.start_run(example(3)).await.is_err());
        service.control("cancel").await.unwrap();
        assert_eq!(terminal(&mut service).await["state"], "cancelled");
        let mut history = vec![];
        for dim in [3, 2] {
            service.start_run(example(dim)).await.unwrap();
            if dim == 2 {
                service.control("pause").await.unwrap();
                let paused = terminal(&mut service).await;
                assert_eq!(paused["state"], "paused", "{paused}");
                service.control("resume").await.unwrap();
            }
            let s = terminal(&mut service).await;
            assert_eq!(s["state"], "completed", "{s}");
            assert!(service.describe("other").await.is_err());
            let id = s["id"].as_str().unwrap();
            let drop_me = service.describe(id).await.unwrap();
            service
                .consume(drop_me["descriptor"]["resource_id"].as_str().unwrap(), true)
                .await
                .unwrap();
            let meta = service.describe(id).await.unwrap();
            let descriptor = &meta["descriptor"];
            let rid = descriptor["resource_id"].as_str().unwrap();
            if dim == 3 {
                let preview = service
                    .describe_mesh(
                        engine::MeshRequest::Config { input: example(3) },
                        "A".into(),
                        "low".into(),
                    )
                    .await
                    .unwrap();
                let previous = preview["resource_id"].as_str().unwrap();
                let mesh = service
                    .describe_mesh(
                        engine::MeshRequest::Result {
                            job_id: id.into(),
                            result_id: descriptor["result_id"].as_str().unwrap().into(),
                            field: "Ts".into(),
                        },
                        "S".into(),
                        "low".into(),
                    )
                    .await
                    .unwrap();
                let mesh_id = mesh["resource_id"].as_str().unwrap();
                assert!(service.consume_mesh(previous, false).await.is_err());
                assert!(service.consume_mesh(rid, true).await.is_err());
                assert!(service.consume(mesh_id, true).await.is_err());
                let payload = service.consume_mesh(mesh_id, false).await.unwrap();
                assert_eq!(mesh["byte_length"], payload.len());
                assert!(service.consume_mesh(mesh_id, false).await.is_err());
            }
            assert!(service.consume("../x", false).await.is_err());
            let bytes = service.consume(rid, false).await.unwrap();
            assert_eq!(descriptor["byte_length"], bytes.len());
            assert!(service.consume(rid, false).await.is_err());
            assert_eq!(descriptor["dimension"], dim);
            let mut bad = descriptor.clone();
            bad["fields"][1]["offset_bytes"] = json!(0);
            assert!(
                block::Layout::check(&bad, id, descriptor["result_id"].as_str().unwrap()).is_err()
            );
            assert_eq!(
                meta["metrics"]["Q"]["unit"],
                if dim == 2 { "W/m" } else { "W" }
            );
            history.push((id.to_owned(), meta.clone(), bytes));
            println!(
                "{dim}D {} {} {}",
                meta["metrics"]["Q"], meta["status"], descriptor["result_id"]
            );
        }
        let (id, first, bytes) = &history[0];
        let restored = service.describe(id).await.unwrap();
        assert_eq!(restored["metrics"], first["metrics"]);
        let resource = restored["descriptor"]["resource_id"].as_str().unwrap();
        assert_eq!(&service.consume(resource, false).await.unwrap(), bytes);
        let mesh = service
            .describe_mesh(
                engine::MeshRequest::Result {
                    job_id: id.clone(),
                    result_id: first["descriptor"]["result_id"].as_str().unwrap().into(),
                    field: "Ts".into(),
                },
                "S".into(),
                "low".into(),
            )
            .await
            .unwrap();
        service
            .consume_mesh(mesh["resource_id"].as_str().unwrap(), false)
            .await
            .unwrap();
        service.shutdown().await;
    }
}
