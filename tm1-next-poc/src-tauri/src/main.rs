#![cfg_attr(not(test), windows_subsystem = "windows")]
mod block;
mod engine;
mod mesh;
use engine::{fixture, home, Inputs, Reply, Worker};
use serde_json::{json, Value};
use tauri::{ipc::Response, Manager, State, WebviewUrl, WebviewWindowBuilder};
use tokio::sync::Mutex;

type Session = Mutex<Option<Worker>>;

#[tauri::command]
async fn connect(session: State<'_, Session>) -> Reply<Value> {
    let mut service = session.lock().await;
    if service.is_none() {
        *service = Some(Worker::start().await?);
    }
    Ok(
        json!({"hello":service.as_ref().unwrap().hello, "cases":[fixture(0)?,fixture(1)?,fixture(2)?,fixture(3)?]}),
    )
}
#[tauri::command]
async fn simulate(input: Inputs, session: State<'_, Session>) -> Reply<Value> {
    session
        .lock()
        .await
        .as_mut()
        .ok_or("尚未连接")?
        .start_run(input)
        .await
}
#[tauri::command]
async fn job(action: String, session: State<'_, Session>) -> Reply<Value> {
    session
        .lock()
        .await
        .as_mut()
        .ok_or("尚未连接")?
        .control(&action)
        .await
}
#[tauri::command]
async fn preview(input: Inputs, suggest: bool, session: State<'_, Session>) -> Reply<Value> {
    session
        .lock()
        .await
        .as_mut()
        .ok_or("尚未连接")?
        .preview(input, suggest)
        .await
}
#[tauri::command]
async fn describe(id: String, session: State<'_, Session>) -> Reply<Value> {
    session
        .lock()
        .await
        .as_mut()
        .ok_or("尚未连接")?
        .describe(&id)
        .await
}
#[tauri::command]
async fn fields(id: String, discard: bool, session: State<'_, Session>) -> Reply<Response> {
    let raw = session
        .lock()
        .await
        .as_mut()
        .ok_or("尚未连接")?
        .consume(&id, discard)
        .await?;
    Ok(Response::new(raw))
}
#[tauri::command]
async fn describe_mesh(
    request: engine::MeshRequest,
    phase: String,
    detail: String,
    session: State<'_, Session>,
) -> Reply<Value> {
    session
        .lock()
        .await
        .as_mut()
        .ok_or("尚未连接")?
        .describe_mesh(request, phase, detail)
        .await
}
#[tauri::command]
async fn mesh_bytes(id: String, discard: bool, session: State<'_, Session>) -> Reply<Response> {
    let raw = session
        .lock()
        .await
        .as_mut()
        .ok_or("尚未连接")?
        .consume_mesh(&id, discard)
        .await?;
    Ok(Response::new(raw))
}
#[tauri::command]
async fn show_files(session: State<'_, Session>) -> Reply<()> {
    session
        .lock()
        .await
        .as_ref()
        .ok_or("尚未连接")?
        .show_files()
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
    let app = tauri::Builder::default()
        .manage(Session::default())
        .invoke_handler(tauri::generate_handler![
            connect,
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
                .focused(false)
                .build()?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("TM1 startup failed");
    app.run(|app, event| {
        if let tauri::RunEvent::Exit = event {
            let session = app.state::<Session>();
            tauri::async_runtime::block_on(async {
                if let Some(mut worker) = session.lock().await.take() {
                    worker.shutdown().await;
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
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
    #[ignore = "requires the M0.3 engine checkout and published native libraries"]
    async fn real_engine() {
        let mut service = Worker::start().await.unwrap();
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
        for dim in [2, 3] {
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
            println!(
                "{dim}D {} {} {}",
                meta["metrics"]["Q"], meta["status"], descriptor["result_id"]
            );
        }
        service.shutdown().await;
    }
}
