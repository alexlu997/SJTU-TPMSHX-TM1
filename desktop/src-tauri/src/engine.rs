use crate::block::{token, Layout, Pinned};
use crate::mesh::MeshLayout;
use crate::{
    bench,
    tree::{Tree, Watch},
};
use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc,
};
use std::time::Instant;
pub const OFFLINE: &str = "计算服务已断开，请重新连接。";
static GENERATION: AtomicU32 = AtomicU32::new(1);
use serde::Deserialize;
use serde_json::{json, Value};
#[cfg(not(feature = "portable"))]
use std::path::Path;
use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    process::Stdio,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    time::timeout,
};

pub type Reply<T> = Result<T, String>;
const PROTOCOL: &str = "tm1.protocol/1";
const MAX_FRAME: usize = 16 * 1024 * 1024;
const LIB: &str = "native/lib/windows-x64";

fn io_error(e: std::io::Error) -> String {
    format!("本机计算服务：{e}")
}
pub fn home() -> PathBuf {
    #[cfg(feature = "portable")]
    {
        std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .to_owned()
    }
    #[cfg(not(feature = "portable"))]
    {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_owned()
    }
}
fn root() -> PathBuf {
    if cfg!(feature = "portable") {
        home().join("engine")
    } else {
        std::env::var_os("TM1_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| home().parent().unwrap().to_owned())
    }
}
fn libraries() -> PathBuf {
    #[cfg(feature = "portable")]
    {
        root().join(LIB)
    }
    #[cfg(not(feature = "portable"))]
    {
        std::env::var_os("TM1_NATIVE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root().join(LIB))
    }
}
fn python() -> Reply<Command> {
    #[cfg(not(feature = "portable"))]
    let mut cmd = if let Some(path) = std::env::var_os("TM1_PYTHON") {
        Command::new(path)
    } else {
        let path = fs::read_to_string(root().join(".venv-path")).map_err(io_error)?;
        Command::new(path.lines().next().ok_or("未配置计算环境")?.trim())
    };
    #[cfg(feature = "portable")]
    let mut cmd = Command::new(root().join("python/python.exe"));
    fs::create_dir_all(home().join("tmp")).map_err(io_error)?;
    cmd.current_dir(root())
        .arg("-B")
        .creation_flags(0x08000000)
        .env(
            "PYTHONPATH",
            std::env::join_paths([root(), root().join("src")]).map_err(|e| e.to_string())?,
        )
        .env("PYTHONUTF8", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("TEMP", home().join("tmp"))
        .env("TMP", home().join("tmp"))
        .env(
            "TPMSHX_NATIVE_SOLVER_EXTENSION",
            libraries().join("_tm1_solver.pyd"),
        );
    for name in ["geometry", "result", "preparation"] {
        cmd.env(
            format!("TPMSHX_{}_EXTENSION", name.to_uppercase()),
            libraries().join(format!("_tm1_{name}.pyd")),
        );
    }
    #[cfg(not(feature = "portable"))]
    if let Some(path) = std::env::var_os("TPMSHX_GEOMETRY_EXTENSION") {
        cmd.env("TPMSHX_GEOMETRY_EXTENSION", path);
    }
    Ok(cmd)
}

pub fn fixture(preset: u8) -> Reply<Value> {
    if preset == 2 || preset == 3 {
        let mut cfg: Value = serde_json::from_str(include_str!("../../fixtures/shanghai.json"))
            .map_err(|_| "上海预设无效")?;
        if preset == 3 {
            let depth = cfg["geometry"]["Lz_m"].as_f64().ok_or("未指定深度")?;
            for side in ["bc_A", "bc_B"] {
                for end in ["in", "out"] {
                    cfg[side][format!("{end}_z_ctr")] = json!(depth / 2.);
                    cfg[side][format!("{end}_z_w")] = json!(depth);
                }
            }
        }
        cfg["solver"] = if preset == 2 {
            json!({"Nx":84,"Ny":24,"Nz":1})
        } else {
            json!({"Nx":92,"Ny":14,"Nz":10})
        };
        return Ok(cfg);
    }
    if preset > 1 {
        return Err("未知示例".into());
    }
    let dim = preset + 2;
    let raw = fs::read(root().join(format!("examples/cases/air_{dim}d.json"))).map_err(io_error)?;
    serde_json::from_slice(&raw).map_err(|e| e.to_string())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inputs {
    pub preset: u8,
    pub tpms: String,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub ta: f64,
    pub tb: f64,
    pub ua: f64,
    pub ub: f64,
    pub wall: f64,
    pub cell: f64,
}
impl Inputs {
    fn apply(&self) -> Reply<Value> {
        if !matches!(self.tpms.as_str(), "Gyroid" | "Diamond") {
            return Err("未知晶格拓扑".into());
        }
        let mut cfg = fixture(self.preset)?;
        cfg["geometry"]["tpms"] = json!(self.tpms);
        if self.nx == 0
            || self.ny == 0
            || self.nz == 0
            || (self.nz == 1) != (self.preset % 2 == 0)
            || self.nx.saturating_mul(self.ny).saturating_mul(self.nz) > 2_000_000
        {
            return Err(
                "请输入正整数网格，二维 Nz 固定为 1，三维 Nz 至少为 2；桌面版上限为 200 万单元。"
                    .into(),
            );
        }
        cfg["solver"] = json!({"Nx":self.nx,"Ny":self.ny,"Nz":self.nz});
        if [self.ta, self.tb, self.ua, self.ub, self.wall, self.cell]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || self.wall >= self.cell
        {
            return Err("输入须为正数，壁厚须小于胞元尺寸。".into());
        }
        for (side, t, u) in [("fluid_A", self.ta, self.ua), ("fluid_B", self.tb, self.ub)] {
            cfg[side]["T_in_K"] = json!(t);
            cfg[side]["u_mps"] = json!(u);
        }
        cfg["geometry"]["t_wall_mm"] = json!(self.wall);
        cfg["geometry"]["L_cell_mm"] = json!(self.cell);
        Ok(cfg)
    }
}

#[derive(Deserialize)]
#[serde(tag = "source", rename_all = "lowercase", deny_unknown_fields)]
pub enum MeshRequest {
    Config {
        input: Inputs,
    },
    Result {
        job_id: String,
        result_id: String,
        field: String,
    },
}

#[derive(Default)]
struct Handles {
    live_field: Option<(String, Layout)>,
    live_mesh: Option<(String, MeshLayout)>,
}
fn take_live<T>(slot: &mut Option<(String, T)>, id: &str) -> Reply<T> {
    if !slot.as_ref().is_some_and(|(s, _)| s == id) {
        return Err("交换数据已失效".into());
    }
    Ok(slot.take().unwrap().1)
}

fn inlets(config: &Value) -> Reply<[f64; 2]> {
    let read = |side: &str| {
        config[side]["T_in_K"]
            .as_f64()
            .filter(|t| t.is_finite() && *t > 0.)
            .ok_or("入口温度无效")
    };
    Ok([read("fluid_A")?, read("fluid_B")?])
}

// The registry key is the job ID. Only the current Worker can populate it.
struct CompletedRun {
    inlets_k: [f64; 2],
    output_dir: PathBuf,
    converged: bool,
    result_id: Option<String>,
}

pub struct Worker {
    child: Child,
    tree: Arc<Tree>,
    pub generation: u32,
    deadline: Duration,
    replay: Option<Value>,
    resume_origin: Option<Value>,
    inlets_k: Option<[f64; 2]>,
    session: PathBuf,
    seq: u64,
    pub hello: Value,
    job: Value,
    report: Value,
    out: PathBuf,
    connected: bool,
    _root: Pinned,
    exchange: Option<Pinned>,
    handles: Handles,
    completed: HashMap<String, CompletedRun>,
}

impl Worker {
    pub async fn start(watch: &Watch) -> Reply<Self> {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_micros();
        let session = home()
            .join("runs")
            .join(format!("{ts}-{}", std::process::id()));
        fs::create_dir_all(&session).map_err(io_error)?;
        let log = fs::File::create(session.join("startup.log")).map_err(io_error)?;
        let tables = session.join("tables");
        fs::create_dir(&tables).map_err(io_error)?;
        let base = home().join("exchange");
        fs::create_dir_all(&base).map_err(io_error)?;
        let pinned = Pinned::new(base.clone())?;
        pinned.reclaim();
        let replay = bench::import(&session)?;
        let child = python()?
            .kill_on_drop(true)
            .env("TM1_FIELD_EXCHANGE_ROOT", base)
            .args(["main.py", "worker", "--job-store"])
            .arg(session.join("jobs"))
            .arg("--native-library")
            .arg(libraries().join("_tm1_solver.pyd"))
            .arg("--native-table-directory")
            .arg(tables)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(log)
            .spawn()
            .map_err(io_error)?;
        let mut service = Self::attach(child, watch, session, pinned)?;
        service.replay = replay;
        let hello = service
            .rpc(
                "protocol.hello",
                json!({"client":"desktop-poc", "protocols":[PROTOCOL]}),
            )
            .await?;
        let operations = hello["operations"]
            .as_array()
            .ok_or("计算服务缺少操作清单")?;
        if hello["protocol"] != PROTOCOL
            || [
                "case.preview_grid",
                "geometry.export_lattice_mesh",
                "result.export_surface_mesh",
                "result.export_field_block",
                "result.release_block",
                "model.suggest_grid",
            ]
            .iter()
            .any(|op| !operations.contains(&json!(op)))
        {
            return Err("计算协议不匹配".into());
        }
        service.exchange = Some(
            service._root.session(
                hello["field_exchange_session"]
                    .as_str()
                    .ok_or("缺少交换会话")?,
            )?,
        );
        service.hello = json!({"protocol":PROTOCOL,"package_version":hello["package_version"],"native_libraries":hello["native_libraries"]});
        Ok(service)
    }
    fn attach(child: Child, watch: &Watch, session: PathBuf, pinned: Pinned) -> Reply<Self> {
        let tree = watch.bind(&child).map_err(io_error)?;
        Ok(Self {
            child,
            tree,
            generation: GENERATION.fetch_add(1, Ordering::Relaxed),
            deadline: Duration::from_secs(60),
            replay: None,
            resume_origin: None,
            inlets_k: None,
            session,
            seq: 0,
            hello: Value::Null,
            job: Value::Null,
            report: Value::Null,
            out: PathBuf::new(),
            connected: true,
            _root: pinned,
            exchange: None,
            handles: Handles::default(),
            completed: HashMap::new(),
        })
    }
    pub fn sample(&self) -> Reply<Value> {
        bench::sample(
            self.child.raw_handle().ok_or(OFFLINE)?,
            self.child.id().ok_or(OFFLINE)?,
        )
    }
    pub async fn replay(&mut self) -> Reply<Value> {
        let record = self.replay.take().ok_or("未指定基准任务")?;
        let mut config = record["args"]["config"].clone();
        let temperatures = inlets(&config)?;
        let topology = config["geometry"]["tpms"].clone();
        let obj = config.as_object_mut().ok_or("基准算例无效")?;
        obj.remove("fluid_A");
        obj.remove("fluid_B");
        let grid = self
            .rpc("case.preview_grid", json!({"config":config}))
            .await?;
        let job = self
            .rpc("job.status", json!({"job_id":record["job_id"]}))
            .await?;
        if job["state"] != "completed"
            || job["job_id"] != record["job_id"]
            || job["route"] != "run.full"
        {
            return Err("基准任务身份不符".into());
        }
        let path = PathBuf::from(job["outputs"]["metrics"].as_str().ok_or("缺少基准指标")?);
        if path.file_name().is_none_or(|f| f != "metrics.json") {
            return Err("基准指标无效".into());
        }
        self.out = path.parent().ok_or("基准目录无效")?.to_owned();
        self.job = job;
        self.inlets_k = Some(temperatures);
        self.report = json!({"warnings":[]});
        Ok(json!({"job":self.status(),"topology":topology,"grid":grid}))
    }
    fn disconnect(&mut self) {
        self.connected = false;
        self.handles = Handles::default();
        self.completed.clear();
        self.job = Value::Null;
        self.resume_origin = None;
        self.inlets_k = None;
        self.report = Value::Null;
        self.exchange.take();
        self.child.stdin.take();
        self.child.stdout.take();
        self.tree.stop();
    }
    pub fn alive(&mut self) -> bool {
        if self.connected && matches!(self.child.try_wait(), Ok(None)) {
            return true;
        }
        self.disconnect();
        false
    }
    pub fn needs_confirmation(&self) -> bool {
        self.active() || self.job["state"] == "paused"
    }
    async fn rpc(&mut self, method: &str, params: Value) -> Reply<Value> {
        if !self.connected {
            return Err(OFFLINE.into());
        }
        let result = self.exchange_rpc(method, params).await;
        if !self.connected {
            self.disconnect();
            return Err(format!("{OFFLINE}{}", result.err().unwrap_or_default()));
        }
        result
    }
    async fn exchange_rpc(&mut self, method: &str, params: Value) -> Reply<Value> {
        self.seq += 1;
        let id = self.seq.to_string();
        let frame =
            serde_json::to_vec(&json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
                .map_err(|e| e.to_string())?;
        if frame.len() > MAX_FRAME {
            return Err("请求超过协议上限".into());
        }
        self.connected = false;
        let exchange = async {
            let input = self.child.stdin.as_mut().ok_or("计算服务输入已关闭")?;
            input
                .write_u32(frame.len() as u32)
                .await
                .map_err(io_error)?;
            input.write_all(&frame).await.map_err(io_error)?;
            let output = self.child.stdout.as_mut().unwrap();
            loop {
                let n = output.read_u32().await.map_err(io_error)? as usize;
                if n == 0 || n > MAX_FRAME {
                    return Err("无效的响应长度".to_string());
                }
                let mut raw = vec![0; n];
                output.read_exact(&mut raw).await.map_err(io_error)?;
                let msg = serde_json::from_slice::<Value>(&raw).map_err(|e| e.to_string())?;
                if msg["method"] == "job.event"
                    && msg.get("id").is_none()
                    && msg["jsonrpc"] == "2.0"
                {
                    let event = &msg["params"];
                    if event["type"] == "warning" && event["job_id"] == self.job["job_id"] {
                        if let Some(warnings) = self.report["warnings"].as_array_mut() {
                            warnings.push(json!({"message":event["data"]["message"]}));
                        }
                    }
                    continue;
                }
                return Ok(msg);
            }
        };
        let mut reply = timeout(self.deadline, exchange)
            .await
            .map_err(|_| "计算服务响应超时")??;
        if reply["id"] != id || reply["jsonrpc"] != "2.0" {
            return Err("响应编号不匹配".into());
        }
        self.connected = true;
        if let Some(error) = reply.get("error") {
            let code = error["data"]["code"].as_str().unwrap_or("internal.error");
            let msg = match code {
                "input.invalid" => "请检查结构参数、网格数量和入口工况",
                "block.too_large" => "场数据超过 64 MiB，请减小网格",
                "result.identity_mismatch" => "结果与指标不匹配",
                "block.io" => "交换文件读写失败",
                "block.busy" => "交换空间不足，请稍后重试",
                "geometry.not_3d" => "二维算例没有三维晶格",
                "geometry.graded_l_unsupported" => "梯度胞元尺寸的晶格相规则尚未确定",
                "geometry.invalid" => "请核查拓扑、胞元和壁厚，壁厚须小于半个胞元",
                "mesh.too_large" => "晶格网格超过上限，请降低精细度",
                _ => "计算服务未能完成请求",
            };
            return Err(format!("{msg}（{code}）"));
        }
        reply
            .get_mut("result")
            .map(Value::take)
            .ok_or_else(|| "计算服务未返回结果".into())
    }
    fn active(&self) -> bool {
        !self.job.is_null()
            && !matches!(
                self.job["state"].as_str(),
                Some("completed" | "paused" | "cancelled" | "failed" | "interrupted")
            )
    }
    pub async fn preview(&mut self, input: Inputs, suggest: bool) -> Reply<Value> {
        let mut cfg = input.apply()?;
        if !suggest {
            if let Some(obj) = cfg.as_object_mut() {
                obj.remove("fluid_A");
                obj.remove("fluid_B");
            }
            return self.rpc("case.preview_grid", json!({"config":cfg})).await;
        }
        let g = &cfg["geometry"];
        let geom=self.rpc("model.tpms_geometry",json!({"topology":g["tpms"],"geometry_model":"tpms","L_cell_mm":input.cell,"t_wall_mm":input.wall,"k_s_W_mK":g["k_s_W_mK"]})).await?;
        self.rpc("model.suggest_grid",json!({"dimension":if input.nz>1{3}else{2},"D_h_m":geom["D_h_m"],"L_dom_m":g["L_dom_m"],"H_dom_m":g["H_dom_m"],"Lz_m":g["Lz_m"],"alpha":0.4})).await
    }
    pub async fn start_run(&mut self, input: Inputs) -> Reply<Value> {
        if self.active() {
            return Err("已有计算任务".into());
        }
        self.discard_all().await?;
        let cfg = input.apply()?;
        let report = self.rpc("case.preflight", json!({"config":cfg})).await?;
        let errors = report["errors"].as_array().ok_or("预检响应无效")?;
        if !errors.is_empty() {
            return Err("预检失败，请核查网格与入口条件。".into());
        }
        self.report = report;
        self.submit("run.full", json!({"config":cfg})).await
    }
    async fn submit(&mut self, route: &str, mut args: Value) -> Reply<Value> {
        // A resume submits only a checkpoint. Keep the original inlet pair.
        let temperatures = if route == "run.resume" {
            self.inlets_k.ok_or("缺少原始入口温度")?
        } else {
            inlets(&args["config"])?
        };
        let key = format!("run-{}", self.seq);
        let out = self.session.join(&key);
        args["output_dir"] = json!(out);
        args["checkpoint_interval_s"] = json!(60);
        let submitted = self
            .rpc(
                "job.submit",
                json!({"route":route,"idempotency_key":key,"cpu_limit":1,"args":args}),
            )
            .await?;
        self.resume_origin = (route == "run.resume").then(|| self.job.take());
        self.job = submitted;
        self.inlets_k = Some(temperatures);
        self.out = out;
        Ok(self.status())
    }
    fn status(&mut self) -> Value {
        if !self.active() {
            if let Some(mut paused) = self.resume_origin.take() {
                if matches!(self.job["state"].as_str(), Some("failed" | "interrupted")) {
                    paused["resume_failed"] = json!(true);
                    self.job = paused;
                }
            }
        }
        if self.job["state"] == "completed" {
            if let (Some(id), Some(inlets_k)) = (self.job["job_id"].as_str(), self.inlets_k) {
                self.completed
                    .entry(id.to_owned())
                    .or_insert_with(|| CompletedRun {
                        inlets_k,
                        output_dir: self.out.clone(),
                        converged: self.job["summary"]["converged"] == true,
                        result_id: None,
                    });
            }
        }
        json!({"id":self.job["job_id"],"state":self.job["state"],"progress":self.job["latest"]["progress"]["data"]["percent"],"error":self.job["error"]["code"],"resumeFailed":self.job["resume_failed"]==true, "warnings":self.report["warnings"]})
    }
    pub async fn control(&mut self, action: &str) -> Reply<Value> {
        if self.job.is_null() {
            return Err("尚无任务".into());
        }
        if action == "resume" && self.job["state"] == "paused" {
            let file = self.job["outputs"]["checkpoint"]
                .as_str()
                .ok_or("未找到检查点")?
                .to_owned();
            return self
                .submit("run.resume", json!({"checkpoint_file":file}))
                .await;
        }
        if !matches!(action, "status" | "pause" | "cancel") {
            return Err("无效的任务操作".into());
        }
        if self.active() {
            self.job = self
                .rpc(
                    &format!("job.{action}"),
                    json!({"job_id":self.job["job_id"]}),
                )
                .await?;
        }
        Ok(self.status())
    }
    async fn release(&mut self, id: &str) -> Reply<()> {
        let released = self
            .rpc("result.release_block", json!({"resource_id":id}))
            .await?;
        if released["released"] != true {
            return Err("交换资源释放失败".into());
        }
        Ok(())
    }
    async fn discard_field(&mut self) -> Reply<()> {
        if let Some((id, _)) = self.handles.live_field.take() {
            self.release(&id).await?
        }
        Ok(())
    }
    async fn discard_mesh(&mut self) -> Reply<()> {
        if let Some((id, _)) = self.handles.live_mesh.take() {
            self.release(&id).await?
        }
        Ok(())
    }
    async fn discard_all(&mut self) -> Reply<()> {
        let field = self.discard_field().await;
        field.and(self.discard_mesh().await)
    }
    fn completed_run(&self, id: &str) -> Reply<&CompletedRun> {
        self.completed
            .get(id)
            .ok_or_else(|| "本次会话中没有该已完成任务".into())
    }
    fn check_mesh_result(&self, job_id: &str, result_id: &str) -> Reply<()> {
        if self.completed_run(job_id)?.result_id.as_deref() != Some(result_id) {
            return Err("晶格与当前结果不匹配".into());
        }
        Ok(())
    }
    pub async fn describe_mesh(
        &mut self,
        request: MeshRequest,
        phase: String,
        detail: String,
    ) -> Reply<Value> {
        if self.active() {
            return Err("计算中暂停晶格预览".into());
        }
        if !matches!(phase.as_str(), "A" | "B" | "S")
            || !matches!(detail.as_str(), "low" | "medium" | "high")
        {
            return Err("无效的晶格选项".into());
        }
        let (method, params) = match request {
            MeshRequest::Config { input } => {
                if input.nz < 2 {
                    return Err("二维算例没有三维晶格".into());
                }
                (
                    "geometry.export_lattice_mesh",
                    json!({"config":input.apply()?,"phase":phase,"detail":detail}),
                )
            }
            MeshRequest::Result {
                job_id,
                result_id,
                field,
            } => {
                self.check_mesh_result(&job_id, &result_id)?;
                if !matches!(field.as_str(), "Ta" | "Tb" | "Ts") {
                    return Err("晶格与当前结果不匹配".into());
                }
                (
                    "result.export_surface_mesh",
                    json!({"job_id":job_id,"expected_result_id":result_id,"field":field,"phase":phase,"detail":detail}),
                )
            }
        };
        self.discard_mesh().await?;
        let start = Instant::now();
        let desc = self.rpc(method, params.clone()).await?;
        bench::mark("meshExportRpc", start);
        let id = desc["resource_id"].as_str().filter(|s| token(s));
        if id.is_some_and(|id| {
            self.handles
                .live_field
                .as_ref()
                .is_some_and(|(f, _)| f == id)
        }) {
            return Err("重复的交换资源标识".into());
        }
        match MeshLayout::check(&desc, &params) {
            Ok(layout) => self.handles.live_mesh = id.map(|s| (s.to_owned(), layout)),
            Err(e) => {
                if let Some(id) = id {
                    self.release(id).await?
                }
                return Err(e);
            }
        }
        Ok(desc)
    }
    pub async fn describe(&mut self, job: &str) -> Reply<Value> {
        if self.active() {
            return Err("计算中暂停历史结果切换".into());
        }
        let run = self.completed_run(job)?;
        let converged = run.converged;
        let inlets_k = run.inlets_k;
        let start = Instant::now();
        let folder = Pinned::new(run.output_dir.clone())?;
        let n = run
            .output_dir
            .join("metrics.json")
            .metadata()
            .map_err(io_error)?
            .len();
        if n > MAX_FRAME as u64 {
            return Err("指标记录过大".into());
        }
        let report: Value = serde_json::from_slice(&folder.read("metrics.json", n as usize)?)
            .map_err(|_| "指标文件无效")?;
        let result = report["source_result_id"]
            .as_str()
            .ok_or("指标缺少结果标识")?;
        if run.result_id.as_deref().is_some_and(|id| id != result) {
            return Err("指标与已登记结果不匹配（result.identity_mismatch）".into());
        }
        self.discard_field().await?;
        let design = &report["qualification"]["design"];
        let mut metrics = json!({});
        for k in [
            "Q",
            "dP_A",
            "dP_B",
            "T_out_A",
            "T_out_B",
            "energy_imbalance_rel",
        ] {
            let m = &report["metrics"][k];
            metrics[k] = json!({"unit":m["spec"]["unit"],"value":m["value"],"status":m["status"]});
        }
        bench::mark("metrics", start);
        let start = Instant::now();
        let desc = self
            .rpc(
                "result.export_field_block",
                json!({"job_id":job,"expected_result_id":result}),
            )
            .await?;
        bench::mark("fieldExportRpc", start);
        let start = Instant::now();
        let id = desc["resource_id"]
            .as_str()
            .filter(|s| token(s))
            .ok_or("交换标识无效")?
            .to_owned();
        if self
            .handles
            .live_mesh
            .as_ref()
            .is_some_and(|(m, _)| m == &id)
        {
            return Err("重复的交换资源标识".into());
        }
        let layout = match Layout::check(&desc, job, result) {
            Ok(l) => l,
            Err(e) => {
                self.release(&id).await?;
                return Err(e);
            }
        };
        bench::mark("fieldDescriptor", start);
        self.completed.get_mut(job).unwrap().result_id = Some(result.to_owned());
        self.handles.live_field = Some((id, layout));
        Ok(
            json!({"descriptor":desc,"inletsK":inlets_k,"metrics":metrics,"status":design["status"],"requirements":design["requirements"],"converged":converged}),
        )
    }
    pub async fn consume(&mut self, id: &str, discard: bool) -> Reply<Vec<u8>> {
        let layout = take_live(&mut self.handles.live_field, id)?;
        self.read_block(id, discard, layout.bytes, |raw| layout.validate(raw))
            .await
    }
    pub async fn consume_mesh(&mut self, id: &str, discard: bool) -> Reply<Vec<u8>> {
        let layout = take_live(&mut self.handles.live_mesh, id)?;
        self.read_block(id, discard, layout.bytes, |raw| layout.validate(raw))
            .await
    }
    async fn read_block(
        &mut self,
        id: &str,
        discard: bool,
        bytes: usize,
        validate: impl FnOnce(&[u8]) -> Reply<()>,
    ) -> Reply<Vec<u8>> {
        let start = Instant::now();
        let data = if discard {
            Ok(vec![])
        } else {
            self.exchange
                .as_ref()
                .ok_or_else(|| "交换已关闭".to_string())
                .and_then(|p| p.read(&format!("{id}.bin"), bytes))
                .and_then(|raw| {
                    bench::mark("read", start);
                    let check = Instant::now();
                    validate(&raw)?;
                    bench::mark("validate", check);
                    Ok(raw)
                })
        };
        let release = Instant::now();
        self.release(id).await?;
        bench::mark("releaseRpc", release);
        data
    }
    fn result_directory(&self, job_id: Option<&str>) -> Reply<&PathBuf> {
        let id = job_id
            .or_else(|| self.job["job_id"].as_str())
            .ok_or("尚无已完成结果")?;
        Ok(&self.completed_run(id)?.output_dir)
    }
    pub fn show_files(&self, job_id: Option<&str>) -> Reply<()> {
        std::process::Command::new("explorer.exe")
            .arg(self.result_directory(job_id)?)
            .spawn()
            .map_err(io_error)?;
        Ok(())
    }
    pub async fn shutdown(&mut self) {
        self.exchange.take();
        self.handles = Handles::default();
        let _ = timeout(Duration::from_secs(7), async {
            if self.connected {
                let _ = self.rpc("sys.shutdown", json!({})).await;
            }
            self.child.stdin.take();
            let _ = self.child.wait().await;
        })
        .await;
        self.disconnect();
        let _ = timeout(Duration::from_secs(1), self.child.wait()).await;
        self._root.reclaim();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mock_worker() -> Worker {
        let dir = home().join("tmp");
        fs::create_dir_all(&dir).unwrap();
        let child = Command::new("cmd.exe")
            .args(["/d", "/q", "/c", "for /l %i in (1,1,128) do @pause >nul"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut w = Worker::attach(
            child,
            &Watch::default(),
            dir.clone(),
            Pinned::new(dir.clone()).unwrap(),
        )
        .unwrap();
        w.exchange = Some(Pinned::new(dir).unwrap());
        w
    }
    #[tokio::test]
    async fn stale_generation_cannot_access_replacement() {
        let session = crate::Session::default();
        let old = mock_worker();
        let id = old.generation;
        *session.worker.lock().await = Some(old);
        assert!(session.current(id).await.is_ok());
        let new = mock_worker();
        let next = new.generation;
        *session.worker.lock().await = Some(new);
        assert!(session.current(id).await.is_err());
        assert!(session.current(next).await.is_ok());
    }
    fn complete(w: &mut Worker, id: &str, converged: bool) {
        w.inlets_k = Some(inlets(&fixture(1).unwrap()).unwrap());
        w.job = json!({"job_id":id,"state":"completed","summary":{"converged":converged}});
        w.out = w.session.join(id);
        w.status();
        w.completed.get_mut(id).unwrap().result_id = Some(format!("result-{id}"));
        w.status();
    }
    #[tokio::test]
    async fn completed_runs_are_bound_to_their_own_directory_and_identity() {
        let mut w = mock_worker();
        assert!(w.result_directory(None).is_err());
        complete(&mut w, "first", true);
        complete(&mut w, "second", false);
        assert_eq!(w.result_directory(None).unwrap(), &w.session.join("second"));
        assert!(w.show_files(Some("unknown")).is_err());
        assert!(w.describe("unknown").await.is_err());
        assert!(w.check_mesh_result("unknown", "result-first").is_err());
        assert!(w.check_mesh_result("first", "result-second").is_err());
        for state in ["running", "paused", "cancelled", "failed"] {
            w.job = json!({"job_id":"third","state":state});
            w.status();
            assert_eq!(w.completed.len(), 2);
            assert!(w.completed_run("first").unwrap().converged);
            assert!(!w.completed_run("second").unwrap().converged);
            assert_eq!(
                w.result_directory(Some("first")).unwrap(),
                &w.session.join("first")
            );
            w.check_mesh_result("first", "result-first").unwrap();
            if state == "running" {
                assert!(w.describe("first").await.unwrap_err().contains("计算中"));
            }
        }
    }
    #[tokio::test]
    async fn submitted_and_resumed_runs_keep_their_inlets() {
        let mut w = mock_worker();
        complete(&mut w, "first", true);
        let mut cfg = fixture(1).unwrap();
        cfg["fluid_A"]["T_in_K"] = json!(392.75);
        w.inlets_k = Some(inlets(&cfg).unwrap());
        w.resume_origin = Some(json!({"state":"paused"}));
        w.job = json!({"job_id":"resumed","state":"completed"});
        w.status();
        assert_eq!(w.completed["first"].inlets_k, [422., 322.]);
        assert_eq!(w.completed["resumed"].inlets_k, [392.75, 322.]);
    }
    #[tokio::test]
    async fn replay_checks_inlets_before_preview() {
        let mut w = mock_worker();
        for value in [Value::Null, json!("300"), json!(0), json!(-1)] {
            let mut cfg = fixture(3).unwrap();
            cfg["fluid_B"]["T_in_K"] = value;
            w.replay = Some(json!({"args":{"config":cfg}}));
            assert_eq!(w.replay().await.unwrap_err(), "入口温度无效");
        }
    }
    #[tokio::test]
    async fn failed_resume_keeps_the_previous_checkpoint() {
        let mut w = mock_worker();
        complete(&mut w, "old", true);
        w.job = json!({"state":"failed"});
        w.resume_origin =
            Some(json!({"state":"paused","job_id":"original","outputs":{"checkpoint":"saved.h5"}}));
        let restored = w.status();
        assert!(
            restored["id"] == "original"
                && restored["resumeFailed"] == true
                && w.needs_confirmation()
        );
        assert_eq!(w.job["outputs"]["checkpoint"], "saved.h5");
        w.check_mesh_result("old", "result-old").unwrap();
    }
    #[tokio::test]
    async fn timeout_and_exit_retire_handles() {
        for exit in [true, false] {
            let mut w = mock_worker();
            w.handles.live_field = Some(("f".into(), Layout::default()));
            w.handles.live_mesh = Some(("m".into(), MeshLayout::default()));
            complete(&mut w, "old", true);
            w.job = json!({"state":"running"});
            if exit {
                w.child.kill().await.unwrap();
                assert!(!w.alive())
            } else {
                w.deadline = Duration::from_millis(1);
                let error = w.rpc("test", json!({})).await.unwrap_err();
                assert!(
                    error.starts_with(OFFLINE) && error.contains("超时"),
                    "{error}"
                )
            }
            assert!(
                !w.connected
                    && w.completed.is_empty()
                    && w.job.is_null()
                    && w.exchange.is_none()
                    && w.handles.live_field.is_none()
                    && w.handles.live_mesh.is_none()
            );
            assert!(w.rpc("test", json!({})).await.is_err());
            for worker in [&mut w, &mut mock_worker()] {
                assert!(worker.describe("old").await.is_err());
                assert!(worker.check_mesh_result("old", "result").is_err());
                assert!(worker.show_files(Some("old")).is_err());
            }
        }
    }
    #[test]
    fn isolated_handles() {
        let mut handles = Handles {
            live_field: Some((String::from("field"), Layout::default())),
            live_mesh: Some((String::from("mesh"), MeshLayout::default())),
        };
        assert!(take_live(&mut handles.live_field, "mesh").is_err());
        assert!(take_live(&mut handles.live_mesh, "field").is_err());
        take_live(&mut handles.live_mesh, "mesh").unwrap();
        assert!(take_live(&mut handles.live_mesh, "mesh").is_err());
        assert!(handles.live_field.is_some());
        handles.live_mesh = Some((String::from("new"), MeshLayout::default()));
        take_live(&mut handles.live_field, "field").unwrap();
        assert!(take_live(&mut handles.live_mesh, "mesh").is_err());
        take_live(&mut handles.live_mesh, "new").unwrap();
    }
    #[test]
    fn topology() {
        let mut input = Inputs {
            preset: 3,
            tpms: "Diamond".into(),
            nx: 92,
            ny: 14,
            nz: 10,
            ta: 400.,
            tb: 300.,
            ua: 1.,
            ub: 1.,
            wall: 0.6,
            cell: 7.,
        };
        assert_eq!(input.apply().unwrap()["geometry"]["tpms"], "Diamond");
        input.tpms = "other".into();
        assert!(input.apply().is_err());
    }
}
