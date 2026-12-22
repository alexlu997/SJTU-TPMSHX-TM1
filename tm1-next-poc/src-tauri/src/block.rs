use crate::engine::Reply;
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::Read,
    os::windows::{
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::{Path, PathBuf},
};
use windows_sys::Win32::Storage::FileSystem::*;

const INVALID: &str = "场数据格式或身份不匹配";
const ACCESS: &str = "交换文件不可用或不安全";
const CAP: usize = 64 * 1024 * 1024;

pub fn token(s: &str) -> bool {
    s.len() == 32
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

// Resolve the open handle, not a second lookup of the pathname.
fn final_name(f: &File) -> Reply<Vec<u16>> {
    let mut buf = vec![0u16; 32768];
    let n = unsafe {
        GetFinalPathNameByHandleW(f.as_raw_handle(), buf.as_mut_ptr(), buf.len() as u32, 0)
    } as usize;
    if n == 0 || n >= buf.len() {
        return Err(ACCESS.into());
    }
    buf.truncate(n);
    Ok(buf)
}
fn open(path: &Path, dir: bool, lock: bool) -> Reply<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(lock)
        .share_mode(if dir || lock {
            FILE_SHARE_READ | FILE_SHARE_WRITE
        } else {
            FILE_SHARE_READ
        })
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
        .map_err(|_| ACCESS)?;
    let meta = file.metadata().map_err(|_| ACCESS)?;
    if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || (if dir { !meta.is_dir() } else { !meta.is_file() })
    {
        return Err(ACCESS.into());
    }
    if !dir {
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0
            || info.nNumberOfLinks != 1
        {
            return Err(ACCESS.into());
        }
    }
    Ok(file)
}
// The directory handle denies rename and deletion for the entire read.
pub struct Pinned {
    path: PathBuf,
    handle: File,
}
impl Pinned {
    pub fn new(path: PathBuf) -> Reply<Self> {
        Ok(Self {
            handle: open(&path, true, false)?,
            path,
        })
    }
    fn child(&self, name: &str, dir: bool, lock: bool) -> Reply<File> {
        let f = open(&self.path.join(name), dir, lock)?;
        let mut expected = final_name(&self.handle)?;
        expected.push(b'\\' as u16);
        expected.extend(name.encode_utf16());
        if final_name(&f)? != expected {
            return Err(ACCESS.into());
        }
        Ok(f)
    }
    pub fn session(&self, id: &str) -> Reply<Self> {
        if !token(id) {
            return Err(ACCESS.into());
        }
        Ok(Self {
            path: self.path.join(id),
            handle: self.child(id, true, false)?,
        })
    }
    pub fn read(&self, name: &str, n: usize) -> Reply<Vec<u8>> {
        let mut f = self.child(name, false, false)?;
        if n > crate::mesh::CAP || f.metadata().map_err(|_| ACCESS)?.len() != n as u64 {
            return Err(INVALID.into());
        }
        let mut bytes = vec![0; n];
        f.read_exact(&mut bytes).map_err(|_| ACCESS)?;
        Ok(bytes)
    }
    pub fn reclaim(&self) {
        let Ok(entries) = fs::read_dir(&self.path) else {
            return;
        };
        for entry in entries.flatten() {
            let Ok(dir) = self.session(&entry.file_name().to_string_lossy()) else {
                continue;
            };
            let Ok(lock) = dir.child("session.lock", false, true) else {
                continue;
            };
            if lock.try_lock().is_err() {
                continue;
            }
            let Ok(files) = fs::read_dir(&dir.path) else {
                continue;
            };
            let mut clean = true;
            for f in files.flatten() {
                let name = f.file_name();
                let name = name.to_string_lossy();
                if name == "session.lock" {
                    continue;
                }
                let id = name
                    .strip_prefix(".tmp-")
                    .unwrap_or(&name)
                    .strip_suffix(".bin");
                if !id.is_some_and(token)
                    || dir.child(&name, false, false).is_err()
                    || fs::remove_file(f.path()).is_err()
                {
                    clean = false
                }
            }
            if clean {
                drop(lock);
                if fs::remove_file(dir.path.join("session.lock")).is_ok() {
                    drop(dir.handle);
                    let _ = fs::remove_dir(dir.path);
                }
            }
        }
    }
}

#[cfg_attr(test, derive(Default))]
pub struct Layout {
    pub bytes: usize,
    edges: Vec<usize>,
}
impl Layout {
    pub fn check(v: &Value, job: &str, result: &str) -> Reply<Self> {
        let shape: Vec<usize> =
            serde_json::from_value(v["cell_shape"].clone()).map_err(|_| INVALID)?;
        let d = shape.len();
        if !(2..=3).contains(&d)
            || v["dimension"] != d
            || v["format"] != "tm1.field-block/0"
            || v["job_id"] != job
            || result.is_empty()
            || v["result_id"] != result
            || !v["resource_id"].as_str().is_some_and(token)
            || v["schema_version"] != "three_module_v1"
            || !v["backend_version"].as_str().is_some_and(|x| !x.is_empty())
            || v["length_unit"] != "m"
            || v["dtype"] != "float64-le"
            || v["order"] != "C"
            || v["axis_order"] != json!(&["x", "y", "z"][..d])
        {
            return Err(INVALID.into());
        }
        let mut edges = vec![];
        let mut cells = 1usize;
        let mut bytes = 0usize;
        for (&n, axis) in shape.iter().zip(["x", "y", "z"]) {
            if n == 0 || n > CAP / 8 {
                return Err(INVALID.into());
            }
            cells = cells
                .checked_mul(n)
                .filter(|n| *n <= CAP / 24)
                .ok_or(INVALID)?;
            edges.push(json!({"axis":axis,"shape":[n+1],"offset_bytes":bytes}));
            bytes += 8 * (n + 1);
        }
        let mut fields = vec![];
        for name in ["Ta", "Tb", "Ts"] {
            fields.push(json!({"name":name,"shape":shape,"offset_bytes":bytes,"association":"cell-centered","component":null,"unit":"K"}));
            bytes += cells * 8;
        }
        if bytes > CAP
            || v["byte_length"] != bytes
            || v["edges"] != Value::Array(edges)
            || v["fields"] != Value::Array(fields)
        {
            return Err(INVALID.into());
        }
        Ok(Self {
            bytes,
            edges: shape.iter().map(|x| x + 1).collect(),
        })
    }
    pub fn validate(&self, raw: &[u8]) -> Reply<()> {
        let mut data = raw
            .chunks_exact(8)
            .map(|x| f64::from_le_bytes(x.try_into().unwrap()));
        if raw.len() != self.bytes {
            return Err(INVALID.into());
        }
        for &n in &self.edges {
            if data.next() != Some(0.) {
                return Err(INVALID.into());
            }
            let mut last = 0.;
            for v in data.by_ref().take(n - 1) {
                if !v.is_finite() || v <= last {
                    return Err(INVALID.into());
                }
                last = v;
            }
        }
        if !data.all(f64::is_finite) {
            return Err(INVALID.into());
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bad_bytes() {
        let layout = Layout {
            bytes: 88,
            edges: vec![3, 2],
        };
        let mut raw: Vec<_> = [
            0f64, 0.01, 0.03, 0., 0.02, 400., 390., 300., 310., 350., 348.,
        ]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
        layout.validate(&raw).unwrap();
        assert!(layout.validate(&raw[..80]).is_err());
        raw[80..].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(layout.validate(&raw).is_err());
        raw[80..].copy_from_slice(&348f64.to_le_bytes());
        raw[8..16].fill(0);
        assert!(layout.validate(&raw).is_err());
    }
    #[test]
    fn field_identity() {
        let mut d = json!({"job_id":"job","result_id":"result","resource_id":"a".repeat(32),"format":"tm1.field-block/0","dimension":2,"cell_shape":[1,1],"length_unit":"m","order":"C","schema_version":"three_module_v1","backend_version":"test","dtype":"float64-le","axis_order":["x","y"],"byte_length":56,
            "edges":[{"axis":"x","shape":[2],"offset_bytes":0},{"axis":"y","shape":[2],"offset_bytes":16}]});
        d["fields"]=Value::Array(["Ta","Tb","Ts"].iter().enumerate().map(|(i,name)|json!({"name":name,"shape":[1,1],"offset_bytes":32+8*i,"association":"cell-centered","component":null,"unit":"K"})).collect());
        Layout::check(&d, "job", "result").unwrap();
        assert!(Layout::check(&d, "other", "result").is_err());
        assert!(Layout::check(&d, "job", "stale").is_err());
        d["fields"][1]["offset_bytes"] = json!(32);
        assert!(Layout::check(&d, "job", "result").is_err());
    }
    #[test]
    fn links_and_locks() {
        let root = crate::home().join(format!("tmp/block-test-{}", std::process::id()));
        let id = "abcdef0123456789abcdef0123456789";
        let path = root.join(id);
        fs::create_dir_all(&path).unwrap();
        let pin = Pinned::new(root.clone()).unwrap();
        assert!(pin.session("../x").is_err());
        let lock = File::create(path.join("session.lock")).unwrap();
        lock.try_lock().unwrap();
        let name = format!("{id}.bin");
        let p = path.join(&name);
        fs::write(&p, [1u8]).unwrap();
        fs::hard_link(&p, root.join("other")).unwrap();
        assert!(pin.session(id).unwrap().read(&name, 1).is_err());
        fs::remove_file(root.join("other")).unwrap();
        assert!(pin.session(id).unwrap().read(&name, 2).is_err());
        assert_eq!(pin.session(id).unwrap().read(&name, 1).unwrap(), [1u8]);
        let orphan = root.join("b".repeat(32));
        fs::create_dir(&orphan).unwrap();
        fs::write(orphan.join("session.lock"), [0]).unwrap();
        fs::write(orphan.join(format!(".tmp-{name}")), [1]).unwrap();
        let saved = root.join("results.h5");
        fs::write(&saved, [42]).unwrap();
        pin.reclaim();
        assert!(!orphan.exists());
        assert_eq!(fs::read(&saved).unwrap(), [42]);
        fs::remove_file(saved).unwrap();
        assert!(p.exists());
        drop(lock);
        pin.reclaim();
        assert!(!path.exists());
        drop(pin);
        fs::remove_dir(root).unwrap();
    }
}
