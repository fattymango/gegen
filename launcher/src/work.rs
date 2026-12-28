//! The work behind the window: checking the computer, installing, updating, starting and uninstalling Gegen.
//! Runs on its own thread and reports to the window through `Ui`.

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use crate::{Check, Msg, Screen, Ui, Verdict};

const REPO: &str = "fattymango/gegen";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const PORT: u16 = 8000;
const UV_VERSION: &str = "0.13.10";
const TORCH: [&str; 2] = ["torch==2.14.1", "torchvision==0.29.1"];

/// What `print(torch.__version__, torchvision.__version__)` shows when TORCH is installed from `build`'s index.
fn torch_wanted(build: &str) -> String {
    TORCH.map(|t| format!("{}+{build}", t.split("==").nth(1).unwrap())).join(" ")
}
const PNL_COMMIT: &str = "42088864170f75ea02e76d20e9a9a1db59edb3e3"; // github.com/mguti97/PnLCalib, as install.sh
const PNL_RELEASE: &str = "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0";
const PNL_WEIGHTS: [(&str, &str); 2] = [
    ("SV_kp", "7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113"),
    ("SV_lines", "d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455"),
];
const MODELS: [(&str, &str, &str); 2] = [
    ("models/football/gegen-detector.pth", "Football detector", "https://huggingface.co/fattymango/gegen-detector/resolve/main/gegen-detector.pth"),
    ("models/pitch/gegen-pitch.pth", "Pitch model", "https://huggingface.co/fattymango/gegen-pitch/resolve/main/gegen-pitch.pth"),
];
const APP_ASSET: &str = "gegen-app.zip";
const EXE_ASSET: &str = "gegen-setup.exe";
/// Program files an update replaces. Everything else in the folder (data, runs, models, .venv) is left alone.
const APP_PARTS: [&str; 5] = ["gegen", "web", "requirements.lock", "README.md", "LICENSE"];

const MIN_DISK_GB: f64 = 15.0; // PyTorch with CUDA, Python, models and the download cache, plus room for a match
const MIN_RAM_GB: f64 = 8.0;
const MIN_VRAM_GB: f64 = 4.0; // the detector at full size; less runs out of GPU memory
const MIN_DRIVER: f64 = 528.0; // CUDA 12.6 PyTorch on Windows (Linux: 525)
const MIN_DRIVER_CU130: f64 = 580.0; // CUDA 13.0 PyTorch, which RTX 50-series (Blackwell) cards need

pub type Res<T> = Result<T, String>;

pub struct Opts {
    pub check_only: bool,
    pub uninstall: bool,
    pub no_update: bool,
    pub yes: bool, // install without waiting for the Install button (unless the check says it can't work)
}

/// The whole job, start to finish. Errors end up on the window's error screen.
pub fn run(o: Opts, ui: Ui, rx: Receiver<Msg>) {
    if let Err(e) = job(&o, &ui, &rx) {
        ui.set(Screen::Failed(e));
    }
}

fn job(o: &Opts, ui: &Ui, rx: &Receiver<Msg>) -> Res<()> {
    let root = home();
    fs::create_dir_all(&root).map_err(|e| format!("Can't create {}: {e}", root.display()))?;
    if o.uninstall {
        ui.set(Screen::Uninstall { folder: root.display().to_string() });
        return match rx.recv() {
            Ok(Msg::Uninstall { delete_matches }) => {
                let done = uninstall(&root, delete_matches);
                ui.set(Screen::Done(done));
                Ok(())
            }
            _ => Ok(()),
        };
    }
    let installed = root.join(".setup-done").exists();
    if o.check_only || !installed {
        ui.set(Screen::Checking);
        let (checks, verdict) = check_system(&root);
        ui.set(Screen::Checked { checks: crate::check_lines(&checks), verdict, check_only: o.check_only });
        if o.check_only || verdict == Verdict::Stop || !(o.yes || matches!(rx.recv(), Ok(Msg::Go))) {
            return Ok(());
        }
    }
    let version = fs::read_to_string(root.join("VERSION")).ok().map(|s| s.trim().to_string());
    let local_zip = std::env::var_os("GEGEN_APP_ZIP").map(PathBuf::from);
    let mut w = Work::new(ui, if installed { "Updating Gegen" } else { "Installing Gegen" });
    let latest = if o.no_update || local_zip.is_some() {
        None
    } else {
        w.step("Checking for updates");
        match latest_release() {
            Ok(r) => Some(r),
            Err(_) if installed => None, // offline: start what's installed
            Err(e) => return Err(format!("Installing Gegen needs the internet.\n\n{e}")),
        }
    };

    // Gegen still running (this window's, or one left behind): close it, or the update would be skipped
    if installed && server_up() {
        if let Some((tag, _)) = &latest {
            if is_update(tag, version.as_deref()) {
                w.step("Closing the running Gegen to update it");
                kill_server(ui);
            }
        }
    }
    // a newer launcher first, so it is the one that installs the new app
    if let Some((tag, assets)) = &latest {
        if cfg!(windows) && newer(tag, VERSION) {
            if let Some(url) = asset(assets, EXE_ASSET) {
                w.step(&format!("Updating this app to {tag}"));
                let tmp = root.join("gegen-new.exe");
                w.download(&url, &tmp)?;
                self_replace::self_replace(&tmp).map_err(|e| format!("Can't update this app: {e}"))?;
                let _ = fs::remove_file(&tmp);
                let me = std::env::current_exe().map_err(|e| e.to_string())?;
                quiet(&mut Command::new(me).args(std::env::args().skip(1))).spawn().map_err(|e| e.to_string())?;
                ui.set(Screen::Close);
                return Ok(());
            }
        }
    }
    let target = latest.as_ref().map(|(t, _)| t.trim_start_matches('v').to_string());
    if let Some(zip) = &local_zip {
        w.step("Unpacking Gegen");
        install_app(&root, zip)?;
        setup(&root, &mut w)?;
        write(&root.join("VERSION"), "local")?;
    } else if let Some((tag, assets)) = latest.as_ref().filter(|_| version != target || !installed) {
        if installed {
            w.title(&format!("Updating Gegen to {tag}"));
        }
        let url = asset(assets, APP_ASSET).ok_or(format!("Release {tag} has no {APP_ASSET}"))?;
        let zip = root.join(APP_ASSET);
        w.step(&format!("Downloading Gegen {tag}"));
        w.download(&url, &zip)?;
        install_app(&root, &zip)?;
        let _ = fs::remove_file(&zip);
        setup(&root, &mut w)?;
        write(&root.join("VERSION"), target.as_deref().unwrap_or(VERSION))?;
    } else if !installed {
        setup(&root, &mut w)?;
    }
    if cfg!(windows) {
        install_launcher(&root);
    }
    start(&root, ui, rx, &mut w)
}

/// The install folder: GEGEN_HOME, else the user's local app data folder.
pub fn home() -> PathBuf {
    if let Some(h) = std::env::var_os("GEGEN_HOME") {
        return PathBuf::from(h);
    }
    if cfg!(windows) {
        PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_else(|| ".".into())).join("Gegen")
    } else {
        PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into())).join(".local/share/gegen")
    }
}

// ---------- progress reporting ----------

/// The install screen: a title, the steps done so far, the current one and its progress.
struct Work<'a> {
    ui: &'a Ui,
    title: String,
    done: Vec<String>,
    step: String,
}

impl<'a> Work<'a> {
    fn new(ui: &'a Ui, title: &str) -> Self {
        Work { ui, title: title.into(), done: vec![], step: String::new() }
    }
    fn title(&mut self, t: &str) {
        self.title = t.into();
        self.show(None, "");
    }
    fn step(&mut self, s: &str) {
        if !self.step.is_empty() {
            self.done.push(std::mem::take(&mut self.step));
        }
        self.step = s.into();
        self.show(None, "");
    }
    fn show(&self, progress: Option<f32>, detail: &str) {
        self.ui.set(Screen::Working {
            title: self.title.clone(),
            done: self.done.clone(),
            step: self.step.clone(),
            progress,
            detail: detail.into(),
        });
    }
    fn download(&self, url: &str, dest: &Path) -> Res<()> {
        download(url, dest, &mut |got, total| {
            if total > 0 {
                self.show(Some(got as f32 / total as f32), &format!("{} of {} MB", got >> 20, total >> 20));
            } else {
                self.show(None, &format!("{} MB", got >> 20));
            }
        })
    }
    /// Run a command, showing its latest output line under the step.
    fn cmd(&self, c: &mut Command) -> Res<()> {
        let mut child = quiet(c).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("{:?}: {e}", c.get_program()))?;
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        for pipe in [child.stdout.take().map(|p| Box::new(p) as Box<dyn Read + Send>), child.stderr.take().map(|p| Box::new(p) as Box<dyn Read + Send>)]
            .into_iter()
            .flatten()
        {
            let tx = tx.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                    let _ = tx.send(line);
                }
            });
        }
        drop(tx);
        let mut tail: Vec<String> = vec![];
        for line in rx {
            let l = line.trim().to_string();
            if !l.is_empty() {
                self.show(None, &l);
                tail.push(l);
                if tail.len() > 8 {
                    tail.remove(0);
                }
            }
        }
        let s = child.wait().map_err(|e| e.to_string())?;
        if s.success() {
            Ok(())
        } else {
            Err(format!("{} failed.\n\n{}", self.step, tail.join("\n")))
        }
    }
}

// ---------- checking the computer ----------

/// What this computer has, checked before anything is downloaded: Stop for problems that rule Gegen out,
/// Slow for ones it works around.
pub fn check_system(root: &Path) -> (Vec<Check>, Verdict) {
    let mut checks = vec![];
    let mut verdict = Verdict::Ready;
    let mut add = |ok: bool, title: String, note: &str, v: Verdict| {
        checks.push(Check { ok, title, note: note.into() });
        if !ok && v > verdict {
            verdict = v;
        }
    };
    match gpu() {
        Gpu::Ready { name, vram_gb, driver } => {
            add(true, format!("Graphics card: {name}"), "", Verdict::Ready);
            if vram_gb < MIN_VRAM_GB {
                add(false, format!("Graphics memory: {vram_gb:.1} GB"), &format!("Gegen needs about {MIN_VRAM_GB:.0} GB, so it may run out of memory."), Verdict::Slow);
            } else {
                add(true, format!("Graphics memory: {vram_gb:.0} GB"), "", Verdict::Ready);
            }
            let min = if blackwell() { MIN_DRIVER_CU130 } else { MIN_DRIVER - if cfg!(windows) { 0.0 } else { 3.0 } };
            if driver < min {
                add(false, format!("NVIDIA driver {driver}"), "Too old for Gegen. Update it from nvidia.com/drivers, then open this again.", Verdict::Stop);
            } else {
                add(true, format!("NVIDIA driver {driver}"), "", Verdict::Ready);
            }
        }
        Gpu::Broken(why) => add(false, format!("NVIDIA card found, but its driver isn't working ({why})"), "Restart the computer, or reinstall the driver from nvidia.com/drivers.", Verdict::Slow),
        Gpu::None => add(false, "No NVIDIA graphics card".into(), "Gegen still works, but on the processor alone a full match takes many hours.", Verdict::Slow),
    }
    let (disk, ram) = disk_and_ram(root);
    if let Some(d) = disk {
        if d < MIN_DISK_GB {
            add(false, format!("Free disk space: {d:.0} GB"), &format!("Gegen needs about {MIN_DISK_GB:.0} GB. Free up some space, then open this again."), Verdict::Stop);
        } else {
            add(true, format!("Free disk space: {d:.0} GB"), "", Verdict::Ready);
        }
    }
    if let Some(r) = ram {
        if r < MIN_RAM_GB - 0.5 {
            add(false, format!("Memory: {r:.0} GB"), &format!("{MIN_RAM_GB:.0} GB or more is recommended; long matches may not fit."), Verdict::Slow);
        } else {
            add(true, format!("Memory: {r:.0} GB"), "", Verdict::Ready);
        }
    }
    (checks, verdict)
}

enum Gpu {
    Ready { name: String, vram_gb: f64, driver: f64 },
    Broken(String),
    None,
}

fn gpu() -> Gpu {
    let out = quiet(Command::new("nvidia-smi").args(["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])).output();
    let Ok(out) = out else { return Gpu::None }; // no nvidia-smi: no NVIDIA driver
    let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    let first = text.lines().next().unwrap_or("").trim().to_string();
    if !out.status.success() {
        // "Failed to initialize NVML: Driver/library version mismatch" -> the part after the colon
        return Gpu::Broken(first.rsplit(": ").next().unwrap_or("nvidia-smi failed").to_string());
    }
    let f: Vec<&str> = first.split(',').map(str::trim).collect();
    match f.as_slice() {
        [name, mib, driver, ..] => Gpu::Ready {
            name: name.to_string(),
            vram_gb: mib.parse::<f64>().unwrap_or(0.0) / 1024.0,
            driver: driver.split('.').take(2).collect::<Vec<_>>().join(".").parse().unwrap_or(0.0),
        },
        _ => Gpu::Broken(format!("unexpected answer: {first}")),
    }
}

fn has_nvidia() -> bool {
    matches!(gpu(), Gpu::Ready { .. })
}

/// An RTX 50-series (Blackwell, compute capability 10 or more) card. The CUDA 12.6 PyTorch the test matches ran on
/// has no kernels for these, so they get the CUDA 13.0 build of the same version. A driver too old to report
/// compute_cap is too old for one of these cards anyway.
fn blackwell() -> bool {
    let out = quiet(Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"])).output();
    let Ok(out) = out else { return false };
    out.status.success()
        && String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.trim().parse::<f64>().ok()).any(|cap| cap >= 10.0)
}

/// Free space on the install drive and total memory, in GB (None when it can't be read).
fn disk_and_ram(root: &Path) -> (Option<f64>, Option<f64>) {
    let gb = |s: &str| s.trim().parse::<f64>().ok().map(|b| b / 1e9);
    if cfg!(windows) {
        let drive: String = root.display().to_string().chars().take(3).collect();
        let ps = format!("[IO.DriveInfo]::new('{drive}').AvailableFreeSpace; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory");
        let out = quiet(Command::new("powershell").args(["-NoProfile", "-Command", &ps])).output();
        let text = out.map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
        let mut l = text.lines();
        (l.next().and_then(gb), l.next().and_then(gb))
    } else {
        let disk = Command::new("df").arg("-Pk").arg(root).output().ok().and_then(|o| {
            let t = String::from_utf8_lossy(&o.stdout).to_string();
            t.lines().nth(1)?.split_whitespace().nth(3)?.parse::<f64>().ok().map(|k| k * 1024.0 / 1e9)
        });
        let ram = fs::read_to_string("/proc/meminfo").ok().and_then(|t| {
            t.lines().find(|l| l.starts_with("MemTotal"))?.split_whitespace().nth(1)?.parse::<f64>().ok().map(|k| k * 1024.0 / 1e9)
        });
        (disk, ram)
    }
}

// ---------- releases ----------

fn latest_release() -> Res<(String, Vec<(String, String)>)> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let body = agent()
        .get(&url)
        .set("User-Agent", "gegen-launcher")
        .timeout(Duration::from_secs(10))
        .call()
        .map_err(|e| e.to_string())?
        .into_string()
        .map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let tag = v["tag_name"].as_str().ok_or("no tag in the latest release")?.to_string();
    let assets = v["assets"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| Some((x["name"].as_str()?.to_string(), x["browser_download_url"].as_str()?.to_string()))).collect())
        .unwrap_or_default();
    Ok((tag, assets))
}

fn asset(assets: &[(String, String)], name: &str) -> Option<String> {
    assets.iter().find(|(n, _)| n == name).map(|(_, u)| u.clone())
}

fn version_parts(v: &str) -> Vec<u64> {
    v.trim_start_matches('v').split('.').map(|p| p.parse().unwrap_or(0)).collect()
}

/// Is release `a` newer than version `b` (both like v1.2.3)?
pub fn newer(a: &str, b: &str) -> bool {
    version_parts(a) > version_parts(b)
}

// ---------- install ----------

/// Replace the program files with the ones in the release zip, keeping matches, models and the Python env.
fn install_app(root: &Path, zip: &Path) -> Res<()> {
    for part in APP_PARTS {
        let p = root.join(part);
        if p.is_dir() {
            fs::remove_dir_all(&p).map_err(|e| format!("Can't remove the old {part}: {e}"))?;
        }
    }
    unzip(zip, root, false)
}

fn setup(root: &Path, w: &mut Work) -> Res<()> {
    let _ = fs::remove_file(root.join(".setup-done"));
    let uv = uv(root, w)?;
    let py = venv_python(root);
    let env = [("UV_PYTHON_INSTALL_DIR", root.join("python")), ("UV_CACHE_DIR", root.join("cache"))];
    if !py.exists() {
        w.step("Python");
        w.cmd(Command::new(&uv).args(["venv", "--managed-python", "--python", "3.12", ".venv"]).current_dir(root).envs(env.clone()))?;
    }
    let gpu = has_nvidia();
    let build = match (gpu, gpu && blackwell()) {
        (true, true) => "cu130",
        (true, false) => "cu126",
        _ => "cpu",
    };
    let index = format!("https://download.pytorch.org/whl/{build}");
    // Updates skip the PyTorch step when the exact build is already there (its label promised a 3 GB download).
    // An install from before Blackwell cards got CUDA 13.0 has the CUDA 12.6 build, which already counts as
    // torch==2.14.1 to uv: swap it once, on the next update.
    let have = quiet(Command::new(&py).args(["-c", "import torch, torchvision; print(torch.__version__, torchvision.__version__)"])).output();
    let have = have.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    if have != torch_wanted(build) {
        w.step(if gpu { "PyTorch for NVIDIA cards (about 3 GB, the longest step)" } else { "PyTorch" });
        let swap: &[&str] =
            if build == "cu130" && !have.contains("+cu130") { &["--reinstall-package", "torch", "--reinstall-package", "torchvision"] } else { &[] };
        w.cmd(Command::new(&uv).args(["pip", "install", "--python"]).arg(&py).args(TORCH).args(swap).args(["--index-url", &index]).current_dir(root).envs(env.clone()))?;
    }
    w.step("Python packages");
    w.cmd(Command::new(&uv).args(["pip", "install", "--python"]).arg(&py).args(["-r", "requirements.lock"]).current_dir(root).envs(env))?;
    for (file, name, url) in MODELS {
        let dest = root.join(file);
        if !dest.exists() {
            w.step(name);
            w.download(url, &dest)?;
        }
    }
    let pnl = root.join("PnLCalib");
    if !pnl.join("model").exists() {
        w.step("Pitch mapper");
        let zip = root.join("pnlcalib.zip");
        w.download(&format!("https://codeload.github.com/mguti97/PnLCalib/zip/{PNL_COMMIT}"), &zip)?;
        unzip(&zip, &pnl, true)?;
        let _ = fs::remove_file(&zip);
    }
    for (name, sha) in PNL_WEIGHTS {
        let f = pnl.join(name);
        if !sha_ok(&f, sha) {
            w.step(&format!("Pitch mapper weights ({name})"));
            w.download(&format!("{PNL_RELEASE}/{name}"), &f)?;
            if !sha_ok(&f, sha) {
                let _ = fs::remove_file(&f);
                return Err(format!("{name} didn't download correctly. Open Gegen again to retry."));
            }
        }
    }
    write(&root.join(".setup-done"), "")
}

/// A pinned copy of uv in the install folder (on Windows), else uv from PATH. uv fetches Python itself.
fn uv(root: &Path, w: &mut Work) -> Res<PathBuf> {
    let exe = root.join(if cfg!(windows) { "uv.exe" } else { "uv" });
    if exe.exists() {
        return Ok(exe);
    }
    if !cfg!(windows) {
        return Ok("uv".into());
    }
    w.step("Python installer (uv)");
    let zip = root.join("uv.zip");
    w.download(&format!("https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip"), &zip)?;
    unzip(&zip, root, false)?;
    let _ = fs::remove_file(&zip);
    Ok(exe)
}

fn venv_python(root: &Path) -> PathBuf {
    root.join(if cfg!(windows) { ".venv/Scripts/python.exe" } else { ".venv/bin/python" })
}

/// Copy the app into the install folder, add desktop and Start menu shortcuts and an Apps & features entry.
fn install_launcher(root: &Path) {
    let exe = root.join("gegen.exe");
    if let Ok(me) = std::env::current_exe() {
        if me != exe {
            let _ = fs::copy(&me, &exe); // fails harmlessly while the installed copy runs
        }
    }
    let ico = root.join("gegen.ico");
    let _ = fs::write(&ico, crate::logo::ico());
    let ps = format!(
        "$s = New-Object -ComObject WScript.Shell; foreach ($d in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {{ \
         $l = $s.CreateShortcut((Join-Path $d 'Gegen.lnk')); $l.TargetPath = '{}'; $l.WorkingDirectory = '{}'; $l.IconLocation = '{}'; $l.Save() }}",
        exe.display(),
        root.display(),
        ico.display()
    );
    let _ = quiet(Command::new("powershell").args(["-NoProfile", "-Command", &ps])).status();
    let key = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\Gegen";
    let uninstall = format!("\"{}\" --uninstall", exe.display());
    for (name, value) in [
        ("DisplayName", "Gegen"),
        ("DisplayVersion", VERSION),
        ("Publisher", "Gegen"),
        ("DisplayIcon", &ico.display().to_string()),
        ("InstallLocation", &root.display().to_string()),
        ("UninstallString", &uninstall),
    ] {
        let _ = quiet(Command::new("reg").args(["add", key, "/v", name, "/d", value, "/f"])).status();
    }
}

/// Remove the program, keeping the matches (data/, runs/) unless the user chose to delete them.
fn uninstall(root: &Path, delete_matches: bool) -> String {
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if (!delete_matches && (name == "data" || name.starts_with("runs"))) || name == "gegen.exe" {
                continue;
            }
            let p = entry.path();
            let _ = if p.is_dir() { fs::remove_dir_all(&p) } else { fs::remove_file(&p) };
        }
    }
    if cfg!(windows) {
        for d in ["Desktop", "Programs"] {
            let ps = format!("Remove-Item -ErrorAction SilentlyContinue (Join-Path ([Environment]::GetFolderPath('{d}')) 'Gegen.lnk')");
            let _ = quiet(Command::new("powershell").args(["-NoProfile", "-Command", &ps])).status();
        }
        let _ = quiet(Command::new("reg").args(["delete", r"HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\Gegen", "/f"])).status();
        let _ = self_replace::self_delete();
    }
    if delete_matches {
        let _ = fs::remove_dir(root);
        "Gegen is uninstalled.".into()
    } else {
        format!("Gegen is uninstalled. Your matches are still in {}.", root.display())
    }
}

// ---------- run ----------

fn start(root: &Path, ui: &Ui, rx: &Receiver<Msg>, w: &mut Work) -> Res<()> {
    if server_up() {
        open_browser();
        ui.set(Screen::Running { update: None });
        return wait_running(None, rx);
    }
    w.step("Starting Gegen");
    let log = fs::File::create(root.join("gegen.log")).map_err(|e| e.to_string())?;
    let child = quiet(
        Command::new(venv_python(root))
            .args(["-m", "gegen.api"])
            .current_dir(root)
            .env("PYTHONPATH", root)
            .env("PYTHONUTF8", "1")
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log),
    )
    .spawn()
    .map_err(|e| format!("Can't start Gegen: {e}"))?;
    *ui.child.lock().unwrap() = Some(child);
    let t0 = Instant::now();
    while !server_up() {
        if let Some(s) = ui.child.lock().unwrap().as_mut().and_then(|c| c.try_wait().ok().flatten()) {
            return Err(format!("Gegen stopped while starting ({s}). Details are in {}.", root.join("gegen.log").display()));
        }
        if t0.elapsed() > Duration::from_secs(180) {
            stop(ui);
            return Err("Gegen didn't start within 3 minutes.".into());
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    open_browser();
    ui.set(Screen::Running { update: None });
    wait_running(Some(ui), rx)
}

const UPDATE_EVERY: Duration = Duration::from_secs(3600);   // while Gegen runs, look for a new release this often

/// While Gegen runs: until it stops by itself or the user presses Stop. A newer release shows an Update button;
/// pressing it closes Gegen and opens this app again, which updates (see run) and starts the new version.
fn wait_running(ui: Option<&Ui>, rx: &Receiver<Msg>) -> Res<()> {
    let mut checked: Option<Instant> = None;
    loop {
        if checked.map_or(true, |t| t.elapsed() > UPDATE_EVERY) {
            checked = Some(Instant::now());
            if let (Some(ui), Some(tag)) = (ui, update_available()) {
                ui.set(Screen::Running { update: Some(tag) });
            }
        }
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(Msg::Open) => open_browser(),
            Ok(Msg::Update) => {
                if let Some(ui) = ui {
                    kill_server(ui);
                    let me = std::env::current_exe().map_err(|e| e.to_string())?;
                    quiet(&mut Command::new(me)).spawn().map_err(|e| format!("Can't restart to update: {e}"))?;
                    ui.set(Screen::Close);
                }
                return Ok(());
            }
            Ok(Msg::Stop) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(ui) = ui {
                    stop(ui);
                    ui.set(Screen::Close);
                }
                return Ok(());
            }
            _ => {}
        }
        if let Some(ui) = ui {
            if let Some(s) = ui.child.lock().unwrap().as_mut().and_then(|c| c.try_wait().ok().flatten()) {
                return Err(format!("Gegen stopped ({s}). Details are in {}.", home().join("gegen.log").display()));
            }
        }
    }
}

pub fn stop(ui: &Ui) {
    if let Some(mut c) = ui.child.lock().unwrap().take() {
        // the venv's python.exe only starts the real Python as its child: killing it alone left Gegen running, and
        // the next start then found it up and skipped the update
        #[cfg(windows)]
        let _ = quiet(Command::new("taskkill").args(["/F", "/T", "/PID", &c.id().to_string()])).status();
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Stop Gegen however it was started: this window's process tree, then whatever still serves Gegen's port.
fn kill_server(ui: &Ui) {
    stop(ui);
    #[cfg(windows)]
    if let Ok(out) = quiet(Command::new("netstat").args(["-ano", "-p", "tcp"])).output() {
        for pid in listening_pids(&String::from_utf8_lossy(&out.stdout), PORT) {
            let _ = quiet(Command::new("taskkill").args(["/F", "/T", "/PID", &pid.to_string()])).status();
        }
    }
    let t0 = Instant::now();
    while server_up() && t0.elapsed() < Duration::from_secs(15) {
        std::thread::sleep(Duration::from_millis(300));
    }
}

/// Process ids listening on a local TCP port, from `netstat -ano` output.
fn listening_pids(netstat: &str, port: u16) -> Vec<u32> {
    let suffix = format!(":{port}");
    let mut out: Vec<u32> = netstat
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f.len() >= 5 && f[0] == "TCP" && f[1].ends_with(&suffix) && f[3] == "LISTENING").then(|| f[4].parse().ok()).flatten()
        })
        .filter(|&p| p != 0)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Is release `tag` an update for this launcher or for the installed app (its VERSION file)?
fn is_update(tag: &str, app: Option<&str>) -> bool {
    (cfg!(windows) && newer(tag, VERSION)) || app.map_or(true, |v| v != "local" && newer(tag, v))
}

/// The newest release's tag when it is an update (none when offline).
pub fn update_available() -> Option<String> {
    let app = fs::read_to_string(home().join("VERSION")).ok().map(|s| s.trim().to_string());
    latest_release().ok().map(|(t, _)| t).filter(|t| is_update(t, app.as_deref()))
}

pub fn server_up() -> bool {
    agent().get(&format!("http://127.0.0.1:{PORT}/api/health")).timeout(Duration::from_secs(2)).call().is_ok()
}

pub fn open_browser() {
    let url = format!("http://127.0.0.1:{PORT}");
    let _ = if cfg!(windows) {
        quiet(Command::new("cmd").args(["/C", "start", "", &url])).status()
    } else if cfg!(target_os = "macos") {
        Command::new("open").arg(&url).status()
    } else {
        Command::new("xdg-open").arg(&url).status()
    };
}

// ---------- helpers ----------

/// No console window flashing up for the commands this app runs.
fn quiet(c: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    c
}

fn agent() -> ureq::Agent {
    let b = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10));
    #[cfg(windows)]
    let b = b.tls_connector(std::sync::Arc::new(native_tls::TlsConnector::new().expect("Windows TLS")));
    b.build()
}

/// Download to `dest` via a .part file (a broken download is never mistaken for a finished one), retrying.
fn download(url: &str, dest: &Path, progress: &mut dyn FnMut(u64, u64)) -> Res<()> {
    if let Some(d) = dest.parent() {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let mut last = String::new();
    for _ in 0..3 {
        match try_download(url, dest, progress) {
            Ok(()) => return Ok(()),
            Err(e) => last = e,
        }
    }
    Err(format!("Couldn't download {url}\n\n{last}"))
}

fn try_download(url: &str, dest: &Path, progress: &mut dyn FnMut(u64, u64)) -> Res<()> {
    let r = agent().get(url).set("User-Agent", "gegen-launcher").call().map_err(|e| e.to_string())?;
    let total: u64 = r.header("Content-Length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let part = dest.with_extension("part");
    let mut out = fs::File::create(&part).map_err(|e| e.to_string())?;
    let (mut body, mut buf, mut got, mut shown) = (r.into_reader(), vec![0u8; 1 << 16], 0u64, 0u64);
    loop {
        let n = body.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        got += n as u64;
        if got - shown >= 1 << 20 {
            shown = got;
            progress(got, total);
        }
    }
    if total > 0 && got != total {
        return Err(format!("got {got} of {total} bytes"));
    }
    drop(out);
    fs::rename(&part, dest).map_err(|e| e.to_string())
}

/// Unzip into `dest`; `strip` drops the archive's top folder (GitHub source zips have one).
pub fn unzip(zip: &Path, dest: &Path, strip: bool) -> Res<()> {
    let f = fs::File::open(zip).map_err(|e| format!("{}: {e}", zip.display()))?;
    let mut a = zip::ZipArchive::new(f).map_err(|e| format!("{} is not a valid zip: {e}", zip.display()))?;
    for i in 0..a.len() {
        let mut e = a.by_index(i).map_err(|e| e.to_string())?;
        let Some(rel) = e.enclosed_name() else { continue }; // skips ../ paths
        let rel: PathBuf = if strip { rel.components().skip(1).collect() } else { rel };
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out = dest.join(rel);
        if e.is_dir() {
            fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        } else {
            if let Some(d) = out.parent() {
                fs::create_dir_all(d).map_err(|e| e.to_string())?;
            }
            let mut w = fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?;
            io::copy(&mut e, &mut w).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn sha_ok(f: &Path, want: &str) -> bool {
    use sha2::{Digest, Sha256};
    let Ok(mut file) = fs::File::open(f) else { return false };
    let mut h = Sha256::new();
    if io::copy(&mut file, &mut h).is_err() {
        return false;
    }
    format!("{:x}", h.finalize()) == want
}

fn write(p: &Path, s: &str) -> Res<()> {
    fs::write(p, s).map_err(|e| format!("{}: {e}", p.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_build_matches_what_python_prints() {
        assert_eq!(torch_wanted("cu126"), "2.14.1+cu126 0.29.1+cu126");
    }

    #[test]
    fn versions() {
        assert!(newer("v0.10.0", "0.9.9"));
        assert!(newer("v1.0.0", "0.2.0"));
        assert!(!newer("v0.2.0", "0.2.0"));
        assert!(!newer("v0.1.9", "0.2.0"));
        assert!(is_update("v0.2.4", Some("0.2.3")) && !is_update("v0.2.3", Some("0.2.3")) || cfg!(windows));
        assert!(!is_update("v0.2.4", Some("local")) || cfg!(windows));   // a test build stays as it is
    }

    #[test]
    fn port_owners() {
        let netstat = "\r\nActive Connections\r\n\r\n  Proto  Local Address          Foreign Address        State           PID\r\n\
              TCP    0.0.0.0:135            0.0.0.0:0              LISTENING       1032\r\n\
              TCP    127.0.0.1:8000         0.0.0.0:0              LISTENING       13724\r\n\
              TCP    127.0.0.1:8000         127.0.0.1:51234        ESTABLISHED     13724\r\n\
              TCP    127.0.0.1:18000        0.0.0.0:0              LISTENING       999\r\n";
        assert_eq!(listening_pids(netstat, 8000), vec![13724]);
        assert_eq!(listening_pids(netstat, 9000), Vec::<u32>::new());
    }

    #[test]
    fn unzip_keeps_inside_and_strips_top() {
        let dir = std::env::temp_dir().join(format!("gegen-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let z = dir.join("a.zip");
        let mut w = zip::ZipWriter::new(fs::File::create(&z).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        w.start_file("top/model/x.py", o).unwrap();
        w.write_all(b"hi").unwrap();
        w.start_file("../evil.txt", o).unwrap();
        w.write_all(b"no").unwrap();
        w.finish().unwrap();
        unzip(&z, &dir.join("out"), true).unwrap();
        assert_eq!(fs::read_to_string(dir.join("out/model/x.py")).unwrap(), "hi");
        assert!(!dir.join("evil.txt").exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
