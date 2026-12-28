//! Gegen's installer and launcher for Windows: a small native window that checks the computer, installs Gegen on
//! first run, keeps itself and the app up to date from GitHub releases, starts the app and opens it in the browser.
//!
//! Everything lives in one folder (%LOCALAPPDATA%\Gegen, or GEGEN_HOME). Updates replace only the program files;
//! the matches (data/, runs/) and downloaded models are never touched.
//!
//! Usage: gegen [--check] [--yes] [--no-update] [--uninstall]
//! Testing: GEGEN_APP_ZIP=path/to/gegen-app.zip installs that build instead of the latest release.
//! Linux and Mac use install.sh; this builds there only so the shared code can be tested.
#![cfg_attr(windows, windows_subsystem = "windows")] // a window, no console
#![cfg_attr(not(windows), allow(dead_code))] // the window is Windows-only; elsewhere only the tests build

#[cfg(windows)]
mod gui;
mod logo;
mod work;

use std::process::Child;
use std::sync::{Arc, Mutex};

pub struct Check {
    pub ok: bool,
    pub title: String,
    pub note: String,
}

/// How the computer check came out; ordered from best to worst.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub enum Verdict {
    Ready,
    Slow,
    Stop,
}

#[derive(Clone)]
pub enum Screen {
    Checking,
    Checked { checks: Vec<String>, verdict: Verdict, check_only: bool },
    Working { title: String, done: Vec<String>, step: String, progress: Option<f32>, detail: String },
    Running { update: Option<String> }, // update: a newer release to offer (its tag)
    Failed(String),
    Uninstall { folder: String },
    Done(String),
    Close,
}

/// What the user chose in the window, for the worker thread.
pub enum Msg {
    Go,
    Open,
    Stop,
    Update,
    Uninstall { delete_matches: bool },
}

/// The window's state, shared with the worker thread; `wake` asks the window to redraw.
#[derive(Clone)]
pub struct Ui {
    pub screen: Arc<Mutex<Screen>>,
    pub child: Arc<Mutex<Option<Child>>>,
    pub wake: Arc<dyn Fn() + Send + Sync>,
}

impl Ui {
    pub fn set(&self, s: Screen) {
        *self.screen.lock().unwrap() = s;
        (self.wake)();
    }
}

/// The check results as display lines: "✓ title", and under a problem the advice.
pub fn check_lines(checks: &[Check]) -> Vec<String> {
    let mut lines = vec![];
    for c in checks {
        lines.push(format!("{}  {}", if c.ok { "✓" } else { "⚠" }, c.title));
        if !c.note.is_empty() {
            lines.push(format!("      {}", c.note));
        }
    }
    lines
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| args.iter().any(|a| a == f);
    let opts = work::Opts { check_only: has("--check"), uninstall: has("--uninstall"), no_update: has("--no-update"), yes: has("--yes") };
    // already running and up to date: just show it (with a newer release out, the window closes it and updates)
    if !opts.check_only && !opts.uninstall && work::server_up() && (opts.no_update || work::update_available().is_none()) {
        work::open_browser();
        return;
    }
    #[cfg(windows)]
    gui::run(opts);
    #[cfg(not(windows))]
    {
        let _ = opts;
        eprintln!("This installer is for Windows. On Linux or Mac, run ./install.sh from the Gegen repository.");
        std::process::exit(1);
    }
}
