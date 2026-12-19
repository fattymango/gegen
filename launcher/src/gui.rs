//! The native Windows window (native-windows-gui): standard controls, a few MB of memory, no GPU needed.
//! One window whose labels and buttons change with the screen the worker thread reports.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};

use native_windows_gui as nwg;

use crate::{work, Msg, Screen, Ui, Verdict};

const W: i32 = 520;
const H: i32 = 440;

#[derive(Default)]
struct Controls {
    window: nwg::Window,
    icon: nwg::Icon,
    logo: nwg::ImageFrame,
    title: nwg::Label,
    subtitle: nwg::Label,
    heading: nwg::Label,
    body: nwg::Label,
    bar: nwg::ProgressBar,
    detail: nwg::Label,
    delete: nwg::CheckBox,
    primary: nwg::Button,
    secondary: nwg::Button,
    update: nwg::Button,
    notice: nwg::Notice,
    fonts: [nwg::Font; 4], // title, heading, body, small
}

pub fn run(opts: work::Opts) {
    nwg::init().expect("Windows controls");
    let c = Rc::new(build().expect("window"));
    let (tx, rx) = channel::<Msg>();
    let sender = c.notice.sender();
    let ui = Ui {
        screen: Arc::new(Mutex::new(Screen::Checking)),
        child: Arc::new(Mutex::new(None)),
        wake: Arc::new(move || sender.notice()),
    };
    let worker = ui.clone();
    std::thread::spawn(move || work::run(opts, worker, rx));
    show(&c, &Screen::Checking);

    let tx = RefCell::new(Some(tx));
    let (c2, ui2) = (c.clone(), ui.clone());
    let handler = nwg::full_bind_event_handler(&c.window.handle, move |evt, _data, handle| {
        let screen = ui2.screen.lock().unwrap().clone();
        let send = |m: Msg| {
            if let Some(tx) = tx.borrow().as_ref() {
                let _ = tx.send(m);
            }
        };
        match evt {
            nwg::Event::OnNotice => {
                if matches!(screen, Screen::Close) {
                    nwg::stop_thread_dispatch();
                } else {
                    show(&c2, &screen);
                }
            }
            nwg::Event::OnButtonClick if handle == c2.primary.handle => match screen {
                Screen::Checked { .. } => send(Msg::Go),
                Screen::Running { .. } => send(Msg::Open),
                Screen::Uninstall { .. } => {
                    send(Msg::Uninstall { delete_matches: c2.delete.check_state() == nwg::CheckBoxState::Checked })
                }
                _ => close(&ui2, &tx),
            },
            nwg::Event::OnButtonClick if handle == c2.update.handle => send(Msg::Update),
            nwg::Event::OnButtonClick if handle == c2.secondary.handle => match screen {
                Screen::Running { .. } => {
                    send(Msg::Stop);
                }
                _ => close(&ui2, &tx),
            },
            nwg::Event::OnWindowClose => close(&ui2, &tx),
            _ => {}
        }
    });
    nwg::dispatch_thread_events();
    nwg::unbind_event_handler(&handler);
    work::stop(&ui); // closing the window stops Gegen
}

/// Closing the window: stop Gegen if it runs, tell the worker, leave the message loop.
fn close(ui: &Ui, tx: &RefCell<Option<Sender<Msg>>>) {
    work::stop(ui);
    tx.borrow_mut().take(); // the worker sees the channel close
    nwg::stop_thread_dispatch();
}

fn build() -> Result<Controls, nwg::NwgError> {
    let mut c = Controls::default();
    let ico = std::env::temp_dir().join("gegen-launcher.ico");
    let _ = std::fs::write(&ico, crate::logo::ico());
    let ico_path = ico.display().to_string();
    nwg::Icon::builder().source_file(Some(&ico_path)).size(Some((48, 48))).strict(false).build(&mut c.icon)?;
    let mut window_icon = nwg::Icon::default();
    nwg::Icon::builder().source_file(Some(&ico_path)).strict(false).build(&mut window_icon)?;
    for (f, (size, weight)) in c.fonts.iter_mut().zip([(30, 700), (21, 600), (17, 400), (15, 400)]) {
        nwg::Font::builder().family("Segoe UI").size(size).weight(weight).build(f)?;
    }
    nwg::Window::builder()
        .flags(nwg::WindowFlags::WINDOW | nwg::WindowFlags::MINIMIZE_BOX | nwg::WindowFlags::VISIBLE)
        .size((W, H))
        .center(true)
        .title("Gegen")
        .icon(Some(&window_icon))
        .build(&mut c.window)?;
    std::mem::forget(window_icon); // the window keeps using it
    let p = &c.window;
    nwg::ImageFrame::builder().parent(p).position((24, 22)).size((48, 48)).icon(Some(&c.icon)).build(&mut c.logo)?;
    let label = |out: &mut nwg::Label, text: &str, pos: (i32, i32), size: (i32, i32), font: &nwg::Font| {
        nwg::Label::builder().parent(p).text(text).position(pos).size(size).font(Some(font)).v_align(nwg::VTextAlign::Top).build(out)
    };
    label(&mut c.title, "Gegen", (84, 18), (400, 34), &c.fonts[0])?;
    label(&mut c.subtitle, "Free match analysis for amateur football", (86, 52), (400, 22), &c.fonts[3])?;
    label(&mut c.heading, "", (24, 92), (W - 48, 28), &c.fonts[1])?;
    label(&mut c.body, "", (24, 126), (W - 48, 196), &c.fonts[2])?;
    nwg::ProgressBar::builder().parent(p).position((24, 300)).size((W - 48, 14)).range(0..1000).build(&mut c.bar)?;
    label(&mut c.detail, "", (24, 320), (W - 48, 20), &c.fonts[3])?;
    nwg::CheckBox::builder()
        .parent(p)
        .text("Also delete my analysed matches (can't be undone)")
        .position((24, 170))
        .size((W - 48, 24))
        .font(Some(&c.fonts[2]))
        .build(&mut c.delete)?;
    nwg::Button::builder().parent(p).text("").position((W - 24 - 110, H - 24 - 34)).size((110, 34)).font(Some(&c.fonts[2])).build(&mut c.primary)?;
    nwg::Button::builder().parent(p).text("").position((W - 24 - 110 - 10 - 110, H - 24 - 34)).size((110, 34)).font(Some(&c.fonts[2])).build(&mut c.secondary)?;
    nwg::Button::builder().parent(p).text("").position((24, H - 24 - 34)).size((150, 34)).font(Some(&c.fonts[2])).build(&mut c.update)?;
    c.update.set_visible(false);
    nwg::Notice::builder().parent(p).build(&mut c.notice)?;
    Ok(c)
}

/// Put a screen on the window.
fn show(c: &Controls, s: &Screen) {
    let buttons = |primary: Option<&str>, secondary: Option<&str>| {
        // a lone secondary button takes the right-hand spot
        let x = if primary.is_some() { W - 24 - 110 - 10 - 110 } else { W - 24 - 110 };
        c.secondary.set_position(x, H - 24 - 34);
        c.primary.set_visible(primary.is_some());
        c.primary.set_text(primary.unwrap_or(""));
        c.secondary.set_visible(secondary.is_some());
        c.secondary.set_text(secondary.unwrap_or(""));
    };
    let progress = |p: Option<Option<f32>>, detail: &str| {
        c.bar.set_visible(p.is_some());
        match p {
            Some(Some(f)) => {
                c.bar.set_marquee(false, 0);
                c.bar.remove_flags(nwg::ProgressBarFlags::MARQUEE);
                c.bar.set_pos((f * 1000.0) as u32);
            }
            Some(None) => {
                c.bar.add_flags(nwg::ProgressBarFlags::MARQUEE);
                c.bar.set_marquee(true, 30);
            }
            None => {}
        }
        c.detail.set_text(detail);
    };
    c.delete.set_visible(matches!(s, Screen::Uninstall { .. }));
    match s {
        Screen::Running { update: Some(t) } => {
            c.update.set_text(&format!("Update to {t}"));
            c.update.set_visible(true);
        }
        _ => c.update.set_visible(false),
    }
    match s {
        Screen::Checking => {
            c.heading.set_text("Checking this computer...");
            c.body.set_text("");
            progress(Some(None), "");
            buttons(None, Some("Cancel"));
        }
        Screen::Checked { checks, verdict, check_only, .. } => {
            c.heading.set_text("Your computer");
            let msg = match verdict {
                Verdict::Ready => "This computer is ready for Gegen. The download is about 4 GB.",
                Verdict::Slow => "Gegen will work on this computer, but slowly.",
                Verdict::Stop => "Gegen can't be installed on this computer yet. Nothing was downloaded.",
            };
            c.body.set_text(&format!("{}\r\n\r\n{msg}", checks.join("\r\n")));
            progress(None, "");
            let install = match verdict {
                _ if *check_only => None,
                Verdict::Ready => Some("Install"),
                Verdict::Slow => Some("Install anyway"),
                Verdict::Stop => None,
            };
            buttons(install, Some("Close"));
        }
        Screen::Working { title, done, step, progress: p, detail } => {
            c.heading.set_text(title);
            let mut lines: Vec<String> = done.iter().rev().take(5).rev().map(|d| format!("✓  {d}")).collect();
            lines.push(format!("→  {step}"));
            c.body.set_text(&lines.join("\r\n"));
            let short: String = detail.chars().take(80).collect();
            progress(Some(*p), &short);
            buttons(None, Some("Cancel"));
        }
        Screen::Running { update } => {
            c.heading.set_text("Gegen is running");
            let news = update.as_ref().map(|t| format!("\r\n\r\nGegen {t} is out. Update restarts Gegen; your matches stay.")).unwrap_or_default();
            c.body.set_text(&format!(
                "It's open in your browser at http://127.0.0.1:{}\r\n\r\nKeep this window open while you use Gegen. Closing it stops Gegen.{news}",
                work::PORT
            ));
            progress(None, "");
            buttons(Some("Open Gegen"), Some("Stop Gegen"));
        }
        Screen::Failed(e) => {
            c.heading.set_text("Something went wrong");
            let e: String = e.chars().take(600).collect();
            c.body.set_text(&format!("{}\r\n\r\nOpen Gegen again to try again. It picks up where it stopped.", e.replace('\n', "\r\n")));
            progress(None, "");
            buttons(Some("Close"), None);
        }
        Screen::Uninstall { folder } => {
            c.heading.set_text("Uninstall Gegen");
            c.body.set_text(&format!("This removes Gegen from {folder}."));
            progress(None, "");
            buttons(Some("Uninstall"), Some("Cancel"));
        }
        Screen::Done(m) => {
            c.heading.set_text("Done");
            c.body.set_text(m);
            progress(None, "");
            buttons(Some("Close"), None);
        }
        Screen::Close => {}
    }
}
