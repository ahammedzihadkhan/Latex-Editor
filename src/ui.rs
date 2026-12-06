use crate::backend::{
    apply_ai_action_to_text, ask_ai, builtin_google_client, chat_stream, compile_tex, compute_line_diff,
    delete_history_files, delete_template, discover_openai_models, fnv1a_bytes, get_claude_key, get_gemini_auth,
    get_gemini_key, get_ollama_url, google_oauth_info, history_with_sizes, import_template_from_url, import_zip,
    in_progress_edit_files, inject_project_context, list_custom_ai_providers, list_projects, list_templates,
    load_chat_sessions, load_edit_history, log_event, make_diagram, model_list, new_project, ollama_models,
    parse_ai_actions, parse_google_client_json, profile, project_dir, project_latex_fingerprint, read_log,
    record_edit_history, rename_history_file, safe_path, save_asset, save_chat_sessions, save_claude_key,
    save_custom_ai_providers, save_gemini_key, save_ollama_url, save_profile, sign_out_claude, sign_out_google,
    start_google_oauth_login, strip_edit_blocks_for_display, strip_fences, synctex, synctex_forward, walk, AiEditKind,
    CustomAiProvider, DiffLine, DiffLineKind, EditHistoryEntry, CLAUDE_MODELS, EDIT_HISTORY_KEEP, GEMINI_MODELS, LOGO,
    WRITE_SYSTEM,
};
use std::fmt::Write as _;
use crate::editor::{
    char_of_line, ensure_package, highlight_latex, indent_selection, insert_at_cursor,
    line_col_of_char, toggle_comment, wrap_selection,
};
use crate::gdrive::{
    link_drive_folder, load_drive_meta, share_drive_folder, sync_project_with_drive,
    sync_project_with_local_folder, DriveSyncReport,
};
use crate::pdf::{render_pdf_file, PdfChar, RenderedPage};
use crate::theme::{install_fonts, paint_frosted_menu_bg, paint_glass_backdrop, ThemeKind, ThemePalette};
use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, FontId, Frame, Key, Layout, Margin, RichText,
    ScrollArea, Sense, Stroke, TextEdit, TextureHandle, TextureOptions, Ui, Vec2,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    Code,
    Split,
    Pdf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AiTab {
    Chat,
    Edit,
}

struct PdfPageView {
    tex: TextureHandle,
    pt_width: f32,
    pt_height: f32,
    chars: Vec<PdfChar>,
}

#[derive(Clone)]
struct CompileError {
    file: String,
    line: usize,
    msg: String,
}

#[derive(Clone, PartialEq, Eq)]
enum ChangeStatus {
    Pending,
    Applied,
    Reverted,
    Failed(String),
}

enum FileRowReq {
    Open(String),
    Rename(String),
    Delete(String),
}

#[derive(Clone)]
struct AppliedFileChange {
    file: String,
    mode_label: String, // "Patch", "Rewrite", "New"
    before: Option<String>,
    after: String,
    added: usize,
    removed: usize,
    diff_lines: Vec<DiffLine>,
    status: ChangeStatus,
}

#[derive(Clone, PartialEq, Eq)]
enum TurnCompileStatus {
    Compiling,
    Success { ms: u64 },
    Failed { errors: usize },
}

#[derive(Clone)]
struct ChatMessage {
    role: String, // "user" | "assistant"
    text: String,
    thinking: String,
    context_badge: String,
    is_auto: bool,
    changes: Vec<AppliedFileChange>,
    compile_status: Option<TurnCompileStatus>,
}

#[derive(Clone)]
struct ChatSession {
    id: u64,
    title: String,
    mode: AiTab,
    messages: Vec<ChatMessage>,
}

struct AgentRunState {
    session_id: u64,
    assistant_msg_idx: usize,
    auto_apply: bool,
    auto_debug: bool,
    debug_pass: usize,
    max_debug_passes: usize,
    awaiting_compile: bool,
}

#[derive(Clone)]
struct DiffPreview {
    file: String,
    proposed: String,
    added: usize,
    removed: usize,
    diff_lines: Vec<DiffLine>,
    recompile_after: bool,
    read_only: bool,
    chat_ref: Option<(u64, usize, usize)>, // (session_id, msg_idx, change_idx)
}

impl DiffPreview {
    fn new(
        file: String,
        original: &str,
        proposed: String,
        recompile_after: bool,
        read_only: bool,
        chat_ref: Option<(u64, usize, usize)>,
    ) -> Self {
        let (added, removed, diff_lines) = compute_line_diff(original, &proposed);
        Self { file, proposed, added, removed, diff_lines, recompile_after, read_only, chat_ref }
    }
}

enum ChatEvent {
    Thinking(String),
    Text(String),
    Done(Result<Value, String>),
}

enum BgResult {
    Compiled {
        ok: bool,
        pdf: Option<String>,
        log: String,
        errors: Vec<CompileError>,
        ms: u64,
    },
    PdfRendered {
        path: String,
        pages: Result<Vec<RenderedPage>, String>,
    },
    AiEdit(Result<String, String>, bool), // (text, recompile_after)
    HelpWrite(Result<String, String>),
    DiagramBuilt(Result<(String, String), String>), // (pdf_rel_path, caption)
    GoogleLogin(Result<String, String>),
    ClipboardKey(&'static str, String),
    Thumb { key: String, stamp: u64, image: Option<ColorImage> },
    DriveSynced(Result<DriveSyncReport, String>),
    DriveShared(Result<String, String>),
    TemplateImported(Result<String, String>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LayoutJobCacheKey {
    hash: u64,
    len: usize,
    wrap_bits: u32,
    theme: ThemeKind,
}

#[derive(Clone, Debug)]
struct AiModelOption {
    display: String,
    provider: String,
    model_id: String,
    base_url: String,
    api_key: String,
}

pub struct TexCraftApp {
    theme: ThemeKind,
    text_scale: f32,
    icon_scale: f32,
    logo_tex: Option<TextureHandle>,
    status_msg: String,
    status_is_err: bool,

    // Home state
    projects: Vec<Value>,
    project_search: String,
    open_project: Option<String>,
    open_project_root: Option<PathBuf>,

    // Profile & Keys
    prof_name: String,
    prof_affil: String,
    prof_email: String,
    gemini_key_input: String,
    gemini_key_show: bool,
    gemini_key_set: bool,
    oauth_client_id: String,
    oauth_client_secret: String,
    google_signed_in_email: Option<String>,
    google_login_busy: bool,
    clipboard_watch_until: Option<Instant>,
    clipboard_watch_kind: &'static str, // "gemini" | "claude"
    show_login: bool,
    ribbon_tab: u8,
    last_typing: Option<(Instant, Instant)>, // (burst start, last keystroke) for grouped undo
    pending_cursor: Option<usize>,           // move the editor caret here next frame (after a toolbar edit)
    thumbs: HashMap<String, (u64, Option<TextureHandle>)>, // project -> (pdf mtime, first-page thumbnail)
    thumb_jobs: usize,
    pinned: BTreeSet<String>,
    ai_autofix: bool,       // user permission: let the AI fix compile errors and apply the fix without review
    autofix_attempts: u8,   // tries since the user last typed; capped at AUTOFIX_MAX
    autofix_pending: bool,  // the running AI edit is an auto-fix
    claude_key_set: bool,
    compiler_desc: String,
    show_profile_dlg: bool,
    profile_err: String,

    // Modals
    show_new_proj_dlg: bool,
    new_proj_name: String,
    new_proj_template: String,
    show_templates_dlg: bool,
    tpl_import_name: String,
    tpl_import_url: String,
    tpl_busy: bool,
    tpl_err: String,
    templates_cache: Vec<(String, bool)>,
    confirm_delete_proj: Option<String>,
    show_logs_dlg: bool,
    logs_cache: Vec<Value>,
    show_edit_history: bool,
    edit_history: Vec<EditHistoryEntry>,
    edit_history_idx: usize,
    edit_history_current_only: bool,

    // Editor state
    view_mode: ViewMode,
    split_ratio: f32,
    files: Vec<String>,
    collapsed_dirs: BTreeSet<String>,
    current_file: String,
    code_text: String,
    saved_text: String,
    undo_stack: Vec<String>,
    redo_stack: Vec<String>,
    last_edit_time: Option<Instant>,
    auto_save: bool,
    cursor_range: Option<(usize, usize)>,
    jump_to_line: Option<usize>,
    code_scroll_to_line: Option<usize>,
    code_flash_line: Option<(usize, Instant)>,
    gutter_cache_lines: usize,
    gutter_cache_hash: u64,
    gutter_cache_err_sig: u64,
    gutter_cache_text: String,
    layout_job_cache: Option<(LayoutJobCacheKey, egui::text::LayoutJob)>,

    // File actions
    show_new_file_dlg: bool,
    new_file_name: String,
    rename_file_target: Option<String>,
    rename_file_input: String,
    rename_history_target: Option<String>,
    rename_history_input: String,
    confirm_delete_file: Option<String>,

    // Compile & PDF
    compiling: bool,
    has_compiled: bool,
    last_compiled_hash: Option<u64>,
    pending_compile_hash: Option<u64>,
    compile_log: String,
    compile_errors: Vec<CompileError>,
    show_logs_drawer: bool,
    current_pdf_rel: Option<String>,
    pdf_zoom: f32,
    pdf_pages: Vec<PdfPageView>,
    pdf_sel: Option<(usize, usize, usize)>, // (page_idx, anchor_char_idx, focus_char_idx)
    pdf_scroll_to: Option<(usize, f32)>,
    pdf_flash: Option<(usize, f32, f32, f32, f32, Instant)>,
    pdf_rendering: bool,
    pdf_err: String,
    pdf_history: Vec<(String, u64, u64)>, // (filename, unix_secs, size_bytes)
    pdf_history_h: f32,
    selected_pdf_history: BTreeSet<String>,
    preview_image: Option<(String, TextureHandle)>,

    // AI state
    show_files_drawer: bool,
    show_ai_drawer: bool,
    files_panel_w: f32,
    ai_panel_w: f32,
    ai_tab: AiTab,
    models: Vec<AiModelOption>,
    selected_model_idx: usize,
    custom_ai_providers: Vec<CustomAiProvider>,
    ollama_url_input: String,
    new_ai_name: String,
    new_ai_base_url: String,
    new_ai_api_key: String,
    new_ai_model: String,
    detected_ai_models: Vec<String>,
    ai_detect_msg: String,
    full_project_access: bool,
    ai_auto_apply: bool,
    ai_auto_debug: bool,
    chat_sessions: Vec<ChatSession>,
    active_chat_id: u64,
    active_edit_id: u64,
    next_session_id: u64,
    chat_input: String,
    edit_chat_input: String,
    chat_streaming: bool,
    streaming_session_id: Option<u64>,
    chat_rx: Option<mpsc::Receiver<ChatEvent>>,
    chat_cancel: Arc<AtomicBool>,
    agent_run: Option<AgentRunState>,
    ai_edit_busy: bool,
    ai_diff_proposal: Option<DiffPreview>,

    // Tool dialogs
    show_image_dlg: bool,
    img_dlg_file: String,
    img_dlg_width: String,
    img_dlg_caption: String,
    img_dlg_pos: String,

    show_table_dlg: bool,
    tbl_rows: usize,
    tbl_cols: usize,
    tbl_align: String,
    tbl_caption: String,

    show_nn_dlg: bool,
    nn_name: String,
    nn_spec: String,
    nn_caption: String,
    nn_busy: bool,

    show_symbols_dlg: bool,
    symbols_tab: u8,
    symbols_auto_math: bool,
    show_hw_dlg: bool,
    hw_prompt: String,
    hw_busy: bool,
    hw_result: Option<String>,

    // Google Drive Live Sync & Share
    show_share_dlg: bool,
    drive_syncing: bool,
    live_sync: bool,
    last_live_sync: Instant,
    drive_folder_id: String,
    drive_share_url: String,
    drive_collab_email: String,
    drive_collab_role: String,
    drive_link_input: String,
    drive_msg: String,

    bg_tx: mpsc::Sender<BgResult>,
    bg_rx: mpsc::Receiver<BgResult>,
}

impl TexCraftApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_project: Option<String>) -> Self {
        let text_scale = cc.egui_ctx.data_mut(|d| d.get_persisted::<f32>(egui::Id::unique(TEXT_SCALE_ID))).unwrap_or(1.0);
        let icon_scale = cc.egui_ctx.data_mut(|d| d.get_persisted::<f32>(egui::Id::unique(ICON_SCALE_ID))).unwrap_or(1.0);
        install_fonts(&cc.egui_ctx, text_scale);
        let prof = profile();
        let theme = prof["theme"]
            .as_str()
            .map(ThemeKind::from_id)
            .unwrap_or(ThemeKind::Dark);
        theme.apply(&cc.egui_ctx);

        let logo_tex = image::load_from_memory(LOGO).ok().map(|img| {
            let rgba = img.to_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let color_img = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            cc.egui_ctx.load_texture("texcraft_logo", color_img, TextureOptions::LINEAR)
        });

        let (bg_tx, bg_rx) = mpsc::channel();
        let mut app = Self {
            theme,
            text_scale,
            icon_scale,
            logo_tex,
            status_msg: "Ready".into(),
            status_is_err: false,

            projects: list_projects(),
            project_search: String::new(),
            open_project: None,
            open_project_root: None,

            prof_name: prof["name"].as_str().unwrap_or("").to_string(),
            prof_affil: prof["affiliation"].as_str().unwrap_or("").to_string(),
            prof_email: prof["email"].as_str().unwrap_or("").to_string(),
            gemini_key_input: get_gemini_key().unwrap_or_default(),
            gemini_key_show: false,
            gemini_key_set: get_gemini_auth().is_ok(),
            oauth_client_id: google_oauth_info()
                .map(|(_, cid)| cid)
                .filter(|s| !s.is_empty())
                .or_else(|| std::env::var("GOOGLE_OAUTH_CLIENT_ID").ok())
                .unwrap_or_else(|| prof["google_client_id"].as_str().unwrap_or("").to_string()),
            oauth_client_secret: prof["google_client_secret"].as_str().unwrap_or("").to_string(),
            google_signed_in_email: google_oauth_info().map(|(em, _)| em),
            google_login_busy: false,
            clipboard_watch_until: None,
            clipboard_watch_kind: "gemini",
            show_login: false,
            ribbon_tab: 0,
            last_typing: None,
            pending_cursor: None,
            thumbs: HashMap::new(),
            thumb_jobs: 0,
            ai_autofix: cc.egui_ctx.data_mut(|d| d.get_persisted::<bool>(egui::Id::unique(AUTOFIX_ID))).unwrap_or(false),
            autofix_attempts: 0,
            autofix_pending: false,
            pinned: cc.egui_ctx.data_mut(|d| d.get_persisted::<Vec<String>>(egui::Id::unique(PINNED_ID))).unwrap_or_default().into_iter().collect(),
            claude_key_set: get_claude_key().is_ok(),
            compiler_desc: find_compiler_desc(),
            show_profile_dlg: false,
            profile_err: String::new(),

            show_new_proj_dlg: false,
            new_proj_name: String::new(),
            new_proj_template: "blank".into(),
            show_templates_dlg: false,
            tpl_import_name: String::new(),
            tpl_import_url: String::new(),
            tpl_busy: false,
            tpl_err: String::new(),
            templates_cache: list_templates(),
            confirm_delete_proj: None,
            show_logs_dlg: false,
            logs_cache: vec![],
            show_edit_history: false,
            edit_history: vec![],
            edit_history_idx: 0,
            edit_history_current_only: false,

            view_mode: ViewMode::Split,
            split_ratio: 0.5,
            files: vec![],
            collapsed_dirs: BTreeSet::new(),
            current_file: String::new(),
            code_text: String::new(),
            saved_text: String::new(),
            undo_stack: vec![],
            redo_stack: vec![],
            last_edit_time: None,
            auto_save: true,
            cursor_range: None,
            jump_to_line: None,
            code_scroll_to_line: None,
            code_flash_line: None,
            gutter_cache_lines: 0,
            gutter_cache_hash: 0,
            gutter_cache_err_sig: 0,
            gutter_cache_text: String::new(),
            layout_job_cache: None,

            show_new_file_dlg: false,
            new_file_name: String::new(),
            rename_file_target: None,
            rename_file_input: String::new(),
            rename_history_target: None,
            rename_history_input: String::new(),
            confirm_delete_file: None,

            compiling: false,
            has_compiled: false,
            last_compiled_hash: None,
            pending_compile_hash: None,
            compile_log: String::new(),
            compile_errors: vec![],
            show_logs_drawer: false,
            current_pdf_rel: None,
            pdf_zoom: 1.0,
            pdf_pages: vec![],
            pdf_sel: None,
            pdf_scroll_to: None,
            pdf_flash: None,
            pdf_rendering: false,
            pdf_err: String::new(),
            pdf_history: vec![],
            pdf_history_h: 185.0,
            selected_pdf_history: BTreeSet::new(),
            preview_image: None,

            show_files_drawer: true,
            show_ai_drawer: false,
            files_panel_w: 220.0,
            ai_panel_w: 340.0,
            ai_tab: AiTab::Chat,
            models: vec![],
            selected_model_idx: 0,
            custom_ai_providers: list_custom_ai_providers(),
            ollama_url_input: get_ollama_url(),
            new_ai_name: String::new(),
            new_ai_base_url: String::new(),
            new_ai_api_key: String::new(),
            new_ai_model: String::new(),
            detected_ai_models: vec![],
            ai_detect_msg: String::new(),
            full_project_access: true,
            ai_auto_apply: cc.egui_ctx.data_mut(|d| d.get_persisted::<bool>(egui::Id::unique(AUTO_APPLY_ID))).unwrap_or(true),
            ai_auto_debug: cc.egui_ctx.data_mut(|d| d.get_persisted::<bool>(egui::Id::unique(AUTO_DEBUG_ID))).unwrap_or(true),
            chat_sessions: vec![
                ChatSession { id: 1, title: "New Chat".into(), mode: AiTab::Chat, messages: vec![] },
                ChatSession { id: 2, title: "New Edit Session".into(), mode: AiTab::Edit, messages: vec![] },
            ],
            active_chat_id: 1,
            active_edit_id: 2,
            next_session_id: 3,
            chat_input: String::new(),
            edit_chat_input: String::new(),
            chat_streaming: false,
            streaming_session_id: None,
            chat_rx: None,
            chat_cancel: Arc::new(AtomicBool::new(false)),
            agent_run: None,
            ai_edit_busy: false,
            ai_diff_proposal: None,

            show_image_dlg: false,
            img_dlg_file: String::new(),
            img_dlg_width: "0.85\\linewidth".into(),
            img_dlg_caption: String::new(),
            img_dlg_pos: "htbp".into(),

            show_table_dlg: false,
            tbl_rows: 3,
            tbl_cols: 3,
            tbl_align: "l".into(),
            tbl_caption: String::new(),

            show_nn_dlg: false,
            nn_name: "network".into(),
            nn_spec: "conv     conv1  s=512 n=64 w=2 h=64 d=64 caption=Conv1\npool     pool1\nconv     conv2  s=128 n=64 w=2 h=32 d=32 caption=Conv2\nsoftmax  soft1  s=10 caption=Softmax gap=3\n".into(),
            nn_caption: "Neural network architecture.".into(),
            nn_busy: false,

            show_symbols_dlg: false,
            symbols_tab: 0,
            symbols_auto_math: true,
            show_hw_dlg: false,
            hw_prompt: String::new(),
            hw_busy: false,
            hw_result: None,

            show_share_dlg: false,
            drive_syncing: false,
            live_sync: false,
            last_live_sync: Instant::now(),
            drive_folder_id: String::new(),
            drive_share_url: String::new(),
            drive_collab_email: String::new(),
            drive_collab_role: "writer".into(),
            drive_link_input: String::new(),
            drive_msg: String::new(),

            bg_tx,
            bg_rx,
        };
        app.refresh_models();
        // First run (or signed out): show the sign-in page until the user connects an account or skips it.
        let skipped = cc.egui_ctx.data_mut(|d| d.get_persisted::<bool>(egui::Id::unique(LOGIN_SKIPPED))).unwrap_or(false);
        app.show_login = !skipped && app.models.is_empty();
        if let Some(p) = initial_project {
            app.open_project_by_name(&cc.egui_ctx, &p);
        }
        app
    }

    fn set_status(&mut self, msg: impl Into<String>, is_err: bool) {
        self.status_msg = msg.into();
        self.status_is_err = is_err;
    }

    fn refresh_models(&mut self) {
        self.custom_ai_providers = list_custom_ai_providers();
        let mut list = vec![];
        if self.gemini_key_set {
            for m in model_list("GEMINI_MODEL", GEMINI_MODELS) {
                list.push(AiModelOption {
                    display: format!("Gemini · {m}"),
                    provider: "gemini".into(),
                    model_id: m,
                    base_url: String::new(),
                    api_key: String::new(),
                });
            }
        }
        if self.claude_key_set {
            for m in model_list("CLAUDE_MODEL", CLAUDE_MODELS) {
                list.push(AiModelOption {
                    display: format!("Claude · {m}"),
                    provider: "claude".into(),
                    model_id: m,
                    base_url: String::new(),
                    api_key: String::new(),
                });
            }
        }
        for c in &self.custom_ai_providers {
            list.push(AiModelOption {
                display: format!("{} · {}", c.name, c.model),
                provider: "openai_compat".into(),
                model_id: c.model.clone(),
                base_url: c.base_url.clone(),
                api_key: c.api_key.clone(),
            });
        }
        for m in ollama_models() {
            list.push(AiModelOption {
                display: format!("Local · {m}"),
                provider: "ollama".into(),
                model_id: m,
                base_url: String::new(),
                api_key: String::new(),
            });
        }
        if self.selected_model_idx >= list.len() {
            self.selected_model_idx = 0;
        }
        self.models = list;
    }

    fn open_project_by_name(&mut self, ctx: &egui::Context, name: &str) {
        match project_dir(name) {
            Ok(root) => {
                self.open_project = Some(name.to_string());
                self.open_project_root = Some(root.clone());
                self.load_project_chat_sessions();
                self.has_compiled = false;
                self.last_compiled_hash = None;
                self.pending_compile_hash = None;
                self.layout_job_cache = None;
                self.gutter_cache_lines = 0;
                self.autofix_attempts = 0;
                self.autofix_pending = false;
                self.rename_history_target = None;
                self.compile_errors.clear();
                self.compile_log.clear();
                self.ai_diff_proposal = None;
                self.preview_image = None;
                self.pdf_sel = None;
                self.pdf_scroll_to = None;
                self.pdf_flash = None;
                self.code_scroll_to_line = None;
                self.code_flash_line = None;
                self.selected_pdf_history.clear();
                self.refresh_project_files();
                // Pick main.tex or first .tex
                let first_tex = self
                    .files
                    .iter()
                    .find(|f| f.eq_ignore_ascii_case("main.tex"))
                    .or_else(|| self.files.iter().find(|f| f.to_lowercase().ends_with(".tex")))
                    .cloned();
                if let Some(f) = first_tex {
                    self.open_file(ctx, &f);
                } else {
                    self.current_file.clear();
                    self.code_text.clear();
                    self.saved_text.clear();
                }
                // Check for existing PDF
                let default_pdf = self
                    .current_file
                    .strip_suffix(".tex")
                    .map(|s| format!("{s}.pdf"))
                    .unwrap_or_else(|| "main.pdf".into());
                if root.join(&default_pdf).is_file() {
                    self.load_pdf(ctx, &default_pdf);
                } else if let Some(first_pdf) = self.files.iter().find(|f| f.to_lowercase().ends_with(".pdf")).cloned() {
                    self.load_pdf(ctx, &first_pdf);
                } else {
                    self.current_pdf_rel = None;
                    self.pdf_pages.clear();
                }
                self.set_status(format!("Opened {name}"), false);
            }
            Err(e) => self.set_status(e, true),
        }
    }

    fn refresh_project_files(&mut self) {
        if let Some(root) = &self.open_project_root {
            let mut f = vec![];
            walk(root, root, &mut f);
            f.sort();
            self.files = f;
            self.pdf_history = history_with_sizes(root);
            self.selected_pdf_history.retain(|n| self.pdf_history.iter().any(|(h, _, _)| h == n));
            self.edit_history = load_edit_history(root);
        }
    }

    fn open_file(&mut self, ctx: &egui::Context, rel: &str) {
        if self.code_text != self.saved_text && !self.current_file.is_empty() {
            self.save_current_file();
        }
        let Some(root) = &self.open_project_root else { return };
        let lower = rel.to_lowercase();
        if lower.ends_with(".png") || lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
            if let Ok(path) = safe_path(root, rel) {
                if let Ok(bytes) = fs::read(&path) {
                    if let Ok(img) = image::load_from_memory(&bytes) {
                        let rgba = img.to_rgba8();
                        let ci = ColorImage::from_rgba_unmultiplied(
                            [rgba.width() as usize, rgba.height() as usize],
                            rgba.as_raw(),
                        );
                        let tex = ctx.load_texture(format!("preview_{rel}"), ci, TextureOptions::LINEAR);
                        self.preview_image = Some((rel.to_string(), tex));
                        return;
                    }
                }
            }
        }
        if lower.ends_with(".pdf") {
            self.preview_image = None;
            self.load_pdf(ctx, rel);
            return;
        }
        if let Ok(path) = safe_path(root, rel) {
            match fs::read_to_string(&path) {
                Ok(text) => {
                    self.current_file = rel.to_string();
                    self.code_text = text.clone();
                    self.saved_text = text;
                    self.undo_stack.clear();
                    self.redo_stack.clear();
                    self.last_edit_time = None;
                    self.ai_diff_proposal = None;
                    self.set_status(format!("Opened {rel}"), false);
                }
                Err(e) => self.set_status(format!("Cannot read {rel}: {e}"), true),
            }
        }
    }

    fn save_current_file(&mut self) {
        if self.current_file.is_empty() {
            return;
        }
        let Some(root) = &self.open_project_root else { return };
        match safe_path(root, &self.current_file) {
            Ok(p) => {
                if let Some(parent) = p.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                if p.exists() {
                    let bak = p.with_file_name(format!("{}.bak", p.file_name().unwrap().to_string_lossy()));
                    let _ = fs::copy(&p, bak);
                }
                match fs::write(&p, &self.code_text) {
                    Ok(_) => {
                        if let Some(entry) = record_edit_history(root, &self.current_file, &self.saved_text, &self.code_text) {
                            self.edit_history.insert(0, entry);
                            self.edit_history.truncate(EDIT_HISTORY_KEEP);
                            self.edit_history_idx = 0;
                        }
                        self.saved_text = self.code_text.clone();
                        self.last_edit_time = None;
                    }
                    Err(e) => self.set_status(format!("Save failed: {e}"), true),
                }
            }
            Err(e) => self.set_status(e, true),
        }
    }

    fn download_current_pdf(&mut self) {
        let Some(pdf_rel) = &self.current_pdf_rel else {
            self.set_status("Compile a PDF first to download.", true);
            return;
        };
        let Some(root) = &self.open_project_root else { return };
        match safe_path(root, pdf_rel) {
            Ok(src) => {
                let default_name = src.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "document.pdf".into());
                if let Some(dest) = rfd::FileDialog::new().set_file_name(&default_name).add_filter("PDF", &["pdf"]).save_file() {
                    match fs::copy(&src, &dest) {
                        Ok(_) => self.set_status(format!("Downloaded {}", dest.display()), false),
                        Err(e) => self.set_status(format!("Download failed: {e}"), true),
                    }
                }
            }
            Err(e) => self.set_status(e, true),
        }
    }

    fn trigger_compile(&mut self) {
        if self.compiling {
            return;
        }
        self.save_current_file();
        let Some(root) = self.open_project_root.clone() else { return };
        let Some(proj) = self.open_project.clone() else { return };
        let target = if self.files.iter().any(|f| f == "main.tex") {
            "main.tex".to_string()
        } else if !self.current_file.is_empty() && self.current_file.ends_with(".tex") {
            self.current_file.clone()
        } else {
            self.files
                .iter()
                .find(|f| f.ends_with(".tex"))
                .cloned()
                .unwrap_or_else(|| "main.tex".into())
        };

        let fp = project_latex_fingerprint(&root, &target);
        let out_pdf = root.join(std::path::Path::new(&target).with_extension("pdf"));
        if self.has_compiled && self.last_compiled_hash == Some(fp) && out_pdf.is_file() {
            self.set_status("No LaTeX changes since last compile — PDF is up to date", false);
            if self.agent_run.as_ref().is_some_and(|r| r.awaiting_compile) {
                if let Some(run) = self.agent_run.take() {
                    if let Some(msg) = self
                        .session_index_by_id(run.session_id)
                        .and_then(|i| self.chat_sessions[i].messages.get_mut(run.assistant_msg_idx))
                    {
                        msg.compile_status = Some(TurnCompileStatus::Success { ms: 0 });
                    }
                    self.persist_chat_sessions();
                }
            }
            return;
        }

        self.pending_compile_hash = Some(fp);
        self.compiling = true;
        self.set_status(format!("Compiling {target}..."), false);
        let tx = self.bg_tx.clone();
        thread::spawn(move || {
            let res = compile_tex(&root, &target);
            match res {
                Ok(v) => {
                    let ok = v["ok"].as_bool().unwrap_or(false);
                    let pdf = v["pdf"].as_str().map(String::from);
                    let log = v["log"].as_str().unwrap_or("").to_string();
                    let ms = v["ms"].as_u64().unwrap_or(0);
                    let errors: Vec<CompileError> = v["errors"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|e| CompileError {
                            file: e["file"].as_str().unwrap_or("").to_string(),
                            line: e["line"].as_u64().unwrap_or(0) as usize,
                            msg: e["msg"].as_str().unwrap_or("").to_string(),
                        })
                        .collect();
                    let first_err = errors.first().map(|e| e.msg.as_str()).unwrap_or("");
                    log_event(
                        &proj,
                        "Compile",
                        ok,
                        &if ok {
                            format!("{ms} ms")
                        } else {
                            format!("{} error(s): {first_err}", errors.len())
                        },
                    );
                    let _ = tx.send(BgResult::Compiled { ok, pdf, log, errors, ms });
                }
                Err(e) => {
                    log_event(&proj, "Compile", false, &e);
                    let _ = tx.send(BgResult::Compiled {
                        ok: false,
                        pdf: None,
                        log: e.clone(),
                        errors: vec![CompileError { file: target, line: 0, msg: e }],
                        ms: 0,
                    });
                }
            }
        });
    }

    fn load_pdf(&mut self, ctx: &egui::Context, rel: &str) {
        let Some(root) = &self.open_project_root else { return };
        let Ok(path) = safe_path(root, rel) else { return };
        if !path.is_file() {
            return;
        }
        self.current_pdf_rel = Some(rel.to_string());
        self.pdf_sel = None;
        self.pdf_rendering = true;
        self.pdf_err.clear();
        let rel_owned = rel.to_string();
        let tx = self.bg_tx.clone();
        let ctx_clone = ctx.clone();
        thread::spawn(move || {
            let pages = render_pdf_file(&path, 1.5, usize::MAX);
            let _ = tx.send(BgResult::PdfRendered { path: rel_owned, pages });
            ctx_clone.request_repaint();
        });
    }

    /// Double-click on a PDF sentence: jump to the matching LaTeX source file and line (SyncTeX + text fallback).
    fn jump_pdf_to_code(&mut self, ctx: &egui::Context, page_idx: usize, pt_x: f32, pt_y: f32) {
        let mut target: Option<(String, usize)> = None;
        if let (Some(root), Some(pdf_rel)) = (&self.open_project_root, &self.current_pdf_rel) {
            if let Ok(v) = synctex(root, pdf_rel, (page_idx + 1) as u32, pt_x as f64, pt_y as f64) {
                if let (Some(file), Some(line)) = (v["file"].as_str(), v["line"].as_u64()) {
                    target = Some((file.to_string(), (line as usize).max(1)));
                }
            }
        }

        // Plain-text fallback when .synctex.gz is unavailable or misses
        if target.is_none() {
            if let Some(page) = self.pdf_pages.get(page_idx) {
                if let Some(cidx) = nearest_pdf_char(&page.chars, pt_x, pt_y) {
                    let y_mid = (page.chars[cidx].y0 + page.chars[cidx].y1) * 0.5;
                    let h = (page.chars[cidx].y1 - page.chars[cidx].y0).max(6.0);
                    let mut lo = cidx;
                    while lo > 0 && ((page.chars[lo - 1].y0 + page.chars[lo - 1].y1) * 0.5 - y_mid).abs() <= h * 0.7 {
                        lo -= 1;
                    }
                    let mut hi = cidx;
                    while hi + 1 < page.chars.len()
                        && ((page.chars[hi + 1].y0 + page.chars[hi + 1].y1) * 0.5 - y_mid).abs() <= h * 0.7
                    {
                        hi += 1;
                    }
                    let is_word_ch = |i: usize| page.chars[i].text.chars().any(|c| c.is_alphanumeric());
                    let mut w_lo = cidx;
                    while w_lo > lo && is_word_ch(w_lo - 1) {
                        w_lo -= 1;
                    }
                    let mut w_hi = cidx;
                    while w_hi < hi && is_word_ch(w_hi + 1) {
                        w_hi += 1;
                    }
                    let clicked_word: String = extract_selected_pdf_text(&page.chars, w_lo, w_hi)
                        .trim_matches(|c: char| !c.is_alphanumeric())
                        .to_lowercase();

                    let line_str = extract_selected_pdf_text(&page.chars, lo, hi);
                    let words: Vec<String> = line_str
                        .split_whitespace()
                        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
                        .filter(|w| w.len() >= 3)
                        .collect();
                    let left_words = extract_selected_pdf_text(&page.chars, lo, w_hi)
                        .split_whitespace()
                        .filter(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).len() >= 3)
                        .count();
                    let center = left_words.saturating_sub(1);
                    let p_start = center.saturating_sub(2).min(words.len().saturating_sub(5));
                    let p_end = (p_start + 5).min(words.len());
                    let phrase = words[p_start..p_end].join(" ");

                    let find_in_text = |txt: &str, needle: &str| -> Option<usize> {
                        txt.lines()
                            .enumerate()
                            .find(|(_, l)| plain_latex_line(l).contains(needle))
                            .map(|(i, _)| i + 1)
                    };
                    let search_files = |needle: &str| -> Option<(String, usize)> {
                        if !self.current_file.is_empty() {
                            if let Some(ln) = find_in_text(&self.code_text, needle) {
                                return Some((self.current_file.clone(), ln));
                            }
                        }
                        if let Some(root) = &self.open_project_root {
                            for f in &self.files {
                                if f.to_lowercase().ends_with(".tex") && f != &self.current_file {
                                    if let Ok(p) = safe_path(root, f) {
                                        if let Ok(txt) = fs::read_to_string(p) {
                                            if let Some(ln) = find_in_text(&txt, needle) {
                                                return Some((f.clone(), ln));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        None
                    };

                    if phrase.len() >= 4 {
                        target = search_files(&phrase);
                    }
                    if target.is_none() && clicked_word.len() >= 3 {
                        target = search_files(&clicked_word);
                    }
                }
            }
        }

        if let Some((file, line)) = target {
            if self.view_mode == ViewMode::Pdf {
                self.view_mode = ViewMode::Split;
            }
            if self.current_file != file {
                self.open_file(ctx, &file);
            }
            self.jump_to_line = Some(line);
            self.code_scroll_to_line = Some(line);
            self.code_flash_line = Some((line, Instant::now()));
            self.set_status(format!("Jumped to {file}:{line}"), false);
            ctx.request_repaint();
        } else {
            self.set_status("No matching LaTeX line found here (recompile for exact sync)", false);
        }
    }

    /// Double-click (or right-click -> Jump to PDF) in LaTeX editor: locate and highlight that sentence in PDF.
    fn jump_code_to_pdf(&mut self, ctx: &egui::Context, line: usize) {
        if self.pdf_pages.is_empty() || self.current_file.is_empty() {
            return;
        }
        let mut target: Option<(usize, f32, f32, f32, f32)> = None;
        if let (Some(root), Some(pdf_rel)) = (&self.open_project_root, &self.current_pdf_rel) {
            if let Ok(v) = synctex_forward(root, pdf_rel, &self.current_file, line) {
                if let (Some(pg), Some(x), Some(y), Some(w), Some(h)) = (
                    v["page"].as_u64(),
                    v["x"].as_f64(),
                    v["y"].as_f64(),
                    v["w"].as_f64(),
                    v["h"].as_f64(),
                ) {
                    let pidx = (pg as usize).saturating_sub(1);
                    if pidx < self.pdf_pages.len() {
                        target = Some((pidx, x as f32, y as f32, w as f32, h as f32));
                    }
                }
            }
        }

        // Plain-text fallback if .synctex.gz doesn't map that line
        if target.is_none() {
            let src_line = self.code_text.lines().nth(line.saturating_sub(1)).unwrap_or("");
            let cleaned = plain_latex_line(src_line);
            target = find_phrase_in_pdf_pages(&self.pdf_pages, &cleaned);
        }

        if let Some((pidx, x, y, w, h)) = target {
            if self.view_mode == ViewMode::Code {
                self.view_mode = ViewMode::Split;
            }
            self.pdf_scroll_to = Some((pidx, y));
            self.pdf_flash = Some((pidx, x, y, w, h, Instant::now()));
            self.set_status(format!("Jumped to PDF page {}", pidx + 1), false);
            ctx.request_repaint();
        } else {
            self.set_status("Recompile once to sync this line with the PDF", false);
        }
    }

    fn selected_text_with_lines(text: &str, cursor_range: Option<(usize, usize)>) -> Option<(usize, usize, String)> {
        let (a, b) = cursor_range?;
        let char_count = text.chars().count();
        let (s, e) = (a.min(b).min(char_count), a.max(b).min(char_count));
        if s == e {
            return None;
        }
        let bs = crate::editor::char_to_byte(text, s);
        let be = crate::editor::char_to_byte(text, e);
        let (l1, _) = line_col_of_char(text, s);
        let (l2, _) = line_col_of_char(text, e);
        Some((l1, l2, text[bs..be].to_string()))
    }

    fn session_index_by_id(&self, id: u64) -> Option<usize> {
        self.chat_sessions.iter().position(|s| s.id == id)
    }

    fn active_session_id(&self, mode: AiTab) -> u64 {
        match mode {
            AiTab::Chat => self.active_chat_id,
            AiTab::Edit => self.active_edit_id,
        }
    }

    fn set_active_session_id(&mut self, mode: AiTab, id: u64) {
        match mode {
            AiTab::Chat => self.active_chat_id = id,
            AiTab::Edit => self.active_edit_id = id,
        }
    }

    fn ensure_active_session(&mut self, mode: AiTab) -> usize {
        let cur_id = self.active_session_id(mode);
        if let Some(idx) = self.chat_sessions.iter().position(|s| s.id == cur_id && s.mode == mode) {
            return idx;
        }
        if let Some(idx) = self.chat_sessions.iter().position(|s| s.mode == mode) {
            let id = self.chat_sessions[idx].id;
            self.set_active_session_id(mode, id);
            return idx;
        }
        let id = self.next_session_id;
        self.next_session_id += 1;
        let title = if mode == AiTab::Edit { "New Edit Session" } else { "New Chat" };
        self.chat_sessions.push(ChatSession {
            id,
            title: title.into(),
            mode,
            messages: vec![],
        });
        self.set_active_session_id(mode, id);
        self.chat_sessions.len() - 1
    }

    fn delete_ai_session(&mut self, id: u64) {
        if self.chat_streaming && self.streaming_session_id == Some(id) {
            return;
        }
        let Some(pos) = self.session_index_by_id(id) else {
            return;
        };
        let mode = self.chat_sessions[pos].mode;
        self.chat_sessions.remove(pos);
        self.ensure_active_session(mode);
        self.persist_chat_sessions();
    }

    fn persist_chat_sessions(&self) {
        let Some(root) = &self.open_project_root else {
            return;
        };
        let non_empty: Vec<&ChatSession> = self.chat_sessions.iter().filter(|s| !s.messages.is_empty()).collect();
        let skip = non_empty.len().saturating_sub(20);
        let sessions_json: Vec<Value> = non_empty[skip..]
            .iter()
            .map(|s| {
                let msgs_json: Vec<Value> = s
                    .messages
                    .iter()
                    .map(|m| {
                        let changes_json: Vec<Value> = m
                            .changes
                            .iter()
                            .map(|c| {
                                let (st, err) = match &c.status {
                                    ChangeStatus::Pending => ("pending", String::new()),
                                    ChangeStatus::Applied => ("applied", String::new()),
                                    ChangeStatus::Reverted => ("reverted", String::new()),
                                    ChangeStatus::Failed(e) => ("failed", e.clone()),
                                };
                                json!({
                                    "file": c.file,
                                    "mode_label": c.mode_label,
                                    "before": c.before,
                                    "after": c.after,
                                    "added": c.added,
                                    "removed": c.removed,
                                    "status": st,
                                    "error": err,
                                })
                            })
                            .collect();
                        let compile_json = match &m.compile_status {
                            Some(TurnCompileStatus::Success { ms }) => json!({"kind": "ok", "ms": ms}),
                            Some(TurnCompileStatus::Failed { errors }) => json!({"kind": "err", "errors": errors}),
                            _ => Value::Null,
                        };
                        json!({
                            "role": m.role,
                            "text": m.text,
                            "thinking": m.thinking,
                            "context_badge": m.context_badge,
                            "is_auto": m.is_auto,
                            "changes": changes_json,
                            "compile_status": compile_json,
                        })
                    })
                    .collect();
                json!({
                    "id": s.id,
                    "title": s.title,
                    "mode": if s.mode == AiTab::Edit { "edit" } else { "chat" },
                    "messages": msgs_json,
                })
            })
            .collect();
        let payload = json!({
            "active_chat_id": self.active_chat_id,
            "active_edit_id": self.active_edit_id,
            "sessions": sessions_json,
        });
        save_chat_sessions(root, &payload);
    }

    fn load_project_chat_sessions(&mut self) {
        self.chat_sessions.clear();
        self.active_chat_id = 0;
        self.active_edit_id = 0;
        self.next_session_id = 1;
        self.agent_run = None;
        self.streaming_session_id = None;
        self.chat_streaming = false;
        self.chat_rx = None;

        if let Some(root) = &self.open_project_root {
            if let Some(v) = load_chat_sessions(root) {
                let mut max_id = 0u64;
                if let Some(arr) = v["sessions"].as_array() {
                    for s in arr {
                        let id = s["id"].as_u64().unwrap_or(self.next_session_id).max(1);
                        max_id = max_id.max(id);
                        let mode = if s["mode"].as_str() == Some("edit") { AiTab::Edit } else { AiTab::Chat };
                        let title = s["title"].as_str().unwrap_or("Chat").to_string();
                        let mut messages = Vec::new();
                        if let Some(marr) = s["messages"].as_array() {
                            for m in marr {
                                let mut changes = Vec::new();
                                if let Some(carr) = m["changes"].as_array() {
                                    for c in carr {
                                        let status = match c["status"].as_str().unwrap_or("pending") {
                                            "applied" => ChangeStatus::Applied,
                                            "reverted" => ChangeStatus::Reverted,
                                            "failed" => ChangeStatus::Failed(c["error"].as_str().unwrap_or("").into()),
                                            _ => ChangeStatus::Pending,
                                        };
                                        let before = c["before"].as_str().map(|x| x.to_string());
                                        let after: String = c["after"].as_str().unwrap_or("").into();
                                        let diff_lines = if matches!(status, ChangeStatus::Failed(_)) {
                                            vec![]
                                        } else {
                                            compute_line_diff(before.as_deref().unwrap_or(""), &after).2
                                        };
                                        changes.push(AppliedFileChange {
                                            file: c["file"].as_str().unwrap_or("").into(),
                                            mode_label: c["mode_label"].as_str().unwrap_or("Edit").into(),
                                            before,
                                            after,
                                            added: c["added"].as_u64().unwrap_or(0) as usize,
                                            removed: c["removed"].as_u64().unwrap_or(0) as usize,
                                            diff_lines,
                                            status,
                                        });
                                    }
                                }
                                let compile_status = match m["compile_status"]["kind"].as_str() {
                                    Some("ok") => Some(TurnCompileStatus::Success {
                                        ms: m["compile_status"]["ms"].as_u64().unwrap_or(0),
                                    }),
                                    Some("err") => Some(TurnCompileStatus::Failed {
                                        errors: m["compile_status"]["errors"].as_u64().unwrap_or(0) as usize,
                                    }),
                                    _ => None,
                                };
                                messages.push(ChatMessage {
                                    role: m["role"].as_str().unwrap_or("user").into(),
                                    text: m["text"].as_str().unwrap_or("").into(),
                                    thinking: m["thinking"].as_str().unwrap_or("").into(),
                                    context_badge: m["context_badge"].as_str().unwrap_or("").into(),
                                    is_auto: m["is_auto"].as_bool().unwrap_or(false),
                                    changes,
                                    compile_status,
                                });
                            }
                        }
                        self.chat_sessions.push(ChatSession { id, title, mode, messages });
                    }
                }
                self.next_session_id = max_id + 1;
                self.active_chat_id = v["active_chat_id"].as_u64().unwrap_or(0);
                self.active_edit_id = v["active_edit_id"].as_u64().unwrap_or(0);
            }
        }
        self.ensure_active_session(AiTab::Chat);
        self.ensure_active_session(AiTab::Edit);
    }

    fn send_ai_turn(&mut self, ctx: &egui::Context, mode: AiTab, prompt: String, is_auto: bool, debug_pass: usize) {
        let q = prompt.trim().to_string();
        if q.is_empty() || self.chat_streaming {
            return;
        }
        if self.models.is_empty() {
            self.show_profile_dlg = true;
            self.set_status("Please configure a Gemini or Claude API key first", true);
            return;
        }
        self.save_current_file();
        let s_idx = self.ensure_active_session(mode);
        let session_id = self.chat_sessions[s_idx].id;

        if matches!(self.chat_sessions[s_idx].title.as_str(), "New Chat" | "New Edit Session") && !is_auto {
            let short: String = q.lines().next().unwrap_or(&q).chars().take(36).collect();
            self.chat_sessions[s_idx].title = if q.chars().count() > 36 {
                format!("{short}...")
            } else {
                short
            };
        }

        let sel_info = Self::selected_text_with_lines(&self.code_text, self.cursor_range);
        let mut badge_parts = Vec::new();
        if !self.current_file.is_empty() {
            badge_parts.push(self.current_file.clone());
        }
        if let Some((l1, l2, _)) = &sel_info {
            if l1 == l2 {
                badge_parts.push(format!("L{l1}"));
            } else {
                badge_parts.push(format!("L{l1}-L{l2}"));
            }
        }
        if !self.compile_errors.is_empty() {
            badge_parts.push(format!("{} error(s)", self.compile_errors.len()));
        }
        let context_badge = badge_parts.join(" · ");

        self.chat_sessions[s_idx].messages.push(ChatMessage {
            role: "user".into(),
            text: q.clone(),
            thinking: String::new(),
            context_badge,
            is_auto,
            changes: vec![],
            compile_status: None,
        });
        self.chat_sessions[s_idx].messages.push(ChatMessage {
            role: "assistant".into(),
            text: String::new(),
            thinking: String::new(),
            context_badge: String::new(),
            is_auto,
            changes: vec![],
            compile_status: None,
        });
        let assistant_msg_idx = self.chat_sessions[s_idx].messages.len() - 1;

        let picked_model = self.models[self.selected_model_idx].clone();
        let msg_slice = &self.chat_sessions[s_idx].messages[..assistant_msg_idx];
        let recent_cutoff = msg_slice
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == "assistant")
            .rev()
            .nth(1)
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        let mut msgs_json: Vec<Value> = msg_slice
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let is_latest_user = i + 1 == msg_slice.len();
                let mut content = m.text.clone();
                if m.role == "assistant" && !is_latest_user {
                    // Scrub legacy "[Files: ...]" annotations so the model never imitates them without XML blocks.
                    let scrubbed: Vec<&str> = content
                        .lines()
                        .filter(|l| !l.trim_start().starts_with("[Files:"))
                        .collect();
                    content = scrubbed.join("\n").trim().to_string();
                    if i < recent_cutoff || content.len() > 8000 {
                        let clean = strip_edit_blocks_for_display(&content);
                        content = if clean.is_empty() {
                            "Applied earlier file edits.".to_string()
                        } else {
                            clean
                        };
                    }
                }
                json!({"role": m.role, "text": content})
            })
            .collect();

        // Prepend active file, selection, error files, and compile log tail to latest user message
        if let Some(last) = msgs_json.last_mut() {
            let mut ctx_prefix = String::new();
            let include_active = mode == AiTab::Edit || self.full_project_access;
            if include_active && !self.current_file.is_empty() {
                ctx_prefix.push_str(&format!("<file name=\"{}\">\n{}\n</file>\n\n", self.current_file, self.code_text));
            }
            if include_active {
                if let Some((l1, l2, sel_txt)) = &sel_info {
                    ctx_prefix.push_str(&format!(
                        "<selection file=\"{}\" lines=\"{l1}-{l2}\">\n{sel_txt}\n</selection>\n\n",
                        self.current_file
                    ));
                }
            }
            if mode == AiTab::Edit && !self.full_project_access && !self.compile_errors.is_empty() {
                if let Some(root) = &self.open_project_root {
                    let mut seen = BTreeSet::new();
                    if !self.current_file.is_empty() {
                        seen.insert(self.current_file.clone());
                    }
                    for e in &self.compile_errors {
                        if let Some(rel) = self.files.iter().find(|f| !e.file.is_empty() && f.ends_with(&e.file)) {
                            if seen.insert(rel.clone()) {
                                if let Ok(p) = safe_path(root, rel) {
                                    if let Ok(txt) = fs::read_to_string(p) {
                                        ctx_prefix.push_str(&format!("<file name=\"{rel}\">\n{txt}\n</file>\n\n"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !self.compile_errors.is_empty() {
                ctx_prefix.push_str("<compile_errors>\n");
                for e in &self.compile_errors {
                    ctx_prefix.push_str(&format!("{}:{}: {}\n", e.file, e.line, e.msg));
                }
                ctx_prefix.push_str("</compile_errors>\n\n");
                if !self.compile_log.is_empty() {
                    let skip = self.compile_log.len().saturating_sub(3500);
                    let start = self.compile_log.char_indices().map(|(i, _)| i).find(|&i| i >= skip).unwrap_or(0);
                    ctx_prefix.push_str(&format!(
                        "<compile_log_tail>\n{}\n</compile_log_tail>\n\n",
                        &self.compile_log[start..]
                    ));
                }
            }
            if !ctx_prefix.is_empty() {
                let hdr = if mode == AiTab::Edit { "User Request:" } else { "User Question:" };
                last["text"] = json!(format!("{ctx_prefix}{hdr}\n{q}"));
            }
            if mode == AiTab::Edit {
                let prev = last["text"].as_str().unwrap_or(&q).to_string();
                last["text"] = json!(format!(
                    "{prev}\n\n[Output actual <replace file=\"...\"><find>...</find><with>...</with></replace> or <edit file=\"...\">...</edit> XML blocks for any file edits. Do not write \"[Files: ...]\" without XML blocks.]"
                ));
            }
        }

        let mut body = json!({
            "provider": picked_model.provider,
            "model": picked_model.model_id,
            "base_url": picked_model.base_url,
            "api_key": picked_model.api_key,
            "mode": if mode == AiTab::Edit { "agent" } else { "chat" },
            "question": q,
            "messages": msgs_json,
        });
        if self.full_project_access {
            if let Some(root) = &self.open_project_root {
                inject_project_context(root, &mut body);
            }
        }

        let (tx, rx) = mpsc::channel();
        self.chat_rx = Some(rx);
        self.chat_streaming = true;
        self.streaming_session_id = Some(session_id);
        self.chat_cancel.store(false, Ordering::SeqCst);
        if mode == AiTab::Edit {
            self.agent_run = Some(AgentRunState {
                session_id,
                assistant_msg_idx,
                auto_apply: self.ai_auto_apply,
                auto_debug: self.ai_auto_debug && self.ai_auto_apply,
                debug_pass,
                max_debug_passes: 3,
                awaiting_compile: false,
            });
        } else {
            self.agent_run = None;
        }
        let cancel = self.chat_cancel.clone();
        let proj = self.open_project.clone().unwrap_or_default();
        let action_lbl = if mode == AiTab::Edit { "AI edit chat" } else { "AI chat" };
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let mut emit = |v: Value| -> std::io::Result<()> {
                if cancel.load(Ordering::SeqCst) {
                    return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "Stopped"));
                }
                if let Some(t) = v["thinking"].as_str() {
                    let _ = tx.send(ChatEvent::Thinking(t.to_string()));
                }
                if let Some(t) = v["t"].as_str().or_else(|| v["text"].as_str()) {
                    let _ = tx.send(ChatEvent::Text(t.to_string()));
                }
                ctx_clone.request_repaint();
                Ok(())
            };
            let res = chat_stream(&body, &mut emit);
            log_event(&proj, action_lbl, res.is_ok(), &q);
            let _ = tx.send(ChatEvent::Done(res));
            ctx_clone.request_repaint();
        });
    }

    fn finalize_ai_turn(&mut self, ctx: &egui::Context, session_id: u64) {
        let Some(s_idx) = self.session_index_by_id(session_id) else {
            self.agent_run = None;
            return;
        };
        let Some(msg_idx) = self.chat_sessions[s_idx].messages.len().checked_sub(1) else {
            self.agent_run = None;
            return;
        };
        let reply_text = self.chat_sessions[s_idx].messages[msg_idx].text.clone();
        let mut actions = parse_ai_actions(&reply_text);
        if actions.is_empty() {
            let user_prompt = msg_idx
                .checked_sub(1)
                .and_then(|ui_idx| self.chat_sessions[s_idx].messages.get(ui_idx))
                .filter(|m| m.role == "user")
                .map(|m| m.text.as_str())
                .unwrap_or("");
            let can_retry = self
                .agent_run
                .as_ref()
                .is_some_and(|r| r.session_id == session_id && r.assistant_msg_idx == msg_idx && r.auto_apply && r.debug_pass == 0);
            let should_retry = can_retry
                && (reply_text.contains("[Files:")
                    || reply_text.contains("```")
                    || !user_prompt.trim().ends_with('?'));
            if should_retry {
                self.set_status("AI omitted edit XML blocks — requesting exact file patch", false);
                self.send_ai_turn(
                    ctx,
                    AiTab::Edit,
                    "Your previous reply contained no <replace file=\"...\"> or <edit file=\"...\"> XML blocks, so NO files were changed. Emit the exact <replace file=\"...\"><find>...</find><with>...</with></replace> or <edit file=\"...\">...</edit> XML block now to perform the edit.".into(),
                    true,
                    1,
                );
                return;
            }
            if self.chat_sessions[s_idx].mode == AiTab::Edit {
                self.set_status("AI replied without edit blocks — no files were changed", false);
            }
            self.agent_run = None;
            return;
        }

        // Resolve relative / basename paths against project files
        let root = self.open_project_root.clone();
        for act in &mut actions {
            let direct_exists = self.current_file == act.file
                || root
                    .as_ref()
                    .is_some_and(|r| safe_path(r, &act.file).is_ok_and(|p| p.is_file()));
            if !direct_exists {
                let needle = act.file.to_lowercase();
                if let Some(exact) = self.files.iter().find(|f| f.eq_ignore_ascii_case(&act.file)) {
                    act.file = exact.clone();
                } else {
                    let suffix_matches: Vec<&String> = self
                        .files
                        .iter()
                        .filter(|f| f.to_lowercase().ends_with(&format!("/{needle}")))
                        .collect();
                    if suffix_matches.len() == 1 {
                        act.file = suffix_matches[0].clone();
                    } else if !needle.contains('/') {
                        let base_matches: Vec<&String> = self
                            .files
                            .iter()
                            .filter(|f| f.rsplit('/').next().is_some_and(|b| b.eq_ignore_ascii_case(&needle)))
                            .collect();
                        if base_matches.len() == 1 {
                            act.file = base_matches[0].clone();
                        }
                    }
                }
            }
        }

        // Group sequential actions per file in first-seen order
        let mut order: Vec<String> = Vec::new();
        let mut grouped: BTreeMap<String, Vec<crate::backend::AiFileAction>> = BTreeMap::new();
        for act in actions {
            if !grouped.contains_key(&act.file) {
                order.push(act.file.clone());
            }
            grouped.entry(act.file.clone()).or_default().push(act);
        }
        let mut changes: Vec<AppliedFileChange> = Vec::new();
        let mut patch_errs: Vec<String> = Vec::new();

        for file in order {
            let file_acts = grouped.remove(&file).unwrap_or_default();
            let before = if self.current_file == file {
                Some(self.code_text.clone())
            } else if let Some(r) = &root {
                safe_path(r, &file).ok().and_then(|p| fs::read_to_string(p).ok())
            } else {
                None
            };
            let mut cur = before.clone();
            let mut all_replace = true;
            let mut err_msg: Option<String> = None;

            for act in &file_acts {
                if matches!(act.kind, AiEditKind::FullFile(_)) {
                    all_replace = false;
                }
                match apply_ai_action_to_text(cur.as_deref(), act) {
                    Ok(next) => cur = Some(next),
                    Err(e) => {
                        err_msg = Some(e);
                        break;
                    }
                }
            }

            let after = cur.unwrap_or_default();
            let mode_label = if before.is_none() {
                "New"
            } else if all_replace {
                "Patch"
            } else {
                "Rewrite"
            }
            .to_string();

            if let Some(e) = err_msg {
                patch_errs.push(format!("{file}: {e}"));
                changes.push(AppliedFileChange {
                    file,
                    mode_label,
                    before,
                    after,
                    added: 0,
                    removed: 0,
                    diff_lines: vec![],
                    status: ChangeStatus::Failed(e),
                });
            } else {
                let (added, removed, diff_lines) = compute_line_diff(before.as_deref().unwrap_or(""), &after);
                changes.push(AppliedFileChange {
                    file,
                    mode_label,
                    before,
                    after,
                    added,
                    removed,
                    diff_lines,
                    status: ChangeStatus::Pending,
                });
            }
        }

        self.chat_sessions[s_idx].messages[msg_idx].changes = changes;

        let should_auto_apply = self
            .agent_run
            .as_ref()
            .is_some_and(|r| r.session_id == session_id && r.assistant_msg_idx == msg_idx && r.auto_apply);

        if should_auto_apply {
            let count = self.chat_sessions[s_idx].messages[msg_idx].changes.len();
            let mut applied_any = 0usize;
            for c_idx in 0..count {
                let is_pending = self.chat_sessions[s_idx].messages[msg_idx].changes[c_idx].status == ChangeStatus::Pending;
                if is_pending {
                    let (file, after) = {
                        let c = &self.chat_sessions[s_idx].messages[msg_idx].changes[c_idx];
                        (c.file.clone(), c.after.clone())
                    };
                    match self.apply_file_edit(&file, &after) {
                        Ok(()) => {
                            self.chat_sessions[s_idx].messages[msg_idx].changes[c_idx].status = ChangeStatus::Applied;
                            applied_any += 1;
                        }
                        Err(e) => {
                            patch_errs.push(format!("{file}: {e}"));
                            self.chat_sessions[s_idx].messages[msg_idx].changes[c_idx].status = ChangeStatus::Failed(e);
                        }
                    }
                }
            }

            if !patch_errs.is_empty() {
                if let Some(run) = self.agent_run.as_ref() {
                    if run.auto_debug && run.debug_pass < run.max_debug_passes {
                        let next_pass = run.debug_pass + 1;
                        let err_summary = patch_errs.join("\n");
                        self.set_status("AI patch mismatch — asking agent to retry cleanly", true);
                        self.send_ai_turn(
                            ctx,
                            AiTab::Edit,
                            format!(
                                "The following edit(s) failed to apply:\n{err_summary}\n\nPlease inspect the exact current file content above and emit a corrected <replace> (with exact matching lines) or full <edit> block."
                            ),
                            true,
                            next_pass,
                        );
                        return;
                    }
                }
            }

            if applied_any > 0 {
                self.set_status(format!("AI updated {applied_any} file(s), compiling..."), false);
                self.chat_sessions[s_idx].messages[msg_idx].compile_status = Some(TurnCompileStatus::Compiling);
                if let Some(run) = &mut self.agent_run {
                    run.awaiting_compile = true;
                }
                self.trigger_compile();
            } else {
                self.agent_run = None;
            }
        } else {
            self.agent_run = None;
        }
    }

    fn apply_change(&mut self, session_id: u64, msg_idx: usize, change_idx: usize) {
        let Some(s_idx) = self.session_index_by_id(session_id) else { return };
        let Some((file, after)) = self
            .chat_sessions
            .get(s_idx)
            .and_then(|s| s.messages.get(msg_idx))
            .and_then(|m| m.changes.get(change_idx))
            .map(|c| (c.file.clone(), c.after.clone()))
        else {
            return;
        };
        match self.apply_file_edit(&file, &after) {
            Ok(()) => {
                self.chat_sessions[s_idx].messages[msg_idx].changes[change_idx].status = ChangeStatus::Applied;
                self.set_status(format!("Applied AI edit to {file}"), false);
                self.persist_chat_sessions();
            }
            Err(e) => {
                self.chat_sessions[s_idx].messages[msg_idx].changes[change_idx].status = ChangeStatus::Failed(e.clone());
                self.set_status(format!("Failed editing {file}: {e}"), true);
            }
        }
    }

    fn revert_change(&mut self, session_id: u64, msg_idx: usize, change_idx: usize) {
        let Some(s_idx) = self.session_index_by_id(session_id) else { return };
        let Some((file, before)) = self
            .chat_sessions
            .get(s_idx)
            .and_then(|s| s.messages.get(msg_idx))
            .and_then(|m| m.changes.get(change_idx))
            .map(|c| (c.file.clone(), c.before.clone()))
        else {
            return;
        };
        let res = match before {
            Some(old_txt) => self.apply_file_edit(&file, &old_txt),
            None => self.remove_new_file(&file),
        };
        match res {
            Ok(()) => {
                self.chat_sessions[s_idx].messages[msg_idx].changes[change_idx].status = ChangeStatus::Reverted;
                self.set_status(format!("Reverted {file}"), false);
                self.persist_chat_sessions();
            }
            Err(e) => {
                self.set_status(format!("Failed reverting {file}: {e}"), true);
            }
        }
    }

    fn apply_turn_pending(&mut self, session_id: u64, msg_idx: usize, recompile_after: bool) {
        let Some(s_idx) = self.session_index_by_id(session_id) else { return };
        let Some(count) = self.chat_sessions.get(s_idx).and_then(|s| s.messages.get(msg_idx)).map(|m| m.changes.len()) else {
            return;
        };
        let mut applied = 0usize;
        for c_idx in 0..count {
            let actionable = matches!(
                self.chat_sessions[s_idx].messages[msg_idx].changes[c_idx].status,
                ChangeStatus::Pending | ChangeStatus::Reverted
            );
            if actionable {
                self.apply_change(session_id, msg_idx, c_idx);
                if self.chat_sessions[s_idx].messages[msg_idx].changes[c_idx].status == ChangeStatus::Applied {
                    applied += 1;
                }
            }
        }
        if applied > 0 {
            self.set_status(format!("Applied {applied} file edit(s)"), false);
            if recompile_after {
                self.chat_sessions[s_idx].messages[msg_idx].compile_status = Some(TurnCompileStatus::Compiling);
                self.agent_run = Some(AgentRunState {
                    session_id,
                    assistant_msg_idx: msg_idx,
                    auto_apply: false,
                    auto_debug: false,
                    debug_pass: 0,
                    max_debug_passes: 0,
                    awaiting_compile: true,
                });
                self.trigger_compile();
            }
        }
    }

    fn revert_turn(&mut self, session_id: u64, msg_idx: usize) {
        let Some(s_idx) = self.session_index_by_id(session_id) else { return };
        let Some(count) = self.chat_sessions.get(s_idx).and_then(|s| s.messages.get(msg_idx)).map(|m| m.changes.len()) else {
            return;
        };
        let mut reverted = 0usize;
        for c_idx in 0..count {
            if self.chat_sessions[s_idx].messages[msg_idx].changes[c_idx].status == ChangeStatus::Applied {
                self.revert_change(session_id, msg_idx, c_idx);
                if self.chat_sessions[s_idx].messages[msg_idx].changes[c_idx].status == ChangeStatus::Reverted {
                    reverted += 1;
                }
            }
        }
        if reverted > 0 {
            self.set_status(format!("Reverted {reverted} file(s)"), false);
        }
    }

    fn start_ai_edit(&mut self, ctx: &egui::Context, instruction: String, recompile_after: bool) {
        if self.ai_edit_busy || self.current_file.is_empty() {
            return;
        }
        if self.models.is_empty() {
            self.show_profile_dlg = true;
            return;
        }
        self.save_current_file();
        let picked_model = self.models[self.selected_model_idx].clone();
        let errors_json: Vec<Value> = self
            .compile_errors
            .iter()
            .map(|e| json!({"file": e.file, "line": e.line, "msg": e.msg}))
            .collect();
        let skip = self.compile_log.len().saturating_sub(3000);
        let start = self
            .compile_log
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| i >= skip)
            .unwrap_or(0);
        let log_tail = &self.compile_log[start..];
        let body = json!({
            "provider": picked_model.provider,
            "model": picked_model.model_id,
            "base_url": picked_model.base_url,
            "api_key": picked_model.api_key,
            "text": self.code_text,
            "instruction": instruction,
            "errors": errors_json,
            "log": log_tail,
        });
        self.ai_edit_busy = true;
        self.set_status("AI is editing...", false);
        let tx = self.bg_tx.clone();
        let proj = self.open_project.clone().unwrap_or_default();
        let ctx_clone = ctx.clone();
        thread::spawn(move || {
            let res = ask_ai(&body);
            log_event(&proj, "AI edit", res.is_ok(), &instruction);
            let _ = tx.send(BgResult::AiEdit(res, recompile_after));
            ctx_clone.request_repaint();
        });
    }

    /// After a failed compile: if the user allowed it, let the AI fix the file with the first error and recompile.
    fn maybe_autofix(&mut self, ctx: &egui::Context) {
        if !self.ai_autofix
            || self.ai_edit_busy
            || self.models.is_empty()
            || (self.compile_errors.is_empty() && self.compile_log.trim().is_empty())
        {
            return;
        }
        if self.autofix_attempts >= AUTOFIX_MAX {
            self.set_status(format!("AI couldn't fix the errors in {AUTOFIX_MAX} tries; please check them yourself"), true);
            return;
        }
        // Fix the file the first error is in (the AI edits one file at a time).
        if let Some(first) = self.compile_errors.first() {
            let file = first.file.clone();
            if !file.is_empty() && !self.current_file.ends_with(&file) {
                if let Some(m) = self.files.iter().find(|f| f.ends_with(&file)).cloned() {
                    self.open_file(ctx, &m);
                }
            }
        }
        self.autofix_attempts += 1;
        self.autofix_pending = true;
        self.start_ai_edit(ctx, "Fix all compile errors in this file. Change only what is needed to fix them.".into(), true);
        if !self.ai_edit_busy {
            self.autofix_pending = false; // start_ai_edit bailed out (e.g. no file open)
        }
    }

    fn autofix_toggle(&mut self, ui: &mut Ui) {
        let r = ui.checkbox(&mut self.ai_autofix, "Auto-fix errors with AI").on_hover_text(
            "When a compile fails, the AI fixes the file and recompiles (up to 3 tries) without asking. Fixes are saved; Ctrl+Z undoes them.",
        );
        if r.changed() {
            let v = self.ai_autofix;
            ui.data_mut(|d| d.insert_persisted(egui::Id::unique(AUTOFIX_ID), v));
        }
    }

    fn start_help_me_write(&mut self, ctx: &egui::Context) {
        let prompt = self.hw_prompt.trim().to_string();
        if prompt.is_empty() || self.hw_busy {
            return;
        }
        if self.models.is_empty() {
            self.show_profile_dlg = true;
            return;
        }
        let picked_model = self.models[self.selected_model_idx].clone();
        let char_count = self.code_text.chars().count();
        let (s, e) = self.cursor_range.unwrap_or((char_count, char_count));
        let (s, e) = (s.min(e).min(char_count), s.max(e).min(char_count));
        let bs = crate::editor::char_to_byte(&self.code_text, s);
        let be = crate::editor::char_to_byte(&self.code_text, e);
        let before: String = self.code_text[..bs].chars().rev().take(6000).collect::<String>().chars().rev().collect();
        let sel = &self.code_text[bs..be];
        let after: String = self.code_text[be..].chars().take(2000).collect();

        let context_msg = if sel.is_empty() {
            format!("Request: {prompt}\n\n<before>\n{before}\n</before>\n<cursor/>\n<after>\n{after}\n</after>")
        } else {
            format!("Request: {prompt}\n\n<before>\n{before}\n</before>\n<selection>\n{sel}\n</selection>\n<after>\n{after}\n</after>")
        };
        let body = json!({
            "mode": "write",
            "provider": picked_model.provider,
            "model": picked_model.model_id,
            "base_url": picked_model.base_url,
            "api_key": picked_model.api_key,
            "system": WRITE_SYSTEM,
            "text": context_msg,
            "instruction": prompt,
        });
        self.hw_busy = true;
        self.hw_result = None;
        let tx = self.bg_tx.clone();
        let ctx_clone = ctx.clone();
        thread::spawn(move || {
            let res = ask_ai(&body);
            let _ = tx.send(BgResult::HelpWrite(res));
            ctx_clone.request_repaint();
        });
    }

    fn poll_background(&mut self, ctx: &egui::Context) {
        // Poll streaming chat
        let mut completed_stream: Option<(u64, Result<Value, String>)> = None;
        if let Some(rx) = &self.chat_rx {
            let sid = self.streaming_session_id.unwrap_or(0);
            let s_idx_opt = self.session_index_by_id(sid);
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    ChatEvent::Thinking(t) => {
                        if let Some(last) = s_idx_opt.and_then(|i| self.chat_sessions[i].messages.last_mut()) {
                            last.thinking.push_str(&t);
                        }
                    }
                    ChatEvent::Text(t) => {
                        if let Some(last) = s_idx_opt.and_then(|i| self.chat_sessions[i].messages.last_mut()) {
                            last.text.push_str(&t);
                        }
                    }
                    ChatEvent::Done(res) => {
                        completed_stream = Some((sid, res));
                    }
                }
            }
        }
        if let Some((sid, res)) = completed_stream {
            self.chat_streaming = false;
            self.chat_rx = None;
            self.streaming_session_id = None;
            match res {
                Ok(_) => {
                    self.finalize_ai_turn(ctx, sid);
                }
                Err(e) => {
                    self.agent_run = None;
                    if e != "Stopped" {
                        if let Some(last) = self.session_index_by_id(sid).and_then(|i| self.chat_sessions[i].messages.last_mut()) {
                            if last.text.is_empty() {
                                last.text = format!("Error: {e}");
                            } else {
                                last.text.push_str(&format!("\n\n[Error: {e}]"));
                            }
                        }
                    }
                }
            }
            self.persist_chat_sessions();
        }

        // Poll background jobs
        while let Ok(res) = self.bg_rx.try_recv() {
            match res {
                BgResult::Compiled { ok, pdf, log, errors, ms } => {
                    self.compiling = false;
                    self.has_compiled = true;
                    if ok {
                        self.last_compiled_hash = self.pending_compile_hash.take();
                    } else {
                        self.pending_compile_hash = None;
                        self.last_compiled_hash = None;
                    }
                    self.compile_log = log;
                    self.compile_errors = errors;
                    self.refresh_project_files();
                    if ok {
                        self.autofix_attempts = 0;
                        self.set_status(format!("Compiled in {ms} ms"), false);
                        if let Some(p) = pdf {
                            self.preview_image = None;
                            self.load_pdf(ctx, &p);
                        }
                        if let Some(run) = self.agent_run.take() {
                            if run.awaiting_compile {
                                if let Some(msg) = self
                                    .session_index_by_id(run.session_id)
                                    .and_then(|i| self.chat_sessions[i].messages.get_mut(run.assistant_msg_idx))
                                {
                                    msg.compile_status = Some(TurnCompileStatus::Success { ms });
                                }
                                self.persist_chat_sessions();
                            }
                        }
                    } else {
                        self.show_logs_drawer = true;
                        let err_len = self.compile_errors.len();
                        self.set_status(format!("Compile failed ({err_len} error(s))"), true);
                        let mut handled_by_agent = false;
                        if let Some(run) = self.agent_run.take() {
                            if run.awaiting_compile {
                                handled_by_agent = true;
                                if let Some(msg) = self
                                    .session_index_by_id(run.session_id)
                                    .and_then(|i| self.chat_sessions[i].messages.get_mut(run.assistant_msg_idx))
                                {
                                    msg.compile_status = Some(TurnCompileStatus::Failed { errors: err_len });
                                }
                                if run.auto_debug && run.debug_pass < run.max_debug_passes && (err_len > 0 || !self.compile_log.trim().is_empty()) {
                                    self.send_ai_turn(
                                        ctx,
                                        AiTab::Edit,
                                        format!(
                                            "Compilation failed with {err_len} error(s) after the previous edit. Diagnose the remaining <compile_errors> and <compile_log_tail>, and patch the broken file(s)."
                                        ),
                                        true,
                                        run.debug_pass + 1,
                                    );
                                }
                                self.persist_chat_sessions();
                            }
                        }
                        if !handled_by_agent {
                            self.maybe_autofix(ctx);
                        }
                    }
                }
                BgResult::PdfRendered { path, pages } => {
                    self.pdf_rendering = false;
                    match pages {
                        Ok(list) => {
                            self.pdf_pages = list
                                .into_iter()
                                .enumerate()
                                .map(|(i, rp)| {
                                    let tex = ctx.load_texture(
                                        format!("pdf_page_{path}_{i}"),
                                        rp.image,
                                        TextureOptions::LINEAR,
                                    );
                                    PdfPageView {
                                        tex,
                                        pt_width: rp.pt_width,
                                        pt_height: rp.pt_height,
                                        chars: rp.chars,
                                    }
                                })
                                .collect();
                            self.pdf_sel = None;
                        }
                        Err(e) => {
                            self.pdf_err = e;
                        }
                    }
                }
                BgResult::AiEdit(res, recompile_after) => {
                    self.ai_edit_busy = false;
                    match res {
                        Ok(new_text) => {
                            let mut cleaned = strip_fences(&new_text);
                            let actions = parse_ai_actions(&cleaned);
                            if !actions.is_empty() {
                                let mut patched = self.code_text.clone();
                                let mut applied_ok = false;
                                for act in actions {
                                    if let Ok(next) = apply_ai_action_to_text(Some(&patched), &act) {
                                        patched = next;
                                        applied_ok = true;
                                    }
                                }
                                if applied_ok {
                                    cleaned = patched;
                                }
                            }
                            let auto = std::mem::take(&mut self.autofix_pending);
                            if auto && cleaned == self.code_text {
                                self.set_status("AI auto-fix returned no changes", true);
                            } else if auto && cleaned.trim().len() * 2 >= self.code_text.trim().len() {
                                // Auto-apply only fixes that keep most of the file; anything drastic goes to review.
                                self.push_undo();
                                self.code_text = cleaned;
                                self.save_current_file();
                                self.set_status(format!("AI fixed errors (try {}/{AUTOFIX_MAX}), recompiling. Ctrl+Z undoes it.", self.autofix_attempts), false);
                                self.trigger_compile();
                            } else {
                                if auto {
                                    self.set_status("AI's fix removes a lot of the file, so it needs your review", true);
                                } else {
                                    self.set_status("AI proposed changes — review diff", false);
                                }
                                self.ai_diff_proposal = Some(DiffPreview::new(
                                    self.current_file.clone(),
                                    &self.code_text,
                                    cleaned,
                                    recompile_after,
                                    false,
                                    None,
                                ));
                            }
                        }
                        Err(e) => {
                            self.autofix_pending = false;
                            self.set_status(format!("AI error: {e}"), true);
                        }
                    }
                }
                BgResult::HelpWrite(res) => {
                    self.hw_busy = false;
                    match res {
                        Ok(txt) => self.hw_result = Some(strip_fences(&txt)),
                        Err(e) => self.set_status(format!("Help me write failed: {e}"), true),
                    }
                }
                BgResult::DiagramBuilt(res) => {
                    self.nn_busy = false;
                    match res {
                        Ok((pdf_rel, caption)) => {
                            ensure_package(&mut self.code_text, "graphicx");
                            let cap = if caption.trim().is_empty() {
                                String::new()
                            } else {
                                format!("\n  \\caption{{{}}}", caption.trim())
                            };
                            let snippet = format!(
                                "\\begin{{figure}}[htbp]\n  \\centering\n  \\includegraphics[width=\\linewidth]{{{pdf_rel}}}{cap}\n\\end{{figure}}\n"
                            );
                            let c = insert_at_cursor(&mut self.code_text, self.cursor_range, &snippet);
                            self.cursor_range = Some((c, c));
                            self.refresh_project_files();
                            self.show_nn_dlg = false;
                            self.set_status(format!("Inserted diagram {pdf_rel}"), false);
                        }
                        Err(e) => self.set_status(format!("NN Diagram error: {e}"), true),
                    }
                }
                BgResult::Thumb { key, stamp, image } => {
                    self.thumb_jobs = self.thumb_jobs.saturating_sub(1);
                    if let (Some(entry), Some(img)) = (self.thumbs.get_mut(&key), image) {
                        if entry.0 == stamp {
                            entry.1 = Some(ctx.load_texture(format!("thumb_{key}"), img, TextureOptions::LINEAR));
                        }
                    }
                }
                BgResult::ClipboardKey(kind, key) => {
                    if kind == self.clipboard_watch_kind {
                        self.clipboard_watch_until = None;
                    }
                    let saved = match (kind, key.is_empty()) {
                        (_, true) => {
                            if kind == self.clipboard_watch_kind {
                                self.profile_err = "No key was copied within 90 seconds. Try again, or paste it in AI > Settings.".into();
                            }
                            None
                        }
                        ("claude", false) => Some(save_claude_key(&key).map(|_| self.claude_key_set = true)),
                        _ => Some(save_gemini_key(&key).map(|_| {
                            self.gemini_key_input = key.clone();
                            self.gemini_key_set = true;
                        })),
                    };
                    match saved {
                        Some(Ok(())) => {
                            self.profile_err.clear();
                            self.refresh_models();
                            self.set_status(if kind == "claude" { "Claude connected" } else { "Gemini connected" }, false);
                        }
                        Some(Err(e)) => self.profile_err = e,
                        None => {}
                    }
                }
                BgResult::GoogleLogin(res) => {
                    self.google_login_busy = false;
                    match res {
                        Ok(email) => {
                            self.google_signed_in_email = Some(email.clone());
                            self.gemini_key_set = true;
                            self.profile_err.clear();
                            self.refresh_models();
                            self.set_status(format!("Signed in to Gemini as {email}"), false);
                        }
                        Err(e) => {
                            self.profile_err = e;
                        }
                    }
                }
                BgResult::DriveSynced(res) => {
                    self.drive_syncing = false;
                    self.last_live_sync = Instant::now();
                    match res {
                        Ok(rep) => {
                            self.drive_folder_id = rep.folder_id;
                            self.drive_share_url = rep.share_url;
                            self.refresh_project_files();
                            if !self.current_file.is_empty() {
                                if let Some(root) = &self.open_project_root {
                                    if let Ok(p) = safe_path(root, &self.current_file) {
                                        if let Ok(txt) = fs::read_to_string(&p) {
                                            if txt != self.code_text && self.code_text == self.saved_text {
                                                self.code_text = txt.clone();
                                                self.saved_text = txt;
                                            }
                                        }
                                    }
                                }
                            }
                            let msg = format!("Drive synced ({} up, {} down)", rep.uploaded, rep.downloaded);
                            self.drive_msg = msg.clone();
                            self.set_status(msg, false);
                        }
                        Err(e) => {
                            self.drive_msg = e.clone();
                            self.set_status(e, true);
                        }
                    }
                }
                BgResult::DriveShared(res) => match res {
                    Ok(url) => {
                        self.drive_share_url = url.clone();
                        self.drive_msg = format!("Shared! Link: {url}");
                        self.set_status("Shared project on Google Drive", false);
                    }
                    Err(e) => {
                        self.drive_msg = e.clone();
                        self.set_status(e, true);
                    }
                },
                BgResult::TemplateImported(res) => {
                    self.tpl_busy = false;
                    match res {
                        Ok(name) => {
                            self.tpl_import_name.clear();
                            self.tpl_import_url.clear();
                            self.tpl_err.clear();
                            self.templates_cache = list_templates();
                            self.set_status(format!("Imported template '{name}'"), false);
                        }
                        Err(e) => self.tpl_err = e,
                    }
                }
            }
        }
    }

    fn trigger_drive_sync(&mut self, ctx: &egui::Context) {
        if self.drive_syncing {
            return;
        }
        let Some(root) = self.open_project_root.clone() else { return };
        let Some(proj) = self.open_project.clone() else { return };
        let meta = load_drive_meta(&root);
        let has_local = meta["local_sync_dir"].as_str().is_some_and(|s| !s.is_empty());
        if !has_local && self.google_signed_in_email.is_none() {
            self.show_share_dlg = true;
            let msg = "Pick a Google Drive / OneDrive sync folder or sign in with Google OAuth.".to_string();
            self.drive_msg = msg.clone();
            self.set_status(msg, true);
            return;
        }
        self.save_current_file();
        self.drive_syncing = true;
        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();
        thread::spawn(move || {
            let res = if let Some(local_dir) = meta["local_sync_dir"].as_str().filter(|s| !s.is_empty()) {
                sync_project_with_local_folder(&root, std::path::Path::new(local_dir)).map(|(up, down)| DriveSyncReport {
                    folder_id: meta["folder_id"].as_str().unwrap_or("").to_string(),
                    uploaded: up,
                    downloaded: down,
                    share_url: local_dir.to_string(),
                })
            } else {
                sync_project_with_drive(&root, &proj)
            };
            let _ = tx.send(BgResult::DriveSynced(res));
            ctx_c.request_repaint();
        });
    }

    fn push_undo(&mut self) {
        if self.undo_stack.last().map(|s| s.as_str()) != Some(self.code_text.as_str()) {
            self.undo_stack.push(self.code_text.clone());
            if self.undo_stack.len() > 100 {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
        }
    }

    fn undo(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.code_text.clone());
            self.code_text = prev;
            self.last_edit_time = Some(Instant::now());
            self.last_typing = None;
            self.set_status("Undone", false);
        }
    }

    fn redo(&mut self) {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.code_text.clone());
            self.code_text = next;
            self.last_edit_time = Some(Instant::now());
            self.last_typing = None;
            self.set_status("Redone", false);
        }
    }

    fn paint_logo_loader(&self, ui: &mut Ui, size: f32, label: &str, pal: ThemePalette) {
        let t = ui.input(|i| i.time);
        ui.ctx().request_repaint();
        if label.is_empty() {
            let tilt = -std::f32::consts::FRAC_PI_4 * 3.0 + (t * 6.5).sin() as f32 * 0.1;
            if let Some(tex) = &self.logo_tex {
                ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(size)).rotate(tilt, Vec2::splat(0.5)));
            } else {
                ui.add(egui::Spinner::new().size(size));
            }
            return;
        }
        // Pen-writing animation: tilted nib glides along a flowing wavy ink stroke
        let phase = (t as f32 * 0.72).fract();
        let draw_t = (phase / 0.85).min(1.0); // brief pause at end before next stroke
        let fade = if phase > 0.85 { (1.0 - (phase - 0.85) / 0.15).clamp(0.0, 1.0) } else { 1.0 };
        let track_w = 170.0;
        let area_h = size + 34.0;
        let ink_col = (if pal.is_dark { pal.text } else { Color32::from_rgb(20, 22, 26) }).gamma_multiply(fade);
        ui.vertical_centered(|ui| {
            let (area_rect, _) = ui.allocate_exact_size(Vec2::new(track_w, area_h), Sense::hover());
            let stroke_left = area_rect.left() + 18.0;
            let stroke_w = track_w - 64.0;
            let base_y = area_rect.bottom() - 14.0;

            let wave_pt = |u: f32| -> egui::Pos2 {
                let x = stroke_left + u * stroke_w;
                let y = base_y - (u * std::f32::consts::TAU * 1.4).sin() * (11.0 * (1.0 - 0.25 * u));
                egui::pos2(x, y)
            };

            let steps = 40;
            let max_step = ((draw_t * steps as f32).ceil() as usize).max(1);
            let mut pts = Vec::with_capacity(max_step + 1);
            for i in 0..=max_step {
                let u = (i as f32 / steps as f32).min(draw_t);
                pts.push(wave_pt(u));
            }
            if pts.len() >= 2 {
                ui.painter().add(egui::Shape::line(pts, Stroke::new(3.5, ink_col)));
            }

            let tip = wave_pt(draw_t);
            let wobble = (t * 10.0).sin() as f32 * 0.08;
            // Rotate logo so nib tip points down-left onto the ink trail (body up-right at ~45 deg)
            let angle = -std::f32::consts::FRAC_PI_4 * 3.0 + wobble;
            let nib_center = tip + Vec2::new(size * 0.34, -size * 0.34);
            let nib_rect = egui::Rect::from_center_size(nib_center, Vec2::splat(size));
            if let Some(tex) = &self.logo_tex {
                egui::Image::new(tex)
                    .tint(Color32::WHITE.gamma_multiply(fade))
                    .rotate(angle, Vec2::splat(0.5))
                    .paint_at(ui, nib_rect);
            }
            ui.add_space(4.0);
            ui.label(RichText::new(label).size(13.0).color(pal.muted));
        });
    }

    fn apply_file_edit(&mut self, rel_path: &str, new_content: &str) -> Result<(), String> {
        let root = self.open_project_root.clone().ok_or("No project open")?;
        let p = safe_path(&root, rel_path)?;
        let old_text = if self.current_file == rel_path {
            self.code_text.clone()
        } else {
            fs::read_to_string(&p).unwrap_or_default()
        };
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if p.exists() {
            let bak = p.with_file_name(format!("{}.bak", p.file_name().unwrap().to_string_lossy()));
            let _ = fs::copy(&p, bak);
        }
        fs::write(&p, new_content).map_err(|e| e.to_string())?;
        let _ = record_edit_history(&root, rel_path, &old_text, new_content);
        if self.current_file == rel_path {
            self.push_undo();
            self.code_text = new_content.to_string();
            self.saved_text = new_content.to_string();
            self.last_edit_time = None;
            self.last_typing = None;
        }
        if let Some(proj) = &self.open_project {
            log_event(proj, "AI edit file", true, rel_path);
        }
        self.refresh_project_files();
        self.edit_history_idx = 0;
        Ok(())
    }

    fn remove_new_file(&mut self, rel_path: &str) -> Result<(), String> {
        let root = self.open_project_root.clone().ok_or("No project open")?;
        let p = safe_path(&root, rel_path)?;
        if p.is_file() {
            fs::remove_file(&p).map_err(|e| e.to_string())?;
        }
        if self.current_file == rel_path {
            self.current_file.clear();
            self.code_text.clear();
            self.saved_text.clear();
        }
        if let Some(proj) = &self.open_project {
            log_event(proj, "Revert AI new file", true, rel_path);
        }
        self.refresh_project_files();
        Ok(())
    }
}

impl eframe::App for TexCraftApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_background(&ctx);

        // Auto-save debounce (1.5s after typing stops)
        if self.open_project.is_some() && self.auto_save && self.code_text != self.saved_text {
            if let Some(t) = self.last_edit_time {
                if t.elapsed().as_secs_f32() >= 1.5 {
                    self.save_current_file();
                } else {
                    ctx.request_repaint_after(std::time::Duration::from_millis(300));
                }
            }
        }

        // MS Word-style keyboard shortcuts when a project is open. Keys are consumed so the text box
        // doesn't also react (its own Ctrl+Z used to fight the app's undo stack).
        if self.open_project.is_some() {
            use egui::Modifiers as M;
            let (cs, ca) = (M::COMMAND | M::SHIFT, M::COMMAND | M::ALT);
            let hit = |m: M, k: Key| ctx.input_mut(|i| i.consume_key(m, k));
            if hit(M::COMMAND, Key::S) {
                self.save_current_file();
                self.set_status("Saved", false);
            }
            if hit(M::COMMAND, Key::Enter) {
                self.autofix_attempts = 0;
                self.trigger_compile();
            }
            // Shift/Alt variants first: consume_key(COMMAND, k) also matches Ctrl+Shift+k.
            if hit(cs, Key::Z) || hit(M::COMMAND, Key::Y) {
                self.redo();
            }
            if hit(M::COMMAND, Key::Z) {
                self.undo();
            }
            if hit(cs, Key::M) {
                self.wrap_pkg("amsmath", "\n\\begin{equation}\n", "\n\\end{equation}\n");
            }
            if hit(M::COMMAND, Key::M) {
                self.wrap("$", "$");
            }
            if hit(cs, Key::L) {
                self.show_ai_drawer = !self.show_ai_drawer;
            }
            if hit(M::COMMAND, Key::L) {
                self.wrap("\n\\begin{flushleft}\n", "\n\\end{flushleft}\n");
            }
            if hit(cs, Key::K) {
                self.wrap("\\textsc{", "}");
            }
            if hit(M::COMMAND, Key::K) {
                self.show_hw_dlg = true;
                self.hw_result = None;
            }
            if hit(cs, Key::Equals) || hit(cs, Key::Plus) {
                self.wrap("\\textsuperscript{", "}");
            }
            if hit(M::COMMAND, Key::Equals) {
                self.wrap("\\textsubscript{", "}");
            }
            for (k, before) in [(Key::B, "\\textbf{"), (Key::I, "\\textit{"), (Key::U, "\\underline{")] {
                if hit(M::COMMAND, k) {
                    self.wrap(before, "}");
                }
            }
            for (k, cmd) in [(Key::Num1, "section"), (Key::Num2, "subsection"), (Key::Num3, "subsubsection")] {
                if hit(ca, k) || hit(M::COMMAND, k) {
                    self.wrap(&format!("\\{cmd}{{"), "}");
                }
            }
            if hit(M::COMMAND, Key::E) {
                self.wrap("\n\\begin{center}\n", "\n\\end{center}\n");
            }
            if hit(M::COMMAND, Key::R) {
                self.wrap("\n\\begin{flushright}\n", "\n\\end{flushright}\n");
            }
            if hit(M::COMMAND, Key::Slash) {
                self.push_undo();
                toggle_comment(&mut self.code_text, self.cursor_range);
                self.last_edit_time = Some(Instant::now());
            }
            if self.pdf_sel.is_some() {
                let copy_pdf = !ctx.egui_wants_keyboard_input()
                    && ctx.input(|i| {
                        i.events.iter().any(|e| matches!(e, egui::Event::Copy))
                            || (i.modifiers.command && i.key_pressed(Key::C))
                    });
                if copy_pdf {
                    self.copy_selected_pdf_text(&ctx);
                }
            }
        }

        // Live Google Drive auto-sync every 12s when enabled
        if self.open_project.is_some() && self.live_sync && !self.drive_syncing && self.last_live_sync.elapsed().as_secs() >= 12 {
            self.trigger_drive_sync(&ctx);
        }

        if let Ok(shot_path) = std::env::var("INKTEX_SCREENSHOT") {
            let pass = ctx.cumulative_pass_nr();
            if pass < 12 {
                ctx.request_repaint();
            } else if pass == 12 {
                let ctx_c = ctx.clone();
                ctx.request_screenshot(move |img| {
                    let rgba: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                    if let Some(buf) = image::RgbaImage::from_raw(img.width() as u32, img.height() as u32, rgba) {
                        let _ = buf.save(&shot_path);
                    }
                    ctx_c.send_viewport_cmd(egui::ViewportCommand::Close);
                });
            }
        }

        let pal = self.theme.palette();

        // Merged title + menu bar (VS Code style; the window is frameless)
        egui::Panel::top("top_bar")
            .frame(pal.glass_panel_frame(Margin { left: 10, right: 0, top: 0, bottom: 0 }))
            .exact_size(38.0)
            .show(ui, |ui| self.ui_top_bar(ui, &ctx, pal));

        // Re-read palette so theme switches inside the top bar apply to the rest of this frame immediately.
        let pal = self.theme.palette();

        // Bottom Status Bar (Compact Glass Footer)
        egui::Panel::bottom("status_bar")
            .frame(pal.glass_panel_frame(Margin::symmetric(10, 1)))
            .exact_size(20.0)
            .show(ui, |ui| self.ui_status_bar(ui, pal));

        if self.show_login {
            egui::CentralPanel::default()
                .frame(Frame::new().fill(pal.bg).inner_margin(Margin::same(24)))
                .show(ui, |ui| {
                    paint_glass_backdrop(ui, pal);
                    self.ui_login(ui, &ctx, pal);
                });
        } else if self.open_project.is_none() {
            egui::CentralPanel::default()
                .frame(Frame::new().fill(pal.bg).inner_margin(Margin::same(24)))
                .show(ui, |ui| {
                    paint_glass_backdrop(ui, pal);
                    self.ui_home(ui, &ctx, pal);
                });
        } else {
            self.ui_workspace(ui, &ctx, pal);
        }

        self.ui_dialogs(&ctx, pal);
        window_edges(&ctx, pal);
    }
}

impl TexCraftApp {
    fn ui_top_bar(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        let bar = ui.max_rect();
        ui.horizontal_centered(|ui| {
            if let Some(tex) = &self.logo_tex {
                let sz = Vec2::splat(30.0 * self.icon_scale);
                let (rect, r) = ui.allocate_exact_size(sz, Sense::click());
                let active_home = self.open_project.is_some();
                let pop = ui.ctx().animate_bool_responsive(r.id.with("logo_pop"), r.hovered() && active_home);
                if r.hovered() && active_home {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if ui.is_rect_visible(rect) {
                    let lift = -1.5 * pop;
                    if pop > 0.01 {
                        let shadow = rect.expand(2.0).translate(Vec2::new(0.0, 1.5));
                        ui.painter().rect_filled(shadow, CornerRadius::same(7), Color32::from_black_alpha((32.0 * pop) as u8));
                        let pill = rect.expand(2.0).translate(Vec2::new(0.0, lift));
                        ui.painter().rect(
                            pill,
                            CornerRadius::same(7),
                            pal.surface_hover,
                            Stroke::new(1.0, pal.accent.gamma_multiply(0.5 * pop)),
                            egui::StrokeKind::Inside,
                        );
                    }
                    let img_rect = rect.translate(Vec2::new(0.0, lift));
                    egui::Image::new(tex)
                        .corner_radius(CornerRadius::same(5))
                        .paint_at(ui, img_rect);
                }
                let r = if active_home { r.on_hover_text("Projects Home") } else { r };
                if r.clicked() && active_home {
                    self.close_project();
                }
            }
            ui.add_space(2.0);

            let prev_spacing_x = ui.spacing().item_spacing.x;
            ui.spacing_mut().item_spacing.x = 2.0;
            top_menu_button(ui, pal, "File", |ui| {
                    if self.open_project.is_some() {
                        if ui.button("Projects Home").clicked() {
                            self.close_project();
                            ui.close();
                        }
                        if ui.button("New file...").clicked() {
                            self.new_file_name.clear();
                            self.show_new_file_dlg = true;
                            ui.close();
                        }
                        if ui.button("New folder...").clicked() {
                            self.new_file_name = "folder/file.tex".into();
                            self.show_new_file_dlg = true;
                            ui.close();
                        }
                        if ui.button("Upload file...").clicked() {
                            self.upload_project_files();
                            ui.close();
                        }
                        if ui.button("Save  (Ctrl+S)").clicked() {
                            self.save_current_file();
                            self.set_status("Saved", false);
                            ui.close();
                        }
                        if ui.button("Edit History...").clicked() {
                            self.show_edit_history = true;
                            self.edit_history_idx = 0;
                            ui.close();
                        }
                        if !self.current_file.is_empty() && ui.button("Save As...").clicked() {
                            let default_name = std::path::Path::new(&self.current_file)
                                .file_name()
                                .map(|s| s.to_string_lossy().to_string())
                                .unwrap_or_else(|| "main.tex".into());
                            if let Some(dest) = rfd::FileDialog::new().set_file_name(&default_name).add_filter("TeX / Bib", &["tex", "bib", "sty", "cls", "txt"]).save_file() {
                                match fs::write(&dest, &self.code_text) {
                                    Ok(_) => self.set_status(format!("Saved as {}", dest.display()), false),
                                    Err(e) => self.set_status(format!("Save As failed: {e}"), true),
                                }
                            }
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Word count").clicked() {
                            let words = self.code_text.split_whitespace().count();
                            let chars = self.code_text.chars().count();
                            let lines = self.code_text.lines().count();
                            self.set_status(format!("{}: {words} words · {chars} chars · {lines} lines", self.current_file), false);
                            ui.close();
                        }
                        ui.menu_button("Download", |ui| {
                            if let Some(pdf_rel) = self.current_pdf_rel.clone() {
                                if ui.button("PDF...").clicked() {
                                    if let Some(root) = &self.open_project_root {
                                        if let Ok(src) = safe_path(root, &pdf_rel) {
                                            let default_name = format!("{}.pdf", self.open_project.as_deref().unwrap_or("paper"));
                                            if let Some(dest) = rfd::FileDialog::new().set_file_name(&default_name).add_filter("PDF", &["pdf"]).save_file() {
                                                match fs::copy(&src, &dest) {
                                                    Ok(_) => self.set_status(format!("Exported PDF to {}", dest.display()), false),
                                                    Err(e) => self.set_status(format!("Export failed: {e}"), true),
                                                }
                                            }
                                        }
                                    }
                                    ui.close();
                                }
                            }
                            if !self.current_file.is_empty() && ui.button("Current .tex source...").clicked() {
                                let default_name = std::path::Path::new(&self.current_file)
                                    .file_name()
                                    .map(|s| s.to_string_lossy().to_string())
                                    .unwrap_or_else(|| "main.tex".into());
                                if let Some(dest) = rfd::FileDialog::new().set_file_name(&default_name).add_filter("TeX", &["tex", "bib"]).save_file() {
                                    let _ = fs::write(&dest, &self.code_text);
                                    self.set_status(format!("Saved source to {}", dest.display()), false);
                                }
                                ui.close();
                            }
                        });
                        if ui.button("Settings").clicked() {
                            self.profile_err.clear();
                            self.show_profile_dlg = true;
                            ui.close();
                        }
                        ui.separator();
                    }
                    if ui.button("New Project...").clicked() {
                        self.new_proj_name.clear();
                        self.new_proj_template = "blank".into();
                        self.show_new_proj_dlg = true;
                        ui.close();
                    }
                    if ui.button("Upload ZIP...").clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("ZIP Archive", &["zip"]).pick_file() {
                            if let Ok(bytes) = fs::read(&path) {
                                let fname = path.file_name().unwrap_or_default().to_string_lossy().to_string();
                                match import_zip(&fname, &bytes) {
                                    Ok(n) => {
                                        log_event(&n, "Upload ZIP", true, &fname);
                                        self.projects = list_projects();
                                        self.open_project_by_name(ctx, &n);
                                    }
                                    Err(e) => self.set_status(e, true),
                                }
                            }
                        }
                        ui.close();
                    }
                });

                if self.open_project.is_some() {
                    top_menu_button(ui, pal, "Edit", |ui| {
                        if ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo  (Ctrl+Z)")).clicked() {
                            self.undo();
                            ui.close();
                        }
                        if ui.add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo  (Ctrl+Y)")).clicked() {
                            self.redo();
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Toggle Comment  (Ctrl+/)").clicked() {
                            self.push_undo();
                            toggle_comment(&mut self.code_text, self.cursor_range);
                            ui.close();
                        }
                        if ui.button("Help me write  (Ctrl+K)").clicked() {
                            self.show_hw_dlg = true;
                            self.hw_result = None;
                            ui.close();
                        }
                    });
                }

                if self.open_project.is_some() {
                    top_menu_button(ui, pal, "Insert", |ui| {
                        ui.menu_button("Math", |ui| {
                            if ui.button("From text / AI  (Ctrl+K)").clicked() {
                                self.show_hw_dlg = true;
                                self.hw_result = None;
                                ui.close();
                            }
                            if ui.button("Inline math  (Ctrl+M)").clicked() {
                                self.wrap("$", "$");
                                ui.close();
                            }
                            if ui.button("Display math  (Ctrl+Shift+M)").clicked() {
                                self.wrap_pkg("amsmath", "\n\\begin{equation}\n", "\n\\end{equation}\n");
                                ui.close();
                            }
                            if ui.button("Aligned equations").clicked() {
                                self.wrap_pkg("amsmath", "\n\\begin{align}\n", "\n\\end{align}\n");
                                ui.close();
                            }
                            ui.separator();
                            ui.menu_button("Structures  (Fraction, Root, Matrix...)", |ui| {
                                self.ui_math_structures_menu(ui, pal);
                            });
                            ui.menu_button("Pre-built Formulas & Equations", |ui| {
                                self.ui_math_formulas_menu(ui, pal);
                            });
                        });
                        if ui.button("Symbol...").clicked() {
                            self.show_symbols_dlg = true;
                            ui.close();
                        }
                        if ui.button("Figure...").clicked() {
                            self.show_image_dlg = true;
                            ui.close();
                        }
                        if ui.button("Table...").clicked() {
                            self.show_table_dlg = true;
                            ui.close();
                        }
                        if ui.button("NN Diagram...").clicked() {
                            self.show_nn_dlg = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Citation  (\\cite)").clicked() {
                            self.wrap("\\cite{", "}");
                            ui.close();
                        }
                        if ui.button("Link  (\\href)").clicked() {
                            self.wrap_pkg("hyperref", "\\href{https://}{", "}");
                            ui.close();
                        }
                        if ui.button("Cross reference  (\\ref)").clicked() {
                            self.wrap("\\ref{", "}");
                            ui.close();
                        }
                        if ui.button("Comment  (%)").clicked() {
                            self.push_undo();
                            toggle_comment(&mut self.code_text, self.cursor_range);
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Abstract").clicked() {
                            self.insert_snippet("\\begin{abstract}\n\n\\end{abstract}\n");
                            ui.close();
                        }
                        if ui.button("Keywords").clicked() {
                            self.insert_snippet("\\textbf{Keywords:} ");
                            ui.close();
                        }
                        if ui.button("Title").clicked() {
                            self.wrap("\\title{", "}");
                            ui.close();
                        }
                    });
                }

                top_menu_button(ui, pal, "View", |ui| {
                    if self.open_project.is_some() {
                        ui.label(RichText::new("Layout options").size(11.5).color(pal.muted));
                        if ui.selectable_label(self.view_mode == ViewMode::Split, "Split view").clicked() {
                            self.view_mode = ViewMode::Split;
                            ui.close();
                        }
                        if ui.selectable_label(self.view_mode == ViewMode::Code, "Editor only").clicked() {
                            self.view_mode = ViewMode::Code;
                            ui.close();
                        }
                        if ui.selectable_label(self.view_mode == ViewMode::Pdf, "PDF only").clicked() {
                            self.view_mode = ViewMode::Pdf;
                            ui.close();
                        }
                        if ui.button("Focus mode").clicked() {
                            self.show_files_drawer = false;
                            self.show_ai_drawer = false;
                            self.show_logs_drawer = false;
                            ui.close();
                        }
                        ui.separator();
                        if ui.checkbox(&mut self.show_files_drawer, "Show File Tree").clicked() {
                            ui.close();
                        }
                        if ui.checkbox(&mut self.show_ai_drawer, "Show AI Assistant  (Ctrl+Shift+L)").clicked() {
                            ui.close();
                        }
                        if ui.checkbox(&mut self.show_logs_drawer, "Show Compile Logs").clicked() {
                            ui.close();
                        }
                        if ui.checkbox(&mut self.show_edit_history, "Show Edit History").clicked() {
                            self.edit_history_idx = 0;
                            ui.close();
                        }
                        ui.separator();
                    }
                    ui.menu_button("Theme", |ui| {
                        for t in ThemeKind::ALL {
                            if ui.selectable_label(self.theme == t, t.label()).clicked() {
                                self.theme = t;
                                self.layout_job_cache = None;
                                t.apply(ctx);
                                ctx.request_repaint();
                                let _ = save_profile(&json!({
                                    "name": self.prof_name,
                                    "affiliation": self.prof_affil,
                                    "email": self.prof_email,
                                    "theme": t.id(),
                                }));
                                ui.close();
                            }
                        }
                        ui.separator();
                        ui.menu_button("Text size", |ui| {
                            for (lbl, v) in TEXT_SIZES {
                                if ui.selectable_label((self.text_scale - v).abs() < 0.01, lbl).clicked() {
                                    self.text_scale = v;
                                    self.layout_job_cache = None;
                                    install_fonts(ctx, v);
                                    ctx.request_repaint();
                                    ui.data_mut(|d| d.insert_persisted(egui::Id::unique(TEXT_SCALE_ID), v));
                                    ui.close();
                                }
                            }
                        });
                        ui.menu_button("Icon size", |ui| {
                            for (lbl, v) in ICON_SIZES {
                                if ui.selectable_label((self.icon_scale - v).abs() < 0.01, lbl).clicked() {
                                    self.icon_scale = v;
                                    ui.data_mut(|d| d.insert_persisted(egui::Id::unique(ICON_SCALE_ID), v));
                                    ui.close();
                                }
                            }
                        });
                    });
                });

                if self.open_project.is_some() {
                    top_menu_button(ui, pal, "Format", |ui| {
                        if ui.button("Bold  (Ctrl+B)").clicked() {
                            self.wrap("\\textbf{", "}");
                            ui.close();
                        }
                        if ui.button("Italics  (Ctrl+I)").clicked() {
                            self.wrap("\\textit{", "}");
                            ui.close();
                        }
                        if ui.button("Underline  (Ctrl+U)").clicked() {
                            self.wrap("\\underline{", "}");
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Bullet list").clicked() {
                            self.insert_snippet("\\begin{itemize}\n  \\item \n\\end{itemize}\n");
                            ui.close();
                        }
                        if ui.button("Numbered list").clicked() {
                            self.insert_snippet("\\begin{enumerate}\n  \\item \n\\end{enumerate}\n");
                            ui.close();
                        }
                        if ui.button("Increase indentation").clicked() {
                            self.push_undo();
                            indent_selection(&mut self.code_text, self.cursor_range, true);
                            ui.close();
                        }
                        if ui.button("Decrease indentation").clicked() {
                            self.push_undo();
                            indent_selection(&mut self.code_text, self.cursor_range, false);
                            ui.close();
                        }
                        ui.separator();
                        ui.label(RichText::new("Paragraph styles").size(11.5).color(pal.muted));
                        if ui.button("Section  (Ctrl+1)").clicked() {
                            self.wrap("\\section{", "}");
                            ui.close();
                        }
                        if ui.button("Subsection  (Ctrl+2)").clicked() {
                            self.wrap("\\subsection{", "}");
                            ui.close();
                        }
                        if ui.button("Subsubsection  (Ctrl+3)").clicked() {
                            self.wrap("\\subsubsection{", "}");
                            ui.close();
                        }
                        if ui.button("Paragraph").clicked() {
                            self.wrap("\\paragraph{", "}");
                            ui.close();
                        }
                        if ui.button("Subparagraph").clicked() {
                            self.wrap("\\subparagraph{", "}");
                            ui.close();
                        }
                    });
                }

                top_menu_button(ui, pal, "AI", |ui| {
                    if ui.button("Sign in...").clicked() {
                        self.profile_err.clear();
                        self.show_login = true;
                        ui.close();
                    }
                    self.autofix_toggle(ui);
                    if ui.button("Google Login & API Settings...").clicked() {
                        self.profile_err.clear();
                        self.show_profile_dlg = true;
                        ui.close();
                    }
                    if self.open_project.is_some() && ui.button("Toggle AI Panel  (Ctrl+Shift+L)").clicked() {
                        self.show_ai_drawer = !self.show_ai_drawer;
                        ui.close();
                    }
                });

                top_menu_button(ui, pal, "Help", |ui| {
                    if ui.button("Activity Logs").clicked() {
                        self.logs_cache = read_log();
                        self.show_logs_dlg = true;
                        ui.close();
                    }
                    if ui.button("Settings & Key").clicked() {
                        self.profile_err.clear();
                        self.show_profile_dlg = true;
                        ui.close();
                    }
                });
            let menus_end = ui.cursor().min.x;
            ui.spacing_mut().item_spacing.x = prev_spacing_x;

            // Right side: window controls, then project quick actions; the gap left over is the drag area.
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                ui.scope(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    if window_button(ui, WinBtn::Close, pal).clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    if window_button(ui, if maximized { WinBtn::Restore } else { WinBtn::Max }, pal).clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                    }
                    if window_button(ui, WinBtn::Min, pal).clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                    }
                });
                ui.add_space(6.0);

                if self.open_project.is_some() {
                    let compile_lbl = if self.compiling {
                        "Compiling"
                    } else if self.has_compiled {
                        "Recompile"
                    } else {
                        "Compile"
                    };
                    let recompile_btn = egui::Button::new(RichText::new(compile_lbl).color(Color32::WHITE).size(12.0))
                        .fill(pal.green)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8));
                    if ui.add_enabled(!self.compiling, recompile_btn).on_hover_text("Ctrl+Enter").clicked() {
                        self.autofix_attempts = 0;
                        self.trigger_compile();
                    }
                    // Redesigned Apple-Intelligence-style AI button positioned right next to Recompile
                    {
                        let ai_busy = self.chat_streaming || self.agent_run.is_some();
                        let active_t = apple_anim(ctx, "anim_ai_btn", self.show_ai_drawer, 0.18);
                        let off_bg = if pal.is_dark {
                            Color32::from_rgba_unmultiplied(124, 58, 237, 46)
                        } else {
                            Color32::from_rgba_unmultiplied(124, 58, 237, 26)
                        };
                        let on_bg = Color32::from_rgb(124, 58, 237);
                        let ai_bg = lerp_color(off_bg, on_bg, active_t);
                        let off_fg = if pal.is_dark { Color32::from_rgb(196, 181, 253) } else { Color32::from_rgb(109, 40, 217) };
                        let ai_fg = lerp_color(off_fg, Color32::WHITE, active_t);
                        let ai_border = Color32::from_rgb(139, 92, 246).gamma_multiply(0.45 + 0.5 * active_t);

                        let galley = ui.painter().layout_no_wrap("AI".to_string(), FontId::proportional(12.0), ai_fg);
                        let icon_w = 13.0;
                        let gap = 5.0;
                        let sz = Vec2::new(icon_w + gap + galley.size().x + 18.0, (galley.size().y + 7.0).max(24.0));
                        let (rect, resp) = ui.allocate_exact_size(sz, Sense::click());
                        let pop = ui.ctx().animate_bool_responsive(resp.id.with("ai_pop"), resp.hovered());
                        if resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if ui.is_rect_visible(rect) {
                            let lift = -1.5 * pop;
                            let pill = rect.translate(Vec2::new(0.0, lift));
                            if pop > 0.01 || ai_busy {
                                let glow_a = if ai_busy {
                                    let pulse = ((ui.input(|i| i.time) * 3.2).sin() as f32 * 0.5 + 0.5) * 0.6 + 0.4;
                                    ui.ctx().request_repaint();
                                    (55.0 * pulse) as u8
                                } else {
                                    (28.0 * pop) as u8
                                };
                                ui.painter().rect_filled(rect.translate(Vec2::new(0.0, 1.5)), CornerRadius::same(11), Color32::from_black_alpha(glow_a));
                            }
                            ui.painter().rect(pill, CornerRadius::same(11), ai_bg, Stroke::new(1.0, ai_border), egui::StrokeKind::Inside);
                            let total_inner = icon_w + gap + galley.size().x;
                            let left_x = pill.center().x - total_inner * 0.5;
                            paint_sparkle_icon(ui.painter(), egui::pos2(left_x + icon_w * 0.5, pill.center().y), 6.2, ai_fg);
                            let tpos = egui::pos2(left_x + icon_w + gap, pill.center().y - galley.size().y * 0.5);
                            ui.painter().galley(tpos, galley, ai_fg);
                        }
                        if resp.on_hover_text("AI Assistant & Debugger (Ctrl+Shift+L)").clicked() {
                            self.show_ai_drawer = !self.show_ai_drawer;
                        }
                    }
                    ui.add_space(6.0);
                    for (m, lbl) in [(ViewMode::Pdf, "PDF"), (ViewMode::Split, "Split"), (ViewMode::Code, "Code")] {
                        if pop_bar_button(ui, pal, lbl, 12.0, self.view_mode == m, pal.text).clicked() {
                            self.view_mode = m;
                        }
                    }
                }

                // Leftover space: drag to move, double-click to maximize, centred window title.
                let rect = egui::Rect::from_x_y_ranges(menus_end + 4.0..=ui.min_rect().left() - 4.0, bar.y_range());
                if rect.width() > 8.0 {
                    let resp = ui.interact(rect, egui::Id::unique("title_drag"), Sense::click_and_drag());
                    if resp.double_clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                    } else if resp.drag_started_by(egui::PointerButton::Primary) {
                        ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                    }
                    let title = match &self.open_project {
                        Some(p) => format!("{p} — inkTeX"),
                        None => "inkTeX".to_string(),
                    };
                    ui.painter().with_clip_rect(rect).text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        title,
                        FontId::proportional(12.5),
                        pal.muted,
                    );
                }
            });
        });
    }

    /// Google OAuth in the browser, on a worker thread; the result comes back as BgResult::GoogleLogin.
    fn start_google_login(&mut self, ctx: &egui::Context, cid: String, csec: String) {
        self.profile_err.clear();
        self.google_login_busy = true;
        let (tx, ctx) = (self.bg_tx.clone(), ctx.clone());
        thread::spawn(move || {
            let res = start_google_oauth_login(&cid, &csec);
            let _ = tx.send(BgResult::GoogleLogin(res));
            ctx.request_repaint();
        });
    }

    /// Watch the clipboard (off the UI thread) for up to 90s for a freshly copied key of `kind`.
    fn start_clipboard_watch(&mut self, ctx: &egui::Context, kind: &'static str) {
        self.profile_err.clear();
        if self.clipboard_watch_until.is_some_and(|t| Instant::now() < t) && self.clipboard_watch_kind == kind {
            return; // already watching for this provider
        }
        self.clipboard_watch_kind = kind;
        self.clipboard_watch_until = Some(Instant::now() + std::time::Duration::from_secs(90));
        let (tx, ctx) = (self.bg_tx.clone(), ctx.clone());
        thread::spawn(move || {
            let end = Instant::now() + std::time::Duration::from_secs(90);
            let mut key = String::new();
            while Instant::now() < end {
                let clip = read_clipboard();
                if key_kind(&clip) == Some(kind) {
                    key = clip;
                    break;
                }
                thread::sleep(std::time::Duration::from_secs(1));
            }
            let _ = tx.send(BgResult::ClipboardKey(kind, key));
            ctx.request_repaint();
        });
    }

    /// Sign-in page: one row per provider, then Continue (or skip, which is remembered).
    fn ui_login(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        let watching = |k: &str| self.clipboard_watch_until.is_some_and(|t| Instant::now() < t) && self.clipboard_watch_kind == k;
        let (watch_google, watch_claude) = (watching("gemini"), watching("claude"));
        let card_w = 380.0;
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.5 - 250.0).max(12.0));
            pal.glass_panel_frame(Margin::symmetric(30, 26))
                .corner_radius(CornerRadius::same(14))
                .shadow(pal.glass_shadow())
                .show(ui, |ui| {
                    ui.set_width(card_w);
                    ui.vertical_centered(|ui| {
                        if let Some(tex) = &self.logo_tex {
                            ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(68.0)).corner_radius(CornerRadius::same(14)));
                        }
                        ui.add_space(8.0);
                        ui.label(RichText::new("Welcome to inkTeX").size(22.0).color(pal.text));
                        ui.label(RichText::new("Sign in to turn on AI writing, error fixing and Google Drive sync.").size(12.5).color(pal.muted));
                        ui.add_space(20.0);

                        // Google
                        let g_sub = if self.gemini_key_set {
                            self.google_signed_in_email.clone().unwrap_or_else(|| "Connected".into())
                        } else if self.google_login_busy {
                            "Finish in your browser...".into()
                        } else if watch_google {
                            "Waiting for copied key...".into()
                        } else {
                            String::new()
                        };
                        let g = provider_button(ui, pal, card_w, "G", Color32::from_rgb(66, 133, 244), "Continue with Google", &g_sub, self.gemini_key_set);
                        if g.clicked() && !self.gemini_key_set && !self.google_login_busy {
                            let configured = (!self.oauth_client_id.trim().is_empty()).then(|| (self.oauth_client_id.clone(), self.oauth_client_secret.clone()));
                            match builtin_google_client().or(configured) {
                                Some((cid, csec)) => self.start_google_login(ctx, cid, csec),
                                None => {
                                    // No OAuth client in this build: fall back to AI Studio key + clipboard detection.
                                    open_url("https://aistudio.google.com/apikey");
                                    self.start_clipboard_watch(ctx, "gemini");
                                }
                            }
                        }
                        if watch_google {
                            ui.label(RichText::new("In Google AI Studio, create an API key and copy it. inkTeX picks it up automatically.").size(11.5).color(pal.muted));
                        }
                        ui.add_space(10.0);

                        // Claude (Anthropic has no third-party sign-in, so this is a guided API key)
                        let c_sub = if self.claude_key_set {
                            "Connected".to_string()
                        } else if watch_claude {
                            "Waiting for copied key...".into()
                        } else {
                            String::new()
                        };
                        let c = provider_button(ui, pal, card_w, "C", Color32::from_rgb(217, 119, 87), "Continue with Claude", &c_sub, self.claude_key_set);
                        if c.clicked() && !self.claude_key_set {
                            open_url("https://console.anthropic.com/settings/keys");
                            self.start_clipboard_watch(ctx, "claude");
                        }
                        if watch_claude {
                            ui.label(RichText::new("In the Claude Console, sign in, create a key and copy it. inkTeX picks it up automatically.").size(11.5).color(pal.muted));
                        }

                        if !self.profile_err.is_empty() {
                            ui.add_space(8.0);
                            ui.label(RichText::new(&self.profile_err).size(12.0).color(pal.red));
                        }
                        ui.add_space(20.0);

                        if self.gemini_key_set || self.claude_key_set {
                            let btn = egui::Button::new(RichText::new("Continue").color(Color32::WHITE)).fill(pal.accent).stroke(Stroke::NONE).min_size(Vec2::new(card_w, 36.0));
                            if ui.add(btn).clicked() {
                                self.show_login = false;
                            }
                        } else if ui.add(egui::Button::new(RichText::new("Continue without signing in").size(12.5).color(pal.muted)).frame(false)).clicked() {
                            self.show_login = false;
                            ui.data_mut(|d| d.insert_persisted(egui::Id::unique(LOGIN_SKIPPED), true));
                        }
                        ui.add_space(6.0);
                        ui.label(RichText::new("Keys and sign-in tokens stay on this computer.").size(11.0).color(pal.muted));
                    });
                });
        });
    }

    fn ui_status_bar(&mut self, ui: &mut Ui, pal: ThemePalette) {
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let color = if self.status_is_err { pal.red } else { pal.muted };
            ui.add(egui::Label::new(RichText::new(&self.status_msg).size(10.5).color(color)).truncate());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.hyperlink_to(
                    RichText::new("github.com/ahammedzihadkhan").size(10.5).color(pal.accent),
                    "https://github.com/ahammedzihadkhan",
                );
                ui.label(RichText::new("Made by Ahammed Zihad Khan ·").size(10.5).color(pal.muted));
                ui.separator();
                if self.open_project.is_some() && !self.current_file.is_empty() {
                    let char_idx = self.cursor_range.map(|(a, _)| a).unwrap_or(0);
                    let (ln, col) = line_col_of_char(&self.code_text, char_idx);
                    ui.label(RichText::new(format!("Ln {ln}, Col {col}")).size(10.5).color(pal.muted));
                    ui.separator();
                    let dirty = self.code_text != self.saved_text;
                    let save_lbl = if dirty { "Unsaved" } else { "Saved" };
                    let save_col = if dirty { pal.amber } else { pal.green };
                    ui.label(RichText::new(save_lbl).size(10.5).color(save_col));
                } else {
                    ui.label(RichText::new(&self.compiler_desc).size(10.5).color(pal.muted));
                }
            });
        });
    }

    fn ui_home(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        // View/sort prefs live in egui's persisted memory, so they survive restarts like Explorer's.
        let prefs_id = egui::Id::unique("home_view_prefs");
        let (mut tiles, mut sort_key, mut asc): (bool, u8, bool) =
            ui.data_mut(|d| *d.get_persisted_mut_or(prefs_id, (false, SORT_DATE, false)));
        let (orig_tiles, orig_sort_key, orig_asc) = (tiles, sort_key, asc);
        let mut to_open: Option<String> = None;
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::F)) {
            ui.memory_mut(|m| m.request_focus(egui::Id::unique(("search_box", HOME_SEARCH_HINT))));
        }

        ui.vertical(|ui| {
            // Hero header: big logo + name, primary actions on the right.
            ui.horizontal(|ui| {
                if let Some(tex) = &self.logo_tex {
                    ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(92.0)).corner_radius(CornerRadius::same(20)));
                    ui.add_space(14.0);
                }
                ui.vertical(|ui| {
                    ui.add_space(10.0);
                    ui.label(RichText::new("inkTeX").size(30.0).strong().color(pal.text));
                    let pinned = self.projects.iter().filter(|p| self.pinned.contains(p["name"].as_str().unwrap_or(""))).count();
                    let mut sub = format!("{} LaTeX projects", self.projects.len());
                    if pinned > 0 {
                        sub.push_str(&format!("  ·  {pinned} pinned"));
                    }
                    ui.label(RichText::new(sub).size(12.5).color(pal.muted));
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let new_btn = egui::Button::new(RichText::new("+ New Project").color(Color32::WHITE)).fill(pal.accent).stroke(Stroke::NONE).min_size(Vec2::new(0.0, 34.0));
                    if ui.add(new_btn).clicked() {
                        self.new_proj_name.clear();
                        self.new_proj_template = "blank".into();
                        self.show_new_proj_dlg = true;
                    }
                    if ui.add(egui::Button::new("Templates").min_size(Vec2::new(0.0, 34.0))).clicked() {
                        self.templates_cache = list_templates();
                        self.tpl_err.clear();
                        self.show_templates_dlg = true;
                    }
                    if ui.add(egui::Button::new("Upload ZIP").min_size(Vec2::new(0.0, 34.0))).clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("ZIP Archive", &["zip"]).pick_file() {
                            match fs::read(&path) {
                                Ok(bytes) => {
                                    let fname = path.file_name().unwrap_or_default().to_string_lossy().to_string();
                                    match import_zip(&fname, &bytes) {
                                        Ok(n) => {
                                            log_event(&n, "Upload ZIP", true, &fname);
                                            self.projects = list_projects();
                                            to_open = Some(n);
                                        }
                                        Err(e) => self.set_status(e, true),
                                    }
                                }
                                Err(e) => self.set_status(format!("Failed to read ZIP: {e}"), true),
                            }
                        }
                    }
                });
            });
            ui.add_space(18.0);

            if self.models.is_empty() {
                Frame::new()
                    .fill(pal.glass_card_color())
                    .stroke(Stroke::new(1.0, pal.amber.gamma_multiply(0.6)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(14, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("AI is off").color(pal.amber));
                            ui.label(RichText::new("Connect Gemini, Claude, any OpenAI-compatible provider, or local Ollama/LM Studio.").size(12.5).color(pal.muted));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Add AI...").clicked() {
                                    self.profile_err.clear();
                                    self.show_profile_dlg = true;
                                }
                                if ui.button("Sign in").clicked() {
                                    self.profile_err.clear();
                                    self.show_login = true;
                                }
                            });
                        });
                    });
                ui.add_space(12.0);
            }

            // Toolbar: search grows on the left; sort + view switch on the right, all one height.
            let ctrl_h = 34.0;
            ui.horizontal(|ui| {
                let search_w = (ui.available_width() - 330.0).clamp(220.0, 520.0);
                search_box(ui, pal, &mut self.project_search, HOME_SEARCH_HINT, search_w, ctrl_h);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    Frame::new()
                        .fill(pal.glass_card_color())
                        .stroke(Stroke::new(1.0, pal.line))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 2.0;
                                for (lbl, val) in [("Tiles", true), ("List", false)] { // right-to-left parent: reads "List | Tiles"
                                    let sel = tiles == val;
                                    let b = egui::Button::new(RichText::new(lbl).size(12.5).color(if sel { Color32::WHITE } else { pal.text }))
                                        .fill(if sel { pal.accent } else { Color32::TRANSPARENT })
                                        .stroke(Stroke::NONE)
                                        .corner_radius(CornerRadius::same(6))
                                        .min_size(Vec2::new(58.0, ctrl_h - 8.0));
                                    if ui.add(b).on_hover_text(format!("{lbl} view")).clicked() {
                                        tiles = val;
                                    }
                                }
                            });
                        });
                    ui.add_space(6.0);
                    let arrow = if asc { "▲" } else { "▼" };
                    let sort_btn = egui::Button::new(RichText::new(format!("Sort: {}  {arrow}", sort_label(sort_key))).size(12.5))
                        .corner_radius(CornerRadius::same(8))
                        .min_size(Vec2::new(0.0, ctrl_h));
                    let r = ui.add(sort_btn);
                    egui::Popup::menu(&r).show(|ui| {
                        for k in [SORT_NAME, SORT_DATE, SORT_BUILDS] {
                            if ui.selectable_label(sort_key == k, sort_label(k)).clicked() {
                                sort_key = k;
                                ui.close();
                            }
                        }
                        ui.separator();
                        if ui.selectable_label(asc, "Ascending").clicked() {
                            asc = true;
                            ui.close();
                        }
                        if ui.selectable_label(!asc, "Descending").clicked() {
                            asc = false;
                            ui.close();
                        }
                    });
                });
            });
            ui.add_space(14.0);

            let query = self.project_search.trim().to_lowercase();
            let mut items: Vec<(String, u64, usize)> = self
                .projects
                .iter()
                .map(|p| {
                    (
                        p["name"].as_str().unwrap_or("").to_string(),
                        p["modified"].as_u64().unwrap_or(0),
                        p["history"].as_array().map_or(0, |h| h.len()),
                    )
                })
                .filter(|(n, _, _)| query.is_empty() || n.to_lowercase().contains(&query))
                .collect();
            sort_projects(&mut items, sort_key, asc);
            items.sort_by_key(|(n, _, _)| !self.pinned.contains(n)); // stable: pinned first, chosen order kept

            if items.is_empty() {
                ui.add_space(40.0);
                ui.vertical_centered(|ui| {
                    let msg = if query.is_empty() { "No projects yet." } else { "No projects match your search." };
                    ui.label(RichText::new(msg).size(15.0).color(pal.muted));
                    ui.label(RichText::new("Create a new paper, start a resume, or upload an Overleaf ZIP.").size(12.5).color(pal.muted));
                });
                return;
            }

            if tiles {
                ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    let gap = 14.0;
                    let w = ui.available_width();
                    let n = (((w + gap) / (150.0 + 40.0 * self.icon_scale + gap)).floor() as usize).max(1);
                    let tile_w = (w - gap * (n - 1) as f32) / n as f32;
                    for row in items.chunks(n) {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            for (i, (name, modified, builds)) in row.iter().enumerate() {
                                if i > 0 {
                                    ui.add_space(gap);
                                }
                                if self.project_tile(ui, ctx, pal, Vec2::new(tile_w, 150.0 * self.icon_scale + 70.0), name, *modified, *builds) {
                                    to_open = Some(name.clone());
                                }
                            }
                        });
                        ui.add_space(gap);
                    }
                });
            } else {
                // Column headers: click to sort, click again to flip direction (like Explorer).
                let (hrect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 24.0), Sense::hover());
                for k in [SORT_NAME, SORT_DATE, SORT_BUILDS] {
                    let col = list_col(hrect, k as usize);
                    let r = ui.interact(col, egui::Id::unique(("home_col", k)), Sense::click());
                    let mut txt = sort_label(k).to_string();
                    if sort_key == k {
                        txt.push_str(if asc { "  ▲" } else { "  ▼" });
                    }
                    let color = if r.hovered() || sort_key == k { pal.text } else { pal.muted };
                    let x = if k == SORT_NAME { 24.0 + 16.0 * self.icon_scale } else { 8.0 };
                    ui.painter().text(col.left_center() + Vec2::new(x, 0.0), egui::Align2::LEFT_CENTER, txt, FontId::proportional(12.0), color);
                    if r.clicked() {
                        if sort_key == k {
                            asc = !asc;
                        } else {
                            sort_key = k;
                            asc = k == SORT_NAME;
                        }
                    }
                }
                ui.add_space(6.0);

                // Each project sits in its own glass card.
                ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
                    for (name, modified, builds) in &items {
                        if self.project_row(ui, pal, name, *modified, *builds) {
                            to_open = Some(name.clone());
                        }
                    }
                });
            }
        });

        if (tiles, sort_key, asc) != (orig_tiles, orig_sort_key, orig_asc) {
            ui.data_mut(|d| d.insert_persisted(prefs_id, (tiles, sort_key, asc)));
        }
        if let Some(n) = to_open {
            self.open_project_by_name(ctx, &n);
        }
    }

    /// Shared Open/Delete/Pin handling for a list row or tile; returns true when the project should open.
    fn project_item_actions(&mut self, ui: &mut Ui, pal: ThemePalette, resp: &egui::Response, del: egui::Rect, hovered: bool, name: &str) -> bool {
        let mut open = resp.clicked();
        if hovered && ui.put(del, egui::Button::new(RichText::new("Delete").size(12.0).color(pal.red)).frame(false)).clicked() {
            self.confirm_delete_proj = Some(name.to_string());
            open = false;
        }
        resp.context_menu(|ui| {
            if ui.button("Open").clicked() {
                open = true;
                ui.close();
            }
            let pinned = self.pinned.contains(name);
            if ui.button(if pinned { "Unpin" } else { "Pin to top" }).clicked() {
                if pinned {
                    self.pinned.remove(name);
                } else {
                    self.pinned.insert(name.to_string());
                }
                let list: Vec<String> = self.pinned.iter().cloned().collect();
                ui.data_mut(|d| d.insert_persisted(egui::Id::unique(PINNED_ID), list));
                ui.close();
            }
            if ui.button("Open folder in File Explorer").clicked() {
                if let Ok(dir) = project_dir(name) {
                    let _ = std::process::Command::new("explorer").arg(dir).spawn();
                }
                ui.close();
            }
            ui.separator();
            if ui.button(RichText::new("Delete").color(pal.red)).clicked() {
                self.confirm_delete_proj = Some(name.to_string());
                ui.close();
            }
        });
        open
    }

    /// Glass card behind a list row / tile; hover brightens it and tints the border.
    fn paint_item_card(ui: &Ui, pal: ThemePalette, rect: egui::Rect, id: egui::Id, hovered: bool, radius: f32) {
        let t = ui.ctx().animate_bool_responsive(id, hovered);
        let fill = pal.glass_card_color().lerp_to_gamma(pal.surface_hover, t * 0.6);
        let border = pal.glass_border_color().lerp_to_gamma(pal.accent, t * 0.5);
        ui.painter().rect(rect, radius, fill, Stroke::new(1.0, border), egui::StrokeKind::Inside);
    }

    /// One Explorer-style list row in its own card. Click opens; hover button or right-click deletes.
    fn project_row(&mut self, ui: &mut Ui, pal: ThemePalette, name: &str, modified: u64, builds: usize) -> bool {
        let s = self.icon_scale;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), (20.0 * s + 22.0).max(44.0)), Sense::click());
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Open project {name}")));
        let hovered = ui.rect_contains_pointer(rect) || resp.context_menu_opened(); // not resp.hovered(): the Delete button on top would steal it
        Self::paint_item_card(ui, pal, rect, egui::Id::unique(("proj_row", name)), hovered, 10.0);
        let icon = egui::Rect::from_center_size(egui::pos2(rect.left() + 16.0 + 8.0 * s, rect.center().y), Vec2::new(16.0, 20.0) * s);
        paint_file_icon(ui.painter(), icon, pal.accent, None);
        // Child ui: placing labels/buttons with put must not move the parent layout cursor.
        let ui = &mut ui.new_child(egui::UiBuilder::new().max_rect(rect));

        let name_col = list_col(rect, 0);
        let name_rect = egui::Rect::from_min_max(egui::pos2(rect.left() + 24.0 + 16.0 * s, rect.top()), egui::pos2(name_col.right() - 8.0, rect.bottom()));
        let label = if self.pinned.contains(name) { format!("★  {name}") } else { name.to_string() };
        put_left(ui, name_rect, egui::Label::new(RichText::new(label).size(13.5).color(pal.text)).truncate().selectable(false));
        let date_col = list_col(rect, 1).shrink2(Vec2::new(8.0, 0.0));
        put_left(ui, date_col, egui::Label::new(RichText::new(format_rel_time(modified)).size(12.5).color(pal.muted)).selectable(false));
        let builds_col = list_col(rect, 2).shrink2(Vec2::new(8.0, 0.0));
        put_left(ui, builds_col, egui::Label::new(RichText::new(builds.to_string()).size(12.5).color(pal.muted)).selectable(false));

        let del = egui::Rect::from_min_size(egui::pos2(rect.right() - 74.0, rect.center().y - 12.0), Vec2::new(66.0, 24.0));
        self.project_item_actions(ui, pal, &resp, del, hovered, name)
    }

    /// One tile: first page of the compiled PDF as a thumbnail (document icon until one exists), name, date.
    #[allow(clippy::too_many_arguments)]
    fn project_tile(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette, size: Vec2, name: &str, modified: u64, builds: usize) -> bool {
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Open project {name}")));
        let hovered = ui.rect_contains_pointer(rect) || resp.context_menu_opened(); // not resp.hovered(): the Delete button on top would steal it
        Self::paint_item_card(ui, pal, rect, egui::Id::unique(("proj_tile", name)), hovered, 12.0);

        let thumb_rect = egui::Rect::from_min_size(rect.min + Vec2::splat(8.0), Vec2::new(rect.width() - 16.0, 150.0 * self.icon_scale));
        match self.thumbnail(ctx, name) {
            Some(tex) => {
                // Show the top of the page at full width, like Overleaf / Explorer previews.
                let [iw, ih] = tex.size().map(|v| v as f32);
                let aspect = thumb_rect.width() / thumb_rect.height();
                let uv = if iw / ih < aspect {
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, ((iw / aspect) / ih).min(1.0)))
                } else {
                    let u = ((ih * aspect) / iw).min(1.0);
                    egui::Rect::from_min_max(egui::pos2((1.0 - u) / 2.0, 0.0), egui::pos2((1.0 + u) / 2.0, 1.0))
                };
                egui::Image::new(&tex).uv(uv).corner_radius(CornerRadius::same(8)).paint_at(ui, thumb_rect);
                ui.painter().rect_stroke(thumb_rect, 8.0, Stroke::new(1.0, pal.line), egui::StrokeKind::Inside);
            }
            None => {
                ui.painter().rect_filled(thumb_rect, 8.0, pal.surface.gamma_multiply(0.6));
                let icon = egui::Rect::from_center_size(thumb_rect.center(), Vec2::new(40.0, 50.0) * self.icon_scale);
                paint_file_icon(ui.painter(), icon, pal.accent, Some("TEX"));
            }
        }
        // Child ui: placing labels/buttons with put must not move the parent layout cursor.
        let ui = &mut ui.new_child(egui::UiBuilder::new().max_rect(rect));
        let label = if self.pinned.contains(name) { format!("★  {name}") } else { name.to_string() };
        let name_rect = egui::Rect::from_min_size(egui::pos2(rect.left() + 12.0, thumb_rect.bottom() + 8.0), Vec2::new(rect.width() - 24.0, 22.0));
        put_left(ui, name_rect, egui::Label::new(RichText::new(label).size(13.5).color(pal.text)).truncate().selectable(false));
        let meta = if builds > 0 { format!("{}  ·  {builds} builds", format_rel_time(modified)) } else { format_rel_time(modified) };
        let meta_rect = egui::Rect::from_min_size(egui::pos2(rect.left() + 12.0, thumb_rect.bottom() + 30.0), Vec2::new(rect.width() - 24.0, 18.0));
        put_left(ui, meta_rect, egui::Label::new(RichText::new(meta).size(11.5).color(pal.muted)).truncate().selectable(false));

        let del = egui::Rect::from_min_size(egui::pos2(rect.right() - 70.0, rect.top() + 12.0), Vec2::new(56.0, 22.0));
        self.project_item_actions(ui, pal, &resp, del, hovered, name)
    }

    /// Cached first-page thumbnail of a project's compiled PDF; renders it in the background when missing or stale.
    fn thumbnail(&mut self, ctx: &egui::Context, name: &str) -> Option<TextureHandle> {
        let p = self.projects.iter().find(|p| p["name"].as_str() == Some(name))?;
        let (pdf, stamp) = (p["pdf"].as_str()?.to_string(), p["pdf_modified"].as_u64().unwrap_or(0));
        match self.thumbs.get(name) {
            Some((st, tex)) if *st == stamp => tex.clone(),
            _ if self.thumb_jobs >= 2 => None, // at most 2 renders at once; the rest start as these finish
            _ => {
                self.thumbs.insert(name.to_string(), (stamp, None));
                self.thumb_jobs += 1;
                let (tx, ctx, key) = (self.bg_tx.clone(), ctx.clone(), name.to_string());
                thread::spawn(move || {
                    let image = render_pdf_file(std::path::Path::new(&pdf), 0.6, 1)
                        .ok()
                        .and_then(|mut pages| (!pages.is_empty()).then(|| pages.swap_remove(0).image));
                    let _ = tx.send(BgResult::Thumb { key, stamp, image });
                    ctx.request_repaint();
                });
                None
            }
        }
    }

    fn ui_workspace(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        let win_w = ctx.content_rect().width().max(640.0);
        let max_files_w = (win_w * 0.30).clamp(190.0, 340.0);
        let max_ai_w = (win_w * 0.42).clamp(240.0, 480.0);
        self.files_panel_w = self.files_panel_w.clamp(190.0, max_files_w);
        self.ai_panel_w = self.ai_panel_w.clamp(220.0, max_ai_w);

        // Left Sidebar: File Tree & PDF History (or slim left rail when collapsed)
        let files_t = apple_anim(ctx, "anim_files_drawer", self.show_files_drawer, 0.22);
        if files_t <= 0.05 {
            let resp = egui::Panel::left("files_collapsed_rail")
                .frame(pal.glass_panel_frame(Margin { left: 4, right: 4, top: 10, bottom: 6 }))
                .resizable(false)
                .exact_size(32.0)
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        if sidebar_toggle_button(ui, pal, false)
                            .on_hover_text("Open Files panel")
                            .clicked()
                        {
                            self.show_files_drawer = true;
                        }
                    });
                });
            ui.painter().vline(
                resp.response.rect.right(),
                resp.response.rect.y_range(),
                Stroke::new(1.5, pal.muted.gamma_multiply(0.55)),
            );
        } else {
            let cur_w = (self.files_panel_w * files_t).max(32.0);
            let mut panel = egui::Panel::left("files_panel")
                .frame(pal.glass_panel_frame(Margin { left: 10, right: 8, top: 10, bottom: 6 }));
            panel = if files_t >= 0.99 {
                panel.resizable(true).default_size(self.files_panel_w).size_range(190.0..=max_files_w)
            } else {
                panel.resizable(false).exact_size(cur_w)
            };
            let resp = panel.show(ui, |ui| {
                isolated_panel_body(ui, "files_panel_body", |ui| {
                    if files_t > 0.5 && ui.available_width() >= 100.0 {
                        self.ui_file_tree(ui, ctx, pal);
                    }
                });
            });
            ui.painter().vline(
                resp.response.rect.right(),
                resp.response.rect.y_range(),
                Stroke::new(1.5, pal.muted.gamma_multiply(0.55)),
            );
            if files_t >= 0.99 {
                self.files_panel_w = resp.response.rect.width().clamp(190.0, max_files_w);
            }
        }

        // Right AI Drawer (Apple-style smooth ease-out drawer)
        let ai_t = apple_anim(ctx, "anim_ai_drawer", self.show_ai_drawer, 0.22);
        if ai_t > 0.01 {
            let cur_w = (self.ai_panel_w * ai_t).max(1.0);
            let mut panel = egui::Panel::right("ai_panel")
                .frame(pal.glass_panel_frame(Margin { left: 10, right: 8, top: 10, bottom: 6 }));
            panel = if ai_t >= 0.99 {
                panel.resizable(true).default_size(self.ai_panel_w).size_range(220.0..=max_ai_w)
            } else {
                panel.resizable(false).exact_size(cur_w)
            };
            let resp = panel.show(ui, |ui| {
                isolated_panel_body(ui, "ai_panel_body", |ui| {
                    if ai_t > 0.5 && ui.available_width() >= 140.0 {
                        self.ui_ai_panel(ui, ctx, pal);
                    }
                });
            });
            if ai_t >= 0.99 {
                self.ai_panel_w = resp.response.rect.width().clamp(220.0, max_ai_w);
            }
        }

        // Formatting Toolbar under top bar (Glass)
        if self.view_mode != ViewMode::Pdf {
            egui::Panel::top("fmt_toolbar")
                .frame(pal.glass_panel_frame(Margin::symmetric(10, 5)))
                .show(ui, |ui| self.ui_formatting_bar(ui, ctx, pal));
        }

        // Central area: Code / Split / PDF
        egui::CentralPanel::default()
            .frame(Frame::new().fill(pal.bg).inner_margin(Margin::same(0)))
            .show(ui, |ui| {
                paint_glass_backdrop(ui, pal);
                match self.view_mode {
                    ViewMode::Code => {
                        self.ui_code_pane(ui, pal);
                    }
                    ViewMode::Pdf => {
                        self.ui_pdf_pane(ui, ctx, pal);
                    }
                    ViewMode::Split => {
                        let avail = ui.available_size();
                        let gap = 6.0;
                        let left_w = ((avail.x - gap) * self.split_ratio).max(160.0).min(avail.x - gap - 160.0);
                        let right_w = (avail.x - gap - left_w).max(160.0);
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.allocate_ui_with_layout(Vec2::new(left_w, avail.y), Layout::top_down(Align::Min), |ui| self.ui_code_pane(ui, pal));
                            let (sep_rect, sep_resp) = ui.allocate_exact_size(Vec2::new(gap, avail.y), Sense::click_and_drag());
                            if sep_resp.hovered() || sep_resp.dragged() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                            }
                            if sep_resp.dragged() {
                                self.split_ratio = (self.split_ratio + sep_resp.drag_delta().x / (avail.x - gap).max(1.0)).clamp(0.2, 0.8);
                            }
                            if sep_resp.double_clicked() {
                                self.split_ratio = 0.5;
                            }
                            let line_col = if sep_resp.hovered() || sep_resp.dragged() { pal.accent } else { pal.muted.gamma_multiply(0.6) };
                            ui.painter().vline(sep_rect.center().x, sep_rect.y_range(), Stroke::new(if sep_resp.hovered() || sep_resp.dragged() { 2.5 } else { 1.5 }, line_col));
                            ui.allocate_ui_with_layout(Vec2::new(right_w, avail.y), Layout::top_down(Align::Min), |ui| self.ui_pdf_pane(ui, ctx, pal));
                        });
                    }
                }
            });
    }

    fn close_project(&mut self) {
        self.save_current_file();
        self.open_project = None;
        self.open_project_root = None;
        self.layout_job_cache = None;
        self.projects = list_projects();
    }

    fn upload_project_files(&mut self) {
        if let Some(paths) = rfd::FileDialog::new().pick_files() {
            if let Some(root) = self.open_project_root.clone() {
                for p in paths {
                    if let Ok(bytes) = fs::read(&p) {
                        let fname = p.file_name().unwrap_or_default().to_string_lossy().to_string();
                        match save_asset(&root, &fname, &bytes) {
                            Ok(rel) => self.set_status(format!("Uploaded {rel}"), false),
                            Err(e) => self.set_status(e, true),
                        }
                    }
                }
                self.refresh_project_files();
            }
        }
    }

    fn copy_selected_pdf_text(&mut self, ctx: &egui::Context) {
        if let Some((pidx, a, b)) = self.pdf_sel {
            if let Some(page) = self.pdf_pages.get(pidx) {
                let txt = extract_selected_pdf_text(&page.chars, a, b);
                if !txt.is_empty() {
                    ctx.copy_text(txt);
                    self.set_status("Copied PDF text", false);
                }
            }
        }
    }

    fn ui_file_tree(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            if sidebar_toggle_button(ui, pal, true)
                .on_hover_text("Collapse Files panel")
                .clicked()
            {
                self.show_files_drawer = false;
            }
            ui.label(RichText::new("FILES").strong().size(12.0).color(pal.muted));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("Upload").on_hover_text("Upload image or .tex/.bib file").clicked() {
                    self.upload_project_files();
                }
                if ui.small_button("+ File").clicked() {
                    self.new_file_name.clear();
                    self.show_new_file_dlg = true;
                }
            });
        });
        ui.add_space(6.0);

        // Group files by top-level folder
        let mut root_files: Vec<String> = vec![];
        let mut folders: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for f in &self.files {
            if let Some((dir, _)) = f.split_once('/') {
                folders.entry(dir.to_string()).or_default().push(f.clone());
            } else {
                root_files.push(f.clone());
            }
        }

        let mut row_req: Option<FileRowReq> = None;
        let has_hist = !self.pdf_history.is_empty();
        let total_h = ui.available_height().max(160.0);
        let hist_h = if has_hist {
            self.pdf_history_h.clamp(110.0, (total_h * 0.55).max(110.0))
        } else {
            0.0
        };
        let tree_h = if has_hist {
            (total_h - hist_h - 8.0).max(80.0)
        } else {
            total_h
        };

        let render_tree = |ui: &mut Ui, row_req: &mut Option<FileRowReq>, collapsed_dirs: &mut BTreeSet<String>, this: &TexCraftApp| {
            ScrollArea::vertical().id_salt("file_tree_scroll").auto_shrink([false, false]).show(ui, |ui| {
                for f in &root_files {
                    this.render_file_row(ui, pal, f, f, row_req);
                }

                for (dir, items) in &folders {
                    let collapsed = collapsed_dirs.contains(dir);
                    let resp = ui.horizontal(|ui| {
                        let (rect, chev_resp) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
                        paint_chevron(ui, rect, !collapsed, pal.muted);
                        paint_folder_icon(ui, pal, !collapsed);
                        let lbl_resp = ui.selectable_label(false, RichText::new(dir).strong().size(13.0).color(pal.text));
                        chev_resp.clicked() || lbl_resp.clicked()
                    });
                    let folder_rect = resp.response.rect;
                    if resp.inner {
                        if collapsed {
                            collapsed_dirs.remove(dir);
                        } else {
                            collapsed_dirs.insert(dir.clone());
                        }
                    }
                    if !collapsed {
                        let mut child_rows: Vec<(f32, f32, bool)> = Vec::new();
                        ui.indent(dir, |ui| {
                            for f in items {
                                let short = f.strip_prefix(&format!("{dir}/")).unwrap_or(f);
                                let row_rect = this.render_file_row(ui, pal, f, short, row_req);
                                child_rows.push((row_rect.center().y, row_rect.left(), this.current_file == *f));
                            }
                        });
                        if !child_rows.is_empty() {
                            let guide_x = folder_rect.left() + 8.0;
                            let top_y = folder_rect.bottom();
                            let last_y = child_rows.last().map(|r| r.0).unwrap_or(top_y);
                            let p = ui.painter();
                            let tree_stroke = Stroke::new(1.25, pal.muted.gamma_multiply(0.45));
                            p.line_segment([egui::pos2(guide_x, top_y), egui::pos2(guide_x, last_y)], tree_stroke);
                            for &(cy, child_left, _) in &child_rows {
                                let branch_end = (child_left - 3.0).max(guide_x + 4.0);
                                p.line_segment([egui::pos2(guide_x, cy), egui::pos2(branch_end, cy)], tree_stroke);
                            }
                            if let Some(&(active_y, child_left, _)) = child_rows.iter().find(|r| r.2) {
                                let branch_end = (child_left - 3.0).max(guide_x + 4.0);
                                let active_stroke = Stroke::new(1.6, pal.accent.gamma_multiply(0.8));
                                p.line_segment([egui::pos2(guide_x, top_y), egui::pos2(guide_x, active_y)], active_stroke);
                                p.line_segment([egui::pos2(guide_x, active_y), egui::pos2(branch_end, active_y)], active_stroke);
                            }
                        }
                    }
                }
            });
        };

        let mut collapsed_dirs = std::mem::take(&mut self.collapsed_dirs);
        if has_hist {
            ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), tree_h), Layout::top_down(Align::Min), |ui| {
                render_tree(ui, &mut row_req, &mut collapsed_dirs, self);
            });
        } else {
            render_tree(ui, &mut row_req, &mut collapsed_dirs, self);
        }
        self.collapsed_dirs = collapsed_dirs;

        if has_hist {
            let (sep_rect, sep_resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 8.0), Sense::click_and_drag());
            if sep_resp.hovered() || sep_resp.dragged() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
            }
            if sep_resp.dragged() {
                self.pdf_history_h = (self.pdf_history_h - sep_resp.drag_delta().y).clamp(110.0, (total_h * 0.55).max(110.0));
            }
            let sep_col = if sep_resp.hovered() || sep_resp.dragged() {
                pal.accent
            } else {
                pal.muted.gamma_multiply(0.55)
            };
            ui.painter().hline(sep_rect.x_range(), sep_rect.center().y, Stroke::new(if sep_resp.hovered() || sep_resp.dragged() { 2.0 } else { 1.5 }, sep_col));

            let rem_h = ui.available_height().max(90.0);
            let mut delete_batch: Vec<String> = Vec::new();
            ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), rem_h), Layout::top_down(Align::Min), |ui| {
                let total_bytes: u64 = self.pdf_history.iter().map(|(_, _, sz)| *sz).sum();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("PDF HISTORY").strong().size(11.0).color(pal.muted));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(RichText::new(format_bytes(total_bytes)).size(10.5).color(pal.muted));
                    });
                });

                if !self.selected_pdf_history.is_empty() {
                    let sel_bytes: u64 = self
                        .pdf_history
                        .iter()
                        .filter(|(n, _, _)| self.selected_pdf_history.contains(n))
                        .map(|(_, _, sz)| *sz)
                        .sum();
                    ui.add_space(3.0);
                    ui.horizontal_wrapped(|ui| {
                        let mut all_selected = self.selected_pdf_history.len() == self.pdf_history.len();
                        if ui
                            .checkbox(&mut all_selected, "All")
                            .on_hover_text("Select or deselect all cached PDFs")
                            .changed()
                        {
                            if all_selected {
                                self.selected_pdf_history = self.pdf_history.iter().map(|(n, _, _)| n.clone()).collect();
                            } else {
                                self.selected_pdf_history.clear();
                            }
                        }
                        let del_lbl = format!("Delete ({} · {})", self.selected_pdf_history.len(), format_bytes(sel_bytes));
                        let del_btn = egui::Button::new(RichText::new(del_lbl).size(11.0).color(Color32::WHITE)).fill(pal.red);
                        if ui.add(del_btn).clicked() {
                            delete_batch = self.selected_pdf_history.iter().cloned().collect();
                        }
                        if ui.small_button("Clear").on_hover_text("Clear selection").clicked() {
                            self.selected_pdf_history.clear();
                        }
                    });
                }

                ui.add_space(4.0);
                let hist_items = self.pdf_history.clone();
                let select_mode = !self.selected_pdf_history.is_empty();
                ScrollArea::vertical().id_salt("pdf_history_scroll").auto_shrink([false, false]).show(ui, |ui| {
                    for (idx, (name, ts, size)) in hist_items.iter().enumerate() {
                        let serial = idx + 1;
                        let rel = format!(".history/{name}");
                        let is_active = self.current_pdf_rel.as_deref() == Some(&rel);
                        let is_selected = self.selected_pdf_history.contains(name);
                        ui.horizontal(|ui| {
                            if select_mode {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                let mut checked = is_selected;
                                if ui.checkbox(&mut checked, "").changed() {
                                    if checked {
                                        self.selected_pdf_history.insert(name.clone());
                                    } else {
                                        self.selected_pdf_history.remove(name);
                                    }
                                }
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(RichText::new(format_bytes(*size)).size(10.0).color(pal.muted));
                                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                    let row_w = ui.available_width().max(40.0);
                                    let (rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 20.0), Sense::click());
                                    if resp.hovered() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                    }
                                    if ui.is_rect_visible(rect) {
                                        if is_selected {
                                            ui.painter().rect_filled(rect, CornerRadius::same(4), pal.accent.gamma_multiply(0.18));
                                            ui.painter().rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0, pal.accent.gamma_multiply(0.55)), egui::StrokeKind::Inside);
                                        } else if is_active || resp.hovered() {
                                            let bg = if is_active { pal.surface_hover } else { pal.surface };
                                            ui.painter().rect_filled(rect, CornerRadius::same(4), bg);
                                        }
                                        let short = strip_history_ts(name);
                                        let lbl = format!("#{serial} {short} ({})", format_rel_time(*ts));
                                        let tcol = if is_selected { pal.accent } else if is_active { pal.text } else { pal.muted };
                                        let inner = rect.shrink2(Vec2::new(5.0, 2.0));
                                        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(inner));
                                        put_left(&mut child, inner, egui::Label::new(RichText::new(lbl).size(11.5).color(tcol)).truncate().selectable(false));
                                    }
                                    let hover = if select_mode {
                                        format!("#{serial} {name} · click to toggle selection · right-click for actions")
                                    } else {
                                        format!("#{serial} {name} · right-click to select, rename, or delete")
                                    };
                                    let resp = resp.on_hover_text(hover);
                                    if resp.clicked() {
                                        if select_mode {
                                            if is_selected {
                                                self.selected_pdf_history.remove(name);
                                            } else {
                                                self.selected_pdf_history.insert(name.clone());
                                            }
                                        } else {
                                            self.load_pdf(ctx, &rel);
                                        }
                                    }
                                    resp.context_menu(|ui| {
                                        if select_mode && ui.button("Open PDF").clicked() {
                                            self.load_pdf(ctx, &rel);
                                            ui.close();
                                        }
                                        let sel_lbl = if is_selected { "Deselect" } else { "Select" };
                                        if ui.button(sel_lbl).clicked() {
                                            if is_selected {
                                                self.selected_pdf_history.remove(name);
                                            } else {
                                                self.selected_pdf_history.insert(name.clone());
                                            }
                                            ctx.request_repaint();
                                            ui.close();
                                        }
                                        if ui.button("Select All").clicked() {
                                            self.selected_pdf_history = hist_items.iter().map(|(n, _, _)| n.clone()).collect();
                                            ctx.request_repaint();
                                            ui.close();
                                        }
                                        if ui.button("Rename...").clicked() {
                                            let short = strip_history_ts(name);
                                            let stem = short
                                                .strip_suffix(".pdf")
                                                .or_else(|| short.strip_suffix(".PDF"))
                                                .unwrap_or(short);
                                            self.rename_history_target = Some(name.clone());
                                            self.rename_history_input = stem.to_string();
                                            ui.close();
                                        }
                                        ui.separator();
                                        if ui.button(RichText::new("Delete").color(pal.red)).clicked() {
                                            delete_batch.push(name.clone());
                                            ui.close();
                                        }
                                        if !self.selected_pdf_history.is_empty() {
                                            let sel_bytes: u64 = hist_items
                                                .iter()
                                                .filter(|(n, _, _)| self.selected_pdf_history.contains(n))
                                                .map(|(_, _, sz)| *sz)
                                                .sum();
                                            let batch_lbl = format!("Delete Selected ({} · {})", self.selected_pdf_history.len(), format_bytes(sel_bytes));
                                            if ui.button(RichText::new(batch_lbl).color(pal.red)).clicked() {
                                                delete_batch = self.selected_pdf_history.iter().cloned().collect();
                                                ui.close();
                                            }
                                            if ui.button("Clear Selection").clicked() {
                                                self.selected_pdf_history.clear();
                                                ui.close();
                                            }
                                        }
                                    });
                                });
                            });
                        });
                    }
                });
            });

            if !delete_batch.is_empty() {
                if let Some(root) = self.open_project_root.clone() {
                    match delete_history_files(&root, &delete_batch) {
                        Ok((cnt, freed)) => {
                            if let Some(cur) = &self.current_pdf_rel {
                                if delete_batch.iter().any(|n| cur == &format!(".history/{n}")) {
                                    self.current_pdf_rel = None;
                                    self.pdf_pages.clear();
                                    self.pdf_sel = None;
                                }
                            }
                            for n in &delete_batch {
                                self.selected_pdf_history.remove(n);
                            }
                            self.refresh_project_files();
                            self.set_status(format!("Freed {} ({cnt} cached PDF(s) deleted)", format_bytes(freed)), false);
                        }
                        Err(e) => self.set_status(e, true),
                    }
                }
            }
        }

        match row_req {
            Some(FileRowReq::Open(f)) => self.open_file(ctx, &f),
            Some(FileRowReq::Rename(f)) => {
                self.rename_file_target = Some(f.clone());
                self.rename_file_input = f;
            }
            Some(FileRowReq::Delete(f)) => self.confirm_delete_file = Some(f),
            None => {}
        }
    }

    fn render_file_row(&self, ui: &mut Ui, pal: ThemePalette, full_rel: &str, label: &str, req: &mut Option<FileRowReq>) -> egui::Rect {
        let selected = self.current_file == full_rel;
        ui.horizontal(|ui| {
            paint_file_type_icon(ui, pal, full_rel);
            let resp = ui.selectable_label(selected, RichText::new(label).size(13.0));
            if resp.clicked() {
                *req = Some(FileRowReq::Open(full_rel.to_string()));
            }
            resp.context_menu(|ui| {
                if ui.button("Rename").clicked() {
                    *req = Some(FileRowReq::Rename(full_rel.to_string()));
                    ui.close();
                }
                if ui.button(RichText::new("Delete").color(pal.red)).clicked() {
                    *req = Some(FileRowReq::Delete(full_rel.to_string()));
                    ui.close();
                }
            });
        })
        .response
        .rect
    }

    /// Wrap the selection (or insert at the cursor) like a Word formatting button: one undo step, cursor lands inside.
    fn wrap(&mut self, before: &str, after: &str) {
        self.push_undo();
        let c = wrap_selection(&mut self.code_text, self.cursor_range, before, after);
        self.after_edit(c);
    }

    /// Same as `wrap`, first adding `\usepackage{pkg}` to the preamble if missing.
    fn wrap_pkg(&mut self, pkg: &str, before: &str, after: &str) {
        self.push_undo();
        let at = self.code_text.find("\\begin{document}").map(|b| self.code_text[..b].chars().count());
        let old = self.code_text.chars().count();
        ensure_package(&mut self.code_text, pkg);
        let delta = self.code_text.chars().count() - old;
        // The \usepackage line lands before the cursor, so shift the selection past it.
        if let (Some(at), Some((a, b)), true) = (at, self.cursor_range, delta > 0) {
            let sh = |x: usize| if x >= at { x + delta } else { x };
            self.cursor_range = Some((sh(a), sh(b)));
        }
        let c = wrap_selection(&mut self.code_text, self.cursor_range, before, after);
        self.after_edit(c);
    }

    fn insert_snippet(&mut self, snippet: &str) {
        self.push_undo();
        let c = insert_at_cursor(&mut self.code_text, self.cursor_range, snippet);
        self.after_edit(c);
    }

    fn insert_snippet_pkgs(&mut self, pkgs: &[&str], snippet: &str) {
        self.push_undo();
        for pkg in pkgs {
            let at = self.code_text.find("\\begin{document}").map(|b| self.code_text[..b].chars().count());
            let old = self.code_text.chars().count();
            ensure_package(&mut self.code_text, pkg);
            let delta = self.code_text.chars().count() - old;
            if let (Some(at), Some((a, b)), true) = (at, self.cursor_range, delta > 0) {
                let sh = |x: usize| if x >= at { x + delta } else { x };
                self.cursor_range = Some((sh(a), sh(b)));
            }
        }
        let c = insert_at_cursor(&mut self.code_text, self.cursor_range, snippet);
        self.after_edit(c);
    }

    fn insert_math_snippet(&mut self, pkgs: &[&str], latex: &str, display_block: bool, standalone_env: bool, auto_math: bool) {
        if standalone_env || !auto_math {
            self.insert_snippet_pkgs(pkgs, latex);
            return;
        }
        let cursor = self
            .cursor_range
            .map(|(a, b)| a.min(b))
            .unwrap_or_else(|| self.code_text.chars().count());
        if is_in_math_mode(&self.code_text, cursor) {
            self.insert_snippet_pkgs(pkgs, latex);
        } else if display_block {
            self.insert_snippet_pkgs(pkgs, &format!("\n\\[\n{latex}\n\\]\n"));
        } else {
            self.insert_snippet_pkgs(pkgs, &format!("${latex}$"));
        }
    }

    fn ui_math_structures_menu(&mut self, ui: &mut Ui, pal: ThemePalette) {
        ui.set_min_width(250.0);
        ScrollArea::vertical().id_salt("menu_math_structs").max_height(360.0).show(ui, |ui| {
            for (gi, grp) in MATH_STRUCTURE_GROUPS.iter().enumerate() {
                if gi > 0 {
                    ui.separator();
                }
                ui.label(RichText::new(*grp).size(10.5).strong().color(pal.muted));
                for t in MATH_STRUCTURES.iter().filter(|t| t.group == *grp) {
                    if ui.button(t.label).on_hover_text(t.latex).clicked() {
                        self.insert_math_snippet(t.pkgs, t.latex, t.display_block, t.standalone_env, true);
                        ui.close();
                    }
                }
            }
        });
    }

    fn ui_math_formulas_menu(&mut self, ui: &mut Ui, pal: ThemePalette) {
        ui.set_min_width(270.0);
        ScrollArea::vertical().id_salt("menu_math_formulas").max_height(360.0).show(ui, |ui| {
            ui.label(RichText::new("PRE-BUILT EQUATIONS & FORMULAS").size(10.5).strong().color(pal.muted));
            for t in MATH_FORMULAS {
                let tip = format!("{}\n{}", t.preview, t.latex);
                if ui.button(t.label).on_hover_text(tip).clicked() {
                    self.insert_math_snippet(t.pkgs, t.latex, t.display_block, t.standalone_env, true);
                    ui.close();
                }
            }
        });
    }

    fn after_edit(&mut self, cursor: usize) {
        self.cursor_range = Some((cursor, cursor));
        self.pending_cursor = Some(cursor);
        self.last_edit_time = Some(Instant::now());
        self.last_typing = None;
    }

    /// Selected text as (start, end, text) in char indices, if anything is selected.
    fn selection(&self) -> Option<(usize, usize, String)> {
        let (a, b) = self.cursor_range?;
        let (s, e) = (a.min(b), a.max(b));
        (s < e).then(|| (s, e, self.code_text.chars().skip(s).take(e - s).collect()))
    }

    /// Word-style ribbon: tabs (Home / Insert / References) over captioned groups of commands.
    fn ui_formatting_bar(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        let _ = ctx;
        // Tab strip + always-visible actions
        ui.horizontal(|ui| {
            for (i, tab) in ["Home", "Insert", "References"].into_iter().enumerate() {
                let sel = self.ribbon_tab == i as u8;
                let r = pop_bar_button(ui, pal, tab, 13.0, false, if sel { pal.accent } else { pal.muted });
                if sel {
                    ui.painter().hline(r.rect.x_range(), r.rect.bottom() + 1.0, Stroke::new(2.0, pal.accent));
                }
                if r.clicked() {
                    self.ribbon_tab = i as u8;
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if pop_bar_button(ui, pal, "Help me write", 12.5, true, pal.accent).on_hover_text("Ctrl+K").clicked() {
                    self.show_hw_dlg = true;
                    self.hw_result = None;
                }
                ui.checkbox(&mut self.auto_save, "Auto-save");
            });
        });
        ui.add_space(2.0);

        let avail_w = ui.available_width();
        match self.ribbon_tab {
            0 => {
                let single_row = avail_w >= 760.0;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ribbon_group(ui, pal, "Undo", |ui| {
                        if ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo")).on_hover_text("Undo (Ctrl+Z)").clicked() {
                            self.undo();
                        }
                        if ui.add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo")).on_hover_text("Redo (Ctrl+Y)").clicked() {
                            self.redo();
                        }
                    });
                    ribbon_group(ui, pal, "Styles", |ui| {
                        ui.menu_button("Style  ▼", |ui| {
                            for (lbl, before, after) in [
                                ("Title", "\\title{", "}"),
                                ("Heading 1   (Ctrl+1)", "\\section{", "}"),
                                ("Heading 2   (Ctrl+2)", "\\subsection{", "}"),
                                ("Heading 3   (Ctrl+3)", "\\subsubsection{", "}"),
                                ("Paragraph heading", "\\paragraph{", "}"),
                                ("Quote", "\n\\begin{quote}\n", "\n\\end{quote}\n"),
                                ("Abstract", "\n\\begin{abstract}\n", "\n\\end{abstract}\n"),
                            ] {
                                if ui.button(lbl).clicked() {
                                    self.wrap(before, after);
                                    ui.close();
                                }
                            }
                        });
                    });
                    ribbon_group(ui, pal, "Font", |ui| {
                        for (txt, tip, before) in [
                            (RichText::new("B").strong(), "Bold (Ctrl+B)", "\\textbf{"),
                            (RichText::new("I").italics(), "Italic (Ctrl+I)", "\\textit{"),
                            (RichText::new("U").underline(), "Underline (Ctrl+U)", "\\underline{"),
                            (RichText::new("x₂"), "Subscript (Ctrl+=)", "\\textsubscript{"),
                            (RichText::new("x²"), "Superscript (Ctrl+Shift+=)", "\\textsuperscript{"),
                            (RichText::new("Code").monospace(), "Monospace", "\\texttt{"),
                            (RichText::new("Aa"), "Small caps (Ctrl+Shift+K)", "\\textsc{"),
                        ] {
                            if ui.add(egui::Button::new(txt.color(pal.text)).min_size(Vec2::new(28.0, 0.0))).on_hover_text(tip).clicked() {
                                self.wrap(before, "}");
                            }
                        }
                        ui.menu_button("Size  ▼", |ui| {
                            for (lbl, cmd) in [("Tiny", "tiny"), ("Small", "small"), ("Normal", "normalsize"), ("Large", "large"), ("Larger", "Large"), ("Huge", "huge")] {
                                if ui.button(lbl).clicked() {
                                    self.wrap(&format!("{{\\{cmd} "), "}");
                                    ui.close();
                                }
                            }
                        });
                        ui.menu_button("Color  ▼", |ui| {
                            for (lbl, c, col) in [
                                ("Red", "red", Color32::from_rgb(220, 38, 38)),
                                ("Blue", "blue", Color32::from_rgb(37, 99, 235)),
                                ("Green", "teal", Color32::from_rgb(13, 148, 136)),
                                ("Orange", "orange", Color32::from_rgb(234, 88, 12)),
                                ("Gray", "gray", Color32::from_rgb(120, 120, 120)),
                            ] {
                                if ui.button(RichText::new(format!("●  {lbl}")).color(col)).clicked() {
                                    self.wrap_pkg("xcolor", &format!("\\textcolor{{{c}}}{{"), "}");
                                    ui.close();
                                }
                            }
                        });
                    });
                    if single_row {
                        self.ui_paragraph_group(ui, pal);
                    }
                });
                if !single_row {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        self.ui_paragraph_group(ui, pal);
                    });
                }
            }
            _ => {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    match self.ribbon_tab {
                1 => {
                    ribbon_group(ui, pal, "Illustrations", |ui| {
                        if ui.button("Image").clicked() {
                            self.img_dlg_file = self
                                .files
                                .iter()
                                .find(|f| {
                                    let l = f.to_lowercase();
                                    l.ends_with(".png") || l.ends_with(".jpg") || l.ends_with(".jpeg")
                                })
                                .cloned()
                                .unwrap_or_default();
                            self.show_image_dlg = true;
                        }
                        if ui.button("Table").clicked() {
                            self.show_table_dlg = true;
                        }
                        if ui.button("NN Diagram").clicked() {
                            self.show_nn_dlg = true;
                        }
                    });
                    ribbon_group(ui, pal, "Math", |ui| {
                        if ui.button("$x$").on_hover_text("Inline math (Ctrl+M)").clicked() {
                            self.wrap("$", "$");
                        }
                        if ui.button("Equation").on_hover_text("Equation block (Ctrl+Shift+M)").clicked() {
                            self.wrap_pkg("amsmath", "\n\\begin{equation}\n", "\n\\end{equation}\n");
                        }
                        if ui.button("Aligned").on_hover_text("Multi-line aligned equations").clicked() {
                            self.wrap_pkg("amsmath", "\n\\begin{align}\n", "\n\\end{align}\n");
                        }
                        ui.menu_button("Structure  ▼", |ui| {
                            self.ui_math_structures_menu(ui, pal);
                        })
                        .response
                        .on_hover_text("Insert fraction, root, integral, matrix, cases...");
                        ui.menu_button("Formula  ▼", |ui| {
                            self.ui_math_formulas_menu(ui, pal);
                        })
                        .response
                        .on_hover_text("Insert pre-built math equations & formulas");
                        if ui.button("Symbols").on_hover_text("Open Symbols, Structures & Formulas picker").clicked() {
                            self.show_symbols_dlg = true;
                        }
                    });
                    ribbon_group(ui, pal, "Text", |ui| {
                        if ui.button("Footnote").clicked() {
                            self.wrap("\\footnote{", "}");
                        }
                        if ui.button("Link").on_hover_text("Hyperlink (adds hyperref)").clicked() {
                            self.wrap_pkg("hyperref", "\\href{https://}{", "}");
                        }
                        if ui.button("Code block").clicked() {
                            self.wrap("\n\\begin{verbatim}\n", "\n\\end{verbatim}\n");
                        }
                        if ui.button("Page break").clicked() {
                            self.insert_snippet("\n\\newpage\n");
                        }
                        if ui.button("Line break").clicked() {
                            self.insert_snippet("\\\\\n");
                        }
                    });
                }
                _ => {
                    ribbon_group(ui, pal, "Captions & links", |ui| {
                        if ui.button("Label").on_hover_text("\\label{...} to refer to later").clicked() {
                            self.wrap("\\label{", "}");
                        }
                        if ui.button("Cross-reference").on_hover_text("\\ref{...}").clicked() {
                            self.wrap("\\ref{", "}");
                        }
                        if ui.button("Cite").on_hover_text("\\cite{...}").clicked() {
                            self.wrap("\\cite{", "}");
                        }
                    });
                    ribbon_group(ui, pal, "Document", |ui| {
                        for (lbl, snip) in [
                            ("Table of contents", "\\tableofcontents\n"),
                            ("List of figures", "\\listoffigures\n"),
                            ("List of tables", "\\listoftables\n"),
                            ("Bibliography", "\n\\bibliographystyle{plain}\n\\bibliography{references}\n"),
                            ("Appendix", "\n\\appendix\n"),
                        ] {
                            if ui.button(lbl).clicked() {
                                self.insert_snippet(snip);
                            }
                        }
                    });
                }
                    }
                });
            }
        }
    }

    fn ui_paragraph_group(&mut self, ui: &mut Ui, pal: ThemePalette) {
        ribbon_group(ui, pal, "Paragraph", |ui| {
            ui.menu_button("List  ▼", |ui| {
                if ui.button("•  Bulleted list (itemize)").clicked() {
                    self.insert_snippet("\\begin{itemize}\n  \\item \n\\end{itemize}\n");
                    ui.close();
                }
                if ui.button("1.  Numbered list (enumerate)").clicked() {
                    self.insert_snippet("\\begin{enumerate}\n  \\item \n\\end{enumerate}\n");
                    ui.close();
                }
                if ui.button("a)  Lettered list (a, b, c)").clicked() {
                    self.insert_snippet_pkgs(&["enumitem"], "\\begin{enumerate}[label=(\\alph*)]\n  \\item \n\\end{enumerate}\n");
                    ui.close();
                }
                if ui.button("i.  Roman numerals (i, ii, iii)").clicked() {
                    self.insert_snippet_pkgs(&["enumitem"], "\\begin{enumerate}[label=(\\roman*)]\n  \\item \n\\end{enumerate}\n");
                    ui.close();
                }
                if ui.button("—  Dash bullets").clicked() {
                    self.insert_snippet_pkgs(&["enumitem"], "\\begin{itemize}[label=--]\n  \\item \n\\end{itemize}\n");
                    ui.close();
                }
                if ui.button("→  Arrow bullets").clicked() {
                    self.insert_snippet_pkgs(&["enumitem"], "\\begin{itemize}[label=$\\rightarrow$]\n  \\item \n\\end{itemize}\n");
                    ui.close();
                }
                if ui.button("Checklist (checkboxes)").clicked() {
                    self.insert_snippet_pkgs(&["enumitem", "amssymb"], "\\begin{itemize}[label=$\\square$]\n  \\item \n\\end{itemize}\n");
                    ui.close();
                }
                if ui.button("Description list (Term)").clicked() {
                    self.insert_snippet("\\begin{description}\n  \\item[Term] Description\n\\end{description}\n");
                    ui.close();
                }
                ui.separator();
                if ui.button("+  Add \\item").clicked() {
                    self.insert_snippet("\n  \\item ");
                    ui.close();
                }
            });

            ui.menu_button("Align  ▼", |ui| {
                for (lbl, env) in [
                    ("Align Left   (Ctrl+L)", "flushleft"),
                    ("Center   (Ctrl+E)", "center"),
                    ("Align Right   (Ctrl+R)", "flushright"),
                ] {
                    if ui.button(lbl).clicked() {
                        self.wrap(&format!("\n\\begin{{{env}}}\n"), &format!("\n\\end{{{env}}}\n"));
                        ui.close();
                    }
                }
                if ui.button("Justify").clicked() {
                    self.wrap_pkg("ragged2e", "\n\\begin{justify}\n", "\n\\end{justify}\n");
                    ui.close();
                }
                ui.separator();
                if ui.button("Block Quote").clicked() {
                    self.wrap("\n\\begin{quote}\n", "\n\\end{quote}\n");
                    ui.close();
                }
                if ui.button("Indent").clicked() {
                    self.push_undo();
                    indent_selection(&mut self.code_text, self.cursor_range, true);
                    self.last_edit_time = Some(Instant::now());
                    ui.close();
                }
                if ui.button("Outdent").clicked() {
                    self.push_undo();
                    indent_selection(&mut self.code_text, self.cursor_range, false);
                    self.last_edit_time = Some(Instant::now());
                    ui.close();
                }
            });

            if ui.button("% Comment").on_hover_text("Toggle comment (Ctrl+/)").clicked() {
                self.push_undo();
                toggle_comment(&mut self.code_text, self.cursor_range);
                self.last_edit_time = Some(Instant::now());
            }
        });
    }

    /// Right-click menu inside the editor: Undo/Redo, Cut/Copy and the common formatting commands.
    fn editor_context_menu(&mut self, ui: &mut Ui) {
        if ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo").shortcut_text("Ctrl+Z")).clicked() {
            self.undo();
            ui.close();
        }
        if ui.add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo").shortcut_text("Ctrl+Y")).clicked() {
            self.redo();
            ui.close();
        }
        ui.separator();
        let sel = self.selection();
        if ui.add_enabled(sel.is_some(), egui::Button::new("Cut").shortcut_text("Ctrl+X")).clicked() {
            if let Some((s, e, t)) = sel.clone() {
                ui.ctx().copy_text(t);
                self.push_undo();
                let c = insert_at_cursor(&mut self.code_text, Some((s, e)), "");
                self.after_edit(c);
            }
            ui.close();
        }
        if ui.add_enabled(sel.is_some(), egui::Button::new("Copy").shortcut_text("Ctrl+C")).clicked() {
            if let Some((_, _, t)) = sel {
                ui.ctx().copy_text(t);
            }
            ui.close();
        }
        ui.separator();
        for (lbl, keys, before, after) in [
            ("Bold", "Ctrl+B", "\\textbf{", "}"),
            ("Italic", "Ctrl+I", "\\textit{", "}"),
            ("Underline", "Ctrl+U", "\\underline{", "}"),
            ("Inline math", "Ctrl+M", "$", "$"),
        ] {
            if ui.add(egui::Button::new(lbl).shortcut_text(keys)).clicked() {
                self.wrap(before, after);
                ui.close();
            }
        }
        if ui.add(egui::Button::new("Comment").shortcut_text("Ctrl+/")).clicked() {
            self.push_undo();
            toggle_comment(&mut self.code_text, self.cursor_range);
            self.last_edit_time = Some(Instant::now());
            ui.close();
        }
        if !self.pdf_pages.is_empty() {
            ui.separator();
            if ui.button("Jump to PDF").clicked() {
                let char_idx = self.cursor_range.map(|(a, _)| a).unwrap_or(0);
                let (ln, _) = line_col_of_char(&self.code_text, char_idx);
                let ctx = ui.ctx().clone();
                self.jump_code_to_pdf(&ctx, ln);
                ui.close();
            }
        }
    }

    fn ui_code_pane(&mut self, ui: &mut Ui, pal: ThemePalette) {
        Frame::new().fill(pal.bg).inner_margin(Margin { left: 8, right: 0, top: 8, bottom: 0 }).show(ui, |ui| {
            // Editor tab bar
            ui.horizontal(|ui| {
                let title = if self.current_file.is_empty() { "No file open" } else { &self.current_file };
                ui.label(RichText::new(title).strong().size(13.0).color(pal.text));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add_space(8.0);
                    if ui.small_button("Save").clicked() {
                        self.save_current_file();
                        self.set_status("Saved", false);
                    }
                });
            });
            ui.separator();

            // AI diff proposal banner if active
            if let Some(preview) = self.ai_diff_proposal.clone() {
                self.ui_diff_overlay(ui, pal, &preview);
                return;
            }

            if self.current_file.is_empty() {
                ui.centered_and_justified(|ui| {
                    ui.label(RichText::new("Select a .tex or .bib file from the sidebar.").color(pal.muted));
                });
                return;
            }

            let text_hash = fnv1a_bytes(self.code_text.as_bytes());
            let mut err_sig = fnv1a_bytes(self.current_file.as_bytes());
            for e in &self.compile_errors {
                if e.file.is_empty() || self.current_file.ends_with(&e.file) {
                    err_sig ^= (e.line as u64).wrapping_mul(0x9e3779b97f4a7c15);
                    err_sig = err_sig.rotate_left(7);
                }
            }
            if text_hash != self.gutter_cache_hash || err_sig != self.gutter_cache_err_sig || self.gutter_cache_lines == 0 {
                let line_count = self.code_text.lines().count().max(1);
                let mut err_lines_vec: Vec<usize> = self
                    .compile_errors
                    .iter()
                    .filter(|e| e.file.is_empty() || self.current_file.ends_with(&e.file))
                    .map(|e| e.line)
                    .collect();
                err_lines_vec.sort_unstable();
                err_lines_vec.dedup();
                self.gutter_cache_text.clear();
                self.gutter_cache_text.reserve(line_count * 5);
                for ln in 1..=line_count {
                    if err_lines_vec.binary_search(&ln).is_ok() {
                        let _ = writeln!(self.gutter_cache_text, "!{ln:>3}");
                    } else {
                        let _ = writeln!(self.gutter_cache_text, "{ln:>4}");
                    }
                }
                self.gutter_cache_lines = line_count;
                self.gutter_cache_hash = text_hash;
                self.gutter_cache_err_sig = err_sig;
            }

            let code_sa = ScrollArea::vertical().id_salt("code_scroll").auto_shrink([false, false]);
            let mut jump_to_pdf_ln: Option<usize> = None;
            code_sa.show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    // Line number gutter
                    ui.add(
                        egui::Label::new(
                            RichText::new(&self.gutter_cache_text)
                                .font(FontId::monospace(13.5))
                                .color(pal.muted),
                        )
                        .selectable(false),
                    );
                    ui.separator();

                    let theme = self.theme;
                    let active_pal = theme.palette();
                    let layout_job_cache = &mut self.layout_job_cache;
                    let mut layouter = |ui: &Ui, buf: &dyn egui::TextBuffer, wrap_width: f32| {
                        let s = buf.as_str();
                        let key = LayoutJobCacheKey {
                            hash: fnv1a_bytes(s.as_bytes()),
                            len: s.len(),
                            wrap_bits: wrap_width.to_bits(),
                            theme,
                        };
                        let job = match layout_job_cache.as_ref() {
                            Some((cached_key, cached_job)) if *cached_key == key => cached_job.clone(),
                            _ => {
                                let mut j = highlight_latex(s, active_pal, 13.5);
                                j.wrap.max_width = wrap_width;
                                *layout_job_cache = Some((key, j.clone()));
                                j
                            }
                        };
                        // Always resolve through egui's internal GalleyCache so glyph atlas
                        // resizes/repacks or font changes never leave stale UV coordinates.
                        ui.fonts_mut(|f| f.layout_job(job))
                    };

                    let may_edit = ui.input(|i| {
                        i.events.iter().any(|e| matches!(e, egui::Event::Text(_) | egui::Event::Paste(_) | egui::Event::Cut | egui::Event::Key { pressed: true, .. }))
                    });
                    let prev_text = may_edit.then(|| self.code_text.clone());
                    let avail_w = ui.available_width().max(200.0);
                    let output = TextEdit::multiline(&mut self.code_text)
                        .id_source("latex_code_editor")
                        .font(FontId::monospace(13.5))
                        .desired_width(avail_w)
                        .desired_rows(40)
                        .lock_focus(true)
                        .frame(Frame::NONE)
                        .layouter(&mut layouter)
                        .show(ui);

                    let line_rect_of = |ln: usize| -> egui::Rect {
                        let start_cidx = char_of_line(&self.code_text, ln);
                        let next_ln = char_of_line(&self.code_text, ln + 1);
                        let end_cidx = if next_ln > start_cidx { next_ln - 1 } else { start_cidx };
                        let start_r = output.galley.pos_from_cursor(egui::text::CCursor::new(start_cidx));
                        let end_r = output.galley.pos_from_cursor(egui::text::CCursor::new(end_cidx));
                        let top_y = output.galley_pos.y + start_r.top();
                        let bot_y = (output.galley_pos.y + end_r.bottom()).max(top_y + 18.0);
                        egui::Rect::from_min_max(
                            egui::pos2(output.response.rect.left() - 4.0, top_y - 1.0),
                            egui::pos2(output.response.rect.left() + avail_w, bot_y + 1.0),
                        )
                    };

                    if let Some(scroll_ln) = self.code_scroll_to_line.take() {
                        let scroll_rect = line_rect_of(scroll_ln);
                        ui.scroll_to_rect(scroll_rect.expand2(Vec2::new(0.0, 90.0)), Some(Align::Center));
                    }

                    if let Some((fln, t0)) = self.code_flash_line {
                        let elapsed = t0.elapsed().as_secs_f32();
                        if elapsed < 1.5 {
                            let burst = if elapsed < 0.22 {
                                1.0 - (elapsed / 0.22) * 0.28
                            } else {
                                (1.0 - ((elapsed - 0.22) / 1.28)).clamp(0.0, 1.0).powi(2) * 0.72
                            };
                            let hi_rect = line_rect_of(fln);
                            let flash_col = if pal.is_dark {
                                Color32::from_rgb(255, 204, 48)
                            } else {
                                Color32::from_rgb(245, 175, 0)
                            };
                            let fill_alpha = if pal.is_dark { 0.48 } else { 0.52 } * burst;
                            let p = ui.painter();
                            p.rect(
                                hi_rect,
                                CornerRadius::same(4),
                                flash_col.gamma_multiply(fill_alpha),
                                Stroke::new(1.5, flash_col.gamma_multiply(0.95 * burst)),
                                egui::StrokeKind::Inside,
                            );
                            let beacon = egui::Rect::from_min_max(
                                hi_rect.left_top(),
                                egui::pos2(hi_rect.left() + 3.5, hi_rect.bottom()),
                            );
                            p.rect_filled(beacon, CornerRadius::same(2), flash_col.gamma_multiply(burst));
                            ui.ctx().request_repaint();
                        } else {
                            self.code_flash_line = None;
                        }
                    }

                    if let Some(range) = output.cursor_range {
                        let a: usize = range.primary.index.into();
                        let b: usize = range.secondary.index.into();
                        self.cursor_range = Some((a, b));
                    }

                    if output.response.double_clicked() && !self.pdf_pages.is_empty() {
                        let char_idx = self.cursor_range.map(|(a, _)| a).unwrap_or(0);
                        let (ln, _) = line_col_of_char(&self.code_text, char_idx);
                        jump_to_pdf_ln = Some(ln);
                    }

                    let target = self.jump_to_line.take().map(|ln| char_of_line(&self.code_text, ln)).or(self.pending_cursor.take());
                    if let Some(char_idx) = target {
                        let mut state = output.state.clone();
                        let ccursor = egui::text::CCursor::new(char_idx);
                        state.cursor.set_char_range(Some(egui::text::CCursorRange::one(ccursor)));
                        state.store(ui.ctx(), output.response.id);
                        output.response.request_focus();
                    }

                    if output.response.changed() {
                        // Group a typing burst into one undo step, like Word: snapshot when a burst starts
                        // (after a 1s pause, or every 5s of continuous typing).
                        let prev_snapshot = prev_text.unwrap_or_else(|| self.saved_text.clone());
                        let now = Instant::now();
                        let new_burst = self.last_typing.is_none_or(|(start, last)| last.elapsed().as_secs_f32() > 1.0 || start.elapsed().as_secs_f32() > 5.0);
                        if new_burst {
                            if self.undo_stack.last().map(|s| s.as_str()) != Some(prev_snapshot.as_str()) {
                                self.undo_stack.push(prev_snapshot);
                                if self.undo_stack.len() > 100 {
                                    self.undo_stack.remove(0);
                                }
                                self.redo_stack.clear();
                            }
                            self.last_typing = Some((now, now));
                        } else if let Some((_, last)) = &mut self.last_typing {
                            *last = now;
                        }
                        self.last_edit_time = Some(now);
                        self.autofix_attempts = 0;
                    }
                    output.response.context_menu(|ui| self.editor_context_menu(ui));
                });
            });
            if let Some(ln) = jump_to_pdf_ln {
                let ctx = ui.ctx().clone();
                self.jump_code_to_pdf(&ctx, ln);
            }
        });
    }

    fn ui_diff_overlay(&mut self, ui: &mut Ui, pal: ThemePalette, preview: &DiffPreview) {
        let (added, removed, diff_lines) = (preview.added, preview.removed, &preview.diff_lines);
        let ctx = ui.ctx().clone();
        ui.horizontal(|ui| {
            let hdr = if preview.read_only {
                format!("Applied Diff: {}", preview.file)
            } else {
                format!("Proposed Changes: {}", preview.file)
            };
            ui.label(RichText::new(hdr).strong().color(pal.accent));
            ui.label(RichText::new(format!("+{added}")).size(12.0).color(pal.green));
            ui.label(RichText::new(format!("-{removed}")).size(12.0).color(pal.red));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if preview.read_only {
                    if ui.button("Close Diff").clicked() {
                        self.ai_diff_proposal = None;
                    }
                    if !preview.file.is_empty() && ui.button("Open File").clicked() {
                        self.ai_diff_proposal = None;
                        self.open_file(&ctx, &preview.file);
                    }
                } else {
                    if ui.button("Discard").clicked() {
                        self.ai_diff_proposal = None;
                    }
                    let acc_btn = egui::Button::new(RichText::new("Accept Changes").color(Color32::WHITE)).fill(pal.green);
                    if ui.add(acc_btn).clicked() {
                        let target = if preview.file.is_empty() {
                            self.current_file.clone()
                        } else {
                            preview.file.clone()
                        };
                        if let Err(e) = self.apply_file_edit(&target, &preview.proposed) {
                            self.set_status(format!("Failed applying edit: {e}"), true);
                        } else {
                            if let Some((sid, midx, cidx)) = preview.chat_ref {
                                if let Some(s_idx) = self.session_index_by_id(sid) {
                                    if let Some(chg) = self.chat_sessions[s_idx]
                                        .messages
                                        .get_mut(midx)
                                        .and_then(|m| m.changes.get_mut(cidx))
                                    {
                                        chg.status = ChangeStatus::Applied;
                                    }
                                    self.persist_chat_sessions();
                                }
                            }
                            self.ai_diff_proposal = None;
                            if preview.recompile_after {
                                self.trigger_compile();
                            }
                        }
                    }
                }
            });
        });
        ui.separator();

        ScrollArea::vertical().id_salt("diff_scroll").auto_shrink([false, false]).show(ui, |ui| {
            if diff_lines.is_empty() {
                ui.label(RichText::new("No textual differences.").color(pal.muted));
                return;
            }
            for dl in diff_lines {
                let (bg, col, prefix) = match dl.kind {
                    DiffLineKind::Added => (pal.diff_add_bg, pal.green, "+"),
                    DiffLineKind::Removed => (pal.diff_del_bg, pal.red, "-"),
                    DiffLineKind::Context => (Color32::TRANSPARENT, pal.text, " "),
                };
                let old_s = dl.old_line.map_or_else(|| "    ".into(), |n| format!("{n:>4}"));
                let new_s = dl.new_line.map_or_else(|| "    ".into(), |n| format!("{n:>4}"));
                Frame::new().fill(bg).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(
                        RichText::new(format!("{old_s} {new_s} {prefix} {}", dl.text))
                            .font(FontId::monospace(12.2))
                            .color(col),
                    );
                });
            }
        });
    }

    fn ui_pdf_pane(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        pal.glass_panel_frame(Margin { left: 4, right: 0, top: 6, bottom: 0 }).show(ui, |ui| {
            // Preview header: right-to-left controls FIRST so long titles never overlap buttons
            ui.horizontal(|ui| {
                ui.add_space(4.0);
                if let Some(img_name) = self.preview_image.as_ref().map(|(n, _)| n.clone()) {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.add_space(6.0);
                        let close_btn = egui::Button::new(RichText::new("Close preview").size(12.0).color(pal.text))
                            .fill(pal.glass_card_color())
                            .stroke(Stroke::new(1.0, pal.glass_border_color()))
                            .corner_radius(CornerRadius::same(6));
                        if ui.add(close_btn).clicked() {
                            self.preview_image = None;
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            paint_file_type_icon(ui, pal, &img_name);
                            ui.add(egui::Label::new(RichText::new(&img_name).strong().size(13.0).color(pal.text)).truncate());
                        });
                    });
                } else {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.add_space(6.0);
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if pop_bar_button(ui, pal, "×", 13.0, false, pal.muted).on_hover_text("Hide PDF pane").clicked() {
                            self.view_mode = ViewMode::Code;
                        }
                        let err_count = self.compile_errors.len();
                        let log_lbl = if err_count > 0 {
                            format!("Logs ({err_count})")
                        } else if self.show_logs_drawer {
                            "Hide Logs".to_string()
                        } else {
                            "Logs".to_string()
                        };
                        let log_col = if err_count > 0 { pal.red } else { pal.text };
                        if pop_bar_button(ui, pal, &log_lbl, 12.0, self.show_logs_drawer, log_col).on_hover_text("Toggle compile logs").clicked() {
                            self.show_logs_drawer = !self.show_logs_drawer;
                        }
                        if self.current_pdf_rel.is_some() {
                            ui.separator();
                            if pop_bar_button(ui, pal, "Download", 12.0, false, pal.text).on_hover_text("Download PDF").clicked() {
                                self.download_current_pdf();
                            }
                            if self.pdf_sel.is_some() {
                                let copy_hdr = pop_bar_button(ui, pal, "Copy", 12.0, true, pal.accent).on_hover_text("Copy selected PDF text (Ctrl+C)");
                                if copy_hdr.clicked() {
                                    self.copy_selected_pdf_text(ctx);
                                }
                            }
                        }
                        ui.separator();
                        Frame::new()
                            .fill(pal.glass_card_color())
                            .stroke(Stroke::new(1.0, pal.line))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(4, 1))
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.x = 2.0;
                                if ui.add(egui::Button::new(RichText::new("+").size(12.0)).frame(false)).on_hover_text("Zoom in").clicked() {
                                    self.pdf_zoom = (self.pdf_zoom + 0.2).min(3.0);
                                }
                                if ui.add(egui::Button::new(RichText::new(format!("{}%", (self.pdf_zoom * 100.0).round() as i32)).size(11.5).color(pal.muted)).frame(false)).on_hover_text("Reset zoom to 100%").clicked() {
                                    self.pdf_zoom = 1.0;
                                }
                                if ui.add(egui::Button::new(RichText::new("−").size(12.0)).frame(false)).on_hover_text("Zoom out").clicked() {
                                    self.pdf_zoom = (self.pdf_zoom - 0.2).max(0.4);
                                }
                            });
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            let pdf_title = self.current_pdf_rel.as_deref().unwrap_or("No PDF compiled yet");
                            paint_file_type_icon(ui, pal, ".pdf");
                            ui.add(egui::Label::new(RichText::new(pdf_title).strong().size(13.0).color(pal.text)).truncate());
                        });
                    });
                }
            });
            ui.separator();

            let logs_t = apple_anim(ctx, "anim_logs_drawer", self.show_logs_drawer, 0.20);
            let logs_h = 170.0 * logs_t;
            let preview_h = (ui.available_height() - logs_h - 8.0).max(120.0);

            let pdf_bg = if pal.is_dark { Color32::from_rgb(46, 49, 56) } else { Color32::from_rgb(214, 217, 222) };
            ui.allocate_ui(Vec2::new(ui.available_width(), preview_h), |ui| {
                Frame::new()
                    .fill(pdf_bg)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::same(0))
                    .show(ui, |ui| {
                        ui.set_min_size(ui.available_size());
                        if let Some((_, tex)) = &self.preview_image {
                            ScrollArea::both().show(ui, |ui| {
                                let avail_w = ui.available_width().max(100.0);
                                let sz = tex.size_vec2();
                                let scale = (avail_w / sz.x).min(1.0);
                                ui.image((tex.id(), sz * scale));
                            });
                        } else if self.pdf_rendering || self.compiling {
                            let top_pad = ((preview_h - 90.0) * 0.45).max(16.0);
                            ui.vertical(|ui| {
                                ui.add_space(top_pad);
                                let msg = if self.compiling { "Compiling LaTeX..." } else { "Rendering PDF..." };
                                self.paint_logo_loader(ui, 44.0, msg, pal);
                            });
                        } else if !self.pdf_err.is_empty() {
                            ui.centered_and_justified(|ui| {
                                ui.label(RichText::new(&self.pdf_err).color(pal.red));
                            });
                        } else if self.pdf_pages.is_empty() {
                            ui.centered_and_justified(|ui| {
                                let act = if self.has_compiled { "Recompile" } else { "Compile" };
                                ui.label(RichText::new(format!("Click {act} (Ctrl+Enter) to build your PDF.")).color(pal.muted));
                            });
                        } else {
                            let ctrl_held = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
                            if ui.rect_contains_pointer(ui.max_rect()) && ctrl_held {
                                let scroll_delta = ui.input_mut(|i| {
                                    let dy = i.smooth_scroll_delta.y;
                                    i.smooth_scroll_delta.y = 0.0;
                                    dy
                                });
                                if scroll_delta != 0.0 {
                                    self.pdf_zoom = (self.pdf_zoom + scroll_delta * 0.002).clamp(0.4, 3.0);
                                }
                            }
                            let smooth_zoom = ctx.animate_value_with_time(egui::Id::unique("anim_pdf_zoom"), self.pdf_zoom, 0.14);
                            let scroll_id = ui.make_persistent_id("pdf_scroll_area");
                            let avail_w = (ui.available_width() - 4.0).max(100.0);
                            let cur_disp_w = (avail_w * smooth_zoom).max(80.0);
                            let prev_w_id = scroll_id.with("prev_disp_w");
                            let prev_y_id = scroll_id.with("prev_scroll_y");
                            let prev_disp_w = ui.data(|d| d.get_temp::<f32>(prev_w_id));
                            let prev_scroll_y = ui.data(|d| d.get_temp::<f32>(prev_y_id)).unwrap_or(0.0);
                            let mut sa = ScrollArea::both()
                                .id_salt("pdf_scroll_area")
                                .scroll_source(egui::scroll_area::ScrollSource::MOUSE_WHEEL | egui::scroll_area::ScrollSource::SCROLL_BAR)
                                .auto_shrink([false, false]);
                            if let Some((target_page, pt_y)) = self.pdf_scroll_to.take() {
                                let mut offset_y = 0.0f32;
                                for (i, p) in self.pdf_pages.iter().enumerate() {
                                    let px_sz = p.tex.size_vec2();
                                    let disp_h = cur_disp_w * (px_sz.y / px_sz.x.max(1.0));
                                    if i < target_page {
                                        offset_y += disp_h + 4.0;
                                    } else {
                                        let sy = disp_h / p.pt_height.max(1.0);
                                        offset_y += pt_y * sy;
                                        break;
                                    }
                                }
                                sa = sa.vertical_scroll_offset((offset_y - preview_h * 0.35).max(0.0));
                            } else if let Some(old_w) = prev_disp_w {
                                if (old_w - cur_disp_w).abs() > 0.5 && old_w > 0.0 && prev_scroll_y > 4.0 {
                                    sa = sa.vertical_scroll_offset(prev_scroll_y * (cur_disp_w / old_w));
                                }
                            }
                            ui.data_mut(|d| d.insert_temp(prev_w_id, cur_disp_w));

                            let mut new_sel = self.pdf_sel;
                            let mut sync_req: Option<(usize, f32, f32)> = None;
                            let mut copy_req: Option<String> = None;
                            let mut ask_ai_req: Option<String> = None;
                            let mut clear_pdf_flash = false;
                            let pdf_flash_snap = self.pdf_flash;

                            sa.show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 0.0;
                                let cur_scroll_y = (ui.clip_rect().top() - ui.cursor().top()).max(0.0);
                                ui.data_mut(|d| d.insert_temp(prev_y_id, cur_scroll_y));
                                let viewport_w = ui.available_width();
                                for (idx, page) in self.pdf_pages.iter().enumerate() {
                                    let px_sz = page.tex.size_vec2();
                                    let disp_w = cur_disp_w;
                                    let disp_h = disp_w * (px_sz.y / px_sz.x.max(1.0));
                                    let sx = disp_w / page.pt_width.max(1.0);
                                    let sy = disp_h / page.pt_height.max(1.0);
                                    let side_pad = ((viewport_w - disp_w) * 0.5).max(2.0);
                                    ui.horizontal(|ui| {
                                        ui.add_space(side_pad);
                                        let resp = ui.add(
                                            egui::Image::new((page.tex.id(), Vec2::new(disp_w, disp_h)))
                                                .sense(Sense::click_and_drag()),
                                        );
                                        let visible = ui.is_rect_visible(resp.rect);
                                        if visible && resp.hovered() && !page.chars.is_empty() {
                                            if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
                                                let ptx = (pos.x - resp.rect.left()) / sx;
                                                let pty = (pos.y - resp.rect.top()) / sy;
                                                if page
                                                    .chars
                                                    .iter()
                                                    .take_while(|c| c.y0 <= pty + 24.0)
                                                    .any(|c| ptx >= c.x0 - 2.0 && ptx <= c.x1 + 2.0 && pty >= c.y0 - 2.0 && pty <= c.y1 + 2.0)
                                                {
                                                    ctx.set_cursor_icon(egui::CursorIcon::Text);
                                                }
                                            }
                                        }
                                        if resp.double_clicked() {
                                            new_sel = None;
                                            if let Some(pos) = resp.interact_pointer_pos() {
                                                let ptx = (pos.x - resp.rect.left()) / sx;
                                                let pty = (pos.y - resp.rect.top()) / sy;
                                                sync_req = Some((idx, ptx, pty));
                                            }
                                        } else if resp.drag_started() {
                                            if let Some(pos) = resp.interact_pointer_pos() {
                                                let ptx = (pos.x - resp.rect.left()) / sx;
                                                let pty = (pos.y - resp.rect.top()) / sy;
                                                if let Some(cidx) = nearest_pdf_char(&page.chars, ptx, pty) {
                                                    new_sel = Some((idx, cidx, cidx));
                                                }
                                            }
                                        } else if resp.dragged() {
                                            if let Some(pos) = resp.interact_pointer_pos() {
                                                let ptx = (pos.x - resp.rect.left()) / sx;
                                                let pty = (pos.y - resp.rect.top()) / sy;
                                                if let Some(cidx) = nearest_pdf_char(&page.chars, ptx, pty) {
                                                    let anchor = match new_sel {
                                                        Some((p, a, _)) if p == idx => a,
                                                        _ => cidx,
                                                    };
                                                    new_sel = Some((idx, anchor, cidx));
                                                }
                                            }
                                        } else if resp.clicked() {
                                            new_sel = None;
                                        }

                                        // Paint selection highlights
                                        if visible {
                                            if let Some((sel_p, a, b)) = new_sel {
                                                if sel_p == idx && !page.chars.is_empty() {
                                                    let lo = a.min(b).min(page.chars.len() - 1);
                                                    let hi = a.max(b).min(page.chars.len() - 1);
                                                    let sel_col = Color32::from_rgba_unmultiplied(64, 156, 255, 82);
                                                    let painter = ui.painter().with_clip_rect(resp.rect);
                                                    let mut cur_rect: Option<egui::Rect> = None;
                                                    for ch in &page.chars[lo..=hi] {
                                                        let r = egui::Rect::from_min_max(
                                                            egui::pos2(resp.rect.left() + ch.x0 * sx, resp.rect.top() + ch.y0 * sy),
                                                            egui::pos2(resp.rect.left() + ch.x1 * sx, resp.rect.top() + ch.y1 * sy),
                                                        );
                                                        cur_rect = match cur_rect {
                                                            Some(cr) if (cr.center().y - r.center().y).abs() <= cr.height().max(8.0) * 0.65 => Some(cr.union(r)),
                                                            Some(cr) => {
                                                                painter.rect_filled(cr, CornerRadius::same(2), sel_col);
                                                                Some(r)
                                                            }
                                                            None => Some(r),
                                                        };
                                                    }
                                                    if let Some(cr) = cur_rect {
                                                        painter.rect_filled(cr, CornerRadius::same(2), sel_col);
                                                    }
                                                }
                                            }

                                            // Paint fading SyncTeX jump spotlight highlight
                                            if let Some((fp, fx, fy, fw, fh, t0)) = pdf_flash_snap {
                                                if fp == idx {
                                                    let elapsed = t0.elapsed().as_secs_f32();
                                                    if elapsed < 1.8 {
                                                        let alpha = (1.0 - elapsed / 1.8).powi(2);
                                                        let flash_rect = egui::Rect::from_min_size(
                                                            egui::pos2(resp.rect.left() + fx * sx - 3.0, resp.rect.top() + fy * sy - 2.0),
                                                            Vec2::new((fw * sx + 6.0).min(disp_w), fh * sy + 4.0),
                                                        );
                                                        ui.painter().with_clip_rect(resp.rect).rect(
                                                            flash_rect,
                                                            CornerRadius::same(4),
                                                            pal.amber.gamma_multiply(0.32 * alpha),
                                                            Stroke::new(1.5, pal.amber.gamma_multiply(0.85 * alpha)),
                                                            egui::StrokeKind::Inside,
                                                        );
                                                        ctx.request_repaint();
                                                    } else {
                                                        clear_pdf_flash = true;
                                                    }
                                                }
                                            }
                                        }

                                        resp.context_menu(|ui| {
                                            let has_sel_here = matches!(new_sel, Some((p, _, _)) if p == idx);
                                            if ui.add_enabled(has_sel_here, egui::Button::new("Copy Selected Text").shortcut_text("Ctrl+C")).clicked() {
                                                if let Some((_, a, b)) = new_sel {
                                                    copy_req = Some(extract_selected_pdf_text(&page.chars, a, b));
                                                }
                                                ui.close();
                                            }
                                            if ui.add_enabled(has_sel_here, egui::Button::new("Ask AI About Selection")).clicked() {
                                                if let Some((_, a, b)) = new_sel {
                                                    ask_ai_req = Some(extract_selected_pdf_text(&page.chars, a, b));
                                                }
                                                ui.close();
                                            }
                                            ui.separator();
                                            if ui.add_enabled(!page.chars.is_empty(), egui::Button::new("Select All on Page")).clicked() {
                                                new_sel = Some((idx, 0, page.chars.len() - 1));
                                                ui.close();
                                            }
                                            if ui.add_enabled(new_sel.is_some(), egui::Button::new("Clear Selection")).clicked() {
                                                new_sel = None;
                                                ui.close();
                                            }
                                        });
                                    });
                                    ui.add_space(4.0);
                                }
                            });

                            if clear_pdf_flash {
                                self.pdf_flash = None;
                            }
                            self.pdf_sel = new_sel;
                            if let Some(txt) = copy_req {
                                if !txt.is_empty() {
                                    ctx.copy_text(txt);
                                    self.set_status("Copied PDF text", false);
                                }
                            }
                            if let Some(txt) = ask_ai_req {
                                if !txt.is_empty() {
                                    self.show_ai_drawer = true;
                                    self.ai_tab = AiTab::Chat;
                                    self.chat_input = format!("Explain / improve this part from the PDF:\n\"{txt}\"");
                                }
                            }
                            if let Some((pg_idx, pt_x, pt_y)) = sync_req {
                                self.jump_pdf_to_code(ctx, pg_idx, pt_x, pt_y);
                            }
                        }
                    });
            });

            if logs_t > 0.02 {
                ui.separator();
                self.ui_compile_logs(ui, ctx, pal);
            }
        });
    }

    fn ui_compile_logs(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Errors ({})", self.compile_errors.len())).strong().size(12.0).color(pal.text));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                self.autofix_toggle(ui);
                if !self.compile_errors.is_empty() && ui.add_enabled(!self.chat_streaming, egui::Button::new("Fix all with AI").small()).clicked() {
                    self.show_ai_drawer = true;
                    self.ai_tab = AiTab::Edit;
                    self.send_ai_turn(
                        ctx,
                        AiTab::Edit,
                        "Diagnose and fix all compile errors across the project.".into(),
                        false,
                        0,
                    );
                }
            });
        });
        ScrollArea::vertical().id_salt("compile_logs_scroll").max_height(135.0).show(ui, |ui| {
            for err in self.compile_errors.clone() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{}:{}: {}", err.file, err.line, err.msg)).size(12.0).color(pal.red));
                    if err.line > 0 && ui.small_button("Go").clicked() {
                        if !err.file.is_empty() && !self.current_file.ends_with(&err.file) {
                            if let Some(m) = self.files.iter().find(|f| f.ends_with(&err.file)).cloned() {
                                self.open_file(ctx, &m);
                            }
                        }
                        self.jump_to_line = Some(err.line);
                    }
                });
            }
            if self.compile_errors.is_empty() && !self.compile_log.is_empty() {
                ui.label(RichText::new(&self.compile_log).font(FontId::monospace(11.5)).color(pal.muted));
            }
        });
    }

    fn ui_ai_panel(&mut self, ui: &mut Ui, ctx: &egui::Context, pal: ThemePalette) {
        enum AiPanelAction {
            OpenFile(String),
            ShowDiff(DiffPreview),
            ApplyOne(u64, usize, usize),
            RevertOne(u64, usize, usize),
            ApplyAll(u64, usize, bool),
            RevertTurn(u64, usize),
            InsertLatex(String),
            CopyText(String),
            SendFollowup(String),
        }

        let panel_w = ui.available_width().max(1.0);
        ui.set_max_width(panel_w);

        let err_count = self.compile_errors.len();
        ui.horizontal(|ui| {
            if ui.selectable_label(self.ai_tab == AiTab::Chat, "Chat").clicked() {
                self.ai_tab = AiTab::Chat;
            }
            let edit_lbl = if err_count > 0 {
                format!("Edit & Debug ({err_count})")
            } else {
                "Edit & Debug".into()
            };
            let edit_rt = if err_count > 0 && self.ai_tab != AiTab::Edit {
                RichText::new(edit_lbl).color(pal.red)
            } else {
                RichText::new(edit_lbl)
            };
            if ui.selectable_label(self.ai_tab == AiTab::Edit, edit_rt).clicked() {
                self.ai_tab = AiTab::Edit;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("×").on_hover_text("Close AI panel").clicked() {
                    self.show_ai_drawer = false;
                }
            });
        });
        ui.separator();

        let tab = self.ai_tab;
        let active_s_idx = self.ensure_active_session(tab);
        let active_sid = self.chat_sessions[active_s_idx].id;

        // Session switcher bar (only shown when multiple past sessions exist)
        let matching_sessions: Vec<(u64, String, usize)> = self
            .chat_sessions
            .iter()
            .filter(|s| s.mode == tab)
            .map(|s| (s.id, s.title.clone(), s.messages.len()))
            .collect();
        if matching_sessions.len() > 1 {
            let mut del_clicked = false;
            ui.horizontal(|ui| {
                let cur_title = matching_sessions
                    .iter()
                    .find(|(id, _, _)| *id == active_sid)
                    .map(|(_, t, cnt)| {
                        if *cnt > 0 { format!("{t} ({cnt})") } else { t.clone() }
                    })
                    .unwrap_or_else(|| "Session".into());
                let show_del = !(self.chat_streaming && self.streaming_session_id == Some(active_sid));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if show_del
                        && ui
                            .small_button("Del")
                            .on_hover_text("Delete current session")
                            .clicked()
                    {
                        del_clicked = true;
                    }
                    let combo_w = (ui.available_width() - 2.0).max(40.0);
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        egui::ComboBox::from_id_salt(("ai_session_picker", tab))
                            .selected_text(cur_title)
                            .width(combo_w)
                            .truncate()
                            .show_ui(ui, |ui| {
                                for (sid, title, cnt) in &matching_sessions {
                                    let lbl = if *cnt > 0 { format!("{title} ({cnt})") } else { title.clone() };
                                    if ui.selectable_label(*sid == active_sid, lbl).clicked() {
                                        self.set_active_session_id(tab, *sid);
                                    }
                                }
                            });
                    });
                });
            });
            if del_clicked {
                self.delete_ai_session(active_sid);
            }
        }

        // Model picker + Refresh / Add Any AI buttons
        ui.horizontal(|ui| {
            if self.models.is_empty() {
                ui.label(RichText::new("No model configured").color(pal.amber));
                if ui.small_button("Add AI / Key").clicked() {
                    self.show_profile_dlg = true;
                }
            } else {
                let cur_label = self.models[self.selected_model_idx].display.clone();
                let mut refresh_clicked = false;
                let mut add_clicked = false;
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if ui.small_button("+").on_hover_text("Add any AI or configure local AI...").clicked() {
                        add_clicked = true;
                    }
                    if ui.small_button("↻").on_hover_text("Refresh local & custom AI models").clicked() {
                        refresh_clicked = true;
                    }
                    let combo_w = (ui.available_width() - 2.0).max(40.0);
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        egui::ComboBox::from_id_salt("ai_model_picker")
                            .selected_text(cur_label)
                            .width(combo_w)
                            .truncate()
                            .show_ui(ui, |ui| {
                                for (idx, m) in self.models.iter().enumerate() {
                                    if ui.selectable_label(self.selected_model_idx == idx, &m.display).clicked() {
                                        self.selected_model_idx = idx;
                                    }
                                }
                            });
                    });
                });
                if refresh_clicked {
                    self.refresh_models();
                }
                if add_clicked {
                    self.show_profile_dlg = true;
                }
            }
        });

        // Context & Execution controls
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.full_project_access, "Full Project")
                .on_hover_text("Include all project .tex and .bib files");
            if tab == AiTab::Edit {
                if ui
                    .checkbox(&mut self.ai_auto_apply, "Auto-apply")
                    .on_hover_text("Automatically apply AI edits and recompile after each reply")
                    .changed()
                {
                    let v = self.ai_auto_apply;
                    ui.data_mut(|d| d.insert_persisted(egui::Id::unique(AUTO_APPLY_ID), v));
                }
                if ui
                    .add_enabled(self.ai_auto_apply, egui::Checkbox::new(&mut self.ai_auto_debug, "Auto-debug"))
                    .on_hover_text("Automatically inspect compile failures and retry up to 3 passes")
                    .changed()
                {
                    let v = self.ai_auto_debug;
                    ui.data_mut(|d| d.insert_persisted(egui::Id::unique(AUTO_DEBUG_ID), v));
                }
            }
        });
        ui.separator();

        let sel_info = Self::selected_text_with_lines(&self.code_text, self.cursor_range);
        let busy = self.chat_streaming || self.agent_run.is_some();
        let mut quick_prompt: Option<String> = None;

        // Bottom input panel (pinned cleanly above the bottom status bar)
        egui::Panel::bottom("ai_chat_input_bar")
            .frame(Frame::NONE)
            .show_separator_line(false)
            .show(ui, |ui| {
                ui.set_max_width(panel_w);
                ui.separator();
                if tab == AiTab::Edit && !busy {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                        if err_count > 0 {
                            let fix_btn = egui::Button::new(
                                RichText::new(format!("Fix {err_count} Error(s)")).size(11.5).color(Color32::WHITE),
                            )
                            .fill(pal.red);
                            if ui.add(fix_btn).on_hover_text("Diagnose & patch compile errors").clicked() {
                                quick_prompt = Some("Diagnose and fix all current compile errors across the project.".into());
                            }
                        }
                        if let Some((l1, l2, _)) = &sel_info {
                            if ui
                                .small_button(format!("Polish L{l1}-L{l2}"))
                                .on_hover_text("Rewrite & improve the selected passage")
                                .clicked()
                            {
                                quick_prompt = Some("Rewrite and polish only the selected LaTeX passage cleanly while preserving existing citations and labels.".into());
                            }
                        }
                        if ui.small_button("Polish File").on_hover_text("Proofread and refine active file").clicked() {
                            quick_prompt = Some("Proofread, tighten, and polish the active file for clarity and academic style without altering technical meaning or citations.".into());
                        }
                        if ui.small_button("Check Refs").on_hover_text("Audit labels, \\ref, and \\cite across project").clicked() {
                            quick_prompt = Some("Inspect all \\label, \\ref, \\eqref, and \\cite commands across the project and fix any undefined, duplicated, or broken references.".into());
                        }
                    });
                    ui.add_space(2.0);
                }

                let draft = if tab == AiTab::Edit { &mut self.edit_chat_input } else { &mut self.chat_input };
                let hint = if tab == AiTab::Edit {
                    "Describe an edit or bug to fix (follow-up anytime, Enter to execute)..."
                } else {
                    "Ask anything about your paper (Enter to send)..."
                };
                let resp = ui.add(
                    TextEdit::multiline(draft)
                        .id_source(("ai_input_box", tab))
                        .hint_text(hint)
                        .desired_rows(3)
                        .desired_width((ui.available_width() - 6.0).max(80.0)),
                );
                let enter_send = resp.has_focus() && ui.input(|i| i.key_pressed(Key::Enter) && !i.modifiers.shift);
                let mut send_clicked = false;
                ui.horizontal(|ui| {
                    if busy {
                        ui.add(egui::Spinner::new().size(14.0));
                        let status_lbl = if let Some(run) = &self.agent_run {
                            if run.awaiting_compile {
                                "Compiling & verifying...".to_string()
                            } else if run.debug_pass > 0 {
                                format!("Auto-debugging ({}/{})...", run.debug_pass, run.max_debug_passes)
                            } else {
                                "Executing...".to_string()
                            }
                        } else {
                            "Generating...".to_string()
                        };
                        ui.label(RichText::new(status_lbl).size(12.0).color(pal.muted));
                        if ui.button(RichText::new("Stop").color(pal.red)).clicked() {
                            self.chat_cancel.store(true, Ordering::SeqCst);
                            self.agent_run = None;
                        }
                    } else {
                        let (btn_lbl, btn_fill) = if tab == AiTab::Edit {
                            ("Send & Execute", pal.green)
                        } else {
                            ("Send", pal.accent)
                        };
                        let send_btn = egui::Button::new(RichText::new(btn_lbl).color(Color32::WHITE)).fill(btn_fill);
                        if ui.add(send_btn).clicked() {
                            send_clicked = true;
                        }
                        if !self.current_file.is_empty() {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let scope = if let Some((l1, l2, _)) = &sel_info {
                                    format!("{} · L{l1}-{l2}", self.current_file)
                                } else {
                                    self.current_file.clone()
                                };
                                ui.add(egui::Label::new(RichText::new(scope).size(11.0).color(pal.muted)).truncate());
                            });
                        }
                    }
                });
                ui.add_space(2.0);
                if (enter_send || send_clicked) && !busy {
                    let msg = if tab == AiTab::Edit {
                        std::mem::take(&mut self.edit_chat_input)
                    } else {
                        std::mem::take(&mut self.chat_input)
                    };
                    if !msg.trim().is_empty() {
                        quick_prompt = Some(msg);
                    }
                }
            });

        if let Some(prompt) = quick_prompt {
            self.send_ai_turn(ctx, tab, prompt, false, 0);
        }

        // Scrollable conversation
        let active_s_idx = self.ensure_active_session(tab);
        let active_sid = self.chat_sessions[active_s_idx].id;
        let mut actions: Vec<AiPanelAction> = Vec::new();
        let streaming_this_session = self.chat_streaming && self.streaming_session_id == Some(active_sid);

        ScrollArea::vertical()
            .id_salt(("ai_chat_scroll", tab, active_sid))
            .max_width(panel_w)
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                let inner_w = (ui.available_width() - 6.0).max(80.0);
                ui.set_max_width(inner_w);
                let messages = &self.chat_sessions[active_s_idx].messages;
                if messages.is_empty() {
                    ui.add_space(4.0);
                    let intro = if tab == AiTab::Edit {
                        "Conversational Code Editor & Debugger. Give an instruction—inkTeX edits the files, compiles, and verifies. Then keep chatting in the same thread to refine or debug!"
                    } else {
                        "Ask about your paper, structure, math equations, citations, or project chapters."
                    };
                    ui.add(egui::Label::new(RichText::new(intro).size(12.2).color(pal.muted)).wrap());
                    ui.add_space(8.0);
                    if !busy {
                        let starters: &[(&str, &str)] = if tab == AiTab::Edit {
                            &[
                                ("Debug & fix all compile errors", "Diagnose and fix all compile errors and broken references across the project."),
                                ("Polish clarity & academic tone", "Proofread and refine the active file to improve clarity, flow, and academic tone."),
                                ("Upgrade math & table formatting", "Inspect equations and tables in the active file, fixing alignment, booktabs formatting, and notation consistency."),
                            ]
                        } else {
                            &[
                                ("Summarize project structure", "Give a concise overview of all chapters and sections in this project."),
                                ("Explain compile errors", "Explain the root cause of all current compile errors and how to fix them."),
                            ]
                        };
                        for (lbl, prompt) in starters {
                            let btn = egui::Button::new(RichText::new(format!("-> {lbl}")).size(12.0).color(pal.accent)).wrap();
                            if ui.add(btn).clicked() {
                                actions.push(AiPanelAction::SendFollowup((*prompt).to_string()));
                            }
                            ui.add_space(3.0);
                        }
                    }
                    return;
                }

                let msg_count = messages.len();
                for (msg_idx, msg) in messages.iter().enumerate() {
                    let is_user = msg.role == "user";
                    let is_last_streaming = streaming_this_session && msg_idx + 1 == msg_count && !is_user;
                    let bg = if is_user { pal.surface } else { pal.bg };
                    Frame::new()
                        .fill(bg)
                        .stroke(Stroke::new(1.0, pal.line))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width((ui.available_width() - 2.0).max(80.0));
                            ui.horizontal_wrapped(|ui| {
                                let (sender_lbl, sender_col) = if is_user {
                                    if msg.is_auto { ("Auto-Debug", pal.amber) } else { ("You", pal.accent) }
                                } else if tab == AiTab::Edit {
                                    ("inkTeX Agent", pal.green)
                                } else {
                                    ("inkTeX AI", pal.green)
                                };
                                ui.label(RichText::new(sender_lbl).strong().size(11.5).color(sender_col));
                                if is_user && !msg.context_badge.is_empty() {
                                    Frame::new()
                                        .fill(pal.panel)
                                        .stroke(Stroke::new(1.0, pal.line))
                                        .corner_radius(CornerRadius::same(4))
                                        .inner_margin(Margin::symmetric(5, 1))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new(&msg.context_badge).size(10.5).color(pal.muted));
                                        });
                                }
                                if is_last_streaming {
                                    ui.add_space(4.0);
                                    ui.add(egui::Spinner::new().size(12.0));
                                    let active_files = in_progress_edit_files(&msg.text);
                                    let st = if !active_files.is_empty() {
                                        format!("Editing {}...", active_files[0])
                                    } else if msg.text.is_empty() {
                                        "Thinking...".into()
                                    } else {
                                        "Writing response...".into()
                                    };
                                    ui.label(RichText::new(st).size(11.0).color(pal.muted));
                                }
                            });

                            if !msg.thinking.is_empty() {
                                ui.collapsing("Reasoning", |ui| {
                                    ui.label(RichText::new(&msg.thinking).size(11.5).color(pal.muted));
                                });
                            }

                            let display_txt: std::borrow::Cow<'_, str> = if msg.text.contains("<replace ") || msg.text.contains("<edit ") {
                                std::borrow::Cow::Owned(strip_edit_blocks_for_display(&msg.text))
                            } else {
                                std::borrow::Cow::Borrowed(msg.text.trim())
                            };
                            if !display_txt.is_empty() {
                                render_chat_markdown(ui, &display_txt, pal);
                            }

                            // File Change Cards
                            if !msg.changes.is_empty() {
                                ui.add_space(6.0);
                                for (c_idx, chg) in msg.changes.iter().enumerate() {
                                    Frame::new()
                                        .fill(pal.surface)
                                        .stroke(Stroke::new(1.0, pal.line))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::same(7))
                                        .show(ui, |ui| {
                                            ui.set_width((ui.available_width() - 2.0).max(80.0));
                                            ui.horizontal_wrapped(|ui| {
                                                ui.label(RichText::new(&chg.file).strong().size(12.0).color(pal.text));
                                                ui.label(RichText::new(&chg.mode_label).size(10.5).color(pal.muted));
                                                if chg.added > 0 || chg.removed > 0 {
                                                    ui.label(RichText::new(format!("+{}", chg.added)).size(11.0).color(pal.green));
                                                    ui.label(RichText::new(format!("-{}", chg.removed)).size(11.0).color(pal.red));
                                                }
                                                let (st_txt, st_col) = match &chg.status {
                                                    ChangeStatus::Applied => ("Applied", pal.green),
                                                    ChangeStatus::Pending => ("Pending", pal.amber),
                                                    ChangeStatus::Reverted => ("Reverted", pal.muted),
                                                    ChangeStatus::Failed(_) => ("Failed", pal.red),
                                                };
                                                ui.label(RichText::new(st_txt).strong().size(11.0).color(st_col));
                                            });
                                            if let ChangeStatus::Failed(err) = &chg.status {
                                                ui.label(RichText::new(err).size(11.0).color(pal.red));
                                            }
                                            ui.horizontal_wrapped(|ui| {
                                                if ui.small_button("Open").clicked() {
                                                    actions.push(AiPanelAction::OpenFile(chg.file.clone()));
                                                }
                                                let can_preview = !matches!(chg.status, ChangeStatus::Failed(_));
                                                if can_preview && ui.small_button("Full Diff").clicked() {
                                                    actions.push(AiPanelAction::ShowDiff(DiffPreview {
                                                        file: chg.file.clone(),
                                                        proposed: chg.after.clone(),
                                                        added: chg.added,
                                                        removed: chg.removed,
                                                        diff_lines: chg.diff_lines.clone(),
                                                        recompile_after: tab == AiTab::Edit,
                                                        read_only: chg.status == ChangeStatus::Applied,
                                                        chat_ref: Some((active_sid, msg_idx, c_idx)),
                                                    }));
                                                }
                                                match &chg.status {
                                                    ChangeStatus::Pending | ChangeStatus::Reverted => {
                                                        if ui.small_button("Apply").clicked() {
                                                            actions.push(AiPanelAction::ApplyOne(active_sid, msg_idx, c_idx));
                                                        }
                                                    }
                                                    ChangeStatus::Applied => {
                                                        if ui.small_button("Revert").clicked() {
                                                            actions.push(AiPanelAction::RevertOne(active_sid, msg_idx, c_idx));
                                                        }
                                                    }
                                                    ChangeStatus::Failed(err) if !busy && ui.small_button("Retry").clicked() => {
                                                        actions.push(AiPanelAction::SendFollowup(format!(
                                                            "Patch failed on {} ({err}). Inspect the exact lines of {} and provide a clean <replace> or <edit> block.",
                                                            chg.file, chg.file
                                                        )));
                                                    }
                                                    _ => {}
                                                }
                                            });
                                            if !chg.diff_lines.is_empty() {
                                                egui::CollapsingHeader::new(RichText::new("Preview diff").size(11.0).color(pal.muted))
                                                    .id_salt(("inline_diff", active_sid, msg_idx, c_idx))
                                                    .show(ui, |ui| {
                                                        for dl in chg.diff_lines.iter().take(60) {
                                                            let (dbg, dcol, pfx) = match dl.kind {
                                                                DiffLineKind::Added => (pal.diff_add_bg, pal.green, "+"),
                                                                DiffLineKind::Removed => (pal.diff_del_bg, pal.red, "-"),
                                                                DiffLineKind::Context => (Color32::TRANSPARENT, pal.muted, " "),
                                                            };
                                                            let lno = dl.new_line.or(dl.old_line).map_or_else(|| "   ".into(), |n| format!("{n:>3}"));
                                                            Frame::new().fill(dbg).show(ui, |ui| {
                                                                ui.label(
                                                                    RichText::new(format!("{lno} {pfx} {}", dl.text))
                                                                        .font(FontId::monospace(11.0))
                                                                        .color(dcol),
                                                                );
                                                            });
                                                        }
                                                        if chg.diff_lines.len() > 60 {
                                                            ui.label(RichText::new("... (click Full Diff for complete file diff)").size(10.5).color(pal.muted));
                                                        }
                                                    });
                                            }
                                        });
                                    ui.add_space(4.0);
                                }

                                // Turn-level batch buttons
                                let pending_cnt = msg.changes.iter().filter(|c| matches!(c.status, ChangeStatus::Pending | ChangeStatus::Reverted)).count();
                                let applied_cnt = msg.changes.iter().filter(|c| c.status == ChangeStatus::Applied).count();
                                if pending_cnt > 0 || applied_cnt > 0 {
                                    ui.horizontal_wrapped(|ui| {
                                        if pending_cnt > 0 {
                                            let all_btn = egui::Button::new(
                                                RichText::new(format!("Apply All ({pending_cnt}) & Recompile")).color(Color32::WHITE),
                                            )
                                            .fill(pal.green);
                                            if ui.add(all_btn).clicked() {
                                                actions.push(AiPanelAction::ApplyAll(active_sid, msg_idx, true));
                                            }
                                        }
                                        if applied_cnt > 0 && ui.small_button("Revert Turn").clicked() {
                                            actions.push(AiPanelAction::RevertTurn(active_sid, msg_idx));
                                        }
                                    });
                                }
                            } else if !is_user && !msg.text.is_empty() && !is_last_streaming {
                                if let Some(code) = extract_latex_block(&msg.text) {
                                    ui.add_space(6.0);
                                    ui.horizontal(|ui| {
                                        if ui.small_button("Insert LaTeX").clicked() {
                                            actions.push(AiPanelAction::InsertLatex(code.clone()));
                                        }
                                        if ui.small_button("Copy").clicked() {
                                            actions.push(AiPanelAction::CopyText(code));
                                        }
                                    });
                                }
                            }

                            // Compile status footer
                            if let Some(st) = &msg.compile_status {
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| match st {
                                    TurnCompileStatus::Compiling => {
                                        ui.add(egui::Spinner::new().size(12.0));
                                        ui.label(RichText::new("Compiling project...").size(11.5).color(pal.muted));
                                    }
                                    TurnCompileStatus::Success { ms } => {
                                        ui.label(RichText::new(format!("Compiled cleanly in {ms} ms")).strong().size(11.5).color(pal.green));
                                    }
                                    TurnCompileStatus::Failed { errors } => {
                                        ui.label(RichText::new(format!("Compile failed ({errors} error(s))")).strong().size(11.5).color(pal.red));
                                        if !busy && ui.small_button("Debug Errors").clicked() {
                                            actions.push(AiPanelAction::SendFollowup(
                                                "Diagnose and fix the remaining compile errors shown in <compile_errors> and <compile_log_tail>.".into(),
                                            ));
                                        }
                                    }
                                });
                            }
                        });
                    ui.add_space(6.0);
                }
            });

        for act in actions {
            match act {
                AiPanelAction::OpenFile(f) => self.open_file(ctx, &f),
                AiPanelAction::ShowDiff(preview) => self.ai_diff_proposal = Some(preview),
                AiPanelAction::ApplyOne(sid, midx, cidx) => self.apply_change(sid, midx, cidx),
                AiPanelAction::RevertOne(sid, midx, cidx) => self.revert_change(sid, midx, cidx),
                AiPanelAction::ApplyAll(sid, midx, recompile) => self.apply_turn_pending(sid, midx, recompile),
                AiPanelAction::RevertTurn(sid, midx) => self.revert_turn(sid, midx),
                AiPanelAction::InsertLatex(code) => {
                    self.push_undo();
                    let c = insert_at_cursor(&mut self.code_text, self.cursor_range, &code);
                    self.cursor_range = Some((c, c));
                    self.last_edit_time = Some(Instant::now());
                }
                AiPanelAction::CopyText(code) => {
                    ctx.copy_text(code);
                    self.set_status("Copied LaTeX block", false);
                }
                AiPanelAction::SendFollowup(prompt) => {
                    self.send_ai_turn(ctx, tab, prompt, false, 0);
                }
            }
        }
    }

    fn ui_dialogs(&mut self, ctx: &egui::Context, pal: ThemePalette) {
        // Profile, Any AI, Local AI & API Key Dialog
        if self.show_profile_dlg {
            let mut open = true;
            egui::Window::new("Profile & AI Providers")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(450.0);
                    ScrollArea::vertical().id_salt("profile_ai_scroll").max_height(520.0).show(ui, |ui| {
                    egui::Grid::new("prof_grid").num_columns(2).spacing([10.0, 8.0]).show(ui, |ui| {
                        ui.label("Author Name");
                        ui.add(TextEdit::singleline(&mut self.prof_name).desired_width(290.0));
                        ui.end_row();

                        ui.label("Affiliation");
                        ui.add(TextEdit::singleline(&mut self.prof_affil).desired_width(290.0));
                        ui.end_row();

                        ui.label("Email");
                        ui.add(TextEdit::singleline(&mut self.prof_email).desired_width(290.0));
                        ui.end_row();
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.label(RichText::new("Any AI & Local AI (OpenAI-Compatible / Ollama / LM Studio)").strong().size(14.0).color(pal.text));
                    ui.add_space(4.0);
                    Frame::new()
                        .fill(pal.surface)
                        .stroke(Stroke::new(1.0, pal.line))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.label(RichText::new("Local Ollama Server").strong().size(12.5).color(pal.text));
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut self.ollama_url_input)
                                        .hint_text("http://127.0.0.1:11434")
                                        .desired_width(270.0),
                                );
                                if ui.button("Save & Refresh").clicked() {
                                    match save_ollama_url(&self.ollama_url_input) {
                                        Ok(()) => {
                                            self.refresh_models();
                                            let local_cnt = self.models.iter().filter(|m| m.provider == "ollama").count();
                                            self.ai_detect_msg = format!("Ollama checked: {local_cnt} local model(s) found.");
                                            self.set_status(self.ai_detect_msg.clone(), false);
                                        }
                                        Err(e) => self.ai_detect_msg = e,
                                    }
                                }
                            });

                            ui.add_space(8.0);
                            ui.separator();
                            ui.add_space(4.0);
                            ui.label(RichText::new("Add Any AI or Local Server (OpenAI API Format)").strong().size(12.5).color(pal.text));
                            ui.horizontal_wrapped(|ui| {
                                for (pname, purl, pmodel) in [
                                    ("OpenAI", "https://api.openai.com/v1", "gpt-5.2"),
                                    ("OpenRouter", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4.5"),
                                    ("DeepSeek", "https://api.deepseek.com/v1", "deepseek-chat"),
                                    ("Groq", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
                                    ("LM Studio (Local)", "http://127.0.0.1:1234/v1", "local-model"),
                                    ("llama.cpp / vLLM", "http://127.0.0.1:8080/v1", "default"),
                                ] {
                                    if ui.small_button(pname).clicked() {
                                        self.new_ai_name = pname.to_string();
                                        self.new_ai_base_url = purl.to_string();
                                        self.new_ai_model = pmodel.to_string();
                                        self.detected_ai_models.clear();
                                        self.ai_detect_msg.clear();
                                    }
                                }
                            });
                            ui.add_space(4.0);
                            egui::Grid::new("custom_ai_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                                ui.label("Name:");
                                ui.add(TextEdit::singleline(&mut self.new_ai_name).hint_text("e.g., OpenAI, LM Studio").desired_width(290.0));
                                ui.end_row();

                                ui.label("Base URL:");
                                ui.add(TextEdit::singleline(&mut self.new_ai_base_url).hint_text("http://127.0.0.1:1234/v1 or https://.../v1").desired_width(290.0));
                                ui.end_row();

                                ui.label("API Key:");
                                ui.add(TextEdit::singleline(&mut self.new_ai_api_key).password(true).hint_text("Optional for local AI (sk-...)").desired_width(290.0));
                                ui.end_row();

                                ui.label("Model ID:");
                                ui.add(TextEdit::singleline(&mut self.new_ai_model).hint_text("e.g., qwen2.5-coder:7b, gpt-5.2").desired_width(290.0));
                                ui.end_row();
                            });
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                if ui.button("Detect Models").clicked() {
                                    match discover_openai_models(&self.new_ai_base_url, &self.new_ai_api_key) {
                                        Ok(list) => {
                                            if !list.is_empty() && (self.new_ai_model.trim().is_empty() || self.new_ai_model == "local-model" || self.new_ai_model == "default") {
                                                self.new_ai_model = list[0].clone();
                                            }
                                            self.ai_detect_msg = format!("Detected {} model(s). Click one to select:", list.len());
                                            self.detected_ai_models = list;
                                        }
                                        Err(e) => {
                                            self.detected_ai_models.clear();
                                            self.ai_detect_msg = e;
                                        }
                                    }
                                }
                                let add_btn = egui::Button::new(RichText::new("+ Add AI").color(Color32::WHITE)).fill(pal.accent);
                                if ui.add(add_btn).clicked() {
                                    let name = self.new_ai_name.trim().to_string();
                                    let base_url = self.new_ai_base_url.trim().to_string();
                                    let model = self.new_ai_model.trim().to_string();
                                    let api_key = self.new_ai_api_key.trim().to_string();
                                    if name.is_empty() || base_url.is_empty() || model.is_empty() {
                                        self.ai_detect_msg = "Name, Base URL, and Model ID are required.".into();
                                    } else {
                                        let mut list = list_custom_ai_providers();
                                        list.push(CustomAiProvider { name: name.clone(), base_url, api_key, model: model.clone() });
                                        match save_custom_ai_providers(&list) {
                                            Ok(()) => {
                                                self.new_ai_name.clear();
                                                self.new_ai_base_url.clear();
                                                self.new_ai_api_key.clear();
                                                self.new_ai_model.clear();
                                                self.detected_ai_models.clear();
                                                self.refresh_models();
                                                if let Some(pos) = self.models.iter().position(|m| m.model_id == model && m.provider == "openai_compat") {
                                                    self.selected_model_idx = pos;
                                                }
                                                self.ai_detect_msg = format!("Added {name} · {model}");
                                                self.set_status(self.ai_detect_msg.clone(), false);
                                            }
                                            Err(e) => self.ai_detect_msg = e,
                                        }
                                    }
                                }
                            });
                            if !self.ai_detect_msg.is_empty() {
                                ui.label(RichText::new(&self.ai_detect_msg).size(11.5).color(pal.muted));
                            }
                            if !self.detected_ai_models.is_empty() {
                                ui.horizontal_wrapped(|ui| {
                                    for mid in self.detected_ai_models.iter().take(24) {
                                        if ui.selectable_label(self.new_ai_model == *mid, mid).clicked() {
                                            self.new_ai_model = mid.clone();
                                        }
                                    }
                                });
                            }

                            if !self.custom_ai_providers.is_empty() {
                                ui.add_space(6.0);
                                ui.separator();
                                ui.label(RichText::new("Configured Custom / Local Providers").strong().size(12.0).color(pal.text));
                                let mut remove_idx: Option<usize> = None;
                                for (i, c) in self.custom_ai_providers.iter().enumerate() {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(format!("{} · {}  ({})", c.name, c.model, c.base_url)).size(11.5).color(pal.muted));
                                        if ui.small_button(RichText::new("Remove").color(pal.red)).clicked() {
                                            remove_idx = Some(i);
                                        }
                                    });
                                }
                                if let Some(idx) = remove_idx {
                                    let mut list = self.custom_ai_providers.clone();
                                    list.remove(idx);
                                    if save_custom_ai_providers(&list).is_ok() {
                                        self.refresh_models();
                                    }
                                }
                            }
                        });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Google Gemini Account Login").strong().size(14.0).color(pal.text));
                        if self.gemini_key_set {
                            ui.label(RichText::new("· Connected & Ready").size(12.5).strong().color(pal.green));
                        }
                    });
                    ui.add_space(4.0);
                    if let Some(email) = self.google_signed_in_email.clone() {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("Signed in as {email}")).color(pal.green).strong());
                            if ui.button("Sign Out").clicked() {
                                sign_out_google();
                                self.google_signed_in_email = None;
                                self.gemini_key_set = get_gemini_auth().is_ok();
                                self.refresh_models();
                            }
                        });
                    } else {
                        // Option 1: Instant browser login via Google AI Studio (auto-detects copied key)
                        Frame::new()
                            .fill(pal.surface)
                            .stroke(Stroke::new(1.0, pal.line))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(10))
                            .show(ui, |ui| {
                                ui.label(RichText::new("Option 1: Sign in with Google AI Studio (No Cloud Setup)").strong().size(12.5).color(pal.text));
                                ui.label(RichText::new("1. Click below to sign in with Google and copy your Gemini key.\n2. inkTeX will automatically detect and activate it when copied.").size(12.0).color(pal.muted));
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    let q_btn = egui::Button::new(RichText::new(if self.clipboard_watch_until.is_some() { "Waiting for copied key..." } else { "Login via Google AI Studio" }).color(Color32::WHITE)).fill(pal.green);
                                    if ui.add(q_btn).clicked() {
                                        open_url("https://aistudio.google.com/apikey");
                                        self.start_clipboard_watch(ctx, "gemini");
                                    }
                                    if ui.button("Paste & Activate").clicked() {
                                        if let Ok(out) = std::process::Command::new("powershell").args(["-NoProfile", "-Command", "Get-Clipboard"]).output() {
                                            let clip = String::from_utf8_lossy(&out.stdout).trim().to_string();
                                            if !clip.is_empty() {
                                                self.gemini_key_input = clip.clone();
                                                if let Err(e) = save_gemini_key(&clip) {
                                                    self.profile_err = e;
                                                } else {
                                                    self.gemini_key_set = true;
                                                    self.clipboard_watch_until = None;
                                                    self.refresh_models();
                                                    self.profile_err.clear();
                                                    self.set_status("Gemini key activated from clipboard!", false);
                                                }
                                            } else {
                                                self.profile_err = "Clipboard is empty. Copy your key from AI Studio first.".into();
                                            }
                                        }
                                    }
                                });
                            });

                        ui.add_space(8.0);

                        // Option 2: Full Google OAuth 2.0 (for Google Drive Sync + Gemini)
                        Frame::new()
                            .fill(pal.surface)
                            .stroke(Stroke::new(1.0, pal.line))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::same(10))
                            .show(ui, |ui| {
                                ui.label(RichText::new("Option 2: Google OAuth 2.0 (For Google Drive Sync)").strong().size(12.5).color(pal.text));
                                egui::Grid::new("oauth_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                                    ui.label("OAuth Client ID:");
                                    ui.horizontal(|ui| {
                                        ui.add(TextEdit::singleline(&mut self.oauth_client_id).hint_text("...apps.googleusercontent.com").desired_width(210.0));
                                        if ui.small_button("Create ID").on_hover_text("Create a Desktop OAuth Client ID in Google Cloud Console").clicked() {
                                            let _ = std::process::Command::new("cmd").args(["/C", "start", "", "https://console.cloud.google.com/apis/credentials/oauthclient"]).spawn();
                                        }
                                    });
                                    ui.end_row();

                                    ui.label("Client Secret:");
                                    ui.add(TextEdit::singleline(&mut self.oauth_client_secret).password(true).hint_text("Paste Client Secret (if issued by Google)").desired_width(210.0));
                                    ui.end_row();
                                });
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    let login_btn = egui::Button::new(RichText::new(if self.google_login_busy { "Waiting for Google Login..." } else { "Sign in with Google OAuth" }).color(Color32::WHITE)).fill(pal.accent);
                                    if ui.add_enabled(!self.google_login_busy, login_btn).clicked() {
                                        if self.oauth_client_id.trim().is_empty() {
                                            self.profile_err = "Paste your Google Cloud Desktop Client ID above, or click 'Import JSON'.".into();
                                        } else {
                                            let _ = save_profile(&json!({
                                                "name": self.prof_name.trim(),
                                                "affiliation": self.prof_affil.trim(),
                                                "email": self.prof_email.trim(),
                                                "theme": self.theme.id(),
                                                "google_client_id": self.oauth_client_id.trim(),
                                                "google_client_secret": self.oauth_client_secret.trim(),
                                            }));
                                            let (cid, csec) = (self.oauth_client_id.clone(), self.oauth_client_secret.clone());
                                            self.start_google_login(ctx, cid, csec);
                                        }
                                    }
                                    if ui.button("Import JSON...").on_hover_text("Load downloaded client_secret_*.json from Google Cloud Console").clicked() {
                                        if let Some(p) = rfd::FileDialog::new().add_filter("OAuth JSON", &["json"]).pick_file() {
                                            match fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|s| parse_google_client_json(&s)) {
                                                Ok((cid, csec)) => {
                                                    self.oauth_client_id = cid.clone();
                                                    self.oauth_client_secret = csec.clone();
                                                    let _ = save_profile(&json!({
                                                        "name": self.prof_name.trim(),
                                                        "affiliation": self.prof_affil.trim(),
                                                        "email": self.prof_email.trim(),
                                                        "theme": self.theme.id(),
                                                        "google_client_id": cid,
                                                        "google_client_secret": csec,
                                                    }));
                                                    self.profile_err.clear();
                                                    self.start_google_login(ctx, cid, csec);
                                                }
                                                Err(e) => self.profile_err = e,
                                            }
                                        }
                                    }
                                });
                            });
                    }

                    ui.add_space(6.0);
                    ui.collapsing("Manual API Key", |ui| {
                        egui::Grid::new("key_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                            ui.label("Gemini API Key");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut self.gemini_key_input)
                                        .password(!self.gemini_key_show)
                                        .hint_text("AIzaSy... or AQ...")
                                        .desired_width(185.0),
                                );
                                if ui.small_button(if self.gemini_key_show { "Hide" } else { "Show" }).clicked() {
                                    self.gemini_key_show = !self.gemini_key_show;
                                }
                            });
                            ui.end_row();
                        });
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("Claude: {}", if self.claude_key_set { "Connected" } else { "Not connected" })).size(12.0).color(pal.muted));
                        if self.claude_key_set {
                            if ui.small_button("Sign out").clicked() {
                                sign_out_claude();
                                self.claude_key_set = get_claude_key().is_ok(); // stays on if ANTHROPIC_API_KEY is set
                                self.refresh_models();
                            }
                        } else if ui.small_button("Sign in...").clicked() {
                            self.show_profile_dlg = false;
                            self.show_login = true;
                        }
                    });
                    ui.label(RichText::new(format!("Compiler: {}", self.compiler_desc)).size(12.0).color(pal.muted));

                    if !self.profile_err.is_empty() {
                        ui.label(RichText::new(&self.profile_err).color(pal.red).size(12.5));
                    }

                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let save_btn = egui::Button::new(RichText::new("Save & Activate").color(Color32::WHITE)).fill(pal.green);
                        if ui.add(save_btn).clicked() {
                            let k = self.gemini_key_input.trim().to_string();
                            if !k.is_empty() {
                                if let Err(e) = save_gemini_key(&k) {
                                    self.profile_err = e;
                                    return;
                                }
                                self.gemini_key_set = true;
                            }
                            match save_profile(&json!({
                                "name": self.prof_name.trim(),
                                "affiliation": self.prof_affil.trim(),
                                "email": self.prof_email.trim(),
                                "theme": self.theme.id(),
                                "google_client_id": self.oauth_client_id.trim(),
                                "google_client_secret": self.oauth_client_secret.trim(),
                            })) {
                                Ok(_) => {
                                    self.refresh_models();
                                    self.show_profile_dlg = false;
                                    self.set_status("Settings & API key saved", false);
                                }
                                Err(e) => self.profile_err = e,
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            self.show_profile_dlg = false;
                        }
                    });
                    });
                });
            if !open {
                self.show_profile_dlg = false;
            }
        }

        // Templates Dialog (Built-in + Import from Internet URL)
        if self.show_templates_dlg {
            let mut open = true;
            let mut use_tpl: Option<String> = None;
            let mut del_tpl: Option<String> = None;
            egui::Window::new("LaTeX Templates")
                .open(&mut open)
                .collapsible(false)
                .default_size([480.0, 360.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(RichText::new("Import Template from Internet (.tex or .zip URL)").strong().color(pal.text));
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.add(TextEdit::singleline(&mut self.tpl_import_name).hint_text("Name (e.g. IEEE Paper)").desired_width(140.0));
                        ui.add(TextEdit::singleline(&mut self.tpl_import_url).hint_text("https://... (.tex or .zip)").desired_width(220.0));
                        let imp_btn = egui::Button::new(if self.tpl_busy { "Importing..." } else { "Import" });
                        if ui.add_enabled(!self.tpl_busy && !self.tpl_import_url.trim().is_empty(), imp_btn).clicked() {
                            self.tpl_busy = true;
                            self.tpl_err.clear();
                            let name = self.tpl_import_name.clone();
                            let url = self.tpl_import_url.clone();
                            let tx = self.bg_tx.clone();
                            let ctx_c = ctx.clone();
                            thread::spawn(move || {
                                let res = import_template_from_url(&name, &url);
                                let _ = tx.send(BgResult::TemplateImported(res));
                                ctx_c.request_repaint();
                            });
                        }
                    });
                    if !self.tpl_err.is_empty() {
                        ui.label(RichText::new(&self.tpl_err).color(pal.red).size(12.0));
                    }
                    ui.separator();
                    ui.label(RichText::new("Available Templates").strong().color(pal.text));
                    ScrollArea::vertical().max_height(210.0).show(ui, |ui| {
                        for (name, builtin) in &self.templates_cache {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(name).size(13.5).color(pal.text));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if !builtin && ui.small_button(RichText::new("Delete").color(pal.red)).clicked() {
                                        del_tpl = Some(name.clone());
                                    }
                                    let btn = egui::Button::new(RichText::new("Use Template").color(Color32::WHITE)).fill(pal.accent);
                                    if ui.add(btn).clicked() {
                                        use_tpl = Some(name.clone());
                                    }
                                });
                            });
                            ui.add_space(4.0);
                        }
                    });
                });
            if !open {
                self.show_templates_dlg = false;
            }
            if let Some(t) = del_tpl {
                let _ = delete_template(&t);
                self.templates_cache = list_templates();
            }
            if let Some(t) = use_tpl {
                match new_project("", &t) {
                    Ok(n) => {
                        log_event(&n, "New project", true, &format!("Template: {t}"));
                        self.projects = list_projects();
                        self.show_templates_dlg = false;
                        self.open_project_by_name(ctx, &n);
                    }
                    Err(e) => self.tpl_err = e,
                }
            }
        }

        // New Project Dialog
        if self.show_new_proj_dlg {
            let mut open = true;
            egui::Window::new("New Project")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label("Project Name");
                    ui.add(TextEdit::singleline(&mut self.new_proj_name).hint_text("e.g., Thesis Paper").desired_width(280.0));
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut self.new_proj_template, "blank".to_string(), "Blank Paper");
                    });
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let create_btn = egui::Button::new(RichText::new("Create").color(Color32::WHITE)).fill(pal.accent);
                        if ui.add(create_btn).clicked() {
                            match new_project(&self.new_proj_name, &self.new_proj_template) {
                                Ok(n) => {
                                    log_event(&n, "New project", true, &self.new_proj_template);
                                    self.projects = list_projects();
                                    self.show_new_proj_dlg = false;
                                    self.open_project_by_name(ctx, &n);
                                }
                                Err(e) => self.set_status(e, true),
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            self.show_new_proj_dlg = false;
                        }
                    });
                });
            if !open {
                self.show_new_proj_dlg = false;
            }
        }

        // Confirm Delete Project
        if let Some(proj_name) = self.confirm_delete_proj.clone() {
            egui::Window::new("Delete Project")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(format!("Permanently delete '{proj_name}'?"));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button(RichText::new("Delete").color(pal.red)).clicked() {
                            if let Ok(dir) = project_dir(&proj_name) {
                                let _ = fs::remove_dir_all(dir);
                                self.projects = list_projects();
                                self.set_status(format!("Deleted {proj_name}"), false);
                            }
                            self.confirm_delete_proj = None;
                        }
                        if ui.button("Cancel").clicked() {
                            self.confirm_delete_proj = None;
                        }
                    });
                });
        }

        // New File Dialog
        if self.show_new_file_dlg {
            let mut open = true;
            egui::Window::new("New File")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label("Relative path (e.g., chapters/intro.tex)");
                    ui.add(TextEdit::singleline(&mut self.new_file_name).desired_width(260.0));
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui.button("Create").clicked() {
                            if let Some(root) = &self.open_project_root {
                                match safe_path(root, self.new_file_name.trim()) {
                                    Ok(p) => {
                                        if let Some(parent) = p.parent() {
                                            let _ = fs::create_dir_all(parent);
                                        }
                                        if fs::write(&p, "").is_ok() {
                                            let rel = self.new_file_name.trim().to_string();
                                            self.refresh_project_files();
                                            self.open_file(ctx, &rel);
                                            self.show_new_file_dlg = false;
                                        }
                                    }
                                    Err(e) => self.set_status(e, true),
                                }
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            self.show_new_file_dlg = false;
                        }
                    });
                });
            if !open {
                self.show_new_file_dlg = false;
            }
        }

        // Rename File Dialog
        if let Some(target) = self.rename_file_target.clone() {
            egui::Window::new("Rename File")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.add(TextEdit::singleline(&mut self.rename_file_input).desired_width(260.0));
                    ui.horizontal(|ui| {
                        if ui.button("Rename").clicked() {
                            if let Some(root) = &self.open_project_root {
                                if let (Ok(src), Ok(dst)) = (safe_path(root, &target), safe_path(root, self.rename_file_input.trim())) {
                                    if let Some(p) = dst.parent() {
                                        let _ = fs::create_dir_all(p);
                                    }
                                    if fs::rename(src, dst).is_ok() {
                                        if self.current_file == target {
                                            self.current_file = self.rename_file_input.trim().to_string();
                                        }
                                        self.refresh_project_files();
                                    }
                                }
                            }
                            self.rename_file_target = None;
                        }
                        if ui.button("Cancel").clicked() {
                            self.rename_file_target = None;
                        }
                    });
                });
        }

        // Rename PDF History Dialog
        if let Some(target) = self.rename_history_target.clone() {
            egui::Window::new("Rename PDF History")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(RichText::new("Name (.pdf added automatically):").size(12.0).color(pal.muted));
                    let resp = ui.add(
                        TextEdit::singleline(&mut self.rename_history_input)
                            .hint_text("e.g., Draft v2")
                            .desired_width(260.0),
                    );
                    let enter = resp.has_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if ui.input(|i| i.key_pressed(Key::Escape)) {
                        self.rename_history_target = None;
                    }
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Rename").clicked() || enter {
                            if let Some(root) = self.open_project_root.clone() {
                                match rename_history_file(&root, &target, &self.rename_history_input) {
                                    Ok(new_name) => {
                                        let old_rel = format!(".history/{target}");
                                        if self.current_pdf_rel.as_deref() == Some(&old_rel) {
                                            self.current_pdf_rel = Some(format!(".history/{new_name}"));
                                        }
                                        if self.selected_pdf_history.remove(&target) {
                                            self.selected_pdf_history.insert(new_name.clone());
                                        }
                                        self.refresh_project_files();
                                        self.set_status(format!("Renamed cached PDF to {}", strip_history_ts(&new_name)), false);
                                    }
                                    Err(e) => self.set_status(e, true),
                                }
                            }
                            self.rename_history_target = None;
                        }
                        if ui.button("Cancel").clicked() {
                            self.rename_history_target = None;
                        }
                    });
                });
        }

        // Confirm Delete File
        if let Some(target) = self.confirm_delete_file.clone() {
            egui::Window::new("Delete File")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(format!("Delete '{target}'?"));
                    ui.horizontal(|ui| {
                        if ui.button(RichText::new("Delete").color(pal.red)).clicked() {
                            if let Some(root) = &self.open_project_root {
                                if let Ok(p) = safe_path(root, &target) {
                                    let _ = fs::remove_file(p);
                                    if self.current_file == target {
                                        self.current_file.clear();
                                        self.code_text.clear();
                                        self.saved_text.clear();
                                    }
                                    self.refresh_project_files();
                                }
                            }
                            self.confirm_delete_file = None;
                        }
                        if ui.button("Cancel").clicked() {
                            self.confirm_delete_file = None;
                        }
                    });
                });
        }

        // Activity Logs Dialog
        if self.show_logs_dlg {
            let mut open = true;
            egui::Window::new("Activity Logs")
                .open(&mut open)
                .collapsible(false)
                .default_size([560.0, 380.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ScrollArea::vertical().show(ui, |ui| {
                        for entry in &self.logs_cache {
                            let proj = entry["project"].as_str().unwrap_or("");
                            let action = entry["action"].as_str().unwrap_or("");
                            let ok = entry["ok"].as_bool().unwrap_or(true);
                            let detail = entry["detail"].as_str().unwrap_or("");
                            ui.horizontal(|ui| {
                                let col = if ok { pal.green } else { pal.red };
                                ui.label(RichText::new(if ok { "OK" } else { "ERR" }).size(11.0).color(col).strong());
                                ui.label(RichText::new(format!("[{proj}] {action}: {detail}")).size(12.5));
                            });
                        }
                    });
                });
            if !open {
                self.show_logs_dlg = false;
            }
        }

        // Edit History Dialog
        if self.show_edit_history {
            let mut open = true;
            let mut jump_req: Option<(String, usize)> = None;
            egui::Window::new("Edit History")
                .open(&mut open)
                .collapsible(false)
                .default_size([740.0, 440.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Filter:").size(12.0).color(pal.muted));
                        if ui.selectable_label(!self.edit_history_current_only, "All files").clicked() {
                            self.edit_history_current_only = false;
                            self.edit_history_idx = 0;
                        }
                        if !self.current_file.is_empty()
                            && ui.selectable_label(self.edit_history_current_only, format!("Current ({})", self.current_file)).clicked()
                        {
                            self.edit_history_current_only = true;
                            self.edit_history_idx = 0;
                        }
                    });
                    ui.separator();

                    let filtered: Vec<&EditHistoryEntry> = self
                        .edit_history
                        .iter()
                        .filter(|e| !self.edit_history_current_only || e.file == self.current_file)
                        .collect();

                    if filtered.is_empty() {
                        ui.add_space(24.0);
                        ui.vertical_centered(|ui| {
                            ui.label(RichText::new("No edits recorded yet.").size(13.0).color(pal.muted));
                            ui.label(RichText::new("Changes are recorded automatically whenever a file is saved.").size(11.5).color(pal.muted));
                        });
                    } else {
                        if self.edit_history_idx >= filtered.len() {
                            self.edit_history_idx = 0;
                        }
                        ui.columns(2, |cols| {
                            cols[0].set_min_width(240.0);
                            ScrollArea::vertical().id_salt("edit_hist_list").max_height(360.0).show(&mut cols[0], |ui| {
                                for (i, e) in filtered.iter().enumerate() {
                                    let selected = i == self.edit_history_idx;
                                    let fill = if selected { pal.surface_hover } else { Color32::TRANSPARENT };
                                    let resp = Frame::new()
                                        .fill(fill)
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::symmetric(8, 6))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new(&e.file).strong().size(12.5).color(pal.text));
                                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                    ui.label(RichText::new(format_rel_time(e.time)).size(11.0).color(pal.muted));
                                                });
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new(format!("Line {}", e.line)).size(11.5).color(pal.accent));
                                                if e.added > 0 {
                                                    ui.label(RichText::new(format!("+{}", e.added)).size(11.0).color(pal.green));
                                                }
                                                if e.removed > 0 {
                                                    ui.label(RichText::new(format!("-{}", e.removed)).size(11.0).color(pal.red));
                                                }
                                            });
                                        })
                                        .response
                                        .interact(Sense::click());
                                    if resp.clicked() {
                                        self.edit_history_idx = i;
                                    }
                                    ui.add_space(2.0);
                                }
                            });

                            let sel = filtered[self.edit_history_idx];
                            cols[1].horizontal(|ui| {
                                ui.label(RichText::new(format!("{}  ·  Line {}  ·  {}", sel.file, sel.line, format_rel_time(sel.time))).strong().size(12.5).color(pal.text));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui.button("Go to Line").clicked() {
                                        jump_req = Some((sel.file.clone(), sel.line));
                                    }
                                });
                            });
                            cols[1].separator();
                            ScrollArea::both().id_salt("edit_hist_diff").max_height(330.0).show(&mut cols[1], |ui| {
                                for line in &sel.diff {
                                    let (bg, col) = if line.starts_with('-') {
                                        (pal.diff_del_bg, pal.red)
                                    } else if line.starts_with('+') {
                                        (pal.diff_add_bg, pal.green)
                                    } else {
                                        (Color32::TRANSPARENT, pal.muted)
                                    };
                                    Frame::new().fill(bg).show(ui, |ui| {
                                        ui.label(RichText::new(line).font(FontId::monospace(12.0)).color(col));
                                    });
                                }
                            });
                        });
                    }
                });
            if let Some((file, line)) = jump_req {
                if self.current_file != file {
                    self.open_file(ctx, &file);
                }
                self.jump_to_line = Some(line);
                if self.view_mode == ViewMode::Pdf {
                    self.view_mode = ViewMode::Split;
                }
            }
            if !open {
                self.show_edit_history = false;
            }
        }

        // Insert Image Dialog
        if self.show_image_dlg {
            let mut open = true;
            egui::Window::new("Insert Figure")
                .open(&mut open)
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Image file:");
                        ui.add(TextEdit::singleline(&mut self.img_dlg_file).desired_width(180.0));
                        if ui.button("Browse & Upload").clicked() {
                            if let Some(p) = rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg", "pdf", "eps"]).pick_file() {
                                if let (Some(root), Ok(bytes)) = (&self.open_project_root, fs::read(&p)) {
                                    let fname = p.file_name().unwrap_or_default().to_string_lossy().to_string();
                                    if let Ok(rel) = save_asset(root, &fname, &bytes) {
                                        self.img_dlg_file = rel;
                                        self.refresh_project_files();
                                    }
                                }
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Width:");
                        ui.add(TextEdit::singleline(&mut self.img_dlg_width).desired_width(140.0));
                        ui.label("Position:");
                        ui.add(TextEdit::singleline(&mut self.img_dlg_pos).desired_width(60.0));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Caption:");
                        ui.add(TextEdit::singleline(&mut self.img_dlg_caption).desired_width(240.0));
                    });
                    ui.add_space(8.0);
                    if ui.button("Insert").clicked() && !self.img_dlg_file.trim().is_empty() {
                        ensure_package(&mut self.code_text, "graphicx");
                        let cap = if self.img_dlg_caption.trim().is_empty() {
                            String::new()
                        } else {
                            format!("\n  \\caption{{{}}}", self.img_dlg_caption.trim())
                        };
                        let snippet = format!(
                            "\\begin{{figure}}[{}]\n  \\centering\n  \\includegraphics[width={}]{{{}}}{}\n\\end{{figure}}\n",
                            self.img_dlg_pos.trim(),
                            self.img_dlg_width.trim(),
                            self.img_dlg_file.trim(),
                            cap
                        );
                        let c = insert_at_cursor(&mut self.code_text, self.cursor_range, &snippet);
                        self.cursor_range = Some((c, c));
                        self.show_image_dlg = false;
                    }
                });
            if !open {
                self.show_image_dlg = false;
            }
        }

        // Insert Table Dialog
        if self.show_table_dlg {
            let mut open = true;
            egui::Window::new("Insert Table")
                .open(&mut open)
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Rows:");
                        ui.add(egui::DragValue::new(&mut self.tbl_rows).range(1..=30));
                        ui.label("Cols:");
                        ui.add(egui::DragValue::new(&mut self.tbl_cols).range(1..=15));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Caption:");
                        ui.add(TextEdit::singleline(&mut self.tbl_caption).desired_width(220.0));
                    });
                    if ui.button("Insert").clicked() {
                        let col_spec = self.tbl_align.repeat(self.tbl_cols);
                        let header = (1..=self.tbl_cols).map(|c| format!("Col {c}")).collect::<Vec<_>>().join(" & ");
                        let row = vec!["cell"; self.tbl_cols].join(" & ");
                        let mut body = String::new();
                        for _ in 0..self.tbl_rows {
                            body.push_str(&format!("    {row} \\\\\n"));
                        }
                        let cap = if self.tbl_caption.trim().is_empty() {
                            String::new()
                        } else {
                            format!("  \\caption{{{}}}\n", self.tbl_caption.trim())
                        };
                        let snippet = format!(
                            "\\begin{{table}}[htbp]\n  \\centering\n{cap}  \\begin{{tabular}}{{{col_spec}}}\n    \\hline\n    {header} \\\\\n    \\hline\n{body}    \\hline\n  \\end{{tabular}}\n\\end{{table}}\n"
                        );
                        let c = insert_at_cursor(&mut self.code_text, self.cursor_range, &snippet);
                        self.cursor_range = Some((c, c));
                        self.show_table_dlg = false;
                    }
                });
            if !open {
                self.show_table_dlg = false;
            }
        }

        // NN Diagram Dialog
        if self.show_nn_dlg {
            let mut open = true;
            egui::Window::new("Neural Network Diagram (PlotNeuralNet)")
                .open(&mut open)
                .collapsible(false)
                .default_size([460.0, 320.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Name:");
                        ui.add(TextEdit::singleline(&mut self.nn_name).desired_width(150.0));
                        ui.label("Caption:");
                        ui.add(TextEdit::singleline(&mut self.nn_caption).desired_width(180.0));
                    });
                    ui.add(
                        TextEdit::multiline(&mut self.nn_spec)
                            .font(FontId::monospace(12.5))
                            .desired_rows(10)
                            .desired_width(440.0),
                    );
                    ui.add_space(6.0);
                    let btn = egui::Button::new(if self.nn_busy { "Building..." } else { "Build & Insert" });
                    if ui.add_enabled(!self.nn_busy, btn).clicked() {
                        if let Some(root) = self.open_project_root.clone() {
                            self.nn_busy = true;
                            let name = self.nn_name.clone();
                            let spec = self.nn_spec.clone();
                            let caption = self.nn_caption.clone();
                            let tx = self.bg_tx.clone();
                            let ctx_clone = ctx.clone();
                            thread::spawn(move || {
                                let res = make_diagram(&root, &name, &spec)
                                    .map(|v| (v["pdf"].as_str().unwrap_or("diagrams/network.pdf").to_string(), caption));
                                let _ = tx.send(BgResult::DiagramBuilt(res));
                                ctx_clone.request_repaint();
                            });
                        }
                    }
                });
            if !open {
                self.show_nn_dlg = false;
            }
        }

        // Symbols, Structures & Formulas Picker Dialog
        if self.show_symbols_dlg {
            let mut open = true;
            egui::Window::new("LaTeX Symbols, Structures & Formulas")
                .open(&mut open)
                .collapsible(false)
                .default_size([520.0, 400.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        for (idx, name) in ["Structures", "Formulas", "Greek & Sets", "Operators"].into_iter().enumerate() {
                            let active = self.symbols_tab == idx as u8;
                            if ui.selectable_label(active, RichText::new(name).strong()).clicked() {
                                self.symbols_tab = idx as u8;
                            }
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.checkbox(&mut self.symbols_auto_math, "Auto $...$")
                                .on_hover_text("Wrap in $...$ or \\[...\\] when cursor is outside math mode");
                        });
                    });
                    ui.separator();
                    let auto_math = self.symbols_auto_math;
                    ScrollArea::vertical().id_salt("symbols_picker_scroll").max_height(320.0).show(ui, |ui| {
                        match self.symbols_tab {
                            0 => {
                                for grp in MATH_STRUCTURE_GROUPS {
                                    ui.add_space(4.0);
                                    ui.label(RichText::new(*grp).size(11.0).strong().color(pal.muted));
                                    ui.horizontal_wrapped(|ui| {
                                        for t in MATH_STRUCTURES.iter().filter(|t| t.group == *grp) {
                                            if ui.button(t.label).on_hover_text(t.latex).clicked() {
                                                self.insert_math_snippet(t.pkgs, t.latex, t.display_block, t.standalone_env, auto_math);
                                            }
                                        }
                                    });
                                }
                            }
                            1 => {
                                ui.add_space(2.0);
                                for t in MATH_FORMULAS {
                                    let btn = egui::Button::new(
                                        RichText::new(format!("{}   ·   {}", t.label, t.preview)).size(12.5).color(pal.text),
                                    )
                                    .min_size(Vec2::new(ui.available_width().max(200.0), 26.0));
                                    if ui.add(btn).on_hover_text(t.latex).clicked() {
                                        self.insert_math_snippet(t.pkgs, t.latex, t.display_block, t.standalone_env, true);
                                    }
                                    ui.add_space(2.0);
                                }
                            }
                            2 => {
                                for (heading, list, pkgs) in [
                                    ("LOWERCASE GREEK", MATH_GREEK_LOWER, &[][..]),
                                    ("UPPERCASE GREEK", MATH_GREEK_UPPER, &[][..]),
                                    ("NUMBER SETS", MATH_SETS, &["amssymb"][..]),
                                ] {
                                    ui.add_space(4.0);
                                    ui.label(RichText::new(heading).size(11.0).strong().color(pal.muted));
                                    ui.horizontal_wrapped(|ui| {
                                        for (lbl, tex) in list {
                                            if ui.button(*lbl).on_hover_text(*tex).clicked() {
                                                self.insert_math_snippet(pkgs, tex, false, false, auto_math);
                                            }
                                        }
                                    });
                                }
                            }
                            _ => {
                                for (heading, list) in [
                                    ("RELATIONS & OPERATORS", MATH_OPERATORS),
                                    ("ARROWS & GEOMETRY", MATH_ARROWS),
                                ] {
                                    ui.add_space(4.0);
                                    ui.label(RichText::new(heading).size(11.0).strong().color(pal.muted));
                                    ui.horizontal_wrapped(|ui| {
                                        for (lbl, tex) in list {
                                            if ui.button(*lbl).on_hover_text(*tex).clicked() {
                                                self.insert_math_snippet(&[], tex, false, false, auto_math);
                                            }
                                        }
                                    });
                                }
                            }
                        }
                    });
                });
            if !open {
                self.show_symbols_dlg = false;
            }
        }

        // Help Me Write Dialog
        if self.show_hw_dlg {
            let mut open = true;
            egui::Window::new("Help me write (Ctrl+K)")
                .open(&mut open)
                .collapsible(false)
                .default_size([440.0, 220.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.add(
                        TextEdit::singleline(&mut self.hw_prompt)
                            .hint_text("e.g., Write an abstract summarizing the methodology...")
                            .desired_width(420.0),
                    );
                    ui.add_space(6.0);
                    let gen_btn = egui::Button::new(if self.hw_busy { "Writing..." } else { "Generate" });
                    if ui.add_enabled(!self.hw_busy && !self.hw_prompt.trim().is_empty(), gen_btn).clicked() {
                        self.start_help_me_write(ctx);
                    }
                    if let Some(res) = self.hw_result.clone() {
                        ui.separator();
                        ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                            ui.label(RichText::new(&res).font(FontId::monospace(12.5)));
                        });
                        ui.horizontal(|ui| {
                            if ui.button("Insert / Replace").clicked() {
                                self.push_undo();
                                let c = insert_at_cursor(&mut self.code_text, self.cursor_range, &res);
                                self.after_edit(c);
                                self.save_current_file();
                                self.show_hw_dlg = false;
                            }
                            if ui.button("Discard").clicked() {
                                self.hw_result = None;
                            }
                        });
                    }
                });
            if !open {
                self.show_hw_dlg = false;
            }
        }

        // Google Drive Live Sync & Share Dialog
        if self.show_share_dlg {
            let mut open = true;
            egui::Window::new("Cloud Live Sync & Share")
                .open(&mut open)
                .collapsible(false)
                .default_size([480.0, 360.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    // Folder sync (OneDrive / Google Drive Desktop / Shared Folder) — works immediately without OAuth
                    Frame::new()
                        .fill(pal.surface)
                        .stroke(Stroke::new(1.0, pal.line))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.label(RichText::new("Instant Folder Sync (OneDrive / Google Drive Desktop / Shared)").strong().color(pal.text));
                            let cur_local = self.open_project_root.as_ref()
                                .map(|r| load_drive_meta(r)["local_sync_dir"].as_str().unwrap_or("").to_string())
                                .unwrap_or_default();
                            if !cur_local.is_empty() {
                                ui.label(RichText::new(format!("Linked: {cur_local}")).size(12.0).color(pal.green));
                            }
                            ui.horizontal(|ui| {
                                if ui.button("Auto-Detect Google Drive").on_hover_text("Find Google Drive for Desktop automatically").clicked() {
                                    if let (Some(root), Some(proj)) = (&self.open_project_root, &self.open_project) {
                                        if let Some(drive_root) = detect_google_drive_root() {
                                            let dest = drive_root.join("inkTeX Projects").join(proj);
                                            if fs::create_dir_all(&dest).is_ok() {
                                                let mut meta = load_drive_meta(root);
                                                meta["local_sync_dir"] = json!(dest.to_string_lossy().to_string());
                                                let _ = fs::write(root.join(".gdrive.json"), meta.to_string());
                                                self.drive_msg = format!("Linked to {}", dest.display());
                                                self.trigger_drive_sync(ctx);
                                            }
                                        } else {
                                            self.drive_msg = "Google Drive Desktop folder not found (checked G:\\My Drive, H:\\My Drive, %USERPROFILE%\\Google Drive).".into();
                                        }
                                    }
                                }
                                if ui.button("Pick Sync Folder...").clicked() {
                                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                        if let Some(root) = &self.open_project_root {
                                            let mut meta = load_drive_meta(root);
                                            meta["local_sync_dir"] = json!(dir.to_string_lossy().to_string());
                                            let _ = fs::write(root.join(".gdrive.json"), meta.to_string());
                                            self.trigger_drive_sync(ctx);
                                        }
                                    }
                                }
                                if !cur_local.is_empty() && ui.button("Unlink").clicked() {
                                    if let Some(root) = &self.open_project_root {
                                        let mut meta = load_drive_meta(root);
                                        if let Some(obj) = meta.as_object_mut() {
                                            obj.remove("local_sync_dir");
                                        }
                                        let _ = fs::write(root.join(".gdrive.json"), meta.to_string());
                                    }
                                }
                                if !cur_local.is_empty() {
                                    ui.checkbox(&mut self.live_sync, "Live Auto-Sync (12s)");
                                }
                            });
                        });

                    ui.add_space(8.0);
                    ui.label(RichText::new("Google Drive Cloud API (OAuth)").strong().color(pal.text));
                    if self.google_signed_in_email.is_none() {
                        ui.label(RichText::new("Sign in with Google OAuth to sync & share directly via Google Drive API.").color(pal.amber));
                        ui.horizontal(|ui| {
                            if ui.button("Import client_secret.json & Sign In...").on_hover_text("Select a Google Cloud OAuth Desktop JSON file").clicked() {
                                if let Some(path) = rfd::FileDialog::new().add_filter("JSON", &["json"]).pick_file() {
                                    if let Ok(raw) = fs::read_to_string(&path) {
                                        match parse_google_client_json(&raw) {
                                            Ok((cid, csec)) => {
                                                self.oauth_client_id = cid.clone();
                                                self.oauth_client_secret = csec.clone();
                                                self.start_google_login(ctx, cid, csec);
                                            }
                                            Err(e) => self.drive_msg = e,
                                        }
                                    }
                                }
                            }
                            if ui.button("Open Settings & Google Login").clicked() {
                                self.show_share_dlg = false;
                                self.show_profile_dlg = true;
                            }
                        });
                    } else {
                        ui.horizontal(|ui| {
                            let sync_btn = egui::Button::new(RichText::new(if self.drive_syncing { "Syncing..." } else { "Sync Now" }).color(Color32::WHITE)).fill(pal.accent);
                            if ui.add_enabled(!self.drive_syncing, sync_btn).clicked() {
                                self.trigger_drive_sync(ctx);
                            }
                            ui.checkbox(&mut self.live_sync, "Live Auto-Sync (every 12s)");
                        });
                        if !self.drive_share_url.is_empty() {
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label("Drive Folder:");
                                ui.add(TextEdit::singleline(&mut self.drive_share_url).desired_width(270.0));
                                if ui.small_button("Copy").clicked() {
                                    ctx.copy_text(self.drive_share_url.clone());
                                    self.set_status("Copied Drive link", false);
                                }
                            });
                        }
                        ui.separator();
                        ui.label(RichText::new("Share with Collaborator").strong().color(pal.text));
                        ui.horizontal(|ui| {
                            ui.add(TextEdit::singleline(&mut self.drive_collab_email).hint_text("collaborator@gmail.com (or blank for link)").desired_width(220.0));
                            egui::ComboBox::from_id_salt("drive_role")
                                .selected_text(if self.drive_collab_role == "writer" { "Can Edit" } else { "View Only" })
                                .width(90.0)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut self.drive_collab_role, "writer".into(), "Can Edit");
                                    ui.selectable_value(&mut self.drive_collab_role, "reader".into(), "View Only");
                                });
                            if ui.button("Share").clicked() {
                                if self.drive_folder_id.is_empty() {
                                    self.drive_msg = "Click Sync Now first to create the Drive folder.".into();
                                } else {
                                    let fid = self.drive_folder_id.clone();
                                    let em = self.drive_collab_email.clone();
                                    let role = self.drive_collab_role.clone();
                                    let tx = self.bg_tx.clone();
                                    let ctx_c = ctx.clone();
                                    thread::spawn(move || {
                                        let res = share_drive_folder(&fid, &em, &role);
                                        let _ = tx.send(BgResult::DriveShared(res));
                                        ctx_c.request_repaint();
                                    });
                                }
                            }
                        });
                        ui.separator();
                        ui.label(RichText::new("Connect to a Collaborator's Shared Folder").strong().color(pal.text));
                        ui.horizontal(|ui| {
                            ui.add(TextEdit::singleline(&mut self.drive_link_input).hint_text("Paste Google Drive folder URL or ID...").desired_width(290.0));
                            if ui.button("Connect & Pull").clicked() {
                                if let Some(root) = &self.open_project_root {
                                    match link_drive_folder(root, &self.drive_link_input) {
                                        Ok(fid) => {
                                            self.drive_folder_id = fid;
                                            self.trigger_drive_sync(ctx);
                                        }
                                        Err(e) => self.drive_msg = e,
                                    }
                                }
                            }
                        });
                    }
                    if !self.drive_msg.is_empty() {
                        ui.add_space(6.0);
                        ui.label(RichText::new(&self.drive_msg).size(12.0).color(pal.muted));
                    }
                });
            if !open {
                self.show_share_dlg = false;
            }
        }
    }
}

fn find_compiler_desc() -> String {
    match crate::backend::find_compiler("main.tex") {
        Some((p, _)) => p.to_string_lossy().to_string(),
        None => "Built-in Tectonic (downloaded on first compile)".into(),
    }
}

/// Custom-painted geometric line chevron (no 3D emojis, no play/pause triangle look).
const LOGIN_SKIPPED: &str = "login_skipped";
const TEXT_SCALE_ID: &str = "ui_text_scale";
const ICON_SCALE_ID: &str = "ui_icon_scale";
const TEXT_SIZES: [(&str, f32); 4] = [("Small", 0.9), ("Default", 1.0), ("Large", 1.1), ("Extra large", 1.2)];
const ICON_SIZES: [(&str, f32); 3] = [("Small", 0.8), ("Medium", 1.0), ("Large", 1.3)];

/// Which provider a copied API key belongs to, by its well-known prefix.
fn key_kind(s: &str) -> Option<&'static str> {
    let s = s.trim();
    if s.len() < 20 || s.contains(char::is_whitespace) {
        None
    } else if s.starts_with("sk-ant-") {
        Some("claude")
    } else if s.starts_with("AIza") || s.starts_with("AQ.") {
        Some("gemini")
    } else {
        None
    }
}

/// Run a console tool without flashing a console window (the app is a GUI-subsystem exe).
fn quiet_cmd(program: &str) -> std::process::Command {
    use std::os::windows::process::CommandExt;
    let mut c = std::process::Command::new(program);
    c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    c
}

fn read_clipboard() -> String {
    quiet_cmd("powershell")
        .args(["-NoProfile", "-Command", "Get-Clipboard"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

fn open_url(url: &str) {
    let _ = quiet_cmd("cmd").args(["/C", "start", "", url]).spawn();
}

/// Full-width sign-in row: brand letter badge, label, and a status on the right.
#[allow(clippy::too_many_arguments)]
fn provider_button(ui: &mut Ui, pal: ThemePalette, w: f32, letter: &str, brand: Color32, label: &str, status: &str, connected: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 44.0), if connected { Sense::hover() } else { Sense::click() });
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, !connected, label));
    let hovered = resp.hovered() && !connected;
    let fill = if hovered { pal.surface_hover } else { pal.glass_card_color() };
    let border = if connected { pal.green.gamma_multiply(0.7) } else if hovered { pal.accent.gamma_multiply(0.6) } else { pal.line };
    let p = ui.painter();
    p.rect(rect, 10.0, fill, Stroke::new(1.0, border), egui::StrokeKind::Inside);
    let badge = egui::pos2(rect.left() + 26.0, rect.center().y);
    p.circle_filled(badge, 12.0, brand);
    p.text(badge, egui::Align2::CENTER_CENTER, letter, FontId::proportional(13.0), Color32::WHITE);
    p.text(egui::pos2(rect.left() + 48.0, rect.center().y), egui::Align2::LEFT_CENTER, label, FontId::proportional(14.0), pal.text);
    if !status.is_empty() {
        let color = if connected { pal.green } else { pal.muted };
        p.text(egui::pos2(rect.right() - 14.0, rect.center().y), egui::Align2::RIGHT_CENTER, status, FontId::proportional(11.5), color);
    }
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

#[cfg(test)]
mod login_tests {
    use super::key_kind;

    #[test]
    fn detects_key_provider_by_prefix() {
        assert_eq!(key_kind("sk-ant-api03-abcdefghijklmnop"), Some("claude"));
        assert_eq!(key_kind("AIzaSyAbcdefghijklmnopqrstu"), Some("gemini"));
        assert_eq!(key_kind("AQ.Abcdefghijklmnopqrstuvw"), Some("gemini"));
        assert_eq!(key_kind("sk-ant-short"), None);
        assert_eq!(key_kind("just some copied sentence here"), None);
        assert_eq!(key_kind("sk-ant-api03 with spaces in it"), None);
    }
}

const HOME_SEARCH_HINT: &str = "Search projects";
const AUTOFIX_ID: &str = "ai_autofix";
const AUTO_APPLY_ID: &str = "ai_auto_apply";
const AUTO_DEBUG_ID: &str = "ai_auto_debug";
const AUTOFIX_MAX: u8 = 3;
const PINNED_ID: &str = "pinned_projects";

/// Search field: solid fill, visible border with an accent focus ring, magnifier, clear button and a Ctrl+F hint.
fn search_box(ui: &mut Ui, pal: ThemePalette, text: &mut String, hint: &str, width: f32, height: f32) -> egui::Response {
    let id = egui::Id::unique(("search_box", hint));
    let focused = ui.memory(|m| m.has_focus(id));
    let border = if focused { Stroke::new(1.5, pal.accent) } else { Stroke::new(1.0, pal.line) };
    Frame::new()
        .fill(pal.panel)
        .stroke(border)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin { left: 34, right: 8, top: 0, bottom: 0 })
        .show(ui, |ui| {
            ui.set_height(height - 2.0);
            ui.set_width(width - 42.0);
            ui.horizontal_centered(|ui| {
                let trailing = if text.is_empty() { 56.0 } else { 26.0 };
                let resp = ui.add(
                    TextEdit::singleline(text)
                        .id(id)
                        .hint_text(hint)
                        .frame(Frame::NONE)
                        .font(FontId::proportional(14.0))
                        .desired_width(width - 42.0 - trailing),
                );
                // magnifier in the left padding
                let c = egui::pos2(resp.rect.left() - 19.0, resp.rect.center().y - 1.0);
                let st = Stroke::new(1.5, if focused { pal.accent } else { pal.muted });
                ui.painter().circle_stroke(c, 5.5, st);
                ui.painter().line_segment([c + Vec2::splat(4.0), c + Vec2::splat(8.0)], st);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if !text.is_empty() {
                        if ui.add(egui::Button::new(RichText::new("×").size(16.0).color(pal.muted)).frame(false)).on_hover_text("Clear search").clicked() {
                            text.clear();
                            ui.memory_mut(|m| m.request_focus(id));
                        }
                    } else if !focused {
                        ui.label(RichText::new(" Ctrl+F ").size(11.0).color(pal.muted).background_color(pal.surface));
                    }
                });
                resp
            })
            .inner
        })
        .inner
}

/// A captioned group of ribbon commands (like Word's "Font" or "Paragraph"), followed by a divider.
fn ribbon_group(ui: &mut Ui, pal: ThemePalette, caption: &str, add: impl FnOnce(&mut Ui)) {
    ui.vertical(|ui| {
        ui.horizontal_wrapped(add);
        ui.label(RichText::new(caption).size(10.5).color(pal.muted));
    });
    ui.separator();
}

const SORT_NAME: u8 = 0;
const SORT_DATE: u8 = 1;
const SORT_BUILDS: u8 = 2;

fn sort_label(k: u8) -> &'static str {
    match k {
        SORT_NAME => "Name",
        SORT_DATE => "Date modified",
        _ => "Builds",
    }
}

/// (name, modified unix secs, build count); ties fall back to name so the order is stable.
fn sort_projects(items: &mut [(String, u64, usize)], key: u8, asc: bool) {
    items.sort_by(|a, b| {
        let by_name = a.0.to_lowercase().cmp(&b.0.to_lowercase());
        let o = match key {
            SORT_NAME => by_name,
            SORT_DATE => a.1.cmp(&b.1).then(by_name),
            _ => a.2.cmp(&b.2).then(by_name),
        };
        if asc { o } else { o.reverse() }
    });
}

/// List-view column rects: Name 55%, Date modified 25%, Builds the rest (minus room for the hover Delete).
fn list_col(row: egui::Rect, i: usize) -> egui::Rect {
    let w = row.width();
    let (a, b) = match i {
        0 => (0.0, 0.55),
        1 => (0.55, 0.80),
        _ => (0.80, 1.0),
    };
    let left = row.left() + w * a;
    let right = if i == 2 { row.left() + w * b - 80.0 } else { row.left() + w * b };
    egui::Rect::from_x_y_ranges(left..=right.max(left), row.y_range())
}

#[cfg(test)]
mod home_sort_tests {
    use super::*;

    #[test]
    fn sorts_by_each_key_and_direction() {
        let mut v = vec![("beta".to_string(), 30, 1), ("Alpha".to_string(), 10, 5), ("gamma".to_string(), 20, 1)];
        sort_projects(&mut v, SORT_NAME, true);
        assert_eq!(v.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["Alpha", "beta", "gamma"]);
        sort_projects(&mut v, SORT_DATE, false);
        assert_eq!(v.iter().map(|x| x.1).collect::<Vec<_>>(), [30, 20, 10]);
        sort_projects(&mut v, SORT_BUILDS, true);
        assert_eq!(v.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["beta", "gamma", "Alpha"]);
    }
}

#[cfg(test)]
mod math_mode_tests {
    use super::*;

    #[test]
    fn math_mode_detection_handles_delimiters_and_comments() {
        assert!(!is_in_math_mode("Plain prose ", 12));
        assert!(is_in_math_mode("Area $x + ", 10));
        assert!(!is_in_math_mode("Area $x$ prose ", 15));
        assert!(!is_in_math_mode("Price is \\$100 ", 15));
        assert!(!is_in_math_mode("% $ignored\nprose ", 18));
        assert!(is_in_math_mode("See \\[ a + ", 11));
        assert!(!is_in_math_mode("See \\[ a \\] prose ", 18));
        assert!(is_in_math_mode("\\begin{equation}\n a + ", 22));
        assert!(!is_in_math_mode("\\begin{equation}\n a\n\\end{equation}\nprose ", 41));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum WinBtn {
    Min,
    Max,
    Restore,
    Close,
}

/// Caption button for the frameless window, painted (no glyph-font dependency), Windows-sized.
fn window_button(ui: &mut Ui, kind: WinBtn, pal: ThemePalette) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(46.0, ui.available_height()), Sense::click());
    let label = match kind {
        WinBtn::Min => "Minimize",
        WinBtn::Max => "Maximize",
        WinBtn::Restore => "Restore",
        WinBtn::Close => "Close",
    };
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label));
    let (bg, fg) = match (kind, resp.hovered()) {
        (WinBtn::Close, true) => (Color32::from_rgb(196, 43, 28), Color32::WHITE),
        (_, true) => (pal.surface_hover, pal.text),
        _ => (Color32::TRANSPARENT, pal.muted),
    };
    let p = ui.painter();
    p.rect_filled(rect, 0.0, bg);
    let c = rect.center();
    let st = Stroke::new(1.0, fg);
    let s = 5.0;
    match kind {
        WinBtn::Min => {
            p.line_segment([egui::pos2(c.x - s, c.y), egui::pos2(c.x + s, c.y)], st);
        }
        WinBtn::Max => {
            p.rect_stroke(egui::Rect::from_center_size(c, Vec2::splat(2.0 * s)), 1.0, st, egui::StrokeKind::Inside);
        }
        WinBtn::Restore => {
            let back = egui::Rect::from_center_size(c + Vec2::new(2.0, -2.0), Vec2::splat(2.0 * s - 2.0));
            let front = egui::Rect::from_center_size(c + Vec2::new(-1.0, 1.0), Vec2::splat(2.0 * s - 2.0));
            p.rect_stroke(back, 1.0, st, egui::StrokeKind::Inside);
            p.rect_filled(front, 1.0, if bg == Color32::TRANSPARENT { pal.panel } else { bg });
            p.rect_stroke(front, 1.0, st, egui::StrokeKind::Inside);
        }
        WinBtn::Close => {
            p.line_segment([c + Vec2::new(-s, -s), c + Vec2::new(s, s)], st);
            p.line_segment([c + Vec2::new(-s, s), c + Vec2::new(s, -s)], st);
        }
    }
    resp
}

/// Frameless window: thin border plus edge/corner resize (winit gives an undecorated window no resize borders).
fn window_edges(ctx: &egui::Context, pal: ThemePalette) {
    use egui::{CursorIcon as C, ResizeDirection as D};
    if ctx.input(|i| i.viewport().maximized.unwrap_or(false) || i.viewport().fullscreen.unwrap_or(false)) {
        return;
    }
    let screen = ctx.content_rect();
    ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("win_border")))
        .rect_stroke(screen, 0.0, Stroke::new(1.0, pal.line), egui::StrokeKind::Inside);

    let Some(pos) = ctx.input(|i| i.pointer.hover_pos()) else { return };
    const M: f32 = 5.0;
    let (l, r) = (pos.x - screen.left() < M, screen.right() - pos.x < M);
    let (t, b) = (pos.y - screen.top() < M, screen.bottom() - pos.y < M);
    let (dir, icon) = match (l, r, t, b) {
        (true, _, true, _) => (D::NorthWest, C::ResizeNorthWest),
        (_, true, true, _) => (D::NorthEast, C::ResizeNorthEast),
        (true, _, _, true) => (D::SouthWest, C::ResizeSouthWest),
        (_, true, _, true) => (D::SouthEast, C::ResizeSouthEast),
        (true, _, _, _) => (D::West, C::ResizeWest),
        (_, true, _, _) => (D::East, C::ResizeEast),
        (_, _, true, _) => (D::North, C::ResizeNorth),
        (_, _, _, true) => (D::South, C::ResizeSouth),
        _ => return,
    };
    ctx.set_cursor_icon(icon);
    if ctx.input(|i| i.pointer.primary_pressed()) {
        ctx.send_viewport_cmd(egui::ViewportCommand::BeginResize(dir));
    }
}

fn detect_google_drive_root() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = ["G:\\My Drive", "H:\\My Drive", "E:\\My Drive", "D:\\My Drive"]
        .into_iter()
        .map(PathBuf::from)
        .collect();
    if let Ok(home) = std::env::var("USERPROFILE") {
        let h = PathBuf::from(home);
        candidates.push(h.join("Google Drive").join("My Drive"));
        candidates.push(h.join("Google Drive"));
        candidates.push(h.join("My Drive"));
    }
    candidates.into_iter().find(|p| p.is_dir())
}

/// Like `ui.put`, but left-aligned and vertically centred (ui.put centres horizontally).
fn put_left(ui: &mut Ui, rect: egui::Rect, w: impl egui::Widget) -> egui::Response {
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Center)), |ui| ui.add(w)).inner
}

/// Document glyph with a folded corner, used by the home list and tile views.
fn paint_file_icon(painter: &egui::Painter, rect: egui::Rect, color: Color32, label: Option<&str>) {
    let fold = rect.width() * 0.3;
    let body = [
        rect.left_top(),
        egui::pos2(rect.right() - fold, rect.top()),
        egui::pos2(rect.right(), rect.top() + fold),
        rect.right_bottom(),
        rect.left_bottom(),
    ];
    painter.add(egui::Shape::convex_polygon(body.to_vec(), color.gamma_multiply(0.18), Stroke::new(1.0, color.gamma_multiply(0.8))));
    painter.line_segment([egui::pos2(rect.right() - fold, rect.top()), egui::pos2(rect.right() - fold, rect.top() + fold)], Stroke::new(1.0, color.gamma_multiply(0.8)));
    painter.line_segment([egui::pos2(rect.right() - fold, rect.top() + fold), egui::pos2(rect.right(), rect.top() + fold)], Stroke::new(1.0, color.gamma_multiply(0.8)));
    if let Some(t) = label {
        painter.text(
            egui::pos2(rect.center().x, rect.bottom() - rect.height() * 0.3),
            egui::Align2::CENTER_CENTER,
            t,
            FontId::monospace((rect.width() * 0.26).max(7.0)),
            color,
        );
    }
}

fn pop_bar_button(ui: &mut Ui, pal: ThemePalette, label: &str, size_px: f32, active: bool, text_color: Color32) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(label.to_string(), FontId::proportional(size_px), text_color);
    let size = galley.size() + Vec2::new(14.0, 6.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();
    let pop = ui.ctx().animate_bool_responsive(resp.id.with("pop_btn"), hovered);
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let lift = -1.5 * pop;
        if active && pop <= 0.01 {
            ui.painter().rect_filled(rect, CornerRadius::same(6), pal.surface_hover);
        }
        if pop > 0.01 {
            let shadow = rect.translate(Vec2::new(0.0, 1.5));
            ui.painter().rect_filled(shadow, CornerRadius::same(6), Color32::from_black_alpha((32.0 * pop) as u8));
            let pill = rect.translate(Vec2::new(0.0, lift));
            ui.painter().rect(
                pill,
                CornerRadius::same(6),
                pal.surface_hover,
                Stroke::new(1.0, pal.accent.gamma_multiply(0.5 * pop)),
                egui::StrokeKind::Inside,
            );
        }
        let text_pos = rect.translate(Vec2::new(0.0, lift)).center() - galley.size() * 0.5;
        ui.painter().galley(text_pos, galley, text_color);
    }
    resp
}

fn top_menu_button(ui: &mut Ui, pal: ThemePalette, label: &str, add_contents: impl FnOnce(&mut Ui)) {
    let resp = pop_bar_button(ui, pal, label, 13.0, false, pal.text);
    egui::Popup::menu(&resp)
        .frame(pal.glass_menu_frame())
        .show(|ui| {
            paint_frosted_menu_bg(ui, pal);
            add_contents(ui);
        });
}

fn paint_chevron(ui: &Ui, rect: egui::Rect, expanded: bool, color: Color32) {
    let c = rect.center();
    let stroke = Stroke::new(1.5, color);
    let pts = if expanded {
        // Downward chevron (⌄)
        [
            egui::pos2(c.x - 3.5, c.y - 2.0),
            egui::pos2(c.x, c.y + 2.0),
            egui::pos2(c.x + 3.5, c.y - 2.0),
        ]
    } else {
        // Rightward chevron (›)
        [
            egui::pos2(c.x - 2.0, c.y - 3.5),
            egui::pos2(c.x + 2.0, c.y),
            egui::pos2(c.x - 2.0, c.y + 3.5),
        ]
    };
    ui.painter().line_segment([pts[0], pts[1]], stroke);
    ui.painter().line_segment([pts[1], pts[2]], stroke);
}

fn apple_ease_out(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

fn apple_anim(ctx: &egui::Context, id: impl std::hash::Hash + std::fmt::Debug, open: bool, secs: f32) -> f32 {
    apple_ease_out(ctx.animate_value_with_time(egui::Id::unique(id), if open { 1.0 } else { 0.0 }, secs))
}

/// Isolate a side panel's interior from expanding its parent `Panel` width across frames.
fn isolated_panel_body(ui: &mut Ui, id_salt: &str, add_contents: impl FnOnce(&mut Ui)) {
    let rect = ui.available_rect_before_wrap();
    ui.advance_cursor_after_rect(rect);
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(id_salt)
            .max_rect(rect)
            .layout(Layout::top_down(Align::Min)),
    );
    child.shrink_clip_rect(rect);
    add_contents(&mut child);
}

/// Crisp vector left-sidebar expand/collapse toggle button (bar + `<` / `>` chevron).
fn sidebar_toggle_button(ui: &mut Ui, pal: ThemePalette, expanded: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if resp.hovered() { pal.surface_hover } else { pal.surface };
        let border = if resp.hovered() { pal.accent } else { pal.line };
        let icon_col = if resp.hovered() { pal.text } else { pal.muted };
        p.rect(rect, CornerRadius::same(5), bg, Stroke::new(1.0, border), egui::StrokeKind::Inside);

        let c = rect.center();
        let stroke = Stroke::new(1.5, icon_col);
        // Left vertical sidebar edge indicator
        p.line_segment(
            [egui::pos2(c.x - 5.0, c.y - 4.5), egui::pos2(c.x - 5.0, c.y + 4.5)],
            stroke,
        );
        // Directional chevron: `<` when expanded (collapse), `>` when collapsed (expand)
        let (tip_x, tail_x) = if expanded { (c.x - 0.5, c.x + 3.5) } else { (c.x + 4.0, c.x) };
        p.line_segment([egui::pos2(tail_x, c.y - 3.5), egui::pos2(tip_x, c.y)], stroke);
        p.line_segment([egui::pos2(tip_x, c.y), egui::pos2(tail_x, c.y + 3.5)], stroke);
    }
    resp
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| ((x as f32) + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()), mix(a.a(), b.a()))
}

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{} KB", (bytes + 512) / 1024)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn strip_history_ts(name: &str) -> &str {
    name.split_once('-').map_or(name, |(_, rest)| rest)
}

fn nearest_pdf_char(chars: &[PdfChar], pt_x: f32, pt_y: f32) -> Option<usize> {
    if chars.is_empty() {
        return None;
    }
    if let Some(exact) = chars.iter().position(|c| pt_x >= c.x0 - 2.0 && pt_x <= c.x1 + 2.0 && pt_y >= c.y0 - 2.0 && pt_y <= c.y1 + 2.0) {
        return Some(exact);
    }
    chars
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let da = ((pt_x - (a.x0 + a.x1) * 0.5).powi(2)) + ((pt_y - (a.y0 + a.y1) * 0.5) * 2.5).powi(2);
            let db = ((pt_x - (b.x0 + b.x1) * 0.5).powi(2)) + ((pt_y - (b.y0 + b.y1) * 0.5) * 2.5).powi(2);
            da.total_cmp(&db)
        })
        .map(|(i, _)| i)
}

fn extract_selected_pdf_text(chars: &[PdfChar], a: usize, b: usize) -> String {
    if chars.is_empty() {
        return String::new();
    }
    let lo = a.min(b).min(chars.len() - 1);
    let hi = a.max(b).min(chars.len() - 1);
    let mut out = String::new();
    let mut prev: Option<&PdfChar> = None;
    for ch in &chars[lo..=hi] {
        if let Some(p) = prev {
            let p_mid = (p.y0 + p.y1) * 0.5;
            let c_mid = (ch.y0 + ch.y1) * 0.5;
            let p_h = (p.y1 - p.y0).max(6.0);
            if (c_mid - p_mid).abs() > p_h * 0.65 {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
            } else if ch.x0 - p.x1 > p_h * 0.22
                && !out.ends_with(char::is_whitespace)
                && !ch.text.starts_with(char::is_whitespace)
            {
                out.push(' ');
            }
        }
        out.push_str(&ch.text);
        prev = Some(ch);
    }
    out.trim().to_string()
}

/// Strip LaTeX commands from one source line so plain prose phrases can match PDF text.
fn plain_latex_line(line: &str) -> String {
    let s = line.split('%').next().unwrap_or("");
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            while let Some(&nc) = chars.peek() {
                if nc.is_ascii_alphabetic() || nc == '*' {
                    chars.next();
                } else {
                    break;
                }
            }
            if matches!(chars.peek(), Some('{')) {
                out.push(' ');
            }
        } else if matches!(c, '{' | '}' | '[' | ']' | '$' | '~') {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn find_phrase_in_pdf_pages(pages: &[PdfPageView], cleaned: &str) -> Option<(usize, f32, f32, f32, f32)> {
    let words: Vec<&str> = cleaned.split_whitespace().filter(|w| w.len() >= 3).collect();
    if words.is_empty() {
        return None;
    }
    let query = words[..words.len().min(4)].join(" ");
    if query.len() < 4 {
        return None;
    }
    for (pidx, page) in pages.iter().enumerate() {
        if page.chars.is_empty() {
            continue;
        }
        let mut norm = String::new();
        let mut span_idx: Vec<usize> = Vec::new();
        let mut prev: Option<&PdfChar> = None;
        for (i, ch) in page.chars.iter().enumerate() {
            if let Some(p) = prev {
                let p_h = (p.y1 - p.y0).max(6.0);
                let nl = ((ch.y0 + ch.y1) * 0.5 - (p.y0 + p.y1) * 0.5).abs() > p_h * 0.65;
                if (nl || ch.x0 - p.x1 > p_h * 0.22) && !norm.ends_with(' ') {
                    norm.push(' ');
                    span_idx.push(i);
                }
            }
            for c in ch.text.chars() {
                if c.is_alphanumeric() {
                    for lc in c.to_lowercase() {
                        norm.push(lc);
                        span_idx.push(i);
                    }
                } else if !norm.ends_with(' ') {
                    norm.push(' ');
                    span_idx.push(i);
                }
            }
            prev = Some(ch);
        }
        if let Some(byte_pos) = norm.find(&query) {
            let start_pos = norm[..byte_pos].chars().count();
            let q_chars = query.chars().count().max(1);
            let end_pos = (start_pos + q_chars - 1).min(span_idx.len().saturating_sub(1));
            let c_start = span_idx[start_pos];
            let c_end = span_idx[end_pos];
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, 0.0f32, 0.0f32);
            for ch in &page.chars[c_start..=c_end] {
                x0 = x0.min(ch.x0);
                y0 = y0.min(ch.y0);
                x1 = x1.max(ch.x1);
                y1 = y1.max(ch.y1);
            }
            if x1 > x0 && y1 > y0 {
                return Some((pidx, x0, y0, x1 - x0, y1 - y0));
            }
        }
    }
    None
}

fn paint_4pt_star(painter: &egui::Painter, c: egui::Pos2, r: f32, color: Color32) {
    let w = r * 0.32;
    painter.add(egui::Shape::convex_polygon(
        vec![egui::pos2(c.x, c.y - r), egui::pos2(c.x + w, c.y), egui::pos2(c.x, c.y + r), egui::pos2(c.x - w, c.y)],
        color,
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![egui::pos2(c.x + r, c.y), egui::pos2(c.x, c.y + w), egui::pos2(c.x - r, c.y), egui::pos2(c.x, c.y - w)],
        color,
        Stroke::NONE,
    ));
}

fn paint_sparkle_icon(painter: &egui::Painter, c: egui::Pos2, r: f32, color: Color32) {
    paint_4pt_star(painter, c, r, color);
    paint_4pt_star(painter, egui::pos2(c.x + r * 0.72, c.y - r * 0.72), r * 0.34, color);
}

fn paint_folder_icon(ui: &mut Ui, pal: ThemePalette, expanded: bool) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(15.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let p = ui.painter();
    let col = pal.amber;
    let body = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 1.5, rect.top() + 4.5),
        egui::pos2(rect.right() - 1.5, rect.bottom() - 2.0),
    );
    let tab = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 1.5, rect.top() + 2.5),
        egui::pos2(rect.left() + 7.0, rect.top() + 5.5),
    );
    p.rect_filled(tab, CornerRadius::same(1), col);
    p.rect_filled(body, CornerRadius::same(2), col.gamma_multiply(if expanded { 0.85 } else { 0.65 }));
}

fn paint_file_type_icon(ui: &mut Ui, pal: ThemePalette, path: &str) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(15.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let p = ui.painter();
    let ext = std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("");
    let is_ext = |target: &str| ext.eq_ignore_ascii_case(target);
    let box_r = rect.shrink2(Vec2::new(2.0, 1.0));
    if is_ext("bib") {
        // Amber bibliography book icon
        p.rect_filled(box_r, CornerRadius::same(2), pal.amber.gamma_multiply(0.22));
        p.rect_stroke(box_r, CornerRadius::same(2), Stroke::new(1.1, pal.amber), egui::StrokeKind::Inside);
        let spine = egui::Rect::from_min_max(box_r.left_top(), egui::pos2(box_r.left() + 3.0, box_r.bottom()));
        p.rect_filled(spine, CornerRadius::same(1), pal.amber);
        p.line_segment([egui::pos2(box_r.left() + 5.0, box_r.top() + 4.5), egui::pos2(box_r.right() - 2.0, box_r.top() + 4.5)], Stroke::new(1.0, pal.amber));
        p.line_segment([egui::pos2(box_r.left() + 5.0, box_r.top() + 7.5), egui::pos2(box_r.right() - 3.0, box_r.top() + 7.5)], Stroke::new(1.0, pal.amber));
    } else if is_ext("png") || is_ext("jpg") || is_ext("jpeg") || is_ext("eps") {
        // Green picture frame with sun + mountain
        p.rect_filled(box_r, CornerRadius::same(2), pal.green.gamma_multiply(0.2));
        p.rect_stroke(box_r, CornerRadius::same(2), Stroke::new(1.1, pal.green), egui::StrokeKind::Inside);
        p.circle_filled(egui::pos2(box_r.right() - 3.5, box_r.top() + 3.8), 1.4, pal.green);
        let mtn = vec![
            egui::pos2(box_r.left() + 1.5, box_r.bottom() - 1.5),
            egui::pos2(box_r.left() + 4.8, box_r.top() + 6.5),
            egui::pos2(box_r.right() - 1.5, box_r.bottom() - 1.5),
        ];
        p.add(egui::Shape::convex_polygon(mtn, pal.green, Stroke::NONE));
    } else {
        let is_pdf = is_ext("pdf");
        let col = if is_pdf {
            pal.red
        } else if is_ext("tex") {
            pal.accent
        } else if is_ext("sty") || is_ext("cls") {
            Color32::from_rgb(168, 85, 247)
        } else {
            pal.muted
        };
        p.rect_filled(box_r, CornerRadius::same(2), col.gamma_multiply(0.18));
        p.rect_stroke(box_r, CornerRadius::same(2), Stroke::new(1.1, col), egui::StrokeKind::Inside);
        if is_pdf {
            let band = egui::Rect::from_min_max(
                egui::pos2(box_r.left() + 1.5, box_r.center().y - 1.5),
                egui::pos2(box_r.right() - 1.5, box_r.center().y + 2.0),
            );
            p.rect_filled(band, CornerRadius::same(1), col);
        } else {
            for dy in [4.0, 6.8, 9.6] {
                let r_pad = if dy > 8.0 { 4.0 } else { 2.2 };
                p.line_segment(
                    [egui::pos2(box_r.left() + 2.2, box_r.top() + dy), egui::pos2(box_r.right() - r_pad, box_r.top() + dy)],
                    Stroke::new(1.0, col),
                );
            }
        }
    }
}

fn format_rel_time(unix_secs: u64) -> String {
    if unix_secs == 0 {
        return "Just now".into();
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let diff = now.saturating_sub(unix_secs);
    if diff < 60 {
        "Just now".into()
    } else if diff < 3600 {
        format!("{}m ago", diff / 60)
    } else if diff < 86400 {
        format!("{}h ago", diff / 3600)
    } else {
        format!("{}d ago", diff / 86400)
    }
}

fn extract_latex_block(text: &str) -> Option<String> {
    let start = text.find("```latex")?;
    let after = &text[start + "```latex".len()..];
    let after = after.strip_prefix('\r').unwrap_or(after);
    let after = after.strip_prefix('\n').unwrap_or(after);
    let end = after.find("```")?;
    Some(after[..end].trim_end().to_string())
}

/// Render chat text with real bold (**text**), italic (*text*), inline code (`code`), headings, and bullets.
fn render_chat_markdown(ui: &mut Ui, text: &str, pal: ThemePalette) {
    use eframe::egui::text::{LayoutJob, TextFormat};
    use eframe::egui::FontFamily;

    let mut job = LayoutJob::default();
    let base_sz = 13.0;
    let normal_fmt = TextFormat {
        font_id: FontId::new(base_sz, FontFamily::Proportional),
        color: pal.text,
        ..Default::default()
    };
    let bold_fmt = TextFormat {
        font_id: FontId::new(base_sz, FontFamily::Name("Bold".into())),
        color: pal.text,
        ..Default::default()
    };
    let italic_fmt = TextFormat {
        font_id: FontId::new(base_sz, FontFamily::Proportional),
        color: pal.text,
        italics: true,
        ..Default::default()
    };
    let code_fmt = TextFormat {
        font_id: FontId::new(12.2, FontFamily::Monospace),
        color: pal.syn_cmd,
        background: pal.surface,
        ..Default::default()
    };
    let heading_fmt = TextFormat {
        font_id: FontId::new(14.5, FontFamily::Proportional),
        color: pal.accent,
        ..Default::default()
    };

    let mut in_fence = false;
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            job.append("\n", 0.0, normal_fmt.clone());
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            job.append(line, 0.0, code_fmt.clone());
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("### ").or_else(|| trimmed.strip_prefix("## ")).or_else(|| trimmed.strip_prefix("# ")) {
            job.append(h, 0.0, heading_fmt.clone());
            continue;
        }

        let line_to_parse = if let Some(b) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            job.append("•  ", 0.0, bold_fmt.clone());
            b
        } else {
            line
        };

        let mut rest = line_to_parse;
        while !rest.is_empty() {
            if let Some(after_open) = rest.strip_prefix("**") {
                if let Some(end) = after_open.find("**") {
                    job.append(&after_open[..end], 0.0, bold_fmt.clone());
                    rest = &after_open[end + 2..];
                    continue;
                }
            }
            if let Some(after_open) = rest.strip_prefix('`') {
                if let Some(end) = after_open.find('`') {
                    job.append(&after_open[..end], 0.0, code_fmt.clone());
                    rest = &after_open[end + 1..];
                    continue;
                }
            }
            if let Some(after_open) = rest.strip_prefix('*') {
                if !after_open.starts_with('*') {
                    if let Some(end) = after_open.find('*') {
                        job.append(&after_open[..end], 0.0, italic_fmt.clone());
                        rest = &after_open[end + 1..];
                        continue;
                    }
                }
            }
            // Advance to next markdown token
            let next_pos = rest[1..]
                .find(['*', '`'])
                .map(|p| p + 1)
                .unwrap_or(rest.len());
            job.append(&rest[..next_pos], 0.0, normal_fmt.clone());
            rest = &rest[next_pos..];
        }
    }

    ui.add(egui::Label::new(job).selectable(true).wrap());
}

struct MathTemplate {
    group: &'static str,
    label: &'static str,
    preview: &'static str,
    pkgs: &'static [&'static str],
    latex: &'static str,
    display_block: bool,
    standalone_env: bool,
}

impl MathTemplate {
    const fn inline(group: &'static str, label: &'static str, pkgs: &'static [&'static str], latex: &'static str) -> Self {
        Self { group, label, preview: "", pkgs, latex, display_block: false, standalone_env: false }
    }
    const fn block(group: &'static str, label: &'static str, pkgs: &'static [&'static str], latex: &'static str, standalone_env: bool) -> Self {
        Self { group, label, preview: "", pkgs, latex, display_block: true, standalone_env }
    }
    const fn formula(label: &'static str, preview: &'static str, latex: &'static str) -> Self {
        Self { group: "Formulas", label, preview, pkgs: &["amsmath"], latex, display_block: true, standalone_env: true }
    }
}

const MATH_STRUCTURE_GROUPS: &[&str] = &[
    "Fractions",
    "Roots & Powers",
    "Calculus & Series",
    "Matrices & Systems",
    "Brackets & Accents",
];

const MATH_STRUCTURES: &[MathTemplate] = &[
    MathTemplate::inline("Fractions", "a/b  Fraction", &[], "\\frac{a}{b}"),
    MathTemplate::inline("Fractions", "a/b  Display Fraction", &["amsmath"], "\\dfrac{a}{b}"),
    MathTemplate::inline("Fractions", "a/(b/c)  Nested Fraction", &[], "\\frac{a}{\\frac{b}{c}}"),
    MathTemplate::inline("Fractions", "a b/c  Mixed Fraction", &[], "a\\frac{b}{c}"),
    MathTemplate::inline("Roots & Powers", "√x  Square Root", &[], "\\sqrt{x}"),
    MathTemplate::inline("Roots & Powers", "ⁿ√x  n-th Root", &[], "\\sqrt[n]{x}"),
    MathTemplate::inline("Roots & Powers", "xⁿ  Superscript / Power", &[], "x^{n}"),
    MathTemplate::inline("Roots & Powers", "xᵢ  Subscript", &[], "x_{i}"),
    MathTemplate::inline("Roots & Powers", "xᵢⁿ  Sub & Superscript", &[], "x_{i}^{n}"),
    MathTemplate::inline("Calculus & Series", "∑  Summation", &[], "\\sum_{i=1}^{n} a_i"),
    MathTemplate::inline("Calculus & Series", "∏  Product", &[], "\\prod_{i=1}^{n} a_i"),
    MathTemplate::inline("Calculus & Series", "∫  Definite Integral", &[], "\\int_{a}^{b} f(x)\\,dx"),
    MathTemplate::inline("Calculus & Series", "∬  Double Integral", &["amsmath"], "\\iint_{D} f(x,y)\\,dA"),
    MathTemplate::inline("Calculus & Series", "lim  Limit", &[], "\\lim_{x \\to \\infty} f(x)"),
    MathTemplate::inline("Calculus & Series", "dy/dx  Derivative", &[], "\\frac{dy}{dx}"),
    MathTemplate::inline("Calculus & Series", "∂f/∂x  Partial Derivative", &[], "\\frac{\\partial f}{\\partial x}"),
    MathTemplate::block("Matrices & Systems", "[2×2]  Bracket Matrix", &["amsmath"], "\\begin{bmatrix}\n  a & b \\\\\n  c & d\n\\end{bmatrix}", false),
    MathTemplate::block("Matrices & Systems", "(2×2)  Paren Matrix", &["amsmath"], "\\begin{pmatrix}\n  a & b \\\\\n  c & d\n\\end{pmatrix}", false),
    MathTemplate::block("Matrices & Systems", "|2×2|  Determinant", &["amsmath"], "\\begin{vmatrix}\n  a & b \\\\\n  c & d\n\\end{vmatrix}", false),
    MathTemplate::block("Matrices & Systems", "[3×3]  Matrix 3×3", &["amsmath"], "\\begin{bmatrix}\n  a_{11} & a_{12} & a_{13} \\\\\n  a_{21} & a_{22} & a_{23} \\\\\n  a_{31} & a_{32} & a_{33}\n\\end{bmatrix}", false),
    MathTemplate::block("Matrices & Systems", "{  Piecewise / Cases", &["amsmath"], "f(x) = \\begin{cases}\n  x^2 & \\text{if } x \\ge 0 \\\\\n  -x & \\text{if } x < 0\n\\end{cases}", false),
    MathTemplate::block("Matrices & Systems", "align  Multi-line Derivation", &["amsmath"], "\n\\begin{align}\n  a &= b + c \\\\\n    &= d\n\\end{align}\n", true),
    MathTemplate::inline("Brackets & Accents", "C(n,k)  Binomial", &["amsmath"], "\\binom{n}{k}"),
    MathTemplate::inline("Brackets & Accents", "( )  Auto Parentheses", &[], "\\left( \\frac{a}{b} \\right)"),
    MathTemplate::inline("Brackets & Accents", "|x|  Absolute / Norm", &[], "\\left| x \\right|"),
    MathTemplate::inline("Brackets & Accents", "v⃗  Vector", &[], "\\vec{v}"),
    MathTemplate::inline("Brackets & Accents", "x̄  Overline / Mean", &[], "\\bar{x}"),
    MathTemplate::inline("Brackets & Accents", "x̂  Hat", &[], "\\hat{x}"),
];

const MATH_FORMULAS: &[MathTemplate] = &[
    MathTemplate::formula("Quadratic Formula", "x = (-b ± √(b² - 4ac)) / 2a", "\n\\begin{equation}\n  x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}\n\\end{equation}\n"),
    MathTemplate::formula("Pythagorean Theorem", "a² + b² = c²", "\n\\begin{equation}\n  a^2 + b^2 = c^2\n\\end{equation}\n"),
    MathTemplate::formula("Binomial Expansion", "(a + b)ⁿ = Σ C(n,k) aⁿ⁻ᵏ bᵏ", "\n\\begin{equation}\n  (a + b)^n = \\sum_{k=0}^{n} \\binom{n}{k} a^{n-k} b^k\n\\end{equation}\n"),
    MathTemplate::formula("Euler's Identity", "e^(iπ) + 1 = 0", "\n\\begin{equation}\n  e^{i\\pi} + 1 = 0\n\\end{equation}\n"),
    MathTemplate::formula("Taylor Series", "f(x) = Σ f⁽ⁿ⁾(a)/n! · (x - a)ⁿ", "\n\\begin{equation}\n  f(x) = \\sum_{n=0}^{\\infty} \\frac{f^{(n)}(a)}{n!}(x - a)^n\n\\end{equation}\n"),
    MathTemplate::formula("Normal / Gaussian PDF", "f(x) = 1/(σ√2π) exp(-½((x-μ)/σ)²)", "\n\\begin{equation}\n  f(x) = \\frac{1}{\\sigma\\sqrt{2\\pi}} \\exp\\!\\left(-\\frac{1}{2}\\left(\\frac{x - \\mu}{\\sigma}\\right)^2\\right)\n\\end{equation}\n"),
    MathTemplate::formula("Bayes' Theorem", "P(A|B) = P(B|A)P(A) / P(B)", "\n\\begin{equation}\n  P(A \\mid B) = \\frac{P(B \\mid A)\\,P(A)}{P(B)}\n\\end{equation}\n"),
    MathTemplate::formula("Arithmetic Mean & Std Dev", "x̄ = (1/n)Σxᵢ,  s = √(Σ(xᵢ - x̄)²/(n-1))", "\n\\begin{equation}\n  \\bar{x} = \\frac{1}{n}\\sum_{i=1}^{n} x_i, \\qquad s = \\sqrt{\\frac{1}{n-1}\\sum_{i=1}^{n}(x_i - \\bar{x})^2}\n\\end{equation}\n"),
    MathTemplate::formula("Fourier Transform", "f̂(ω) = ∫ f(t) e^(-iωt) dt", "\n\\begin{equation}\n  \\hat{f}(\\omega) = \\int_{-\\infty}^{\\infty} f(t)\\,e^{-i\\omega t}\\,dt\n\\end{equation}\n"),
    MathTemplate::formula("Derivative Definition", "f'(x) = lim(h→0) (f(x+h) - f(x)) / h", "\n\\begin{equation}\n  f'(x) = \\lim_{h \\to 0} \\frac{f(x + h) - f(x)}{h}\n\\end{equation}\n"),
    MathTemplate::formula("Integration by Parts", "∫ u dv = uv - ∫ v du", "\n\\begin{equation}\n  \\int u\\,dv = uv - \\int v\\,du\n\\end{equation}\n"),
    MathTemplate::formula("Softmax Function", "softmax(z)ᵢ = e^(zᵢ) / Σ e^(zⱼ)", "\n\\begin{equation}\n  \\operatorname{softmax}(z)_i = \\frac{e^{z_i}}{\\sum_{j=1}^{K} e^{z_j}}\n\\end{equation}\n"),
    MathTemplate::formula("Mean Squared Error (MSE)", "MSE = (1/n) Σ (yᵢ - ŷᵢ)²", "\n\\begin{equation}\n  \\mathrm{MSE} = \\frac{1}{n}\\sum_{i=1}^{n}(y_i - \\hat{y}_i)^2\n\\end{equation}\n"),
    MathTemplate::formula("Newton's Law of Gravitation", "F = G (m₁ m₂) / r²", "\n\\begin{equation}\n  F = G\\frac{m_1 m_2}{r^2}\n\\end{equation}\n"),
    MathTemplate::formula("Mass-Energy Equivalence", "E = mc²", "\n\\begin{equation}\n  E = mc^2\n\\end{equation}\n"),
    MathTemplate::formula("System of Linear Equations", "{ a₁x + b₁y = c₁ ; a₂x + b₂y = c₂ }", "\n\\begin{equation}\n  \\begin{cases}\n    a_1 x + b_1 y = c_1 \\\\\n    a_2 x + b_2 y = c_2\n  \\end{cases}\n\\end{equation}\n"),
];

const MATH_GREEK_LOWER: &[(&str, &str)] = &[
    ("α", "\\alpha"),
    ("β", "\\beta"),
    ("γ", "\\gamma"),
    ("δ", "\\delta"),
    ("ε", "\\epsilon"),
    ("ζ", "\\zeta"),
    ("η", "\\eta"),
    ("θ", "\\theta"),
    ("κ", "\\kappa"),
    ("λ", "\\lambda"),
    ("μ", "\\mu"),
    ("ν", "\\nu"),
    ("ξ", "\\xi"),
    ("π", "\\pi"),
    ("ρ", "\\rho"),
    ("σ", "\\sigma"),
    ("τ", "\\tau"),
    ("φ", "\\phi"),
    ("χ", "\\chi"),
    ("ψ", "\\psi"),
    ("ω", "\\omega"),
];

const MATH_GREEK_UPPER: &[(&str, &str)] = &[
    ("Γ", "\\Gamma"),
    ("Δ", "\\Delta"),
    ("Θ", "\\Theta"),
    ("Λ", "\\Lambda"),
    ("Ξ", "\\Xi"),
    ("Π", "\\Pi"),
    ("Σ", "\\Sigma"),
    ("Φ", "\\Phi"),
    ("Ψ", "\\Psi"),
    ("Ω", "\\Omega"),
];

const MATH_SETS: &[(&str, &str)] = &[
    ("ℝ", "\\mathbb{R}"),
    ("ℤ", "\\mathbb{Z}"),
    ("ℕ", "\\mathbb{N}"),
    ("ℚ", "\\mathbb{Q}"),
    ("ℂ", "\\mathbb{C}"),
];

const MATH_OPERATORS: &[(&str, &str)] = &[
    ("±", "\\pm"),
    ("∓", "\\mp"),
    ("×", "\\times"),
    ("÷", "\\div"),
    ("·", "\\cdot"),
    ("≤", "\\leq"),
    ("≥", "\\geq"),
    ("≠", "\\neq"),
    ("≈", "\\approx"),
    ("≡", "\\equiv"),
    ("∝", "\\propto"),
    ("∞", "\\infty"),
    ("∂", "\\partial"),
    ("∇", "\\nabla"),
    ("∈", "\\in"),
    ("∉", "\\notin"),
    ("⊂", "\\subset"),
    ("⊆", "\\subseteq"),
    ("∪", "\\cup"),
    ("∩", "\\cap"),
    ("∅", "\\emptyset"),
    ("∀", "\\forall"),
    ("∃", "\\exists"),
    ("¬", "\\neg"),
    ("∧", "\\land"),
    ("∨", "\\lor"),
];

const MATH_ARROWS: &[(&str, &str)] = &[
    ("→", "\\rightarrow"),
    ("←", "\\leftarrow"),
    ("↔", "\\leftrightarrow"),
    ("⇒", "\\Rightarrow"),
    ("⇐", "\\Leftarrow"),
    ("⇔", "\\Leftrightarrow"),
    ("↦", "\\mapsto"),
    ("↑", "\\uparrow"),
    ("↓", "\\downarrow"),
    ("⊥", "\\perp"),
    ("∥", "\\parallel"),
    ("∠", "\\angle"),
    ("°", "^\\circ"),
    ("∘", "\\circ"),
];

fn is_math_env_name(name: &[u8]) -> bool {
    matches!(
        name,
        b"equation"
            | b"equation*"
            | b"align"
            | b"align*"
            | b"gather"
            | b"gather*"
            | b"multline"
            | b"multline*"
            | b"flalign"
            | b"flalign*"
            | b"eqnarray"
            | b"eqnarray*"
            | b"math"
            | b"displaymath"
    )
}

fn is_in_math_mode(text: &str, cursor_char: usize) -> bool {
    let byte_end = text
        .char_indices()
        .nth(cursor_char)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let b = &text.as_bytes()[..byte_end];
    let n = b.len();
    let mut i = 0;
    let mut in_dollar = false;
    let mut in_ddollar = false;
    let mut in_paren = false;
    let mut in_bracket = false;
    let mut env_depth: usize = 0;

    while i < n {
        if b[i] == b'%' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'\\' {
            if i + 1 < n {
                match b[i + 1] {
                    b'\\' | b'$' | b'%' => {
                        i += 2;
                        continue;
                    }
                    b'(' => {
                        in_paren = true;
                        i += 2;
                        continue;
                    }
                    b')' => {
                        in_paren = false;
                        i += 2;
                        continue;
                    }
                    b'[' => {
                        in_bracket = true;
                        i += 2;
                        continue;
                    }
                    b']' => {
                        in_bracket = false;
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
                if b[i..].starts_with(b"\\begin{") {
                    let start = i + 7;
                    if let Some(rel_end) = b[start..].iter().take(32).position(|&c| c == b'}') {
                        if is_math_env_name(&b[start..start + rel_end]) {
                            env_depth += 1;
                        }
                        i = start + rel_end + 1;
                        continue;
                    }
                } else if b[i..].starts_with(b"\\end{") {
                    let start = i + 5;
                    if let Some(rel_end) = b[start..].iter().take(32).position(|&c| c == b'}') {
                        if is_math_env_name(&b[start..start + rel_end]) {
                            env_depth = env_depth.saturating_sub(1);
                        }
                        i = start + rel_end + 1;
                        continue;
                    }
                }
            }
            i += 1;
            continue;
        }
        if b[i] == b'$' {
            if i + 1 < n && b[i + 1] == b'$' {
                in_ddollar = !in_ddollar;
                i += 2;
            } else {
                in_dollar = !in_dollar;
                i += 1;
            }
            continue;
        }
        i += 1;
    }

    in_dollar || in_ddollar || in_paren || in_bracket || env_depth > 0
}

#[cfg(test)]
mod theme_tests {
    use super::*;

    fn rel_lum(c: Color32) -> f32 {
        0.299 * c.r() as f32 + 0.587 * c.g() as f32 + 0.114 * c.b() as f32
    }

    #[test]
    fn all_themes_have_legible_editor_contrast() {
        for theme in ThemeKind::ALL {
            let p = theme.palette();
            let bg_lum = rel_lum(p.bg);
            assert!(
                (bg_lum - rel_lum(p.text)).abs() > 100.0,
                "{:?} lacks bg/text contrast",
                theme
            );
            for (name, fg) in [
                ("syn_cmd", p.syn_cmd),
                ("syn_env", p.syn_env),
                ("syn_math", p.syn_math),
                ("syn_brace", p.syn_brace),
            ] {
                assert!(
                    (bg_lum - rel_lum(fg)).abs() > 60.0,
                    "{:?} {} lacks contrast against bg",
                    theme,
                    name
                );
            }
        }
    }

    #[test]
    fn layout_job_cache_key_distinguishes_theme_wrap_and_content() {
        let base = LayoutJobCacheKey {
            hash: 123,
            len: 42,
            wrap_bits: 500.0_f32.to_bits(),
            theme: ThemeKind::Dark,
        };
        assert_ne!(base, LayoutJobCacheKey { theme: ThemeKind::Light, ..base });
        assert_ne!(base, LayoutJobCacheKey { wrap_bits: 600.0_f32.to_bits(), ..base });
        assert_ne!(base, LayoutJobCacheKey { hash: 456, ..base });
        assert_ne!(base, LayoutJobCacheKey { len: 43, ..base });
    }

    #[test]
    fn layout_job_stays_valid_after_font_reload() {
        let ctx = egui::Context::default();
        let pal = ThemeKind::Sepia.palette();
        let mut job = highlight_latex("\\section{Hello}\nWorld $x^2$", pal, 13.5);
        job.wrap.max_width = 400.0;

        let mut uv_nonempty = Vec::new();
        for pass in 0..3 {
            if pass == 1 {
                ctx.set_fonts(egui::FontDefinitions::default());
            }
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(800.0, 600.0))),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                let galley = ui.fonts_mut(|f| f.layout_job(job.clone()));
                let glyph_count: usize = galley.rows.iter().map(|r| r.row.glyphs.len()).sum();
                let valid_uvs = galley
                    .rows
                    .iter()
                    .flat_map(|r| r.row.glyphs.iter())
                    .filter(|g| !g.uv_rect.is_nothing())
                    .count();
                uv_nonempty.push((glyph_count, valid_uvs));
                egui::CentralPanel::default().show(ui, |_| {});
            });
            out.textures_delta.clear();
        }
        assert_eq!(uv_nonempty.len(), 3);
        for (pass, (total, valid)) in uv_nonempty.iter().enumerate() {
            assert!(*total > 0, "pass {pass} produced no glyphs");
            assert!(*valid > 0, "pass {pass} had no valid glyph UVs");
        }
    }
}

#[cfg(test)]
mod panel_layout_tests {
    use super::*;

    #[test]
    fn isolated_side_panel_does_not_expand_across_frames_on_child_overflow() {
        let ctx = egui::Context::default();
        let mut widths = Vec::new();
        for _ in 0..10 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1280.0, 800.0))),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                let resp = egui::Panel::right("ai_panel")
                    .resizable(true)
                    .default_size(300.0)
                    .size_range(220.0..=480.0)
                    .show(ui, |ui| {
                        isolated_panel_body(ui, "ai_panel_body", |ui| {
                            ui.horizontal(|ui| {
                                ui.allocate_exact_size(Vec2::new(600.0, 24.0), Sense::hover());
                            });
                        });
                    });
                widths.push(resp.response.rect.width());
                egui::CentralPanel::default().show(ui, |_| {});
            });
            out.textures_delta.clear();
        }
        assert_eq!(widths.len(), 10);
        for (frame, w) in widths.iter().enumerate() {
            assert!(
                (*w - 300.0).abs() <= 0.5,
                "frame {frame} width drifted to {w} instead of staying 300.0; history={widths:?}"
            );
        }
    }
}
