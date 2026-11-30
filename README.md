# inkTeX (Pure Rust Desktop LaTeX Editor)

An AI-powered local LaTeX desktop editor laid out like Overleaf with a geometric drafting design aesthetic. It features a collapsible file tree, syntax-highlighted code editor, live PDF preview with SyncTeX, Edit History, and built-in AI Assist (Claude, Gemini, or local Ollama models).

![inkTeX Editor](docs/screenshots/editor.jpg)

![inkTeX Home Screen](docs/screenshots/home.png)

## Why inkTeX?

| | inkTeX | Overleaf (free plan) |
|---|---|---|
| **Works offline** | Yes, everything runs locally on your PC | No, requires internet |
| **Compile time limit** | None — large theses compile completely | Short timeout on large projects |
| **Projects & files** | Plain folders on your disk, use Git or any tool | Stored on Overleaf's servers |
| **AI help** | Built in: Claude, Gemini, or free local Ollama models | Paid add-on |
| **Install LaTeX?** | No — Tectonic downloads itself and fetches packages on demand | No |
| **Privacy** | Papers stay on your PC (unless you enable Drive sync) | Uploaded to the cloud |
| **Extras** | Edit History, Google Drive sync, Overleaf ZIP & URL template import, PDF history, NN diagram builder | Templates gallery |
| **Cost** | Free and open source (GPL-3.0) | Free tier, paid plans |

## Setup Guide (Windows)

### Option 1: One-Click Installer (`inkTeX-Setup.exe`) — Recommended
1. Download [`inkTeX-Setup.exe`](https://github.com/ahammedzihadkhan/Latex-Editor/raw/main/inkTeX-Setup.exe) from this repository (includes both **inkTeX** and the **Tectonic LaTeX compiler**).
2. Double-click `inkTeX-Setup.exe` and click **Yes** when prompted.
   - If Windows SmartScreen appears, click **More info → Run anyway**.
   - No administrator rights are required.
3. The installer will:
   - Install `inkTeX.exe` to `%LOCALAPPDATA%\Programs\inkTeX\`.
   - Install `tectonic.exe` to `%LOCALAPPDATA%\texcraft-ai\`.
   - Add **inkTeX** shortcuts to your **Desktop** and **Start Menu**.
   - Register **inkTeX** in Windows **Installed Apps** so you can uninstall it anytime.
4. Launch **inkTeX** from your Desktop shortcut. Your LaTeX projects are saved in `Documents\TeX Projects` by default.

### Option 2: Portable Executable (`inkTeX.exe`)
1. Download [`inkTeX.exe`](https://github.com/ahammedzihadkhan/Latex-Editor/raw/main/inkTeX.exe) and run it directly anywhere.
2. On first **Recompile**, inkTeX uses any installed LaTeX compiler (`tectonic`, `latexmk`, or `pdflatex`) or automatically downloads **Tectonic** to `%LOCALAPPDATA%\texcraft-ai\`.

### Option 3: Build from Source
Requires Rust and Visual Studio C++ Build Tools:
```powershell
cargo build --release
```
The compiled binary is `target/release/inktex.exe` (with `app.ico` and `logo.png` embedded). Copy it to `inkTeX.exe` and run directly, or use `Run-inkTeX.bat` / `Run-inkTeX-Silent.vbs` (and `Stop-inkTeX.bat` to close it).

### Optional: AI Setup (Claude, Gemini, or Local Ollama)
- **API Keys**: Open **AI → Settings & Key...** inside inkTeX to enter your **Gemini** or **Claude** API key (or sign in with Google OAuth).
- **Free & Local (Ollama)**: Install [Ollama](https://ollama.com) and pull a model (e.g., `ollama pull llama3.2`); it appears automatically in the AI model selector.

Other ways to launch:
```powershell
inkTeX.exe "D:\My Papers"           # use a custom projects folder
inkTeX.exe "D:\My Papers\thesis"    # open a project folder directly
```

By default, projects are stored in `Documents\TeX Projects`.

## Key Features

- **Home Screen**:
  - Browse projects in **list** or **tile** view, search, pin favorites, and sort by name, date modified, or build count.
  - **New Project**: Create a blank paper or start from any imported template.
  - **Templates**: Import LaTeX templates directly from a URL / GitHub ZIP and reuse them for new projects.
  - **Upload ZIP**: Import an existing zipped LaTeX project (such as an Overleaf export).

- **Workspace & Top Bar**:
  - Click the **app logo** in the top-left to return to Projects Home.
  - **Menus**: `File`, `Edit`, `Insert`, `View`, `Format`, `Cloud`, `AI`, and `Help`.
  - **Quick toggles**: `Files`, `History`, `AI`, view modes (`Code` / `Split` / `PDF`), and `Recompile` (`Ctrl+Enter`).
  - **Resizable panes**: Drag the divider between Code and PDF (double-click resets to 50/50).

- **Code Editor & Formatting Toolbar**:
  - Syntax-highlighted LaTeX editor with line numbers, compile error markers, grouped `Ctrl+Z` / `Ctrl+Y` undo/redo, and `Save As...` (`Ctrl+S` to save).
  - **Auto-save** toggle in the formatting toolbar (`Home` / `Insert` / `References` tabs).
  - Formatting controls for headings, **B** / *I* / U, math (`$` / `equation`), lists, alignment, comments (`Ctrl+/`), images, tables, citations, references, symbols, and **Help me write** (`Ctrl+K`).

- **Live PDF Preview**:
  - Neutral gray canvas with `−` / `100%` / `+` zoom controls (or `Ctrl+Scroll`), **Download** PDF button, and **Logs** drawer.
  - **SyncTeX**: Click any point in the PDF to jump to the corresponding `.tex` file and line.
  - **PDF History**: Keeps up to 10 recent compiled PDFs in `.history/`.

- **Edit History**:
  - Open via **File → Edit History...**, **View → Show Edit History**, or the **History** button in the top bar.
  - Records where and when changes were saved per project (`.history/edits.json`), shows line-numbered `-` / `+` diffs, and includes **Go to Line**.

- **Built-in LaTeX Compiler**:
  - Uses your installed `tectonic`, `latexmk`, or `pdflatex` if present; otherwise automatically downloads **Tectonic** to `%LOCALAPPDATA%\texcraft-ai\` on first compile.

- **AI Assistant**:
  - Supports **Claude**, **Gemini** (API key or Google OAuth), and local **Ollama** models (`OLLAMA_URL`, default `http://127.0.0.1:11434`).
  - Includes **AI Chat** (`Ctrl+Shift+L`), **Edit** with diff preview, **Auto-fix errors with AI**, and **Help me write** (`Ctrl+K`).

- **Neural-Network Diagrams (`Insert → NN Diagram`)**:
  - Pure-Rust port of [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet) (`src/nn.rs`, MIT) to generate TikZ CNN diagrams as standalone PDFs.
