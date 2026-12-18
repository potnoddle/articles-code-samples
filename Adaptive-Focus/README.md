# Adaptive Focus Breakpoint Experiment (`SPEC-A11Y-FOCUS-001`)

Headless Chromium audit comparing naive responsive navigation DOM teardown (`demo/broken.html`) against deterministic focus handoff with `inert` and `aria-live="polite"` synchronisation (`demo/fixed.html`).

## Design

- **`demo/broken.html`**: Clears `#nav-mount` on breakpoint resize without tracking `document.activeElement`, drops focus back to `<body>`, and leaves `#mobile-drawer` links in keyboard Tab order offscreen (`transform: translateX(-110%)` without `inert`).
- **`demo/fixed.html`**: Assigns stable `data-focus-key` anchors, saves `document.activeElement` before modality sync, moves focus to `#mobile-toggle` on collapse and back to the matching desktop link on expand, toggles `inert` on inactive panels, and announces state transitions through `#a11y-announcer` (`aria-live="polite"` outside every `inert` subtree).
- **`focus_audit.py`**: Drives headless Chromium over local `file://` URLs across all `20` navigation targets (`1280x800 -> 375x800 -> 1280x800`), checking `document.activeElement`, visibility/`boundingBox`, `inert`/`aria-hidden` containment, and Tab steps to reach `#main-cta`. No external websites are touched.

## Reproduction (PowerShell 5.1)

```powershell
Set-Location 'c:\Projects\my-research\articles\Accessibility\Adaptive-Focus\experiments'
C:\Projects\lora-onnx-pipeline\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'tests'); sys.path.insert(0,'.'); import test_core; f=[v for k,v in vars(test_core).items() if k.startswith('test_')]; [x() for x in f]; print(f'passed={len(f)}')"
C:\Projects\lora-onnx-pipeline\.venv\Scripts\python.exe run_audit.py
```
