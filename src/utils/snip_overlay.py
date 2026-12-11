import ctypes
from pathlib import Path
import sys
import tkinter as tk
from PIL import Image, ImageEnhance, ImageGrab, ImageTk


def _enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _virtual_screen_bbox() -> tuple[int, int, int, int]:
    user32 = ctypes.windll.user32
    vx = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
    vy = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
    vw = user32.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
    vh = user32.GetSystemMetrics(79)  # SM_CYVIRTUALSCREEN
    return vx, vy, vw, vh


def run_snipper(output_path: Path) -> int:
    _enable_dpi_awareness()
    vx, vy, vw, vh = _virtual_screen_bbox()

    full_img = ImageGrab.grab(bbox=(vx, vy, vx + vw, vy + vh), all_screens=True)
    dim_img = ImageEnhance.Brightness(full_img).enhance(0.55)

    root = tk.Tk()
    root.overrideredirect(True)
    root.geometry(f"{vw}x{vh}+{vx}+{vy}")
    root.attributes("-topmost", True)
    root.configure(cursor="crosshair")

    tk_dim = ImageTk.PhotoImage(dim_img)
    canvas = tk.Canvas(root, width=vw, height=vh, highlightthickness=0, bd=0)
    canvas.pack(fill="both", expand=True)
    canvas.create_image(0, 0, anchor="nw", image=tk_dim)

    # Top-center HUD hint on the primary monitor
    primary_w = ctypes.windll.user32.GetSystemMetrics(0)
    hud_x = -vx + primary_w // 2
    hud_y = -vy + 28
    canvas.create_rectangle(
        hud_x - 255, hud_y - 18, hud_x + 255, hud_y + 18,
        fill="#0f172a", outline="#38bdf8", width=1.5,
    )
    canvas.create_text(
        hud_x, hud_y,
        text="JARVIS Snip Mode: Drag to box an equation or passage  •  ESC to cancel",
        fill="#e2e8f0", font=("Segoe UI", 11, "bold"),
    )

    state = {
        "start_x": 0,
        "start_y": 0,
        "rect_id": None,
        "size_id": None,
        "crop_box": None,
    }

    def on_press(event):
        state["start_x"] = event.x
        state["start_y"] = event.y
        if state["rect_id"]:
            canvas.delete(state["rect_id"])
        if state["size_id"]:
            canvas.delete(state["size_id"])
        state["rect_id"] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="#38bdf8", width=2.5,
        )
        state["size_id"] = canvas.create_text(
            event.x, max(14, event.y - 14),
            text="", fill="#38bdf8", font=("Segoe UI", 10, "bold"), anchor="sw",
        )

    def on_drag(event):
        if not state["rect_id"]:
            return
        x0, y0, x1, y1 = state["start_x"], state["start_y"], event.x, event.y
        canvas.coords(state["rect_id"], x0, y0, x1, y1)
        w, h = abs(x1 - x0), abs(y1 - y0)
        canvas.coords(state["size_id"], min(x0, x1), max(14, min(y0, y1) - 8))
        canvas.itemconfig(state["size_id"], text=f"{w} × {h} px")

    def on_release(event):
        x0, y0 = state["start_x"], state["start_y"]
        x1, y1 = event.x, event.y
        left, right = sorted((max(0, x0), min(vw, x1)))
        top, bottom = sorted((max(0, y0), min(vh, y1)))
        if (right - left) >= 16 and (bottom - top) >= 16:
            state["crop_box"] = (left, top, right, bottom)
        root.quit()

    def on_cancel(_event=None):
        state["crop_box"] = None
        root.quit()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Escape>", on_cancel)
    root.bind("<Button-3>", on_cancel)

    root.lift()
    root.focus_force()
    root.mainloop()
    root.destroy()

    if not state["crop_box"]:
        return 2  # Cancelled or box too small

    cropped = full_img.crop(state["crop_box"])
    # Upscale compact equation snips so subscripts and exponents stay sharp for vision
    if cropped.width < 900:
        scale = min(2.0, 900 / max(1, cropped.width))
        new_size = (int(cropped.width * scale), int(cropped.height * scale))
        cropped = cropped.resize(new_size, Image.Resampling.LANCZOS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(output_path, format="PNG")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)
    sys.exit(run_snipper(Path(sys.argv[1])))