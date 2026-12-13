"""Show a matplotlib figure at its full size in a scrollable window.

plt.show() squeezes a tall figure into the screen height, so text laid out in inches
(row labels, ruler labels) overlaps. show_scrollable keeps the figure at the size it is
saved with (as in the PNGs) and adds scrollbars instead. Mouse wheel scrolls up/down,
Shift + wheel scrolls left/right. The script pauses until the window is closed, like plt.show().
"""

import matplotlib
import matplotlib.pyplot as plt


def show_scrollable(fig, title=None):
    """Open fig in a scrollable Tk window (falls back to plt.show() on non-Tk backends)."""
    if "tk" not in matplotlib.get_backend().lower():
        plt.show()
        return

    import tkinter as tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    root = tk.Tk()
    root.wm_title(title or (fig._suptitle.get_text().split("\n")[0] if fig._suptitle else "Figure"))

    # Toolbar (zoom / pan / save) along the top, scrollable area below
    frame = tk.Frame(root)
    canvas = tk.Canvas(frame, highlightthickness=0, background="white")
    y_scroll = tk.Scrollbar(frame, orient="vertical", command=canvas.yview)
    x_scroll = tk.Scrollbar(frame, orient="horizontal", command=canvas.xview)
    canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

    # The figure keeps its own size in pixels; it never resizes with the window
    width_px, height_px = (fig.get_size_inches() * fig.dpi).round().astype(int)
    figure_canvas = FigureCanvasTkAgg(fig, master=canvas)
    widget = figure_canvas.get_tk_widget()
    widget.configure(width=width_px, height=height_px)
    canvas.create_window(0, 0, window=widget, anchor="nw")
    figure_canvas.draw()

    toolbar = NavigationToolbar2Tk(figure_canvas, root, pack_toolbar=False)
    toolbar.update()
    toolbar.pack(side="top", fill="x")
    frame.pack(side="top", fill="both", expand=True)
    y_scroll.pack(side="right", fill="y")
    x_scroll.pack(side="bottom", fill="x")
    canvas.pack(side="left", fill="both", expand=True)

    # Matplotlib scales the widget for high-DPI screens after it is placed, so the scroll
    # region follows the widget's actual size rather than the size requested above
    def update_scrollregion(event=None):
        canvas.configure(scrollregion=(0, 0, widget.winfo_reqwidth(), widget.winfo_reqheight()))
    widget.bind("<Configure>", update_scrollregion, add="+")
    root.update()
    update_scrollregion()

    # Open no larger than ~90% of the screen; scrollbars cover the rest
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    extra_w = y_scroll.winfo_reqwidth() + 4
    extra_h = x_scroll.winfo_reqheight() + toolbar.winfo_reqheight() + 4
    window_w = min(widget.winfo_reqwidth() + extra_w, int(screen_w * 0.9))
    window_h = min(widget.winfo_reqheight() + extra_h, int(screen_h * 0.85))
    root.geometry(f"{window_w}x{window_h}+{(screen_w - window_w) // 2}+20")

    # Mouse wheel: vertical scroll; Shift + wheel: horizontal scroll
    def on_wheel(event):
        step = -1 if event.delta > 0 else 1
        (canvas.xview_scroll if event.state & 0x1 else canvas.yview_scroll)(step * 3, "units")
    root.bind_all("<MouseWheel>", on_wheel)

    def on_close():
        plt.close(fig)
        root.quit()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()
