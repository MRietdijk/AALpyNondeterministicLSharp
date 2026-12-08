# A live matplotlib window that shows an observation tree and its hypothesis side by side while a learning algorithm runs.
import io
import subprocess
from time import perf_counter

import matplotlib.pyplot as plt

PAUSE_KEY = 'p'
STOP_KEY = 'q'
FOCUS_KEY = 'f'
STEP_KEYS = ('n', ' ', 'space')
PAUSED_MARKER = "[STEP MODE — n/space: do step, p: run, f: focus/full tree, q: quit]"
RUNNING_MARKER = "[RUNNING — p: step mode, f: focus/full tree, q: quit]"
RENDER_DPI = 150


def render_png(dot: str):
    """
    Renders a Graphviz dot string with the 'dot' executable and returns it as an image array.

    :param str dot: The dot script to render.
    :return: The rendered image, as returned by plt.imread.
    """
    result = subprocess.run(["dot", "-Tpng", f"-Gdpi={RENDER_DPI}"], input=dot.encode("utf-8"), capture_output=True, check=True)
    return plt.imread(io.BytesIO(result.stdout), format="png")


class LiveDiscoveryView:
    """
    A window with two panels: the observation tree on the left and the hypothesis on the right.
    Pressing 'p' in the window switches between step mode and running freely, pressing 'n' or space in step mode
    performs the pending step, pressing 'f' switches between the focused and the full tree, and pressing 'q' or closing
    the window requests a stop.
    """

    def __init__(self, interval: float = 0.5, max_tree_nodes: int = 40, start_paused: bool = False) -> None:
        """
        The constructor of the live view. Opens the window.

        :param float interval: The minimal number of seconds between two redraws.
        :param int max_tree_nodes: The maximal number of tree nodes that may be drawn in the tree panel.
        :param bool start_paused: Whether to start in step mode.
        """
        self.interval = interval
        self.max_tree_nodes = max_tree_nodes
        self.stop_requested = False
        self.paused = start_paused
        self._step_requested = False
        self.focus = True
        self.redraw_requested = False
        self.last_draw = float("-inf")
        self.status = ""
        self.pending = ""

        self._last_hypothesis_dot: str | None = None
        self._hypothesis_image = None

        # matplotlib binds 'p' to pan, 'q' to closing the window and 'f' to fullscreen by default.
        # Unbind them while this view is open.
        unbind = {"keymap.pan": PAUSE_KEY, "keymap.quit": STOP_KEY, "keymap.fullscreen": FOCUS_KEY}
        self._saved_keymaps = {name: list(plt.rcParams[name]) for name in unbind}
        for name, key in unbind.items():
            plt.rcParams[name] = [k for k in plt.rcParams[name] if k != key]

        plt.ion()
        # The tree is usually much wider than the hypothesis, so it gets most of the window.
        self.fig, (self.tree_ax, self.hypothesis_ax) = plt.subplots(1, 2, figsize=(18, 9),
                                                                     gridspec_kw={"width_ratios": [3, 1]})
        self.fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.88, wspace=0.01)
        self._maximize_window()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("close_event", self._on_close)
        self._prepare_axes()
        self.fig.show()
        self.fig.canvas.start_event_loop(0.001)

    def _maximize_window(self) -> None:
        """Tries to maximize the window. How to do this depends on the matplotlib backend, so failures are ignored."""
        window = getattr(self.fig.canvas.manager, "window", None)
        for maximize in (lambda: window.showMaximized(),        # Qt
                         lambda: window.state("zoomed"),         # Tk on Windows / macOS
                         lambda: window.attributes("-zoomed", True),  # Tk on Linux
                         lambda: window.maximize()):             # GTK
            try:
                maximize()
                return
            except Exception:
                continue

    def _prepare_axes(self) -> None:
        """Clears both panels and sets their titles."""
        for ax, title in ((self.tree_ax, "Observation tree"), (self.hypothesis_ax, "Hypothesis")):
            ax.clear()
            ax.set_title(title)
            ax.axis("off")

    def _on_key(self, event) -> None:
        """Handles the pause, step and stop keys."""
        if event.key in STEP_KEYS:
            self._step_requested = True
        elif event.key == PAUSE_KEY:
            self.paused = not self.paused
        elif event.key == STOP_KEY:
            self.stop_requested = True
        elif event.key == FOCUS_KEY:
            self.focus = not self.focus
            self.redraw_requested = True

    def _on_close(self, _event) -> None:
        """Closing the window stops the algorithm."""
        self.stop_requested = True
        self.paused = False

    def _set_title(self) -> None:
        """Shows the status line, with a step mode marker when paused, and the pending step below it."""
        title = self.status + "\n" + (PAUSED_MARKER if self.paused else RUNNING_MARKER)
        if self.pending:
            title += f"\nNEXT: {self.pending}"
        self.fig.suptitle(title)

    def should_redraw(self) -> bool:
        """
        :return bool: True if at least 'interval' seconds have passed since the last redraw.
        """
        return perf_counter() - self.last_draw >= self.interval

    def draw(self, tree_dot: str, hypothesis_dot: str, status: str, pending: str = "") -> None:
        """
        Renders the tree and the hypothesis and shows them in the window.

        :param str tree_dot: The dot script of the observation tree.
        :param str hypothesis_dot: The dot script of the hypothesis.
        :param str status: The status line shown above the panels.
        :param str pending: A description of the step that will be done next.
        """
        if hypothesis_dot != self._last_hypothesis_dot:
            self._hypothesis_image = render_png(hypothesis_dot)
            self._last_hypothesis_dot = hypothesis_dot

        self._prepare_axes()
        self.tree_ax.imshow(render_png(tree_dot))
        self.hypothesis_ax.imshow(self._hypothesis_image)
        self.status = status
        self.pending = pending
        self._set_title()

        self.fig.canvas.draw_idle()
        self.fig.canvas.start_event_loop(0.001)
        self.last_draw = perf_counter()

    def wait_for_step(self) -> float:
        """
        In step mode, blocks until a step key is pressed, step mode is turned off, a redraw is requested or a stop is
        requested, keeping the window responsive. Returns immediately when not in step mode.

        :return float: The number of seconds spent waiting.
        """
        if not self.paused or self.stop_requested:
            return 0.0

        start = perf_counter()
        self._step_requested = False
        self._set_title()
        self.fig.canvas.draw_idle()
        while self.paused and not self._step_requested and not self.redraw_requested and not self.stop_requested:
            self.fig.canvas.start_event_loop(0.1)
        self._step_requested = False

        if not self.stop_requested:
            self._set_title()
            self.fig.canvas.draw_idle()
        return perf_counter() - start

    def close(self) -> None:
        """
        Restores the keymaps and keeps the last frame open until the user closes the window.
        """
        for name, keys in self._saved_keymaps.items():
            plt.rcParams[name] = keys
        plt.ioff()
        if plt.fignum_exists(self.fig.number):
            plt.show()
