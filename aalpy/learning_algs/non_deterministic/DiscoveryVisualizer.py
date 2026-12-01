# A live matplotlib window that shows an observation tree and its hypothesis side by side while a learning algorithm runs.
import io
import subprocess
from time import perf_counter

import matplotlib.pyplot as plt

PAUSE_KEY = 'p'
STOP_KEY = 'q'
PAUSED_MARKER = "  [PAUSED]"


def render_png(dot: str):
    """
    Renders a Graphviz dot string with the 'dot' executable and returns it as an image array.

    :param str dot: The dot script to render.
    :return: The rendered image, as returned by plt.imread.
    """
    result = subprocess.run(["dot", "-Tpng"], input=dot.encode("utf-8"), capture_output=True, check=True)
    return plt.imread(io.BytesIO(result.stdout), format="png")


class LiveDiscoveryView:
    """
    A window with two panels: the observation tree on the left and the hypothesis on the right.
    Pressing 'p' in the window pauses and resumes, pressing 'q' or closing the window requests a stop.
    """

    def __init__(self, interval: float = 0.5, max_tree_nodes: int = 40) -> None:
        """
        The constructor of the live view. Opens the window.

        :param float interval: The minimal number of seconds between two redraws.
        :param int max_tree_nodes: The maximal number of tree nodes that may be drawn in the tree panel.
        """
        self.interval = interval
        self.max_tree_nodes = max_tree_nodes
        self.stop_requested = False
        self.paused = False
        self.last_draw = float("-inf")
        self.status = ""

        self._last_hypothesis_dot: str | None = None
        self._hypothesis_image = None

        # matplotlib binds 'p' to pan and 'q' to closing the window by default. Unbind them while this view is open.
        self._saved_keymaps = {name: list(plt.rcParams[name]) for name in ("keymap.pan", "keymap.quit")}
        plt.rcParams["keymap.pan"] = [k for k in plt.rcParams["keymap.pan"] if k != PAUSE_KEY]
        plt.rcParams["keymap.quit"] = [k for k in plt.rcParams["keymap.quit"] if k != STOP_KEY]

        plt.ion()
        self.fig, (self.tree_ax, self.hypothesis_ax) = plt.subplots(1, 2, figsize=(16, 8))
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("close_event", self._on_close)
        self._prepare_axes()
        self.fig.show()
        self.fig.canvas.start_event_loop(0.001)

    def _prepare_axes(self) -> None:
        """Clears both panels and sets their titles."""
        for ax, title in ((self.tree_ax, "Observation tree"), (self.hypothesis_ax, "Hypothesis")):
            ax.clear()
            ax.set_title(title)
            ax.axis("off")

    def _on_key(self, event) -> None:
        """Handles the pause and stop keys."""
        if event.key == PAUSE_KEY:
            self.paused = not self.paused
        elif event.key == STOP_KEY:
            self.stop_requested = True

    def _on_close(self, _event) -> None:
        """Closing the window stops the algorithm."""
        self.stop_requested = True
        self.paused = False

    def _set_title(self) -> None:
        """Shows the status line, with a pause marker when paused."""
        self.fig.suptitle(self.status + (PAUSED_MARKER if self.paused else ""))

    def should_redraw(self) -> bool:
        """
        :return bool: True if at least 'interval' seconds have passed since the last redraw.
        """
        return perf_counter() - self.last_draw >= self.interval

    def draw(self, tree_dot: str, hypothesis_dot: str, status: str) -> None:
        """
        Renders the tree and the hypothesis and shows them in the window.

        :param str tree_dot: The dot script of the observation tree.
        :param str hypothesis_dot: The dot script of the hypothesis.
        :param str status: The status line shown above the panels.
        """
        if hypothesis_dot != self._last_hypothesis_dot:
            self._hypothesis_image = render_png(hypothesis_dot)
            self._last_hypothesis_dot = hypothesis_dot

        self._prepare_axes()
        self.tree_ax.imshow(render_png(tree_dot))
        self.hypothesis_ax.imshow(self._hypothesis_image)
        self.status = status
        self._set_title()

        self.fig.canvas.draw_idle()
        self.fig.canvas.start_event_loop(0.001)
        self.last_draw = perf_counter()

    def wait_while_paused(self) -> float:
        """
        Blocks while the view is paused, keeping the window responsive.

        :return float: The number of seconds spent paused.
        """
        if not self.paused:
            return 0.0

        start = perf_counter()
        self._set_title()
        self.fig.canvas.draw_idle()
        while self.paused and not self.stop_requested:
            self.fig.canvas.start_event_loop(0.1)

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
