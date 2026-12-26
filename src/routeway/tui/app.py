"""Textual session: status line, scrollback, boxed slash prompt."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.suggester import SuggestFromList
from textual.widgets import Input, RichLog, Static

from routeway.tui.commands import execute_slash, slash_names, status_line


class RoutewayApp(App[int]):  # type: ignore[misc, unused-ignore]
    CSS = """
    Screen {
        layout: vertical;
    }
    #status {
        dock: top;
        height: 1;
        padding: 0 1;
        background: $boost;
        color: $text-muted;
    }
    #log {
        height: 1fr;
        border: none;
        scrollbar-gutter: stable;
        padding: 0 1;
    }
    #prompt-wrap {
        dock: bottom;
        height: auto;
        padding: 0 1 1 1;
    }
    #prompt {
        border: round $accent;
        background: $surface;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit", show=True, priority=True),
        Binding("ctrl+d", "quit", "Quit", show=False, priority=True),
    ]

    def __init__(self, config_path: Path | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.config_path = config_path

    def compose(self) -> ComposeResult:
        yield Static(status_line(self.config_path), id="status")
        yield RichLog(id="log", highlight=False, markup=False, wrap=True)
        with Vertical(id="prompt-wrap"):
            yield Input(
                placeholder="Type /help  ·  /show  ·  /quit",
                suggester=SuggestFromList(slash_names(), case_sensitive=False),
                id="prompt",
            )

    def on_mount(self) -> None:
        log = self.query_one("#log", RichLog)
        log.write("Routeway interactive session. Type /help for commands.")
        log.write(status_line(self.config_path))
        self.query_one("#prompt", Input).focus()

    async def action_quit(self) -> None:
        self.exit(0)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value.strip()
        event.input.value = ""
        if not line:
            return
        log = self.query_one("#log", RichLog)
        display = line if line.startswith("/") else f"/{line}"
        log.write(f"$ {display}")
        result = execute_slash(line, config=self.config_path)
        if result.new_config is not None:
            self.config_path = result.new_config
            self._refresh_status()
        if result.text:
            log.write(result.text.rstrip("\n"))
        if result.code != 0 and not result.text:
            log.write(f"exit {result.code}")
        if result.quit:
            self.exit(0)
            return
        if result.new_config is None:
            self._refresh_status()

    def _refresh_status(self) -> None:
        self.query_one("#status", Static).update(status_line(self.config_path))


def run_tui(config: Path | None = None) -> int:
    app = RoutewayApp(config_path=config)
    result = app.run()
    return int(result) if isinstance(result, int) else 0
