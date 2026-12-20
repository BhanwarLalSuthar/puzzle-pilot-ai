"""Loopback-only Playwright sessions and real UI controls."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode, urlsplit

from playwright.sync_api import (
    Browser,
    Error,
    Locator,
    Page,
    Route,
    TimeoutError,
    sync_playwright,
)

from .result import AgentError, Outcome

DEFAULT_URL = "http://127.0.0.1:5173"
START_HELP = "Run scripts/start_local_app.ps1 and check the local URLs and logs it prints."


def local_origin(url: str) -> str:
    """Accept only explicit loopback host spellings and an HTTP root origin."""
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parts.netloc != parts.netloc.strip()
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
        or "\\" in url
        or any(ord(ch) <= 32 for ch in url)
    ):
        raise ValueError("Use an HTTP loopback origin, for example " + DEFAULT_URL)
    host = f"[{parts.hostname}]" if parts.hostname == "::1" else parts.hostname
    return f"http://{host}" + (f":{parts.port}" if parts.port not in (None, 80) else "")


@dataclass(frozen=True, slots=True)
class BrowserOptions:
    url: str = DEFAULT_URL
    channel: str = "chrome"
    headed: bool = False
    width: int = 1440
    height: int = 900
    timeout_ms: int = 10_000
    delay_ms: int = 0
    mobile: bool = False
    video_dir: Path | None = None

    def __post_init__(self) -> None:
        local_origin(self.url)
        if min(self.width, self.height, self.timeout_ms) <= 0 or self.delay_ms < 0:
            raise ValueError("Viewport and timeout must be positive and delay nonnegative")
        if self.channel not in ("chrome", "chromium"):
            raise ValueError("Choose chrome or chromium")


@contextmanager
def launch(options: BrowserOptions) -> Iterator[Browser]:
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(
                channel="chrome" if options.channel == "chrome" else None,
                headless=not options.headed,
                timeout=options.timeout_ms,
            )
        except Error as exc:
            raise AgentError(
                Outcome.LAUNCH_FAILED,
                f"Could not launch {options.channel}. Use installed Chrome or run "
                f"python -m playwright install chromium and select --browser chromium. {exc}",
            ) from exc
        try:
            yield browser
        finally:
            if browser.is_connected():
                browser.close()


@contextmanager
def isolated_page(
    browser: Browser, options: BrowserOptions, *, device_scale_factor: float = 1
) -> Iterator[Page]:
    origin = local_origin(options.url)

    def restrict(route: Route) -> None:
        parts = urlsplit(route.request.url)
        if f"{parts.scheme}://{parts.netloc}" == origin:
            route.continue_()
        else:
            route.abort()

    context = browser.new_context(
        viewport={"width": options.width, "height": options.height},
        device_scale_factor=device_scale_factor,
        is_mobile=options.mobile,
        has_touch=options.mobile,
        service_workers="block",
        record_video_dir=options.video_dir,
    )
    context.set_default_timeout(options.timeout_ms)
    try:
        context.route("**/*", restrict)
        # The agent needs no WebSocket traffic, including Vite hot reload.
        context.route_web_socket("**/*", lambda socket: socket.close())
        yield context.new_page()
    finally:
        if browser.is_connected():
            context.close()


def open_app(
    page: Page, options: BrowserOptions, size: int | None = None, seed: int | None = None
) -> None:
    """Open the app root or its documented deterministic entry URL."""
    if size is not None and (size not in range(4, 9) or seed is None or not 0 <= seed < 2**53):
        raise ValueError("Seeded entry requires size 4–8 and a JavaScript-safe nonnegative seed")
    query = "?" + urlencode({"size": size, "seed": seed}) if size is not None else ""
    try:
        response = page.goto(local_origin(options.url) + "/" + query, wait_until="domcontentloaded")
        if response is None or not response.ok:
            raise AgentError(
                Outcome.SERVICE_UNAVAILABLE, "Frontend returned an error. " + START_HELP
            )
        page.get_by_role("heading", name="Regional Queens", exact=True).wait_for()
    except Error as exc:
        if page.is_closed() or "has been closed" in str(exc):
            raise
        raise AgentError(
            Outcome.SERVICE_UNAVAILABLE, "Frontend unavailable. " + START_HELP
        ) from exc


def tool(page: Page, name: str) -> Locator:
    return page.get_by_role("group", name="Placement tool").get_by_role(
        "button", name=name, exact=True
    )


def elapsed_ms(start: float) -> float:
    return (perf_counter() - start) * 1000


def browser_error(exc: Error, page: Page | None = None) -> AgentError:
    if (page is not None and page.is_closed()) or "has been closed" in str(exc):
        return AgentError(Outcome.DISCONNECTED, str(exc))
    if isinstance(exc, TimeoutError):
        return AgentError(Outcome.TIMEOUT, str(exc))
    return AgentError(Outcome.BROWSER_ERROR, str(exc))
