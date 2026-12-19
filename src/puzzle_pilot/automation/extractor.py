"""Read a coherent idle snapshot from rendered DOM attributes."""

from time import perf_counter

from playwright.sync_api import Page

from .browser import START_HELP, elapsed_ms
from .observation import Observation
from .result import AgentError, Outcome

BOARD = '[data-testid="puzzle-board"]'

# One synchronous read in the page prevents multiple React commits from mixing
# fields of differently timed snapshots. The clock and React state are ignored.
_SNAPSHOT = """
previous => {
    const find = id => document.querySelector('[data-testid="' + id + '"]');
    const visible = node => node && node.getClientRects().length > 0 &&
        getComputedStyle(node).visibility === 'visible';
    const board = find('puzzle-board');
    const status = find('board-status');
    const size = find('size-selector');
    const message = status?.textContent.trim() ?? '';
    const alert = status?.classList.contains('alert') ?? false;
    if (!board && alert) return {unavailable: message};
    if (!visible(board) || board.getAttribute('aria-busy') === 'true' || size?.disabled)
        return false;
    const id = board.getAttribute('data-puzzle-id');
    const revision = board.getAttribute('data-revision');
    if (previous && id === previous.id &&
        (previous.revision === null || revision === previous.revision) && !alert)
        return false;
    const started = performance.now();
    const queen = [...document.querySelectorAll('[aria-label="Placement tool"] button')]
        .find(button => button.textContent.trim() === 'Queen');
    const dialog = document.querySelector('dialog[open] [id="dialog-title"]');
    const snapshot = {
        id, revision, message, alert, busy: board.getAttribute('aria-busy'),
        size: visible(size) ? size.value : null,
        progress: visible(find('queen-count')) ? find('queen-count').textContent.trim() : '',
        status: visible(status) ? status.getAttribute('data-status') : null,
        queenMode: visible(queen) ? queen.getAttribute('aria-pressed') : null,
        completion: Boolean(visible(dialog) && dialog.textContent.trim() === 'Puzzle completed'),
        cells: [...board.children].filter(node => node.matches('button') && visible(node))
            .map(node => ['testid', 'row', 'col', 'region', 'queen', 'mark']
                .map(name => node.getAttribute('data-' + name)))
    };
    return {...snapshot, readMs: performance.now() - started};
}
"""


def observe(
    page: Page,
    *,
    previous: Observation | None = None,
    replacement: bool = False,
    timings: list[float] | None = None,
) -> Observation:
    """Optionally wait until an idle board advances, is replaced or reports rejection."""
    arg = None
    if previous is not None:
        arg = {
            "id": previous.puzzle_id,
            "revision": None if replacement else str(previous.revision),
        }
    handle = page.wait_for_function(_SNAPSHOT, arg=arg)
    started = perf_counter()
    try:
        raw = handle.json_value()
    finally:
        handle.dispose()
    if "unavailable" in raw:
        raise AgentError(Outcome.SERVICE_UNAVAILABLE, raw["unavailable"] + " " + START_HELP)
    try:
        if raw["busy"] != "false":
            raise ValueError("Board must publish its idle state")
        return Observation.from_dom(raw)
    except (ValueError, TypeError, KeyError) as exc:
        raise AgentError(Outcome.MALFORMED_BOARD, str(exc)) from exc
    finally:
        if timings is not None:
            timings.append(raw.get("readMs", 0) + elapsed_ms(started))
