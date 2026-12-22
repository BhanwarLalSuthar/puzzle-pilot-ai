# Autonomous Chrome agent

The Manifest V3 worker handles Chrome's toolbar action synchronously with
[sidePanel.open](https://developer.chrome.com/docs/extensions/reference/api/sidePanel#method-open).
That action grants [activeTab](https://developer.chrome.com/docs/extensions/develop/concepts/activeTab).
This user gesture applies to the invoked tab. Chrome can retain it across same-origin navigation. A second Play tab in the same window can show the panel without a grant. The loopback host permission lets the panel inspect that tab's document even when Chrome denies capture.

## Readiness

The panel checks the active URL, main frame document ID, Play title and board presence without capturing. The content script checks the full contract before interaction. Readiness separately tracks the last API connection, vision capabilities, selected solver, running state and capture evidence. The panel checks capabilities on mount, port change, explicit reconnect and run start. A successful check cannot guarantee that the backend will still be available later.

Each document starts with unknown capture authority. A toolbar message for the active tab allows a fresh attempt. Only a successful user-initiated capture sets verified. A Chrome permission error blocks Start, Restart and Resume on that document, even after Stop or a tab round trip, until another activation. Quota and renderer errors do not imply a missing grant. Evidence lives in panel memory and expires when the panel unloads. No screenshot is taken for a status indicator.

## Authority and lifetime

| Permission | Purpose |
|---|---|
| `activeTab` | Temporary user-granted permission for [captureVisibleTab](https://developer.chrome.com/docs/extensions/reference/api/tabs#method-captureVisibleTab). |
| `sidePanel` | Show controls and the current run in the existing Chrome window. |
| `scripting` | Inject the isolated Play adapter and perform a bounded read-only check of a dispatched click after cancellation. |
| `http://127.0.0.1/*` | [Extension-origin requests](https://developer.chrome.com/docs/extensions/develop/concepts/network-requests) to FastAPI. This grants HTTP loopback host access across ports. The extension CSP and client further limit network requests to 8000–8002. |

All assets are bundled. The public manifest key fixes the unpacked ID across directories. The server allows this exact extension origin only under the vision prefix, with existing Play origin checks intact. The ID is a routing restriction, not a secret. Trust the installed build and local API. Requests omit credentials, reject redirects and use bounded timeouts. Only theme and port preferences persist in extension local storage.

The React panel owns one state machine, a UUID, AbortController and a Web Lock shared across panels. A run opens a worker port and keeps its initial generation ID. A disconnect pauses the run. A fresh generation check before each placement also catches a [worker restart](https://developer.chrome.com/docs/extensions/develop/concepts/service-workers/lifecycle) before disconnect notification. The worker never owns a plan. A hidden or destroyed panel cannot schedule more clicks. A reopened panel starts idle. No persisted jobs or alarms exist. A new run opens a sequenced port to one main-frame document. The content script validates the sender, port name, sequence and command. It disarms on trusted manual input or visibility change. The panel watches tab changes and navigation, checks active tab and window around capture, and binds resume to the original document and puzzle. Disconnecting aborts outstanding work. An issued toggle can settle after cancellation. The adapter can check its revision and intended cell without replaying it. The canceled run holds the lock during that bounded read and can only publish to its original run ID. New starts wait for this work to drain. A destroyed panel cannot guarantee reconciliation. Review Play before another run.

## Adapter boundary

The URL allowlist selects local Play only. `adapter.ts` binds the active window, tab, main document and observed puzzle, sequences command replies and guards capture. `controls.ts` checks a fresh snapshot against the expected one and rejects busy or terminal writes. `content.ts` implements the synchronous page operations for Queen mode, completion handling, geometry and hit testing. The agent sees snapshots and image-derived coordinates. The separate local fixture exercises the production command port, stale revisions and occupied targets without the React application.

## Capture and decision

1. Check the URL and [Play contract](browser-contract.md), including title, identity, visible board, revision and available controls. Switch to Queen mode. Use only the named completion dialog's Close button to expose a solved board.
2. Space capture calls by at least 540 ms including a fresh interval on acquisition of the run lock. Chrome [limits calls](https://developer.chrome.com/docs/extensions/reference/api/tabs#property-MAX_CAPTURE_VISIBLE_TAB_CALLS_PER_SECOND) to two per second. Send the unchanged viewport PNG only after checking identity and layout again. Drop image references after use.
3. `/solve` supplies a replay-verified complete plan for classical and hybrid search. Hold action IDs and re-read geometry on every move with `/observe`. For live policies `/step` uses the shared ten-channel encoder, legal ranking and the first yield of `live_steps`. Each sampled decision uses seed 42 plus the number of verified moves in that run. Resume starts a fresh stream. Verification and the next decision can share a response. Discard that decision on any mismatch. No live move depends on expert search.
4. Map each fresh pixel center to CSS as `(x × innerWidth / image_width, y × innerHeight / image_height)`. This accounts for zoom and device scaling independently on both axes. Viewport coordinates already include scroll. Compare the board rectangle, dimensions, scroll and device scale again before clicking. Share a limit of three additional scans per run across layout drift and transient missing, obscured or uncertain visual evidence. Invalid queen states and invalid region structure pause immediately. Repeated uncertainty preserves the last confirmed preview and requires explicit resumption. Reject pinch zoom. Hit-test the mapped point and require the documented row and column, empty enabled target, Queen mode, matching session and revision in one synchronous callback.
5. Click the native button once. Wait for one revision and idle Play, allow animation to settle, then verify the exact oriented regions, prior queens plus the target, and visible notes minus any covered note. Confirmation requires a visually solved board and Play's solved status. Recognition, search failures, legal dead ends and inconsistent states remain distinct. A missing acknowledgment stops execution. Only a new explicit run can authorize another placement.

The DOM supplies control and synchronization checks. No region matrix, board size, queen list, reference solution or puzzle identifier enters vision. The local service receives pixels and solver options only. A visually plausible misrecognition can still pass local consistency checks. A browser tab switch and capture cannot be one atomic transaction, so stale captures are discarded. See [Phase 10A](phase10a.md) and [Phase 10B](phase10b.md) for verification scope.

## Development runtime

The [offline diagnostic](phase10e.md) is a separate extension entry point. Development
code can import the existing HTTP client or instantiate the native Client. Neither
runtime retries through the other. The native worker receives a transferred image
buffer or an observable position. It has no tab adapter. The page can request
recognition, a single live decision or a replay-verified solve. Every new solve
uses a request ID. A worker-generation check discards messages after termination.
The queue releases completed jobs and the page invalidates older renders on Clear
and Cancel. Session disposal is serialized. Closing the page also ends the worker.

Production integration remains subject to owner review. It would need to bind
each result to the current capture, document, revision, tab and run, invalidate
stale plans, and repeat the production hit tests, pixel checks, focus and recovery
regressions. Offline file replay supplies no evidence about autonomous clicking.
