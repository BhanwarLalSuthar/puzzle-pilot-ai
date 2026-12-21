# Autonomous Chrome agent

The Manifest V3 worker handles Chrome's toolbar action synchronously with
[sidePanel.open](https://developer.chrome.com/docs/extensions/reference/api/sidePanel#method-open).
That action grants [activeTab](https://developer.chrome.com/docs/extensions/develop/concepts/activeTab).
A panel opened through other browser UI can lack this grant. Capture failure asks for activation.

## Authority and lifetime

| Permission | Purpose |
|---|---|
| `activeTab` | Temporary user-granted permission for [captureVisibleTab](https://developer.chrome.com/docs/extensions/reference/api/tabs#method-captureVisibleTab). |
| `sidePanel` | Show controls and the current run in the existing Chrome window. |
| `scripting` | Inject the isolated Play adapter and perform a bounded read-only check of a dispatched click after cancellation. |
| `http://127.0.0.1/*` | [Extension-origin requests](https://developer.chrome.com/docs/extensions/develop/concepts/network-requests) to FastAPI. This grants HTTP loopback host access across ports. The extension CSP and client further limit network requests to 8000–8002. |

All assets are bundled. The public manifest key fixes the unpacked ID across directories. The server allows this exact extension origin only under the vision prefix, with existing Play origin checks intact. The ID is a routing restriction, not a secret. Trust the installed build and local API. Requests omit credentials, reject redirects and use bounded timeouts. Only theme and port preferences persist in extension local storage.

The React panel owns one state machine, a UUID, AbortController and a Web Lock shared across panels. Worker suspension loses no execution state. A hidden or destroyed panel cannot schedule more clicks. A reopened panel starts idle. No persisted jobs or alarms exist. A new run opens a sequenced port to one main-frame document. The content script validates the sender, port name, sequence and command. It disarms on trusted manual input or visibility change. The panel watches tab changes and navigation, checks active tab and window around capture, and binds resume to the original document and puzzle. Disconnecting aborts outstanding work. An issued toggle can settle after cancellation. The adapter can check its revision and intended cell without replaying it.

## Capture and decision

1. Check the URL and [Play contract](browser-contract.md), including title, identity, visible board, revision and available controls. Switch to Queen mode. Use only the named completion dialog's Close button to expose a solved board.
2. Space capture calls by at least 540 ms including a fresh interval on acquisition of the run lock. Chrome [limits calls](https://developer.chrome.com/docs/extensions/reference/api/tabs#property-MAX_CAPTURE_VISIBLE_TAB_CALLS_PER_SECOND) to two per second. Send the unchanged viewport PNG only after checking identity and layout again. Drop image references after use.
3. `/solve` supplies a replay-verified complete plan for classical and hybrid search. Hold action IDs and re-read geometry on every move with `/observe`. For live policies `/step` uses the shared ten-channel encoder, legal ranking and the first yield of `live_steps`. Each sampled decision uses seed 42 plus the number of verified moves in that run. Resume starts a fresh stream. Verification and the next decision can share a response. Discard that decision on any mismatch. No live move depends on expert search.
4. Map each fresh pixel center to CSS as `(x × innerWidth / image_width, y × innerHeight / image_height)`. This accounts for zoom and device scaling independently on both axes. Viewport coordinates already include scroll. Compare the board rectangle, dimensions, scroll and device scale again before clicking. Recapture up to three times on layout drift. Reject pinch zoom. Hit-test the mapped point and require the documented row and column, empty enabled target, Queen mode, matching session and revision in one synchronous callback.
5. Click the native button once. Wait for one revision and idle Play, allow animation to settle, then verify the exact oriented regions, prior queens plus the target, and visible notes minus any covered note. Confirmation requires a visually solved board and Play's solved status. Recognition, search failures, legal dead ends and inconsistent states remain distinct. A missing acknowledgment stops execution. Only a new explicit run can authorize another placement.

The DOM supplies control and synchronization checks. No region matrix, board size, queen list, reference solution or puzzle identifier enters vision. The local service receives pixels and solver options only. A visually plausible misrecognition can still pass local consistency checks. A browser tab switch and capture cannot be one atomic transaction, so stale captures are discarded. See [Phase 10A](phase10a.md) for evaluation scope.
