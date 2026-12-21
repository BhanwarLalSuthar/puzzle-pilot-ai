// Keep the gesture synchronous. The panel owns all cancellable work.
chrome.action.onClicked.addListener((tab) => {
  void chrome.sidePanel.open({ windowId: tab.windowId })
})
