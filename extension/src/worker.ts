// One generation per worker lifetime. No work or screenshots survive a restart.
const generation = crypto.randomUUID()
chrome.action.onClicked.addListener(({ windowId, id }) => {
  void chrome.sidePanel.open({ windowId })
  void chrome.runtime.sendMessage({ activated: id, windowId }).catch(() => {
    // A newly opened panel may not have installed its listener yet.
  })
})
chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (sender.url === chrome.runtime.getURL('panel.html') && message === 'generation')
    reply(generation)
})
chrome.runtime.onConnect.addListener((port) => {
  // The bundled demo receives its own document-scoped connection.
  if (port.name.startsWith('pilot-demo:')) return
  if (port.name !== 'run' || port.sender?.url !== chrome.runtime.getURL('panel.html'))
    port.disconnect()
  else port.postMessage(generation)
})
