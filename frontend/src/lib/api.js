async function parseResponse(res) {
  let data = null
  try {
    data = await res.json()
  } catch (e) {
    data = null
  }
  if (!res.ok) {
    const detail = data && (data.detail || data.message)
    let message = '请求失败，请稍后重试'
    if (typeof detail === 'string') message = detail
    else if (Array.isArray(detail)) message = detail.map((d) => d.msg || '').join('；') || message
    const err = new Error(message)
    err.status = res.status
    throw err
  }
  return data
}

async function request(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
  })
  return parseResponse(res)
}

export const api = {
  health: () => request('/api/health'),
  samples: () => request('/api/samples'),
  listScripts: () => request('/api/scripts'),
  getScript: (id) => request(`/api/scripts/${encodeURIComponent(id)}`),
  createScript: (payload) => request('/api/scripts', { method: 'POST', body: JSON.stringify(payload) }),
  updateScript: (id, payload) =>
    request(`/api/scripts/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify(payload) }),
  deleteScript: (id) => request(`/api/scripts/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  prewarm: (script_id, voice, speed = 0) =>
    request('/api/tts/prewarm', { method: 'POST', body: JSON.stringify({ script_id, voice, speed }) }),
  ttsPreview: (voice, speed = 0) =>
    request(`/api/tts/preview?voice=${encodeURIComponent(voice)}&speed=${speed}`),
  ttsCacheStats: () => request('/api/tts/cache'),
  clearTtsCache: () => request('/api/tts/cache', { method: 'DELETE' }),
  getSpeakerProfile: () => request('/api/speaker/profile'),
  clearSpeakerProfile: () => request('/api/speaker/profile', { method: 'DELETE' }),
  enrollSpeakerProfile: async (pcmBuffer) => {
    const res = await fetch('/api/speaker/enroll', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: pcmBuffer,
    })
    return parseResponse(res)
  },
  refreshLlm: () => request('/api/llm/refresh', { method: 'POST' }),
  scoreSemanticLab: (payload) => request('/api/semantic-lab/score', { method: 'POST', body: JSON.stringify(payload) }),
  judgeSemanticLab: (payload) => request('/api/semantic-lab/judge', { method: 'POST', body: JSON.stringify(payload) }),
}

export function wsUrl(scriptId) {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}/ws/session?script_id=${encodeURIComponent(scriptId)}`
}
