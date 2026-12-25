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
    let code = ''
    if (typeof detail === 'string') message = detail
    else if (detail && typeof detail === 'object' && !Array.isArray(detail)) {
      message = detail.message || detail.code || message
      code = detail.code || ''
    } else if (Array.isArray(detail)) message = detail.map((d) => d.msg || '').join('；') || message
    const err = new Error(message)
    err.status = res.status
    err.code = code
    throw err
  }
  return data
}

async function request(url, options = {}) {
  let token = ''
  try { token = localStorage.getItem('ear_auth_token') || '' } catch (e) { token = '' }
  const res = await fetch(url, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(options.headers || {}),
    },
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
  ttsSay: (text, voice = 'xiaoya', speed = 0, priority = 0) =>
    request(`/api/tts/say?text=${encodeURIComponent(text)}&voice=${encodeURIComponent(voice)}&speed=${speed}&priority=${priority}`),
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

  // 背诵记忆教练：整篇评分与历史趋势
  reciteScore: (sessionId, startedAt = null) => {
    const q = startedAt != null && Number.isFinite(Number(startedAt)) ? `?started_at=${encodeURIComponent(Number(startedAt))}` : ''
    return request(`/api/recite/sessions/${encodeURIComponent(sessionId)}/score${q}`)
  },
  triggerReciteScore: (sessionId, startedAt = null, force = false) => {
    const params = new URLSearchParams()
    if (startedAt != null && Number.isFinite(Number(startedAt))) params.set('started_at', String(Number(startedAt)))
    if (force) params.set('force', 'true')
    const qs = params.toString()
    return request(`/api/recite/sessions/${encodeURIComponent(sessionId)}/score${qs ? `?${qs}` : ''}`, { method: 'POST' })
  },
  reciteScoreHistory: (scriptId = '', limit = 8) =>
    request(`/api/recite/scores?script_id=${encodeURIComponent(scriptId)}&limit=${encodeURIComponent(limit)}`),

  // 答辩模式：会话与录音
  defenseSessions: () => request('/api/defense/sessions'),
  defenseSession: (id) => request(`/api/defense/sessions/${encodeURIComponent(id)}`),
  defenseEvents: (id) => request(`/api/defense/sessions/${encodeURIComponent(id)}/events`),
  defenseAudioUrl: (id) => `/api/defense/sessions/${encodeURIComponent(id)}/audio`,
  deleteDefenseSession: (id, deleteAudio = false) =>
    request(`/api/defense/sessions/${encodeURIComponent(id)}?delete_audio=${deleteAudio ? 'true' : 'false'}`, { method: 'DELETE' }),

  // 离线转写 / 转写工作台
  offlineCapability: () => request('/api/offline/capability'),
  offlineTranscribe: (sessionId, forceRerun = false) =>
    request(`/api/offline/sessions/${encodeURIComponent(sessionId)}/transcribe`, {
      method: 'POST', body: JSON.stringify({ force_rerun: !!forceRerun }),
    }),
  offlineJobs: (sessionId) => request(`/api/offline/sessions/${encodeURIComponent(sessionId)}/jobs`),
  offlineJob: (jobId) => request(`/api/offline/jobs/${encodeURIComponent(jobId)}`),
  offlineCancelJob: (jobId) => request(`/api/offline/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' }),
  offlineRetryJob: (jobId) => request(`/api/offline/jobs/${encodeURIComponent(jobId)}/retry`, { method: 'POST' }),
  offlineTranscript: (sessionId, runId = '') =>
    request(`/api/offline/sessions/${encodeURIComponent(sessionId)}/transcript${runId ? `?run_id=${encodeURIComponent(runId)}` : ''}`),
  offlineEditSegment: (runId, segmentId, payload) =>
    request(`/api/offline/runs/${encodeURIComponent(runId)}/segments/${encodeURIComponent(segmentId)}`, {
      method: 'PATCH', body: JSON.stringify(payload),
    }),
  offlineUndoSegment: (runId, segmentId) =>
    request(`/api/offline/runs/${encodeURIComponent(runId)}/segments/${encodeURIComponent(segmentId)}/undo`, { method: 'POST' }),
  offlineEditSpeaker: (runId, clusterId, payload) =>
    request(`/api/offline/runs/${encodeURIComponent(runId)}/speakers/${encodeURIComponent(clusterId)}`, {
      method: 'PATCH', body: JSON.stringify(payload),
    }),
  offlineUndoSpeaker: (runId, clusterId) =>
    request(`/api/offline/runs/${encodeURIComponent(runId)}/speakers/${encodeURIComponent(clusterId)}/undo`, { method: 'POST' }),

  // 术语库与证据约束式纠错建议
  correctionStatus: () => request('/api/correction/status'),
  termsList: () => request('/api/terms'),
  offlineAddTerm: (payload) => request('/api/terms', { method: 'POST', body: JSON.stringify(payload) }),
  offlineImportTerms: (payload) => request('/api/terms/import', { method: 'POST', body: JSON.stringify(payload) }),
  offlineUpdateTerm: (termId, payload) =>
    request(`/api/terms/${encodeURIComponent(termId)}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  offlineGenerateSuggestions: (runId, payload = {}) =>
    request(`/api/offline/runs/${encodeURIComponent(runId)}/suggestions`, { method: 'POST', body: JSON.stringify(payload) }),
  offlineSuggestions: (runId) => request(`/api/offline/runs/${encodeURIComponent(runId)}/suggestions`),
  offlineAcceptSuggestion: (suggestionId, payload = {}) =>
    request(`/api/offline/suggestions/${encodeURIComponent(suggestionId)}/accept`, {
      method: 'POST', body: JSON.stringify(payload),
    }),
  offlineRejectSuggestion: (suggestionId) =>
    request(`/api/offline/suggestions/${encodeURIComponent(suggestionId)}/reject`, { method: 'POST' }),
  offlineUndoSuggestion: (suggestionId) =>
    request(`/api/offline/suggestions/${encodeURIComponent(suggestionId)}/undo`, { method: 'POST' }),
  offlineExport: async (runId, format = 'json') => {
    const res = await fetch(`/api/offline/runs/${encodeURIComponent(runId)}/export?format=${encodeURIComponent(format)}`)
    if (!res.ok) {
      let msg = '导出失败'
      try { const d = await res.json(); msg = (d.detail && d.detail.message) || msg } catch (e) { /* ignore */ }
      throw new Error(msg)
    }
    return res.blob()
  },

  // 答辩纪要与复盘
  offlineGetMinutes: (runId) => request(`/api/offline/runs/${encodeURIComponent(runId)}/minutes`),
  offlineGenerateMinutes: (runId, force = false) =>
    request(`/api/offline/runs/${encodeURIComponent(runId)}/minutes`, {
      method: 'POST', body: JSON.stringify({ force: !!force }),
    }),
  reviewStatus: () => request('/api/review/status'),
  offlineGenerateReview: (runId, forceRerun = false) =>
    request(`/api/offline/runs/${encodeURIComponent(runId)}/review`, {
      method: 'POST', body: JSON.stringify({ force_rerun: !!forceRerun }),
    }),
  offlineGetReview: (runId, reviewRunId = '') =>
    request(`/api/offline/runs/${encodeURIComponent(runId)}/review${reviewRunId ? `?review_run_id=${encodeURIComponent(reviewRunId)}` : ''}`),
  offlineListReviews: (runId) => request(`/api/offline/runs/${encodeURIComponent(runId)}/reviews`),
  // 脱稿自测训练档案与纵向进步复盘（独立 training.db）
  trainingProgress: (scriptId = '', limit = 20) =>
    request(`/api/training/progress?script_id=${encodeURIComponent(scriptId)}&limit=${encodeURIComponent(limit)}`),
  trainingSessions: (params = {}) => {
    const qs = new URLSearchParams()
    if (params.scriptId) qs.set('script_id', params.scriptId)
    if (params.mode) qs.set('mode', params.mode)
    if (params.limit) qs.set('limit', String(params.limit))
    return request(`/api/training/sessions${qs.toString() ? `?${qs}` : ''}`)
  },
  trainingSessionDetail: (id) => request(`/api/training/sessions/${encodeURIComponent(id)}`),
  trainingMastery: (scriptId) => request(`/api/training/mastery/${encodeURIComponent(scriptId)}`),
  trainingMasteryDebt: () => request('/api/training/mastery-debt'),
  trainingMasteryFocus: (payload) =>
    request('/api/training/mastery/focus', { method: 'POST', body: JSON.stringify(payload) }),
  trainingQa: (params = {}) => {
    const qs = new URLSearchParams()
    if (params.scriptId) qs.set('script_id', params.scriptId)
    if (params.status) qs.set('status', params.status)
    if (params.limit) qs.set('limit', String(params.limit))
    return request(`/api/training/qa${qs.toString() ? `?${qs}` : ''}`)
  },
  trainingSetQaStatus: (id, passed) =>
    request(`/api/training/qa/${encodeURIComponent(id)}/status?passed=${passed ? 'true' : 'false'}`, { method: 'POST' }),
  trainingBenchmarks: (limit = 20) => request(`/api/training/benchmarks?limit=${encodeURIComponent(limit)}`),
  submitTermFeedback: (wrong, right) =>
    request('/api/training/terms/feedback', { method: 'POST', body: JSON.stringify({ wrong, right }) }),
  reviewGetByRunId: (reviewRunId) => request(`/api/review/runs/${encodeURIComponent(reviewRunId)}`),
  reviewUpdateItem: (reviewRunId, itemId, payload) =>
    request(`/api/review/runs/${encodeURIComponent(reviewRunId)}/items/${encodeURIComponent(itemId)}`, {
      method: 'PATCH', body: JSON.stringify(payload),
    }),
  reviewUndoItem: (reviewRunId, itemId) =>
    request(`/api/review/runs/${encodeURIComponent(reviewRunId)}/items/${encodeURIComponent(itemId)}/undo`, { method: 'POST' }),
  reviewExport: async (reviewRunId, format = 'json') => {
    const res = await fetch(`/api/review/runs/${encodeURIComponent(reviewRunId)}/export?format=${encodeURIComponent(format)}`)
    if (!res.ok) {
      let msg = '复盘导出失败'
      try { const d = await res.json(); msg = (d.detail && d.detail.message) || msg } catch (e) { /* ignore */ }
      throw new Error(msg)
    }
    return res.blob()
  },

  // ---------------------------------------------------------------- 实训场景（面试 / 汇报急救 / 60 秒挑战）
  coachClinicAnalyze: (payload) => request('/api/coach/clinic/analyze', { method: 'POST', body: JSON.stringify(payload) }),
  coachClinicCompress: (payload) => request('/api/coach/clinic/compress', { method: 'POST', body: JSON.stringify(payload) }),
  coachChallengeTopics: () => request('/api/coach/challenge/topics'),
  coachChallengeEvaluate: (payload) => request('/api/coach/challenge/evaluate', { method: 'POST', body: JSON.stringify(payload) }),
  coachChallengeSave: (payload) => request('/api/coach/challenge/save', { method: 'POST', body: JSON.stringify(payload) }),
  coachInterviewStart: (payload) => request('/api/coach/interview/start', { method: 'POST', body: JSON.stringify(payload) }),
  coachInterviewTurn: (payload) => request('/api/coach/interview/turn', { method: 'POST', body: JSON.stringify(payload) }),
  coachInterviewFinish: (sessionId) =>
    request('/api/coach/interview/finish', { method: 'POST', body: JSON.stringify({ session_id: sessionId }) }),

  // 用户账号、专属稿本库与个人数据看板
  authRegister: (username, password) =>
    request('/api/auth/register', { method: 'POST', body: JSON.stringify({ username, password }) }),
  authLogin: (username, password) =>
    request('/api/auth/login', { method: 'POST', body: JSON.stringify({ username, password }) }),
  authLogout: () => request('/api/auth/logout', { method: 'POST', body: '{}' }),
  authMe: () => request('/api/auth/me'),
  myScripts: () => request('/api/user/scripts'),
  createMyScript: (payload) =>
    request('/api/user/scripts', { method: 'POST', body: JSON.stringify(payload) }),
  updateMyScript: (id, payload) =>
    request(`/api/user/scripts/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify(payload) }),
  deleteMyScript: (id) =>
    request(`/api/user/scripts/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  importLocalToMine: (scriptId) =>
    request('/api/user/scripts/import', { method: 'POST', body: JSON.stringify({ script_id: scriptId }) }),
  myDashboard: () => request('/api/user/dashboard'),
}

export function coachDictateWsUrl() {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}/ws/coach-dictate`
}

export function wsUrl(scriptId) {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}/ws/session?script_id=${encodeURIComponent(scriptId)}`
}