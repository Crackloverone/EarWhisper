export function fmtClock(ts) {
  if (!ts) return '--:--'
  const d = new Date(ts)
  const p = (n) => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

export function fmtDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0))
  const m = Math.floor(s / 60)
  const r = s % 60
  if (m <= 0) return `${r} 秒`
  return `${m} 分 ${String(r).padStart(2, '0')} 秒`
}

export function fmtSeconds(seconds, digits = 1) {
  const n = Number(seconds) || 0
  return n.toFixed(digits)
}

export function fmtMs(ms) {
  if (ms === null || ms === undefined) return '—'
  const n = Number(ms)
  if (n < 1000) return `${Math.round(n)} ms`
  return `${(n / 1000).toFixed(2)} s`
}

export function fmtDate(ts) {
  if (!ts) return ''
  const d = new Date(ts * 1000)
  const now = new Date()
  const sameYear = d.getFullYear() === now.getFullYear()
  const md = `${d.getMonth() + 1} 月 ${d.getDate()} 日`
  return sameYear ? md : `${d.getFullYear()} 年 ${md}`
}

export function estimateFromText(text) {
  const paragraphs = String(text || '')
    .replace(/\r\n/g, '\n')
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean)
  let cues = 0
  let chars = 0
  for (const p of paragraphs) {
    const clean = p.replace(/[#>*`\-]/g, ' ').trim()
    const parts = clean.split(/[。！？!?…]+/).map((x) => x.trim()).filter(Boolean)
    for (const part of parts) {
      const n = part.replace(/[\s\p{P}\p{S}]/gu, '').length
      if (!n) continue
      chars += n
      cues += Math.max(1, Math.ceil(n / 240))
    }
  }
  return {
    cues,
    chars,
    seconds: chars ? Math.max(10, Math.round(chars / 3.8)) : 0,
  }
}

export function clamp(n, a, b) {
  return Math.max(a, Math.min(b, n))
}

export function cx(...items) {
  return items.filter(Boolean).join(' ')
}

const CN_DIGITS = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九']

export function progressText(cue, consumedNorm) {
  // 返回每个字符是否已读，用于句内进度着色
  let ord = 0
  return Array.from(cue.text || '').map((ch) => {
    const alnum = /[A-Za-z0-9\u4e00-\u9fff]/.test(ch)
    const item = { ch, spoken: false, active: false }
    if (alnum) {
      if (ord < consumedNorm) item.spoken = true
      else if (ord === consumedNorm) item.active = true
      ord += 1
    }
    return item
  })
}

export function highlightText(text, query) {
  void CN_DIGITS
  return text
}