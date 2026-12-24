// v2.0 共享小工具：TTS 长文本分段朗读（绕开 /api/tts/say 单句 80 字截断）、文件解析、字数与秒数格式化
import { api } from './api'

export function countUnits(text) {
  const t = String(text || '')
  const cjk = (t.match(/[一-鿿]/g) || []).length
  const en = (t.match(/[A-Za-z]+(?:'[A-Za-z]+)?/g) || []).length
  const nums = (t.match(/\d+(?:\.\d+)?/g) || []).length
  return cjk + en + nums
}

export function fmtSec(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

function splitForTts(text, limit = 72) {
  const clean = String(text || '').replace(/\s+/g, ' ').trim()
  if (!clean) return []
  const parts = []
  let rest = clean
  while (rest.length > limit) {
    let cut = -1
    for (const mark of ['。', '！', '？', '；', '，', '、', '.', ',', ' ']) {
      const idx = rest.lastIndexOf(mark, limit)
      if (idx >= Math.floor(limit * 0.4)) {
        cut = idx + 1
        break
      }
    }
    if (cut <= 0) cut = limit
    parts.push(rest.slice(0, cut).trim())
    rest = rest.slice(cut).trim()
  }
  if (rest) parts.push(rest)
  return parts.filter(Boolean)
}

// 顺序朗读长文本（支持分段合成保证不被 80 字截断；voice 英文自动切换）
export async function speakTextSequential(text, { voice = 'xiaoya', onState } = {}) {
  const isEn = /^[\x00-\x7F\s]+$/.test(text || '') || ((text.match(/[A-Za-z]/g) || []).length > (text.match(/[一-鿿]/g) || []).length * 2)
  const useVoice = isEn ? 'en_lessac' : voice
  const chunks = splitForTts(text, isEn ? 200 : 72)
  let stopped = false
  let currentAudio = null
  if (onState) onState(true)

  const stop = () => {
    stopped = true
    if (currentAudio) {
      try { currentAudio.pause() } catch (e) { /* ignore */ }
    }
    if (onState) onState(false)
  }

  const done = (async () => {
    try {
      for (const c of chunks) {
        if (stopped) break
        // 先合成拿到音频，减少段间空白
        const res = await api.ttsSay(c, useVoice)
        if (stopped) break
        if (!res || !res.audio_url) continue
        await new Promise((resolve) => {
          const audio = new Audio(res.audio_url)
          currentAudio = audio
          audio.onended = () => resolve()
          audio.onerror = () => resolve()
          audio.play().catch(() => resolve())
        })
      }
    } catch (e) {
      // 语音播报失败不阻断文字练习
    } finally {
      if (onState) onState(false)
    }
  })()

  return { stop, done }
}

export function readFileAsText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result || ''))
    reader.onerror = () => reject(new Error('文件读取失败'))
    reader.readAsText(file, 'utf-8')
  })
}

export async function extractFileText(file) {
  if (!file) return ''
  const name = String(file.name || '').toLowerCase()
  if (name.endsWith('.docx')) {
    const buf = await file.arrayBuffer()
    const mammothMod = await import('mammoth')
    const mammoth = mammothMod.default || mammothMod
    const out = await mammoth.extractRawText({ arrayBuffer: buf })
    return String(out.value || '').trim()
  }
  return (await readFileAsText(file)).trim()
}

export function downloadDataUrl(dataUrl, filename) {
  const a = document.createElement('a')
  a.href = dataUrl
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
}

export async function copyTextToClipboard(text) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch (e) { /* fallback below */ }
  try {
    const ta = document.createElement('textarea')
    ta.value = text
    ta.style.position = 'fixed'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.select()
    document.execCommand('copy')
    document.body.removeChild(ta)
    return true
  } catch (e) {
    return false
  }
}
