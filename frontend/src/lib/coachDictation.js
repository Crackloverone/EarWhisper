// v2.0 实时自由听写 Hook：连接后端 /ws/coach-dictate，与 CoachSession 提词对齐完全隔离。
// 支持 push（手动作答段：点「答完了」精修返回整段）与 continuous（连续试讲/60 秒挑战：静音自动切句 + 实时统计停顿）。
import { useCallback, useEffect, useRef, useState } from 'react'
import { AudioCapture } from './audio'
import { coachDictateWsUrl } from './api'

export function useCoachDictation() {
  const [micOpen, setMicOpen] = useState(false)
  const [isListening, setIsListening] = useState(false)
  const [partial, setPartial] = useState('')
  const [segments, setSegments] = useState([])
  const [error, setError] = useState('')
  const [level, setLevel] = useState(0)
  const [curPauseS, setCurPauseS] = useState(0)
  const [maxPauseS, setMaxPauseS] = useState(0)
  const [pauseCount, setPauseCount] = useState(0)

  const wsRef = useRef(null)
  const capRef = useRef(null)
  const micStreamRef = useRef(null)
  const sendingRef = useRef(false)
  const listeningRef = useRef(false)
  const partialRef = useRef('')
  const segmentsRef = useRef([])
  const levelRef = useRef(0)
  const pendingFinalRef = useRef(null)
  const sessionStartRef = useRef(0)
  const curSilenceRef = useRef(0)
  const maxPauseRef = useRef(0)
  const pauseCountRef = useRef(0)
  const silenceCountedRef = useRef(false)
  const openedRef = useRef(false)
  const unmountedRef = useRef(false)

  const handleMessage = useCallback((ev) => {
    let msg = null
    try { msg = JSON.parse(ev.data) } catch (e) { return }
    if (!msg || typeof msg !== 'object') return
    if (msg.type === 'partial') {
      partialRef.current = msg.text || ''
      if (!unmountedRef.current) setPartial(partialRef.current)
    } else if (msg.type === 'segment') {
      const nowS = sessionStartRef.current ? (performance.now() - sessionStartRef.current) / 1000 : (msg.end_s || 0)
      const dur = Math.max(0.5, Number(msg.end_s || 0) - Number(msg.start_s || 0))
      // 服务端静音阈值触发切句后会多等约 1.25s，回退这段静音还原真实发声结束时刻
      const speechEndS = Math.max(0, nowS - 1.2)
      const prevEnd = segmentsRef.current.length ? segmentsRef.current[segmentsRef.current.length - 1].end_s : 0
      const st = Math.max(prevEnd, Math.max(0, speechEndS - dur))
      const en = Math.max(st + 0.5, speechEndS)
      const entry = { text: msg.text || '', start_s: Math.round(st * 10) / 10, end_s: Math.round(en * 10) / 10 }
      if (entry.text) {
        segmentsRef.current = [...segmentsRef.current, entry]
        if (!unmountedRef.current) setSegments(segmentsRef.current)
      }
      partialRef.current = ''
      if (!unmountedRef.current) setPartial('')
    } else if (msg.type === 'final') {
      const pf = pendingFinalRef.current
      partialRef.current = msg.text || ''
      if (pf) {
        window.clearTimeout(pf.timer)
        pendingFinalRef.current = null
        pf.resolve(msg)
      }
    } else if (msg.type === 'error') {
      if (!unmountedRef.current) setError(msg.message || '语音识别通道出错')
    }
  }, [])

  const close = useCallback(() => {
    openedRef.current = false
    sendingRef.current = false
    listeningRef.current = false
    if (pendingFinalRef.current) {
      window.clearTimeout(pendingFinalRef.current.timer)
      try { pendingFinalRef.current.resolve({ type: 'final', text: partialRef.current }) } catch (e) { /* ignore */ }
      pendingFinalRef.current = null
    }
    try { if (capRef.current) capRef.current.stop() } catch (e) { /* ignore */ }
    capRef.current = null
    try { if (micStreamRef.current) micStreamRef.current.getTracks().forEach((t) => t.stop()) } catch (e) { /* ignore */ }
    micStreamRef.current = null
    try { if (wsRef.current) wsRef.current.close() } catch (e) { /* ignore */ }
    wsRef.current = null
    if (!unmountedRef.current) {
      setMicOpen(false)
      setIsListening(false)
    }
  }, [])

  useEffect(() => {
    unmountedRef.current = false
    return () => {
      unmountedRef.current = true
      close()
    }
  }, [close])

  // 停顿监测（120ms 粒度）：用麦克风电平估计真实停顿与最长卡壳秒数
  useEffect(() => {
    const timer = window.setInterval(() => {
      if (!listeningRef.current || !sendingRef.current) {
        curSilenceRef.current = 0
        if (unmountedRef.current) return
        setCurPauseS(0)
        return
      }
      if (levelRef.current < 0.055) {
        curSilenceRef.current += 0.12
      } else {
        curSilenceRef.current = 0
        silenceCountedRef.current = false
      }
      const cs = curSilenceRef.current
      if (cs >= 0.6 && cs > maxPauseRef.current) {
        maxPauseRef.current = cs
        setMaxPauseS(Math.round(cs * 10) / 10)
      }
      if (cs >= 1.5 && !silenceCountedRef.current) {
        pauseCountRef.current += 1
        silenceCountedRef.current = true
        setPauseCount(pauseCountRef.current)
      }
      setCurPauseS(Math.round(cs * 10) / 10)
    }, 120)
    return () => window.clearInterval(timer)
  }, [])

  const open = useCallback(async () => {
    if (openedRef.current && wsRef.current && wsRef.current.readyState === WebSocket.OPEN && capRef.current) {
      return true
    }
    setError('')
    // 1) WebSocket 连接
    await new Promise((resolve, reject) => {
      const ws = new WebSocket(coachDictateWsUrl())
      wsRef.current = ws
      const timer = window.setTimeout(() => {
        try { ws.close() } catch (e) { /* ignore */ }
        reject(new Error('连接语音识别服务超时，请确认后端已启动'))
      }, 8000)
      ws.onopen = () => {
        window.clearTimeout(timer)
        openedRef.current = true
        resolve()
      }
      ws.onmessage = handleMessage
      ws.onerror = () => {
        window.clearTimeout(timer)
        reject(new Error('无法连接语音识别通道（/ws/coach-dictate）'))
      }
      ws.onclose = () => {
        openedRef.current = false
        sendingRef.current = false
        listeningRef.current = false
        if (!unmountedRef.current) {
          setMicOpen(false)
          setIsListening(false)
        }
      }
    })

    // 2) 麦克风采集
    try {
      const stream = await AudioCapture.requestStream()
      micStreamRef.current = stream
      const cap = new AudioCapture({
        onChunk: (buf) => {
          if (sendingRef.current && wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
            try { wsRef.current.send(buf) } catch (e) { /* ignore */ }
          }
        },
        onLevel: (lv) => {
          levelRef.current = lv
          setLevel(lv)
        },
      })
      await cap.start(stream)
      capRef.current = cap
      setMicOpen(true)
      return true
    } catch (err) {
      close()
      throw new Error(err && err.message ? err.message : '无法打开麦克风，请检查浏览器麦克风权限')
    }
  }, [close, handleMessage])

  const resetPauseStats = useCallback(() => {
    curSilenceRef.current = 0
    maxPauseRef.current = 0
    pauseCountRef.current = 0
    silenceCountedRef.current = false
    setCurPauseS(0)
    setMaxPauseS(0)
    setPauseCount(0)
  }, [])

  // push 模式：开始一道题/一轮面试的作答
  const beginPush = useCallback(async (lang = 'zh') => {
    await open()
    if (pendingFinalRef.current) {
      window.clearTimeout(pendingFinalRef.current.timer)
      pendingFinalRef.current = null
    }
    partialRef.current = ''
    segmentsRef.current = []
    setPartial('')
    setSegments([])
    resetPauseStats()
    sessionStartRef.current = performance.now()
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'begin', mode: 'push', lang }))
      sendingRef.current = true
      listeningRef.current = true
      setIsListening(true)
    }
  }, [open, resetPauseStats])

  // 结束当前 push 作答段，拿到 Paraformer 精修后的文本（6 秒兜底超时绝不卡死）
  const endPush = useCallback(async () => {
    sendingRef.current = false
    listeningRef.current = false
    setIsListening(false)
    const dur = sessionStartRef.current ? (performance.now() - sessionStartRef.current) / 1000 : 0
    const fallbackText = partialRef.current || ''
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      return { text: fallbackText, duration_s: dur }
    }
    return new Promise((resolve) => {
      const timer = window.setTimeout(() => {
        pendingFinalRef.current = null
        resolve({ text: partialRef.current || fallbackText, duration_s: dur, timeout: true })
      }, 7000)
      pendingFinalRef.current = {
        timer,
        resolve: (msg) => {
          resolve({ text: (msg && msg.text) || fallbackText, duration_s: dur })
        },
      }
      try { wsRef.current.send(JSON.stringify({ type: 'end' })) } catch (e) { /* ignore */ }
    })
  }, [])

  // continuous 模式：汇报试讲 / 60 秒挑战
  const startContinuous = useCallback(async (lang = 'zh') => {
    await open()
    partialRef.current = ''
    segmentsRef.current = []
    setPartial('')
    setSegments([])
    resetPauseStats()
    sessionStartRef.current = performance.now()
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'begin', mode: 'continuous', lang }))
      sendingRef.current = true
      listeningRef.current = true
      setIsListening(true)
    }
  }, [open, resetPauseStats])

  const stopContinuous = useCallback(async () => {
    sendingRef.current = false
    listeningRef.current = false
    setIsListening(false)
    const totalDur = sessionStartRef.current ? (performance.now() - sessionStartRef.current) / 1000 : 0
    let lastText = partialRef.current || ''
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      try {
        const msg = await new Promise((resolve) => {
          const timer = window.setTimeout(() => {
            pendingFinalRef.current = null
            resolve({ text: partialRef.current || '' })
          }, 7000)
          pendingFinalRef.current = {
            timer,
            resolve: (m) => resolve(m || {}),
          }
          wsRef.current.send(JSON.stringify({ type: 'end' }))
        })
        lastText = (msg && msg.text) || lastText
      } catch (e) { /* ignore */ }
    }
    const nowS = totalDur
    const finalText = String(lastText || '').trim()
    // 避免尾段与最后一个已切句完全重复
    const prevLast = segmentsRef.current.length ? segmentsRef.current[segmentsRef.current.length - 1].text.trim() : ''
    if (finalText && finalText !== prevLast) {
      const prevEndS = segmentsRef.current.length ? segmentsRef.current[segmentsRef.current.length - 1].end_s : 0
      const entry = { text: finalText, start_s: Math.min(prevEndS, nowS - 0.5), end_s: Math.max(nowS, prevEndS + 1) }
      segmentsRef.current = [...segmentsRef.current, entry]
      setSegments(segmentsRef.current)
    }
    const segs = segmentsRef.current
    const transcript = segs.map((s) => s.text).join('') || finalText
    return { segments: segs, transcript, duration_s: totalDur }
  }, [])

  const cancelCurrent = useCallback(() => {
    sendingRef.current = false
    listeningRef.current = false
    setIsListening(false)
    partialRef.current = ''
    setPartial('')
    curSilenceRef.current = 0
    setCurPauseS(0)
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      try { wsRef.current.send(JSON.stringify({ type: 'cancel' })) } catch (e) { /* ignore */ }
    }
  }, [])

  const setSending = useCallback((v) => {
    sendingRef.current = !!v
  }, [])

  const getStats = useCallback(() => ({
    maxPauseS: Math.round(maxPauseRef.current * 10) / 10,
    pauseCount: pauseCountRef.current,
  }), [])

  return {
    micOpen, isListening, partial, segments, error, level, curPauseS, maxPauseS, pauseCount,
    open, close, beginPush, endPush, startContinuous, stopContinuous, cancelCurrent, setSending, getStats,
  }
}
