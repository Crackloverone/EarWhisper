// 浏览器麦克风采集：任意采样率 -> 16k 单声道 PCM16，40ms 一块通过 WebSocket 发送。
// 40ms 合并音频块把 WebSocket 消息与线程切换减半；耳机近场麦关闭降噪/AGC，避免吞字与增益抖动。
const TARGET_RATE = 16000
const CHUNK_SAMPLES = 640 // 40ms @ 16k

const WORKLET_CODE = `
class PCMCaptureProcessor extends AudioWorkletProcessor {
  process(inputs, outputs) {
    const input = inputs[0];
    const out = outputs[0] && outputs[0][0];
    if (input && input[0]) {
      this.port.postMessage(input[0].slice(0));
      // 必须把输入接到一个（静音）下游节点，部分浏览器才会持续拉取本处理器
      if (out) out.set(input[0].subarray(0, out.length));
    } else if (out) {
      out.fill(0);
    }
    return true;
  }
}
registerProcessor('pcm-capture', PCMCaptureProcessor);
`

export class AudioCapture {
  constructor({ onChunk, onLevel }) {
    this.onChunk = onChunk
    this.onLevel = onLevel
    this.ctx = null
    this.stream = null
    this.source = null
    this.node = null
    this.workletUrl = null
    this.active = false
    this._out = []
    this._outLen = 0
    this._lastLevelAt = 0
    this._fallback = false
    this._resampleBuf = new Float32Array(0)
    this._resamplePhase = 0
    this.muteNode = null
    this._frames = 0
    this._watchdog = null
  }

  static async requestStream(deviceId = '') {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('当前浏览器不支持麦克风采集，请使用 Chrome / Edge，或切换到演示模式')
    }
    const baseAudio = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: false,
      autoGainControl: false,
    }
    if (deviceId) {
      try {
        return await navigator.mediaDevices.getUserMedia({
          audio: { ...baseAudio, deviceId: { exact: deviceId } },
          video: false,
        })
      } catch (err) {
        // 指定麦克风已拔出或不可用时自动回退到系统默认麦克风
        if (err && (err.name === 'OverconstrainedError' || err.name === 'NotFoundError' || err.name === 'NotReadableError')) {
          return navigator.mediaDevices.getUserMedia({ audio: baseAudio, video: false })
        }
        throw err
      }
    }
    return navigator.mediaDevices.getUserMedia({ audio: baseAudio, video: false })
  }

  static async listDevices({ requestPermission = false } = {}) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      return { inputs: [], outputs: [], canSetSinkId: false, hasLabels: false }
    }
    if (requestPermission && navigator.mediaDevices.getUserMedia) {
      let tempStream = null
      try {
        tempStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false })
      } finally {
        if (tempStream) tempStream.getTracks().forEach((t) => t.stop())
      }
    }
    const all = await navigator.mediaDevices.enumerateDevices()
    const rawInputs = all.filter((d) => d.kind === 'audioinput')
    const rawOutputs = all.filter((d) => d.kind === 'audiooutput')
    const seenIn = new Set()
    const inputs = rawInputs
      .filter((d) => {
        if (!d.deviceId || d.deviceId === 'default') return false
        if (seenIn.has(d.deviceId)) return false
        seenIn.add(d.deviceId)
        return true
      })
      .map((d, idx) => ({
        deviceId: d.deviceId,
        label: d.label || `本地麦克风 ${idx + 1}`,
        hasLabel: !!d.label,
      }))
    const seenOut = new Set()
    const outputs = rawOutputs
      .filter((d) => {
        if (!d.deviceId || d.deviceId === 'default') return false
        if (seenOut.has(d.deviceId)) return false
        seenOut.add(d.deviceId)
        return true
      })
      .map((d, idx) => ({
        deviceId: d.deviceId,
        label: d.label || `本地输出设备 ${idx + 1}`,
        hasLabel: !!d.label,
      }))
    const canSetSinkId =
      typeof HTMLMediaElement !== 'undefined' &&
      (typeof HTMLMediaElement.prototype.setSinkId === 'function' ||
        (typeof AudioContext !== 'undefined' && typeof AudioContext.prototype.setSinkId === 'function'))
    const hasLabels = rawInputs.some((d) => !!d.label) || rawOutputs.some((d) => !!d.label)
    return { inputs, outputs, canSetSinkId, hasLabels }
  }

  async start(stream) {
    if (this.active) return
    this.stream = stream || (await AudioCapture.requestStream())
    let ctx = null
    try {
      ctx = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: TARGET_RATE,
        latencyHint: 'interactive',
      })
    } catch (e) {
      ctx = new (window.AudioContext || window.webkitAudioContext)()
    }
    if (ctx.state === 'suspended') {
      try { await ctx.resume() } catch (e) { /* ignore */ }
    }
    this.ctx = ctx
    this.source = ctx.createMediaStreamSource(this.stream)
    this._out = []
    this._outLen = 0
    this._resampleBuf = new Float32Array(0)
    this._resamplePhase = 0
    this._fallback = false
    this._frames = 0
    this.muteNode = null
    if (this._watchdog) { window.clearTimeout(this._watchdog); this._watchdog = null }
    this.active = true

    if (ctx.audioWorklet && window.AudioWorkletNode) {
      try {
        const blob = new Blob([WORKLET_CODE], { type: 'application/javascript' })
        this.workletUrl = URL.createObjectURL(blob)
        await ctx.audioWorklet.addModule(this.workletUrl)
        if (!this.active) return
        const node = new AudioWorkletNode(ctx, 'pcm-capture', {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          outputChannelCount: [1],
          channelCount: 1,
          channelCountMode: 'explicit',
        })
        node.port.onmessage = (ev) => this._handleFloat(ev.data)
        this.source.connect(node)
        // 经 0 增益节点接到 destination：保证所有浏览器都会持续拉取 worklet，同时不产生回放
        const mute = ctx.createGain()
        mute.gain.value = 0
        node.connect(mute)
        mute.connect(ctx.destination)
        this.muteNode = mute
        this.node = node
      } catch (e) {
        this._useScriptProcessor()
      }
    } else {
      this._useScriptProcessor()
    }
    // 兜底：若 1.2 秒内 worklet 一帧都没有回调（浏览器未拉取），自动切换到 ScriptProcessor
    if (!this._fallback) {
      this._watchdog = window.setTimeout(() => {
        this._watchdog = null
        if (!this.active || this._frames > 0 || this._fallback) return
        try {
          if (this.node) {
            if (this.node.port) this.node.port.onmessage = null
            this.node.disconnect()
          }
          if (this.source) this.source.disconnect()
          if (this.muteNode) this.muteNode.disconnect()
        } catch (e) { /* ignore */ }
        this.node = null
        this.muteNode = null
        this._useScriptProcessor()
      }, 1200)
    }
  }

  _useScriptProcessor() {
    if (!this.ctx || !this.source) return
    this._fallback = true
    const node = this.ctx.createScriptProcessor(4096, 1, 1)
    node.onaudioprocess = (ev) => {
      const data = ev.inputBuffer.getChannelData(0)
      this._handleFloat(data)
    }
    this.source.connect(node)
    // 不输出到扬声器，但 Chrome 需要连接到 destination 才会持续回调
    const mute = this.ctx.createGain()
    mute.gain.value = 0
    node.connect(mute)
    mute.connect(this.ctx.destination)
    this.muteNode = mute
    this.node = node
  }

  _handleFloat(frame) {
    this._frames += 1
    if (!this.active && !this.node) {
      // start 过程中，忽略
    }
    const input = frame instanceof Float32Array ? frame : Float32Array.from(frame || [])
    if (!input.length) return
    let sum = 0
    for (let i = 0; i < input.length; i += 1) sum += input[i] * input[i]
    const rms = Math.sqrt(sum / input.length)
    const now = performance.now()
    if (now - this._lastLevelAt > 70) {
      this._lastLevelAt = now
      const level = Math.min(1, Math.max(0, (rms - 0.004) * 16))
      if (this.onLevel) this.onLevel(level)
    }

    const rate = this.ctx ? this.ctx.sampleRate : TARGET_RATE
    let samples16
    if (Math.abs(rate - TARGET_RATE) < 1) {
      samples16 = input
    } else {
      samples16 = this._resample(input, rate)
      if (!samples16.length) return
    }
    for (let i = 0; i < samples16.length; i += 1) {
      this._out.push(samples16[i])
    }
    this._outLen += samples16.length
    while (this._outLen >= CHUNK_SAMPLES) {
      const chunk = this._out.splice(0, CHUNK_SAMPLES)
      this._outLen -= CHUNK_SAMPLES
      const pcm = new Int16Array(CHUNK_SAMPLES)
      for (let i = 0; i < CHUNK_SAMPLES; i += 1) {
        const v = Math.max(-1, Math.min(1, chunk[i]))
        pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff
      }
      if (this.onChunk) this.onChunk(pcm.buffer)
    }
  }

  _resample(input, inRate) {
    // 线性插值降采样（44100/48000 -> 16000）
    const ratio = inRate / TARGET_RATE
    const buf = new Float32Array(this._resampleBuf.length + input.length)
    buf.set(this._resampleBuf, 0)
    buf.set(input, this._resampleBuf.length)
    const out = []
    let phase = this._resamplePhase
    while (true) {
      const i0 = Math.floor(phase)
      const i1 = i0 + 1
      if (i1 >= buf.length) break
      const frac = phase - i0
      out.push(buf[i0] + (buf[i1] - buf[i0]) * frac)
      phase += ratio
    }
    const consumed = Math.floor(phase)
    this._resamplePhase = phase - consumed
    this._resampleBuf = consumed < buf.length ? buf.slice(consumed) : new Float32Array(0)
    return Float32Array.from(out)
  }

  stop() {
    this.active = false
    if (this._watchdog) { window.clearTimeout(this._watchdog); this._watchdog = null }
    try { if (this.node) { this.node.port && (this.node.port.onmessage = null); this.node.onaudioprocess = null; this.node.disconnect() } } catch (e) { /* ignore */ }
    try { if (this.source) this.source.disconnect() } catch (e) { /* ignore */ }
    try { if (this.muteNode) this.muteNode.disconnect() } catch (e) { /* ignore */ }
    try { if (this.stream) this.stream.getTracks().forEach((t) => t.stop()) } catch (e) { /* ignore */ }
    try { if (this.ctx && this.ctx.state !== 'closed') this.ctx.close() } catch (e) { /* ignore */ }
    try { if (this.workletUrl) URL.revokeObjectURL(this.workletUrl) } catch (e) { /* ignore */ }
    this.node = null
    this.source = null
    this.muteNode = null
    this.ctx = null
    this.stream = null
    this.workletUrl = null
    this._out = []
    this._outLen = 0
    this._resampleBuf = new Float32Array(0)
    this._resamplePhase = 0
    if (this.onLevel) this.onLevel(0)
  }
}

// 录制一段固定时长的 16kHz Int16 PCM 片段，用于上台前预录个人声纹
export async function recordPcmClip({ deviceId = '', durationMs = 3000, onProgress, onLevel } = {}) {
  const stream = await AudioCapture.requestStream(deviceId)
  const chunks = []
  let totalBytes = 0
  const cap = new AudioCapture({
    onChunk: (buf) => {
      chunks.push(new Uint8Array(buf))
      totalBytes += buf.byteLength
    },
    onLevel: (lv) => {
      if (onLevel) onLevel(lv)
    },
  })
  await cap.start(stream)
  const startedAt = performance.now()
  return new Promise((resolve) => {
    const timer = window.setInterval(() => {
      const elapsed = performance.now() - startedAt
      const pct = Math.min(1, elapsed / durationMs)
      if (onProgress) onProgress(pct)
      if (elapsed >= durationMs) {
        window.clearInterval(timer)
        cap.stop()
        const merged = new Uint8Array(totalBytes)
        let offset = 0
        for (const c of chunks) {
          merged.set(c, offset)
          offset += c.byteLength
        }
        resolve(merged.buffer)
      }
    }, 60)
  })
}