// 耳语播放：优先通过 Web Audio 播放本地离线合成的 WAV（支持独立音量、单耳声道与指定输出耳机），
// 失败时退回原生 Audio 元素或浏览器 speechSynthesis。
function panToNumber(pan) {
  if (pan === 'left') return -1
  if (pan === 'right') return 1
  return 0
}

class WhisperPlayer {
  constructor() {
    this.audio = null
    this.currentId = null
    this._currentKey = null
    this._listeners = new Set()
    this._utter = null
    this._playing = false
    this._ctx = null
    this._source = null
    this._sinkAudio = null
    this._playToken = 0
    this._reporter = null          // (kind, whisperId) => void，播放生命周期上报
    this._options = {
      volume: 0.85,
      pan: 'both',
      sinkId: '',
    }
  }

  subscribe(fn) {
    this._listeners.add(fn)
    return () => this._listeners.delete(fn)
  }

  // 播放生命周期上报（play_started/play_done/play_cancelled/play_error）
  setPlayEventReporter(fn) {
    this._reporter = typeof fn === 'function' ? fn : null
  }

  _report(kind, id) {
    if (this._reporter && id) {
      try { this._reporter(kind, id) } catch (e) { /* ignore */ }
    }
  }

  setOutputOptions(patch = {}) {
    if (patch.volume !== undefined) {
      const v = Number(patch.volume)
      if (!Number.isNaN(v)) this._options.volume = Math.max(0.1, Math.min(1, v))
    }
    if (patch.pan === 'left' || patch.pan === 'right' || patch.pan === 'both') {
      this._options.pan = patch.pan
    }
    if (patch.sinkId !== undefined) {
      this._options.sinkId = String(patch.sinkId || '')
    }
  }

  getOutputOptions() {
    return { ...this._options }
  }

  _notify() {
    for (const fn of this._listeners) {
      try { fn({ id: this.currentId, playing: this._playing }) } catch (e) { /* ignore */ }
    }
  }

  get playing() {
    return this._playing
  }

  _ensureCtx() {
    const Ctor = window.AudioContext || window.webkitAudioContext
    if (!Ctor) return null
    if (!this._ctx || this._ctx.state === 'closed') {
      this._ctx = new Ctor()
    }
    return this._ctx
  }

  stop() {
    if (this._playing && this.currentId) {
      this._report('play_cancelled', this.currentId)
    }
    this._playToken += 1
    if (this._source) {
      try {
        this._source.onended = null
        this._source.stop()
        this._source.disconnect()
      } catch (e) { /* ignore */ }
      this._source = null
    }
    if (this._sinkAudio) {
      try {
        this._sinkAudio.pause()
        this._sinkAudio.srcObject = null
      } catch (e) { /* ignore */ }
      this._sinkAudio = null
    }
    if (this.audio) {
      try {
        this.audio.onended = null
        this.audio.onerror = null
        this.audio.pause()
        this.audio.currentTime = 0
      } catch (e) { /* ignore */ }
      this.audio = null
    }
    try {
      if ('speechSynthesis' in window) window.speechSynthesis.cancel()
    } catch (e) { /* ignore */ }
    this._utter = null
    this._currentKey = null
    if (this._playing) {
      this._playing = false
    }
    this._notify()
  }

  async playUrl(url, { id = null, key = '', fallbackText = '', manual = true, options = null } = {}) {
    if (!url) {
      return fallbackText ? this._fallbackSpeech(fallbackText, manual) : false
    }
    const fullUrl = url.startsWith('/') ? `${window.location.origin}${url}` : url
    const opts = { ...this._options, ...(options || {}) }
    this.stop()
    const token = this._playToken
    this.currentId = id
    this._currentKey = key || fullUrl
    this._playing = true
    this._notify()

    const playedWebAudio = await this._playViaWebAudio(fullUrl, opts, token)
    if (token !== this._playToken) return false
    if (playedWebAudio) return true

    const playedElement = await this._playViaElement(fullUrl, opts, token, fallbackText)
    if (token !== this._playToken) return false
    if (playedElement) return true

    if (fallbackText) return this._fallbackSpeech(fallbackText, manual)
    this._playing = false
    this._notify()
    return false
  }

  async _playViaWebAudio(fullUrl, opts, token) {
    const ctx = this._ensureCtx()
    if (!ctx) return false
    try {
      const res = await fetch(fullUrl, { cache: 'force-cache' })
      if (!res.ok) return false
      const arr = await res.arrayBuffer()
      if (token !== this._playToken) return false
      if (ctx.state === 'suspended') {
        try { await ctx.resume() } catch (e) { /* ignore */ }
      }
      const audioBuf = await ctx.decodeAudioData(arr.slice(0))
      if (token !== this._playToken) return false

      const src = ctx.createBufferSource()
      src.buffer = audioBuf
      const gain = ctx.createGain()
      gain.gain.value = opts.volume
      src.connect(gain)

      let tail = gain
      const panVal = panToNumber(opts.pan)
      if (typeof ctx.createStereoPanner === 'function') {
        const panner = ctx.createStereoPanner()
        panner.pan.value = panVal
        tail.connect(panner)
        tail = panner
      }

      const sinkId = opts.sinkId || ''
      let routedViaSinkAudio = false
      if (sinkId) {
        if (typeof ctx.setSinkId === 'function') {
          try {
            await ctx.setSinkId(sinkId)
          } catch (e) { /* 设备不可用时回退默认输出 */ }
        } else if (
          typeof ctx.createMediaStreamDestination === 'function' &&
          typeof HTMLMediaElement !== 'undefined' &&
          typeof HTMLMediaElement.prototype.setSinkId === 'function'
        ) {
          const dest = ctx.createMediaStreamDestination()
          tail.connect(dest)
          const sinkAudio = new Audio()
          sinkAudio.srcObject = dest.stream
          try {
            await sinkAudio.setSinkId(sinkId)
          } catch (e) { /* ignore */ }
          this._sinkAudio = sinkAudio
          await sinkAudio.play()
          routedViaSinkAudio = true
        }
      } else if (typeof ctx.setSinkId === 'function') {
        try {
          await ctx.setSinkId('')
        } catch (e) { /* ignore */ }
      }

      if (!routedViaSinkAudio) {
        tail.connect(ctx.destination)
      }

      this._source = src
      src.onended = () => {
        if (token !== this._playToken) return
        this._source = null
        if (this._sinkAudio) {
          try { this._sinkAudio.pause(); this._sinkAudio.srcObject = null } catch (e) { /* ignore */ }
          this._sinkAudio = null
        }
        this._playing = false
        this._report('play_done', this.currentId)
        this._notify()
      }
      src.start(0)
      this._report('play_started', this.currentId)
      return true
    } catch (e) {
      return false
    }
  }

  async _playViaElement(fullUrl, opts, token, fallbackText) {
    try {
      const audio = new Audio()
      audio.preload = 'auto'
      audio.src = fullUrl
      audio.volume = opts.volume
      if (opts.sinkId && typeof audio.setSinkId === 'function') {
        try { await audio.setSinkId(opts.sinkId) } catch (e) { /* ignore */ }
      }
      if (token !== this._playToken) return false
      this.audio = audio
      audio.onended = () => {
        if (this.audio === audio && token === this._playToken) {
          this._playing = false
          this.audio = null
          this._report('play_done', this.currentId)
          this._notify()
        }
      }
      audio.onerror = () => {
        if (this.audio === audio && token === this._playToken) {
          this.audio = null
          if (fallbackText) this._fallbackSpeech(fallbackText)
          else {
            this._playing = false
            this._report('play_error', this.currentId)
            this._notify()
          }
        }
      }
      await audio.play()
      this._report('play_started', this.currentId)
      return true
    } catch (e) {
      this.audio = null
      return false
    }
  }

  async play(whisper, { manual = false } = {}) {
    if (!whisper) return false
    // 同一条正在播时，再点一次非手动不打断
    if (!manual && this.currentId === whisper.id && this._playing) return true
    // 后端重复下发同一段提示时，不要在播放中途从头重播（否则会只听到第一个字、像卡带）
    const playKey = whisper.audio_key || whisper.audio_url || whisper.text || ''
    if (!manual && this._playing && playKey && playKey === this._currentKey) return true

    let url = whisper.audio_url
    if (url) {
      const sep = url.includes('?') ? '&' : '?'
      url = `${url}${sep}v=${encodeURIComponent(whisper.audio_key || whisper.id)}`
      return this.playUrl(url, {
        id: whisper.id,
        key: playKey,
        fallbackText: whisper.text,
        manual,
      })
    }
    this.stop()
    this.currentId = whisper.id
    this._currentKey = playKey
    return this._fallbackSpeech(whisper.text, manual)
  }

  _fallbackSpeech(text, notifyUser = false) {
    try {
      if (!('speechSynthesis' in window)) {
        this._playing = false
        this._notify()
        return false
      }
      const clean = String(text || '').replace(/[《》「」『』“”"()（）]/g, '')
      if (!clean) return false
      const utter = new SpeechSynthesisUtterance(clean)
      utter.lang = 'zh-CN'
      utter.rate = 1.05
      utter.pitch = 1.0
      utter.volume = Math.max(0.1, Math.min(1, this._options.volume * 0.85))
      const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : []
      const zh = voices.find((v) => /zh[-_]CN|Chinese|中文/i.test(`${v.lang} ${v.name}`))
      if (zh) utter.voice = zh
      utter.onend = () => {
        if (this._utter === utter) {
          this._playing = false
          this._utter = null
          this._report('play_done', this.currentId)
          this._notify()
        }
      }
      utter.onerror = () => {
        if (this._utter === utter) {
          this._playing = false
          this._utter = null
          this._report('play_error', this.currentId)
          this._notify()
        }
      }
      this._utter = utter
      this._playing = true
      this._notify()
      window.speechSynthesis.cancel()
      window.speechSynthesis.speak(utter)
      this._report('play_started', this.currentId)
      void notifyUser
      return true
    } catch (e) {
      this._playing = false
      this._notify()
      return false
    }
  }
}

export const whisperPlayer = new WhisperPlayer()
