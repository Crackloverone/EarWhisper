// 耳语播放：优先播放本地离线合成的 WAV；失败时退回浏览器 speechSynthesis。
class WhisperPlayer {
  constructor() {
    this.audio = null
    this.currentId = null
    this._currentKey = null
    this._listeners = new Set()
    this._utter = null
    this._playing = false
  }

  subscribe(fn) {
    this._listeners.add(fn)
    return () => this._listeners.delete(fn)
  }

  _notify() {
    for (const fn of this._listeners) {
      try { fn({ id: this.currentId, playing: this._playing }) } catch (e) { /* ignore */ }
    }
  }

  get playing() {
    return this._playing
  }

  stop() {
    if (this.audio) {
      try {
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

  async play(whisper, { manual = false } = {}) {
    if (!whisper) return false
    // 同一条正在播时，再点一次 = 停止
    if (!manual && this.currentId === whisper.id && this._playing) return true
    // 后端重复下发同一段提示时，不要在播放中途从头重播（否则会只听到第一个字、像卡带）
    const playKey = whisper.audio_key || whisper.audio_url || whisper.text || ''
    if (!manual && this._playing && playKey && playKey === this._currentKey) return true
    this.stop()
    this.currentId = whisper.id
    this._currentKey = playKey
    this._playing = true
    this._notify()

    let url = whisper.audio_url
    if (url) {
      if (url.startsWith('/')) url = `${window.location.origin}${url}`
      try {
        const audio = new Audio()
        audio.preload = 'auto'
        audio.src = `${url}?v=${encodeURIComponent(whisper.audio_key || whisper.id)}`
        audio.volume = 1
        this.audio = audio
        audio.onended = () => {
          if (this.audio === audio) {
            this._playing = false
            this.audio = null
            this._notify()
          }
        }
        audio.onerror = () => {
          if (this.audio === audio) {
            this._fallbackSpeech(whisper.text)
          }
        }
        await audio.play()
        return true
      } catch (e) {
        // 自动播放被拦截或音频加载失败
        this.audio = null
        if (manual) return this._fallbackSpeech(whisper.text)
        const ok = this._fallbackSpeech(whisper.text)
        return ok
      }
    }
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
      utter.volume = 0.72
      const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : []
      const zh = voices.find((v) => /zh[-_]CN|Chinese|中文/i.test(`${v.lang} ${v.name}`))
      if (zh) utter.voice = zh
      utter.onend = () => {
        if (this._utter === utter) {
          this._playing = false
          this._utter = null
          this._notify()
        }
      }
      utter.onerror = () => {
        if (this._utter === utter) {
          this._playing = false
          this._utter = null
          this._notify()
        }
      }
      this._utter = utter
      this._playing = true
      this._notify()
      window.speechSynthesis.cancel()
      window.speechSynthesis.speak(utter)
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