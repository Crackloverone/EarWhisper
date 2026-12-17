import { useEffect, useRef, useState } from 'react'
import {
  Check, Cpu, Gauge, Headphones, Layers, Loader2, Pause, Play, RefreshCw,
  SlidersHorizontal, Sparkles, Volume2, X, Zap,
} from 'lucide-react'
import { api } from '../lib/api'
import { cx } from '../lib/format'

const VOICES = [
  { id: 'xiaoya', name: '小雅', style: '清柔女声', desc: '快速神经语音，自然清晰，卡顿时几乎立刻开口' },
  { id: 'xiaoyu', name: '小语', style: '自然女声', desc: 'MeloTTS 神经语音，语气更细腻、更像真人；单句合成略慢（约 1.5–2 秒）' },
]

const SPEEDS = [
  { v: -1, label: '稍慢' },
  { v: 0, label: '标准' },
  { v: 1, label: '稍快' },
]

function Switch({ checked, onChange, disabled }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      className={cx('switch', checked && 'is-on')}
      onClick={() => !disabled && onChange(!checked)}
    >
      <i />
    </button>
  )
}

export default function SettingsSheet({
  config, updateConfig, uiPrefs, updateUiPrefs, health, onRefreshLlm, notify, onClose,
}) {
  const [previewing, setPreviewing] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const audioRef = useRef(null)

  useEffect(() => () => {
    if (audioRef.current) {
      try { audioRef.current.pause() } catch (e) { /* ignore */ }
      audioRef.current = null
    }
  }, [])

  async function handlePreview(voice = config.voice, speed = config.speed, mode = 'cue') {
    if (audioRef.current) {
      try { audioRef.current.pause() } catch (e) { /* ignore */ }
      audioRef.current = null
    }
    setPreviewing(true)
    try {
      let res
      if (mode === 'cue') {
        res = await api.ttsPreview(voice, speed)
      } else {
        res = await api.ttsPreview(voice, speed)
      }
      if (!res || !res.ok || !res.audio_url) throw new Error((res && res.error) || '本地语音合成暂不可用')
      const audio = new Audio(`${res.audio_url}?t=${Date.now()}`)
      audio.volume = 1
      audioRef.current = audio
      audio.onended = () => setPreviewing(false)
      audio.onerror = () => { setPreviewing(false); notify('试听音频加载失败', 'error') }
      await audio.play()
    } catch (e) {
      setPreviewing(false)
      notify(e.message || '试听失败', 'error')
    }
  }

  async function handleRefreshLlm() {
    setRefreshing(true)
    try {
      await onRefreshLlm()
      notify('已重新检测本地模型', 'ok')
    } catch (e) {
      notify(e.message || '刷新模型状态失败', 'error')
    } finally {
      setRefreshing(false)
    }
  }

  const llm = health && health.models && health.models.llm
  const ollama = (llm && llm.ollama) || {}
  const models = (health && health.models) || {}
  const voices = (models.tts && models.tts.voices && models.tts.voices.length)
    ? models.tts.voices
    : VOICES.map((v) => ({ id: v.id, name: v.name, style: v.style }))

  const threshold = Number(config.threshold) || 2
  const llmPrewarmed = ollama.prewarmed && !ollama.warming

  return (
    <div className="sheet-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <aside className="settings-sheet" role="dialog" aria-label="耳语提词设置">
        <header className="sheet-head">
          <div>
            <span className="panel-kicker">偏好与模型</span>
            <h2>调成你的节奏</h2>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭设置">
            <X size={18} />
          </button>
        </header>

        <div className="sheet-body">
          <section className="sheet-section">
            <div className="sheet-section-title">
              <Gauge size={15} />
              <span>耳语触发</span>
              <b>{threshold.toFixed(1)} 秒</b>
            </div>
            <p className="sheet-hint">连续这么久没有匹配到新词，才判定为卡壳。讲者故意停顿可以点头停一下，不会被打扰。</p>
            <input
              type="range"
              className="range range-orange"
              min="1.0"
              max="2.5"
              step="0.1"
              value={threshold}
              onChange={(e) => updateConfig({ threshold: Number(e.target.value) })}
              aria-label="卡顿阈值"
            />
            <div className="range-ticks">
              <span>1.0s 更敏感</span>
              <span>2.0s 推荐</span>
              <span>2.5s 更克制</span>
            </div>

            <div className="sheet-row">
              <div>
                <b>同一句最多提醒</b>
                <span>超过次数后，等你自己接上或说「跳过」</span>
              </div>
              <div className="seg-control">
                {[1, 2, 3].map((n) => (
                  <button
                    type="button"
                    key={n}
                    className={cx(Number(config.repeat_limit) === n && 'is-on')}
                    onClick={() => updateConfig({ repeat_limit: n })}
                  >
                    {n} 次
                  </button>
                ))}
              </div>
            </div>

            <div className="sheet-row">
              <div>
                <b>允许耳语提示</b>
                <span>关掉后只跟踪讲述、不出声，适合先彩排走位</span>
              </div>
              <Switch checked={!!config.whisper_enabled} onChange={(v) => updateConfig({ whisper_enabled: v })} />
            </div>
            <div className="sheet-row">
              <div>
                <b>自动播放耳语</b>
                <span>关掉后只在右侧显示提示文字，点重播才出声</span>
              </div>
              <Switch checked={!!uiPrefs.autoWhisper} onChange={(v) => updateUiPrefs({ autoWhisper: v })} />
            </div>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Headphones size={15} />
              <span>耳语音色</span>
              <button
                type="button"
                className="btn btn-sm btn-ghost sheet-mini-btn"
                onClick={() => handlePreview(config.voice, config.speed)}
                disabled={previewing}
              >
                {previewing ? <Loader2 size={13} className="spin" /> : <Play size={13} />}
                试听当前
              </button>
            </div>
            <div className="voice-grid">
              {voices.map((v) => {
                const meta = VOICES.find((x) => x.id === v.id) || { desc: '' }
                const on = config.voice === v.id
                return (
                  <button
                    type="button"
                    key={v.id}
                    className={cx('voice-card', on && 'is-on')}
                    onClick={() => updateConfig({ voice: v.id })}
                  >
                    <span className="voice-radio">{on ? <Check size={12} /> : null}</span>
                    <span className="voice-copy">
                      <b>{v.name}</b>
                      <em>{v.style} · {v.id}</em>
                      <small>{meta.desc}</small>
                    </span>
                  </button>
                )
              })}
            </div>

            <div className="sheet-row">
              <div>
                <b>语速</b>
                <span>耳语版通常比正常语速略慢一点更清楚</span>
              </div>
              <div className="seg-control">
                {SPEEDS.map((s) => (
                  <button
                    type="button"
                    key={s.v}
                    className={cx(Number(config.speed) === s.v && 'is-on')}
                    onClick={() => updateConfig({ speed: s.v })}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Sparkles size={15} />
              <span>提词大脑</span>
              <button
                type="button"
                className="btn btn-sm btn-ghost sheet-mini-btn"
                onClick={handleRefreshLlm}
                disabled={refreshing}
              >
                {refreshing ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
                刷新状态
              </button>
            </div>
            <p className="sheet-hint">卡顿时只补「紧接其后的原稿」。模型超时会自动退回原句直提，保证先出声。</p>

            <div className="brain-list">
              <button
                type="button"
                className={cx('brain-card', config.llm_mode === 'auto' && 'is-on')}
                onClick={() => updateConfig({ llm_mode: 'auto' })}
              >
                <span className="brain-icon"><Sparkles size={16} /></span>
                <span className="brain-copy">
                  <b>智能提句（Ollama · {ollama.model || 'qwen2.5:3b'}）</b>
                  <small>
                    {ollama.available
                      ? (ollama.warming ? '模型正在预热中，热身后约 200ms 出声' : (llmPrewarmed ? '本地模型已就绪并预热，断网也能用' : '本地模型在线，首次调用会稍慢'))
                      : '未检测到 Ollama，将自动使用原句直提'}
                  </small>
                </span>
                <span className={cx('brain-dot', ollama.available && 'is-ready')} />
              </button>
              {llm && llm.api && llm.api.available ? (
                <button
                  type="button"
                  className={cx('brain-card', config.llm_mode === 'api' && 'is-on')}
                  onClick={() => updateConfig({ llm_mode: 'api' })}
                >
                  <span className="brain-icon"><CloudIcon /></span>
                  <span className="brain-copy">
                    <b>云端 API 模型（{llm.api.model || 'OpenAI 兼容'}）</b>
                    <small>已在 .env 中配置，按配置的接口调用</small>
                  </span>
                  <span className="brain-dot is-ready" />
                </button>
              ) : null}
              <button
                type="button"
                className={cx('brain-card', config.llm_mode === 'script' && 'is-on')}
                onClick={() => updateConfig({ llm_mode: 'script' })}
              >
                <span className="brain-icon"><Zap size={16} /></span>
                <span className="brain-copy">
                  <b>原句直提（不经过大模型）</b>
                  <small>直接从原稿里截出紧接其后的文字，响应最快，适合弱网或演示</small>
                </span>
              </button>
            </div>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <SlidersHorizontal size={15} />
              <span>运行与演示</span>
            </div>
            <div className="sheet-row">
              <div>
                <b>演示模式（不占用麦克风）</b>
                <span>在提词台注入「讲一句 / 跳稿 / 改口 / 语音指令」，模拟真实收音。答辩彩排与投屏演示时打开</span>
              </div>
              <Switch checked={!!uiPrefs.demoMode} onChange={(v) => updateUiPrefs({ demoMode: v })} />
            </div>
            {uiPrefs.demoMode ? (
              <div className="sheet-callout">
                <Cpu size={15} />
                <p>演示模式下不会请求麦克风权限，音频采集不会启动；切回真实模式后重新点「开始提词」即可。</p>
              </div>
            ) : null}
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Layers size={15} />
              <span>本地链路状态</span>
            </div>
            <div className="model-grid">
              <div className="model-cell">
                <i className={cx('model-dot', models.asr && (models.asr.asr_ready || models.asr.ready) && 'is-ready')} />
                <div><b>流式 ASR</b><span>{models.asr ? (models.asr.asr_model || models.asr.name || 'Zipformer 中文流式') : '加载中'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', models.vad && models.vad.ready && 'is-ready')} />
                <div><b>VAD 断句</b><span>Silero VAD · 512 帧</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', models.tts && models.tts.available && 'is-ready')} />
                <div><b>耳语 TTS</b><span>{models.tts && models.tts.available ? (models.tts.engine || 'MeloTTS 神经语音 · 本地离线') : '浏览器 speechSynthesis 兜底'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', ollama.available && 'is-ready')} />
                <div><b>提词 LLM</b><span>{ollama.available ? `Ollama · ${ollama.model}` : '未连接，原句兜底'}</span></div>
              </div>
            </div>
          </section>
        </div>
      </aside>
    </div>
  )
}

function CloudIcon() {
  return <Volume2 size={16} />
}