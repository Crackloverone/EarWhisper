import { useCallback, useEffect, useState } from 'react'
import {
  Check, Cpu, Gauge, HardDrive, Headphones, Layers, Loader2, Mic, Play,
  RefreshCw, RotateCcw, ShieldCheck, SlidersHorizontal, Sparkles, Trash2,
  Volume2, X, Zap,
} from 'lucide-react'
import { api } from '../lib/api'
import { AudioCapture, recordPcmClip } from '../lib/audio'
import { cx } from '../lib/format'
import { whisperPlayer } from '../lib/player'

const VOICES = [
  { id: 'xiaoya', name: '小雅', style: '清柔女声', desc: '快速神经语音，自然清晰，卡顿时几乎立刻开口' },
  { id: 'xiaoyu', name: '小语', style: '自然女声', desc: 'MeloTTS 神经语音，语气更细腻；配合滑动前瞻预合成也能秒级开口' },
  { id: 'en_lessac', name: 'Lessac', style: '英文自然女声', desc: 'English Piper 神经语音，朗读英文地道自然；双语稿英文句会自动切换' },
]

const SPEEDS = [
  { v: -1, label: '稍慢' },
  { v: 0, label: '标准' },
  { v: 1, label: '稍快' },
]

const PANS = [
  { v: 'left', label: '仅左耳' },
  { v: 'both', label: '双耳' },
  { v: 'right', label: '仅右耳' },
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
  config, updateConfig, uiPrefs, updateUiPrefs, health, speakerState,
  sessionStarted, onRefreshLlm, onRefreshHealth, onResetSpeaker, notify, onClose,
}) {
  const [previewing, setPreviewing] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [devices, setDevices] = useState({ inputs: [], outputs: [], canSetSinkId: false, hasLabels: false })
  const [loadingDevices, setLoadingDevices] = useState(false)
  const [cacheStats, setCacheStats] = useState(null)
  const [clearingCache, setClearingCache] = useState(false)
  const [enrolling, setEnrolling] = useState(false)
  const [enrollProgress, setEnrollProgress] = useState(0)
  const [enrollLevel, setEnrollLevel] = useState(0)
  const [clearingProfile, setClearingProfile] = useState(false)

  const loadDevices = useCallback(async (requestPermission = false) => {
    setLoadingDevices(true)
    try {
      const info = await AudioCapture.listDevices({ requestPermission })
      setDevices(info)
    } catch (e) {
      if (requestPermission) notify(e.message || '无法读取音频设备列表', 'error')
    } finally {
      setLoadingDevices(false)
    }
  }, [notify])

  const loadCacheStats = useCallback(async () => {
    try {
      const res = await api.ttsCacheStats()
      if (res && res.cache) setCacheStats(res.cache)
    } catch (e) { /* ignore */ }
  }, [])

  useEffect(() => {
    loadDevices(false)
    loadCacheStats()
    if (onRefreshHealth) onRefreshHealth()
    const onDeviceChange = () => loadDevices(false)
    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener('devicechange', onDeviceChange)
    }
    return () => {
      whisperPlayer.stop()
      if (navigator.mediaDevices && navigator.mediaDevices.removeEventListener) {
        navigator.mediaDevices.removeEventListener('devicechange', onDeviceChange)
      }
    }
  }, [loadCacheStats, loadDevices, onRefreshHealth])

  async function handlePreview(voice = config.voice, speed = config.speed) {
    setPreviewing(true)
    try {
      const res = await api.ttsPreview(voice, speed)
      if (!res || !res.ok || !res.audio_url) throw new Error((res && res.error) || '本地语音合成暂不可用')
      const unsub = whisperPlayer.subscribe((st) => {
        if (!st.playing) {
          setPreviewing(false)
          unsub()
        }
      })
      const ok = await whisperPlayer.playUrl(`${res.audio_url}?t=${Date.now()}`, {
        id: `preview-${Date.now()}`,
        manual: true,
        options: {
          volume: uiPrefs.whisperVolume,
          pan: uiPrefs.whisperPan,
          sinkId: uiPrefs.outputDeviceId,
        },
      })
      if (!ok) {
        unsub()
        setPreviewing(false)
        notify('试听音频播放失败', 'error')
      }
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

  async function handleClearCache() {
    setClearingCache(true)
    try {
      const res = await api.clearTtsCache()
      if (res && res.cache) setCacheStats(res.cache)
      if (onRefreshHealth) await onRefreshHealth()
      const removed = (res && res.removed_files) || 0
      const freedMb = (res && res.freed_mb) || 0
      notify(removed > 0 ? `已清理 ${removed} 条缓存音频，释放 ${freedMb} MB` : '音频缓存本来就是空的', 'ok')
    } catch (e) {
      notify(e.message || '清理缓存失败', 'error')
    } finally {
      setClearingCache(false)
    }
  }

  async function handleEnrollSpeaker() {
    if (enrolling) return
    setEnrolling(true)
    setEnrollProgress(0)
    setEnrollLevel(0)
    try {
      const pcm = await recordPcmClip({
        deviceId: uiPrefs.micDeviceId,
        durationMs: 3000,
        onProgress: (p) => setEnrollProgress(p),
        onLevel: (lv) => setEnrollLevel(lv),
      })
      await api.enrollSpeakerProfile(pcm)
      if (onRefreshHealth) await onRefreshHealth()
      if (onResetSpeaker) onResetSpeaker(true)
      await loadDevices(false)
      notify('个人声纹已录制并保存，开场将直接锁定本人声音', 'ok')
    } catch (e) {
      notify(e.message || '声纹录制失败，请检查麦克风权限后重试', 'error')
    } finally {
      setEnrolling(false)
      setEnrollProgress(0)
      setEnrollLevel(0)
    }
  }

  async function handleClearSpeakerProfile() {
    setClearingProfile(true)
    try {
      await api.clearSpeakerProfile()
      if (onRefreshHealth) await onRefreshHealth()
      if (onResetSpeaker) onResetSpeaker(false)
      notify('已清除预录声纹，开场将改用读稿自动锁定模式', 'ok')
    } catch (e) {
      notify(e.message || '清除声纹失败', 'error')
    } finally {
      setClearingProfile(false)
    }
  }

  const llm = health && health.models && health.models.llm
  const ollama = (llm && llm.ollama) || {}
  const models = (health && health.models) || {}
  const speakerModel = models.speaker || {}
  const speakerProfile = speakerModel.profile || {}
  const speakerAvailable = !!speakerModel.available
  const semanticModel = models.semantic || {}
  const cache = cacheStats || (models.tts && models.tts.cache) || null
  const voices = (models.tts && models.tts.voices && models.tts.voices.length)
    ? models.tts.voices
    : VOICES.map((v) => ({ id: v.id, name: v.name, style: v.style }))

  const threshold = Number(config.threshold) || 2
  const hintMode = config.hint_mode === 'fixed' ? 'fixed' : 'resume_stop'
  const hintChars = Math.max(4, Math.min(30, Math.round(Number(config.hint_chars) || 16)))
  const speakerThreshold = Number(config.speaker_threshold) || 0.36
  const semanticBgeThreshold = Number(config.semantic_bge_threshold ?? 0.72)
  const semanticNliThreshold = Number(config.semantic_nli_threshold ?? 0.90)
  const volumePct = Math.round((Number(uiPrefs.whisperVolume) || 0.85) * 100)
  const llmPrewarmed = ollama.prewarmed && !ollama.warming

  const speakerStatusText = !speakerAvailable
    ? (speakerModel.error || '声纹模型未就绪')
    : !config.speaker_enabled
      ? '已关闭：所有人的声音都会进入识别'
      : speakerProfile.has_profile
        ? `已预录本人声纹（${speakerProfile.duration_seconds || 3}s），开场直接锁定，防主持人误录`
        : speakerState && speakerState.enrolled
          ? '本场已自动锁定你的声纹'
          : '未预录：已开启防开场误录，等你读到稿件正文后才会锁定声纹'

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
                <b>提示模式</b>
                <span>
                  {hintMode === 'fixed'
                    ? '固定提示字数：你已经重新开口，也会把这一小段读完'
                    : '随讲停止：重新开口后立刻停止当前提示（当前方案）'}
                </span>
              </div>
              <div className="seg-control">
                <button
                  type="button"
                  className={cx(hintMode === 'resume_stop' && 'is-on')}
                  onClick={() => updateConfig({ hint_mode: 'resume_stop' })}
                >
                  随讲停止
                </button>
                <button
                  type="button"
                  className={cx(hintMode === 'fixed' && 'is-on')}
                  onClick={() => updateConfig({ hint_mode: 'fixed' })}
                >
                  固定字数
                </button>
              </div>
            </div>

            {hintMode === 'fixed' ? (
              <div className="sheet-slider-block">
                <div className="sheet-slider-head">
                  <b>固定提示字数</b>
                  <span>{hintChars} 字</span>
                </div>
                <input
                  type="range"
                  className="range range-orange"
                  min="4"
                  max="30"
                  step="1"
                  value={hintChars}
                  onChange={(e) => updateConfig({ hint_chars: Number(e.target.value) })}
                  aria-label="固定提示字数"
                />
                <div className="range-ticks">
                  <span>4 字 极简</span>
                  <span>16 字 推荐</span>
                  <span>30 字 完整</span>
                </div>
                <p className="sheet-hint">每次提示从卡住的位置起，按原稿顺序念满设定字数；中文按字、英文按词计算。即使你重新开口，也会先把这一段读完再停。</p>
              </div>
            ) : null}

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
              <span>耳语音色与听感</span>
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

            <div className="sheet-slider-block">
              <div className="sheet-slider-head">
                <b>耳语音量</b>
                <span>{volumePct}%</span>
              </div>
              <input
                type="range"
                className="range range-orange"
                min="0.2"
                max="1.0"
                step="0.05"
                value={Number(uiPrefs.whisperVolume) || 0.85}
                onChange={(e) => updateUiPrefs({ whisperVolume: Number(e.target.value) })}
                aria-label="耳语音量"
              />
            </div>

            <div className="sheet-row">
              <div>
                <b>声道分配（单耳耳返）</b>
                <span>戴双耳时可只让一只耳听提词，另一只耳听现场</span>
              </div>
              <div className="seg-control">
                {PANS.map((p) => (
                  <button
                    type="button"
                    key={p.v}
                    className={cx((uiPrefs.whisperPan || 'both') === p.v && 'is-on')}
                    onClick={() => updateUiPrefs({ whisperPan: p.v })}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="sheet-device-box">
              <div className="sheet-device-head">
                <b>麦克风与耳机路由</b>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost sheet-mini-btn"
                  onClick={() => loadDevices(!devices.hasLabels)}
                  disabled={loadingDevices}
                >
                  {loadingDevices ? <Loader2 size={12} className="spin" /> : <RefreshCw size={12} />}
                  {devices.hasLabels ? '刷新设备' : '读取设备名'}
                </button>
              </div>
              <label className="sheet-select-field">
                <span><Mic size={12} /> 收音麦克风</span>
                <select
                  value={uiPrefs.micDeviceId || ''}
                  onChange={(e) => updateUiPrefs({ micDeviceId: e.target.value })}
                >
                  <option value="">跟随系统默认麦克风</option>
                  {devices.inputs.map((d) => (
                    <option key={d.deviceId} value={d.deviceId}>{d.label}</option>
                  ))}
                </select>
              </label>
              <label className="sheet-select-field">
                <span><Headphones size={12} /> 耳语输出耳机</span>
                <select
                  value={uiPrefs.outputDeviceId || ''}
                  onChange={(e) => updateUiPrefs({ outputDeviceId: e.target.value })}
                  disabled={!devices.canSetSinkId}
                >
                  <option value="">
                    {devices.canSetSinkId ? '跟随系统默认输出' : '当前浏览器不支持切换输出设备'}
                  </option>
                  {devices.outputs.map((d) => (
                    <option key={d.deviceId} value={d.deviceId}>{d.label}</option>
                  ))}
                </select>
              </label>
            </div>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Sparkles size={15} />
              <span>当前句完成判断</span>
            </div>
            <p className="sheet-hint">仅当字面对齐停滞、当前句已有进度时，BGE 相似度与 NLI 蕴含分数都达到门槛才自动接到下一句。较高门槛更谨慎，也会漏掉部分改述。</p>
            <div className="sheet-slider-block">
              <div className="sheet-slider-head"><b>BGE 相似度门槛</b><span>{semanticBgeThreshold.toFixed(2)}</span></div>
              <input type="range" className="range range-orange" min="0.50" max="0.99" step="0.01" value={semanticBgeThreshold} onChange={(e) => updateConfig({ semantic_bge_threshold: Number(e.target.value) })} aria-label="当前句完成 BGE 相似度门槛" />
              <div className="range-ticks"><span>0.50 宽松</span><span>0.72 默认</span><span>0.99 严格</span></div>
            </div>
            <div className="sheet-slider-block">
              <div className="sheet-slider-head"><b>NLI 蕴含门槛</b><span>{semanticNliThreshold.toFixed(2)}</span></div>
              <input type="range" className="range range-orange" min="0.50" max="0.99" step="0.01" value={semanticNliThreshold} onChange={(e) => updateConfig({ semantic_nli_threshold: Number(e.target.value) })} aria-label="当前句完成 NLI 蕴含门槛" />
              <div className="range-ticks"><span>0.50 宽松</span><span>0.90 默认</span><span>0.99 严格</span></div>
            </div>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <ShieldCheck size={15} />
              <span>声纹门控</span>
              <b>{speakerAvailable ? (config.speaker_enabled ? `${speakerThreshold.toFixed(2)}` : '已关闭') : '未就绪'}</b>
            </div>
            <p className="sheet-hint">{speakerStatusText}</p>

            <div className="sheet-row">
              <div>
                <b>只听讲者本人（过滤旁人/评委）</b>
                <span>非讲者声音不会推进进度，避免插话误触发</span>
              </div>
              <Switch
                checked={!!config.speaker_enabled && speakerAvailable}
                disabled={!speakerAvailable}
                onChange={(v) => updateConfig({ speaker_enabled: v })}
              />
            </div>

            {speakerAvailable && config.speaker_enabled ? (
              <>
                <div className="sheet-slider-block">
                  <div className="sheet-slider-head">
                    <b>声纹匹配阈值</b>
                    <span>{speakerThreshold.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    className="range range-orange"
                    min="0.22"
                    max="0.55"
                    step="0.02"
                    value={speakerThreshold}
                    onChange={(e) => updateConfig({ speaker_threshold: Number(e.target.value) })}
                    aria-label="声纹匹配阈值"
                  />
                  <div className="range-ticks">
                    <span>0.22 宽松（不易误拒）</span>
                    <span>0.36 推荐</span>
                    <span>0.55 严格（强过滤）</span>
                  </div>
                </div>

                <div className="speaker-enroll-card">
                  <div className="speaker-enroll-copy">
                    <b>上台前预录 3 秒本人声纹（防开场误录主持人）</b>
                    <span>
                      {enrolling
                        ? '请对着耳机正常朗读：「各位老师好，下面开始我的汇报……」'
                        : (speakerProfile.has_profile
                          ? '已保存在本机 data/speaker_profile.json，开场即刻生效'
                          : '不预录也能用：系统会等你读到稿件正文后再自动锁定本人声纹')}
                    </span>
                  </div>
                  {enrolling ? (
                    <div className="speaker-enroll-meter">
                      <div className="speaker-enroll-track">
                        <i style={{ width: `${Math.round(enrollProgress * 100)}%` }} />
                      </div>
                      <span className="speaker-enroll-lv">
                        <i style={{ width: `${Math.round(enrollLevel * 100)}%` }} />
                      </span>
                    </div>
                  ) : null}
                  <div className="speaker-enroll-actions">
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      onClick={handleEnrollSpeaker}
                      disabled={enrolling}
                    >
                      {enrolling ? <Loader2 size={13} className="spin" /> : <Mic size={13} />}
                      {enrolling ? `录制中 ${Math.max(1, Math.ceil((1 - enrollProgress) * 3))}s…` : (speakerProfile.has_profile ? '重新录制 3 秒声纹' : '预录 3 秒声纹')}
                    </button>
                    {speakerProfile.has_profile ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        onClick={handleClearSpeakerProfile}
                        disabled={clearingProfile || enrolling}
                      >
                        <Trash2 size={13} /> 清除档案
                      </button>
                    ) : null}
                    {sessionStarted && onResetSpeaker ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-quiet"
                        onClick={() => { onResetSpeaker(!!speakerProfile.has_profile); notify('已重置本场声纹状态', 'ok') }}
                        disabled={enrolling}
                      >
                        <RotateCcw size={13} /> 重置本场
                      </button>
                    ) : null}
                  </div>
                </div>
              </>
            ) : null}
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
                  <small>直接从原稿里截出紧接其后的文字，配合前瞻缓存 &lt;50ms 出声</small>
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
              <span>本地链路与缓存</span>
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
                <div><b>耳语 TTS</b><span>{models.tts && models.tts.available ? (models.tts.engine || '神经语音 · 本地离线') : '浏览器 speechSynthesis 兜底'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', ollama.available && 'is-ready')} />
                <div><b>提词 LLM</b><span>{ollama.available ? `Ollama · ${ollama.model}` : '未连接，原句兜底'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', speakerAvailable && config.speaker_enabled && 'is-ready')} />
                <div><b>声纹门控</b><span>{speakerAvailable ? (speakerProfile.has_profile ? '预录声纹已就绪' : '3D-Speaker 自动防误录') : '未启用'}</span></div>
              </div>
              <div className="model-cell">
                <i className={cx('model-dot', semanticModel.available && 'is-ready')} />
                <div><b>语义兜底</b><span>{semanticModel.available ? 'bge-small-zh 已就绪' : (semanticModel.loading ? '后台加载中…' : '按需启用')}</span></div>
              </div>
            </div>

            <div className="cache-bar">
              <div className="cache-bar-copy">
                <b><HardDrive size={13} /> 耳语音频缓存（LRU 自动淘汰）</b>
                <span>
                  {cache
                    ? `已缓存 ${cache.files} 条 · ${cache.total_mb} MB（上限 ${cache.max_files} 条 / ${cache.max_mb} MB）`
                    : '滑动前瞻预合成会自动复用已缓存音频'}
                </span>
              </div>
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={handleClearCache}
                disabled={clearingCache || (cache && cache.files === 0)}
              >
                {clearingCache ? <Loader2 size={13} className="spin" /> : <Trash2 size={13} />}
                清理缓存
              </button>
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
