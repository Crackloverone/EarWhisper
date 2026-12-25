import { useCallback, useEffect, useState } from 'react'
import {
  BookOpen, Check, Cpu, Gauge, HardDrive, Headphones, Layers, Loader2, Mic, Play,
  RefreshCw, RotateCcw, ShieldCheck, SlidersHorizontal, Sparkles, Trash2, Volume2, X, Zap,
  HeartHandshake,
} from 'lucide-react'
import { api } from '../lib/api'
import { AudioCapture, recordPcmClip } from '../lib/audio'
import { cx } from '../lib/format'
import { whisperPlayer } from '../lib/player'

const VOICES = [
  { id: 'xiaoya', name: '小雅', style: '清柔女声', desc: '轻快清晰，开口快' },
  { id: 'xiaoyu', name: '小语', style: '自然女声', desc: '语气细腻自然' },
  { id: 'en_lessac', name: 'Lessac', style: '英文自然女声', desc: '地道英文，双语自动切换' },
  { id: 'kokoro_xiaoxiao', name: 'Kokoro 晓晓', style: '温暖自然女声', desc: '高自然度，预合成加速' },
  { id: 'kokoro_heart', name: 'Kokoro Heart', style: '亲和女声', desc: '温暖亲和，适合搭档提醒' },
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

const BRAIN_PERSONAS = [
  { id: 'warm', label: '温暖搭档', desc: '递画面钩子点你回忆，不替你念字。' },
  { id: 'coach', label: '导演点拨', desc: '只点逻辑走向，表达留给你。' },
  { id: 'eloquent', label: '金句灵感', desc: '给更顺口的说法引子。' },
]

const HINT_MODE_LIST = [
  { id: 'resume_stop', label: '随讲停止', short: '随讲停止', desc: '重新开口立刻停播提示', slider: null },
  { id: 'fixed', label: '固定字数', short: '固定字数', desc: '每次念满设定字数再停', slider: true, sliderTitle: '固定提示字数', sliderHint: '中文按字、英文按词（1–60），重新开口也念完这段。' },
]
const HINT_MODE_IDS = HINT_MODE_LIST.map((m) => m.id)

function normalizeHintMode(mode) {
  return HINT_MODE_IDS.includes(mode) ? mode : 'resume_stop'
}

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
  config, updateConfig, onSwitchScene, uiPrefs, updateUiPrefs, health, speakerState,
  sessionStarted, onRefreshLlm, onRefreshHealth, onResetSpeaker, onRememberSpeaker,
  perfStats, notify, onClose, brainStatus = null,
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
  const [kwsDraft, setKwsDraft] = useState(config.kws_custom_keywords || '')
  const [proMode, setProMode] = useState(() => {
    try { return localStorage.getItem('earwhisper_settings_pro') === '1' } catch (e) { return false }
  })
  const switchSettingsMode = (pro) => {
    setProMode(pro)
    try { localStorage.setItem('earwhisper_settings_pro', pro ? '1' : '0') } catch (e) { /* ignore */ }
    if (pro) {
      window.setTimeout(() => {
        const el = document.getElementById('sheet-section-pro-algo')
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
      }, 60)
    }
  }

  useEffect(() => {
    setKwsDraft(config.kws_custom_keywords || '')
  }, [config.kws_custom_keywords])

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
  const llmReady = !!(ollama.available || (llm && llm.api && llm.api.available))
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
  const sceneMode = ['speech', 'defense', 'recite'].includes(config.scene_mode) ? config.scene_mode : 'speech'
  const reciteReminderMode = config.recite_reminder_mode === 'active' ? 'active' : 'passive'
  const reciteActiveReminder = sceneMode === 'recite' && reciteReminderMode === 'active'
  const reciteStrategy = config.recite_strategy === 'legacy' ? 'legacy' : 'coach'
  const reciteCoachActive = sceneMode === 'recite' && reciteStrategy === 'coach'
  const reciteEvalMode = config.recite_eval_mode === 'strict' ? 'strict' : 'key_points'
  const changeSceneMode = (mode) => {
    if (onSwitchScene) {
      onSwitchScene(mode)
      return
    }
    const patch = { scene_mode: mode }
    if (mode === 'recite') {
      if (Number(config.repeat_limit) === 2) patch.repeat_limit = 3
    }
    updateConfig(patch)
    if (notify) notify(mode === 'recite' ? '已切到背诵助记模式' : mode === 'defense' ? '已切到答辩模式' : '已切到演讲提词模式', 'ok')
  }
  const hintMode = normalizeHintMode(config.hint_mode)
  const hintModeMeta = HINT_MODE_LIST.find((m) => m.id === hintMode) || HINT_MODE_LIST[0]
  const hintChars = Math.max(1, Math.min(60, Math.round(Number(config.hint_chars) || 16)))
  const speakerThreshold = Number(config.speaker_threshold) || 0.36
  const speakerLangAdaptive = !!(speakerState && speakerState.adaptive)
  const volumeRaw = Number(uiPrefs.whisperVolume)
  const volumeValue = Number.isFinite(volumeRaw) ? Math.max(0, Math.min(1, volumeRaw)) : 0.85
  const volumePct = Math.round(volumeValue * 100)
  const countdownRaw = Number(uiPrefs.startCountdown)
  const startCountdown = Number.isFinite(countdownRaw) ? Math.max(0, Math.min(10, Math.round(countdownRaw))) : 3
  const llmPrewarmed = ollama.prewarmed && !ollama.warming

  const speakerEffectiveThreshold = speakerState && speakerState.threshold != null
    ? Number(speakerState.threshold)
    : (speakerLangAdaptive ? speakerThreshold * 0.86 : speakerThreshold)
  const speakerStatusLabel = speakerState && speakerState.status
    ? ({ enrolling: '采集中', verifying: '校验中', verified: '已锁定本人', rejected: '疑似非本人' }[speakerState.status] || speakerState.status)
    : ''
  const speakerSim = speakerState && speakerState.last_similarity != null
    ? Number(speakerState.last_similarity).toFixed(2)
    : null

  const speakerStatusText = !speakerAvailable
    ? (speakerModel.error || '声纹模型未就绪')
    : !config.speaker_enabled
      ? '已关闭：所有人的声音都会识别'
      : speakerProfile.has_profile
        ? `已预录声纹（${speakerProfile.duration_seconds || 3}s），开场直接锁定`
        : speakerState && speakerState.enrolled
          ? '本场已自动锁定你的声纹'
          : '未预录：读到正文后自动锁定声纹'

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
          <section className="sheet-section ss-mode-banner">
            <div className="ss-mode-row">
              <div className="ss-mode-copy">
                <b>{proMode ? '专业调参模式' : '简洁模式（推荐普通同学）'}</b>
                <span>
                  {proMode
                    ? '已展开全部算法参数（KWS、声纹、融合判定等）'
                    : '只留常用项，底层算法已用推荐配置并收进专业调参'}
                </span>
              </div>
              <div className="ss-mode-pills" role="group" aria-label="设置显示模式">
                <button
                  type="button"
                  className={cx('ss-mode-pill', !proMode && 'is-on')}
                  onClick={() => switchSettingsMode(false)}
                  aria-pressed={!proMode}
                >简洁模式</button>
                <button
                  type="button"
                  className={cx('ss-mode-pill', proMode && 'is-on')}
                  onClick={() => switchSettingsMode(true)}
                  aria-pressed={proMode}
                >专业调参</button>
              </div>
            </div>
          </section>
          <section className="sheet-section">
            <div className="sheet-section-title">
              <BookOpen size={15} />
              <span>使用场景</span>
              <b>{sceneMode === 'defense' ? '答辩模式' : sceneMode === 'recite' ? '背诵助记' : '演讲提词'}</b>
            </div>
            <div className="scene-mode-grid">
              <button
                type="button"
                className={cx('scene-mode-btn', sceneMode === 'speech' && 'is-on')}
                onClick={() => changeSceneMode('speech')}
              >
                <b>演讲 / 汇报提词</b>
                <span>看稿跟读，卡顿提示下一句</span>
              </button>
              <button
                type="button"
                className={cx('scene-mode-btn', sceneMode === 'defense' && 'is-on')}
                onClick={() => changeSceneMode('defense')}
              >
                <b>答辩模式</b>
                <span>录音转写、声纹区分、智能纪要</span>
              </button>
              <button
                type="button"
                className={cx('scene-mode-btn', sceneMode === 'recite' && 'is-on')}
                onClick={() => changeSceneMode('recite')}
              >
                <b>背诵助记</b>
                <span>遮稿背诵，被动卡顿 / 主动语音提醒</span>
              </button>
            </div>
            {sceneMode === 'speech' ? (
              <>
                <div className="sheet-row">
                  <div>
                    <b>脱稿自测模式</b>
                    <span>遮稿看大纲，三信号判卡壳逐级提示</span>
                  </div>
                  <div className="seg-control">
                    <button type="button" className={cx(!config.self_test && 'is-on')} onClick={() => updateConfig({ self_test: false })}>关闭</button>
                    <button type="button" className={cx(!!config.self_test && 'is-on')} onClick={() => updateConfig({ self_test: true })}>开启自测</button>
                  </div>
                </div>
                {config.self_test ? (
                  <>
                    <div className="sheet-row">
                      <div><b>自测卡壳阈值</b><span>静音、水词或重复达此时长即提示</span></div>
                      <div className="seg-control">
                        {[1.2, 1.6, 2.2, 3.0].map((v) => (
                          <button key={v} type="button" className={cx(Math.abs(Number(config.self_test_stall_threshold || 1.6) - v) < 0.01 && 'is-on')} onClick={() => updateConfig({ self_test_stall_threshold: v })}>{v}s</button>
                        ))}
                      </div>
                    </div>
                    <div className="sheet-row">
                      <div><b>防依赖提示阶梯</b><span>大纲 → 关键词 → 短句逐级给</span></div>
                      <div className="seg-control">
                        <button type="button" className={cx(config.self_test_ladder !== false && 'is-on')} onClick={() => updateConfig({ self_test_ladder: true })}>开启</button>
                        <button type="button" className={cx(config.self_test_ladder === false && 'is-on')} onClick={() => updateConfig({ self_test_ladder: false })}>关闭</button>
                      </div>
                    </div>
                    <div className="sheet-row">
                      <div><b>旁人说话自动闭耳语</b><span>非本人发声即停播，并记录提问</span></div>
                      <div className="seg-control">
                        <button type="button" className={cx(config.self_test_teacher_close !== false && 'is-on')} onClick={() => updateConfig({ self_test_teacher_close: true })}>开启</button>
                        <button type="button" className={cx(config.self_test_teacher_close === false && 'is-on')} onClick={() => updateConfig({ self_test_teacher_close: false })}>关闭</button>
                      </div>
                    </div>
                    <div className="sheet-row">
                      <div><b>提示策略自学习</b><span>自动偏好更有效的提示方式</span></div>
                      <div className="seg-control">
                        <button type="button" className={cx(config.self_test_auto_policy !== false && 'is-on')} onClick={() => updateConfig({ self_test_auto_policy: true })}>开启</button>
                        <button type="button" className={cx(config.self_test_auto_policy === false && 'is-on')} onClick={() => updateConfig({ self_test_auto_policy: false })}>关闭</button>
                      </div>
                    </div>
                  </>
                ) : null}
                <div className="sheet-row">
                  <div><b>本人开口插话即停</b><span>你一接话就停耳语，继续跟稿</span></div>
                  <div className="seg-control">
                    <button type="button" className={cx(config.barge_in_enabled !== false && 'is-on')} onClick={() => updateConfig({ barge_in_enabled: true })}>开启</button>
                    <button type="button" className={cx(config.barge_in_enabled === false && 'is-on')} onClick={() => updateConfig({ barge_in_enabled: false })}>关闭</button>
                  </div>
                </div>
                <div className="sheet-row">
                  <div><b>局部解码热词</b><span>只偏置当前句附近术语</span></div>
                  <div className="seg-control">
                    <button type="button" className={cx(!!config.local_hotwords && 'is-on')} onClick={() => updateConfig({ local_hotwords: true })}>开启</button>
                    <button type="button" className={cx(!config.local_hotwords && 'is-on')} onClick={() => updateConfig({ local_hotwords: false })}>关闭</button>
                  </div>
                </div>
                <div className="sheet-row">
                  <div><b>防误跳二次确认</b><span>跨句跳段须二次确认</span></div>
                  <div className="seg-control">
                    <button type="button" className={cx(!!config.align_strict_jump && 'is-on')} onClick={() => updateConfig({ align_strict_jump: true })}>开启</button>
                    <button type="button" className={cx(!config.align_strict_jump && 'is-on')} onClick={() => updateConfig({ align_strict_jump: false })}>关闭</button>
                  </div>
                </div>
              </>
            ) : null}
            {sceneMode === 'recite' ? (
              <>
                <div className="sheet-row">
                  <div>
                    <b>背诵提醒方式</b>
                    <span>
                      {reciteActiveReminder
                        ? '停顿不自动出声，说「小爱同学，提醒」才提示'
                        : '超时自动递进提示，也可语音喊提醒'}
                    </span>
                  </div>
                  <div className="seg-control">
                    <button
                      type="button"
                      className={cx(reciteReminderMode === 'passive' && 'is-on')}
                      onClick={() => updateConfig({ recite_reminder_mode: 'passive' })}
                    >
                      被动提醒
                    </button>
                    <button
                      type="button"
                      className={cx(reciteReminderMode === 'active' && 'is-on')}
                      onClick={() => updateConfig({ recite_reminder_mode: 'active' })}
                    >
                      主动提醒
                    </button>
                  </div>
                </div>
                <div className="sheet-row">
                  <div>
                    <b>提示策略</b>
                    <span>
                      {reciteStrategy === 'coach'
                        ? '先逼自己回忆，再按线索 → 首字 → 全句逐级给'
                        : '按固定字数给字词引子'}
                    </span>
                  </div>
                  <div className="seg-control">
                    <button
                      type="button"
                      className={cx(reciteStrategy === 'coach' && 'is-on')}
                      onClick={() => updateConfig({ recite_strategy: 'coach' })}
                    >
                      记忆教练
                    </button>
                    <button
                      type="button"
                      className={cx(reciteStrategy === 'legacy' && 'is-on')}
                      onClick={() => updateConfig({ recite_strategy: 'legacy' })}
                    >
                      经典直提
                    </button>
                  </div>
                </div>
                {reciteStrategy === 'coach' ? (
                  <>
                    <div className="sheet-row">
                      <div>
                        <b>评测标准</b>
                        <span>
                          {reciteEvalMode === 'strict'
                            ? '按字句吻合度评分，适合原文'
                            : '按意思要点给分，允许换说法'}
                        </span>
                      </div>
                      <div className="seg-control">
                        <button
                          type="button"
                          className={cx(reciteEvalMode === 'key_points' && 'is-on')}
                          onClick={() => updateConfig({ recite_eval_mode: 'key_points' })}
                        >
                          得分点
                        </button>
                        <button
                          type="button"
                          className={cx(reciteEvalMode === 'strict' && 'is-on')}
                          onClick={() => updateConfig({ recite_eval_mode: 'strict' })}
                        >
                          逐字
                        </button>
                      </div>
                    </div>
                    <div className="sheet-row">
                      <div>
                        <b>结束后大模型综合评分</b>
                        <span>背完由 Qwen 给总分与重背建议</span>
                      </div>
                      <Switch
                        checked={config.recite_llm_score !== false}
                        onChange={(v) => updateConfig({ recite_llm_score: v })}
                      />
                    </div>
                  </>
                ) : null}
                <div className="sheet-row">
                  <div>
                    <b>背诵时遮住稿件</b>
                    <span>模糊遮稿，可随时点「显示稿件」</span>
                  </div>
                  <Switch checked={uiPrefs.reciteVeil !== false} onChange={(v) => updateUiPrefs({ reciteVeil: v })} />
                </div>
              </>
            ) : null}

            <div className="sheet-row" style={{ marginTop: 14 }}>
              <div>
                <b>首次开讲倒计时</b>
                <span>开讲前语音倒计时，Esc 可取消</span>
              </div>
              <b>{startCountdown} 秒</b>
            </div>
            <input
              type="range"
              className="range range-orange"
              min="0"
              max="10"
              step="1"
              value={startCountdown}
              onChange={(e) => updateUiPrefs({ startCountdown: Math.max(0, Math.min(10, Math.round(Number(e.target.value) || 0))) })}
              aria-label="首次开讲倒计时"
            />
            <div className="range-ticks">
              <span>0s 立即</span>
              <span>3s 推荐</span>
              <span>10s</span>
            </div>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Gauge size={15} />
              <span>
                {reciteActiveReminder
                  ? '主动提醒'
                  : reciteCoachActive ? '思考保护' : (sceneMode === 'recite' ? '卡顿触发' : '耳语触发')}
              </span>
              <b>{reciteActiveReminder ? '仅语音触发' : `${threshold.toFixed(1)} 秒`}</b>
            </div>
            <p className="sheet-hint">
              {reciteActiveReminder
                ? '停顿不自动出声，说「小爱同学，提醒」才提示。'
                : reciteCoachActive
                  ? '停顿先留思考时间，说犹豫词自动延长保护。'
                  : '无匹配新词持续该时长才判卡壳，故意停顿不打扰。'}
            </p>
            <input
              type="range"
              className="range range-orange"
              min="1.0"
              max={reciteCoachActive ? '6.0' : '2.5'}
              step="0.1"
              value={Math.min(threshold, reciteCoachActive ? 6.0 : 2.5)}
              disabled={reciteActiveReminder}
              onChange={(e) => updateConfig({ threshold: Number(e.target.value) })}
              aria-label={reciteCoachActive ? '思考保护时长' : '卡顿阈值'}
            />
            <div className="range-ticks" style={reciteActiveReminder ? { opacity: 0.45 } : undefined}>
              {reciteCoachActive ? (
                <>
                  <span>1.0s 更敏感</span>
                  <span>2.0s 默认</span>
                  <span>4.0s 从容</span>
                  <span>6.0s 深思考</span>
                </>
              ) : (
                <>
                  <span>1.0s 更敏感</span>
                  <span>2.0s 推荐</span>
                  <span>2.5s 更克制</span>
                </>
              )}
            </div>

            <div className="sheet-row">
              <div>
                <b>提示模式{sceneMode === 'recite' ? '（仅演讲提词）' : ''}</b>
                <span>{sceneMode === 'recite' ? '切回演讲模式时生效' : hintModeMeta.desc}</span>
              </div>
            </div>
            <div className={cx('hint-mode-grid', sceneMode === 'recite' && 'is-dimmed')}>
              {HINT_MODE_LIST.map((m) => (
                <button
                  type="button"
                  key={m.id}
                  className={cx('hint-mode-btn', hintMode === m.id && 'is-on')}
                  onClick={() => updateConfig({ hint_mode: m.id })}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {hintModeMeta.slider ? (
              <div className="sheet-slider-block">
                <div className="sheet-slider-head">
                  <b>{hintModeMeta.sliderTitle}</b>
                  <label className="hint-chars-custom">
                    <input
                      type="number"
                      min="1"
                      max="60"
                      step="1"
                      value={hintChars}
                      onChange={(e) => {
                        const raw = Number(e.target.value)
                        if (!Number.isFinite(raw)) return
                        updateConfig({ hint_chars: Math.max(1, Math.min(60, Math.round(raw))) })
                      }}
                      aria-label="自定义固定提示字数"
                    />
                    <span>字 / 词</span>
                  </label>
                </div>
                <input
                  type="range"
                  className="range range-orange"
                  min="1"
                  max="60"
                  step="1"
                  value={hintChars}
                  onChange={(e) => updateConfig({ hint_chars: Number(e.target.value) })}
                  aria-label={hintModeMeta.sliderTitle}
                />
                <div className="range-ticks">
                  <span>1 极简</span>
                  <span>16 推荐</span>
                  <span>60 完整</span>
                </div>
                <p className="sheet-hint">{hintModeMeta.sliderHint}</p>
              </div>
            ) : null}

            <div className="sheet-row">
              <div>
                <b>同一句最多提醒</b>
                <span>
                  {reciteCoachActive
                    ? (Number(config.repeat_limit) <= 1
                      ? '首次卡壳给首字'
                      : Number(config.repeat_limit) === 2
                        ? '线索 → 完整句'
                        : '线索 → 首字 → 全句（推荐）')
                    : sceneMode === 'recite'
                      ? (Number(config.repeat_limit) <= 1
                        ? '直接给完整句'
                        : Number(config.repeat_limit) === 2
                          ? '首字 → 完整句'
                          : '首字 → 补充 → 全句')
                      : '超过后等你自己接上'}
                </span>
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
                <span>只跟踪不出声</span>
              </div>
              <Switch checked={!!config.whisper_enabled} onChange={(v) => updateConfig({ whisper_enabled: v })} />
            </div>
            <div className="sheet-row">
              <div>
                <b>自动播放耳语</b>
                <span>只出文字，手动重播</span>
              </div>
              <Switch checked={!!uiPrefs.autoWhisper} onChange={(v) => updateUiPrefs({ autoWhisper: v })} />
            </div>
          </section>

          {proMode && (
          <section className="sheet-section" id="sheet-section-pro-algo">
            <div className="sheet-section-title">
              <Gauge size={15} />
              <span>声学与大模型底层增强</span>
              <b>v2.1.0</b>
            </div>
            <p className="sheet-hint">底层算法增强，默认已按最优配置开启。</p>
            <div className="sheet-row">
              <div>
                <b>KWS 独立关键词快通道</b>
                <span>不依赖转写直检口令，边播边识别</span>
              </div>
              <Switch checked={config.kws_enabled !== false} onChange={(v) => updateConfig({ kws_enabled: v })} />
            </div>
            <div style={{ margin: '6px 0 10px 0' }}>
              <input
                type="text"
                value={kwsDraft}
                placeholder="自定义口令，如：重来一次,跳过这句"
                onChange={(e) => setKwsDraft(e.target.value)}
                onBlur={() => updateConfig({ kws_custom_keywords: kwsDraft.trim() })}
                onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur() }}
                style={{ width: '100%', boxSizing: 'border-box', padding: '7px 10px', borderRadius: 8, border: '1px solid rgba(0,0,0,.14)', fontSize: 12.5 }}
                aria-label="自定义KWS关键词"
              />
              <small style={{ display: 'block', marginTop: 4, color: 'rgba(0,0,0,.52)' }}>
                建议 4 字以上，逗号分隔，回车保存
              </small>
            </div>
            <div className="sheet-row">
              <div>
                <b>声学-文本融合卡壳判定</b>
                <span>结合语气迟疑与水词降低误判</span>
              </div>
              <Switch checked={config.stall_fusion_enabled !== false} onChange={(v) => updateConfig({ stall_fusion_enabled: v })} />
            </div>
            <div className="sheet-row">
              <div>
                <b>重叠语音保护</b>
                <span>师生同讲时立即闭耳语</span>
              </div>
              <Switch checked={config.overlap_guard_enabled !== false} onChange={(v) => updateConfig({ overlap_guard_enabled: v })} />
            </div>
            <div className="sheet-row">
              <div>
                <b>SenseVoice 情绪与事件参考</b>
                <span>识别语气情绪，仅作展示参考</span>
              </div>
              <Switch checked={config.sensevoice_enabled !== false} onChange={(v) => updateConfig({ sensevoice_enabled: v })} />
            </div>
          </section>
          )}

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
                <span>略慢更清楚</span>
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
                <span>{volumePct === 0 ? '已静音（M 恢复）' : `${volumePct}%`}</span>
              </div>
              <input
                type="range"
                className="range range-orange"
                min="0"
                max="1.0"
                step="0.05"
                value={volumeValue}
                onChange={(e) => updateUiPrefs({ whisperVolume: Number(e.target.value) })}
                aria-label="耳语音量"
              />
            </div>

            <div className="sheet-row">
              <div>
                <b>声道分配</b>
                <span>可只让单耳听提词</span>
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
                <b>本地麦克风与耳机设备</b>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost sheet-mini-btn"
                  onClick={() => loadDevices(!devices.hasLabels)}
                  disabled={loadingDevices}
                >
                  {loadingDevices ? <Loader2 size={12} className="spin" /> : <RefreshCw size={12} />}
                  {devices.hasLabels ? '刷新设备列表' : '授权读取本地麦克风'}
                </button>
              </div>
              <p className="sheet-hint" style={{ margin: '0 0 8px' }}>
                {devices.hasLabels
                  ? `已检测到 ${devices.inputs.length} 个麦克风，切换即时生效`
                  : '点右上角授权后，可指定麦克风与耳机'}
              </p>
              <label className="sheet-select-field">
                <span><Mic size={12} /> 收音麦克风</span>
                <select
                  value={uiPrefs.micDeviceId || ''}
                  onChange={(e) => updateUiPrefs({ micDeviceId: e.target.value })}
                >
                  <option value="">跟随系统默认麦克风</option>
                  {uiPrefs.micDeviceId && !devices.inputs.some((d) => d.deviceId === uiPrefs.micDeviceId) ? (
                    <option value={uiPrefs.micDeviceId}>已选麦克风（点右上角刷新查看名称）</option>
                  ) : null}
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
                  {uiPrefs.outputDeviceId && !devices.outputs.some((d) => d.deviceId === uiPrefs.outputDeviceId) ? (
                    <option value={uiPrefs.outputDeviceId}>已选输出设备（点右上角刷新查看名称）</option>
                  ) : null}
                  {devices.outputs.map((d) => (
                    <option key={d.deviceId} value={d.deviceId}>{d.label}</option>
                  ))}
                </select>
              </label>
            </div>
          </section>

          {proMode && (
          <section className="sheet-section" id="sheet-section-speaker-gate">
            <div className="sheet-section-title">
              <ShieldCheck size={15} />
              <span>声纹门控</span>
              <b>{speakerAvailable ? (config.speaker_enabled ? `${speakerEffectiveThreshold.toFixed(2)}${speakerLangAdaptive ? ' 自适应' : ''}` : '已关闭') : '未就绪'}</b>
            </div>
            <p className="sheet-hint">{speakerStatusText}</p>
            {speakerAvailable && config.speaker_enabled && speakerState ? (
              <div className="speaker-live-status">
                <span className={cx('speaker-status-pill', speakerState.status === 'verified' && 'is-ok', speakerState.status === 'rejected' && 'is-bad')}>
                  {speakerStatusLabel || '待机'}
                </span>
                <span>当前阈值 <b>{speakerEffectiveThreshold.toFixed(2)}</b>{speakerLangAdaptive ? `（英文自适应 ×0.86，基础 ${speakerThreshold.toFixed(2)}）` : ''}</span>
                {speakerSim ? <span>最近相似度 <b>{speakerSim}</b></span> : null}
                {speakerLangAdaptive ? <span className="speaker-adapt-note">擦边相似只视为本半句不确定，不回滚已读进度</span> : null}
              </div>
            ) : null}

            <div className="sheet-row">
              <div>
                <b>只听讲者本人（过滤旁人/评委）</b>
                <span>旁人插话不推进进度</span>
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
                    <b>上台前预录 3 秒声纹</b>
                    <span>
                      {enrolling
                        ? '正常朗读「各位老师好，下面开始我的汇报…」'
                        : (speakerProfile.has_profile
                          ? '已保存在本机，开场即刻生效'
                          : '不预录则开场自动锁定本人声纹')}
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
                    {sessionStarted && onRememberSpeaker ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        onClick={() => onRememberSpeaker()}
                        disabled={enrolling}
                        title="讲稿语言切换、换麦或嗓音变化导致声纹误拒时，点这里重新采集本场声纹"
                      >
                        <ShieldCheck size={13} /> 重新记住我的声音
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
          )}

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

            <div className="brain-list">
              <button
                type="button"
                className={cx('brain-card brain-card-hero', config.llm_mode === 'brain' && 'is-on')}
                onClick={() => updateConfig({ llm_mode: 'brain' })}
              >
                <span className="brain-icon"><HeartHandshake size={16} /></span>
                <span className="brain-copy">
                  <b>提词大脑 · 灵魂搭档</b>
                  <small>
                    {llmReady
                      ? '提前备课预合成：忘词给画面钩子，反复卡壳帮你圆场'
                      : '模型离线先用要点卡兜底，上线自动升级'}
                  </small>
                </span>
                <span className={cx('brain-dot', llmReady && 'is-ready')} />
              </button>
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
                      ? (ollama.warming ? '模型预热中' : (llmPrewarmed ? '已预热就绪，断网可用' : '模型在线，首句稍慢'))
                      : '未检测到 Ollama，将自动使用原句直提'}
                  </small>
                </span>
                <span className={cx('brain-dot', ollama.available && 'is-ready')} />
              </button>
              <button
                type="button"
                className={cx('brain-card', config.llm_mode === 'condensed' && 'is-on')}
                onClick={() => updateConfig({ llm_mode: 'condensed' })}
              >
                <span className="brain-icon"><Sparkles size={16} /></span>
                <span className="brain-copy">
                  <b>精炼关键词</b>
                  <small>
                    {llmReady
                      ? '开讲前把每句压成短关键词，卡顿时直接提示'
                      : '未检测到模型，自动回退原句'}
                  </small>
                </span>
                <span className={cx('brain-dot', llmReady && 'is-ready')} />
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
                    <small>按 .env 接口配置调用</small>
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
                  <b>原句直提</b>
                  <small>不经过大模型，直接截原稿后续文字</small>
                </span>
              </button>
            </div>
            {config.llm_mode === 'brain' ? (
              <div className="brain-subpanel">
                <div className="brain-sub-head">
                  <b>搭档人设</b>
                  <span>切换即时生效</span>
                </div>
                <div className="seg-control brain-persona-seg">
                  {BRAIN_PERSONAS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      className={cx(config.brain_persona === p.id && 'is-on')}
                      onClick={() => updateConfig({ brain_persona: p.id })}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
                <p className="brain-persona-desc">
                  {(BRAIN_PERSONAS.find((p) => p.id === config.brain_persona) || BRAIN_PERSONAS[0]).desc}
                </p>
                <div className="sheet-row">
                  <div>
                    <b>允许口语化接话</b>
                    <span>第二次接不上时给更好说的说法</span>
                  </div>
                  <Switch
                    checked={config.brain_paraphrase_ok !== false}
                    onChange={(v) => updateConfig({ brain_paraphrase_ok: v })}
                  />
                </div>
                <div className="sheet-row">
                  <div>
                    <b>冷场救场圆场句</b>
                    <span>反复卡壳时给一句自然过渡话</span>
                  </div>
                  <Switch
                    checked={config.brain_rescue_ok !== false}
                    onChange={(v) => updateConfig({ brain_rescue_ok: v })}
                  />
                </div>
                <div className="brain-prep-status">
                  {brainStatus && Number(brainStatus.total) > 0
                    ? (brainStatus.running
                      ? `搭档备课中：${brainStatus.ready || 0}/${brainStatus.total} 句已写好，即刻生效`
                      : (Number(brainStatus.ready) > 0
                        ? `搭档卡已就绪 ${brainStatus.ready}/${brainStatus.total} 句`
                        : '先用本地要点卡兜底，备课好自动替换'))
                    : '开讲后自动后台备课并预合成语音'}
                </div>
                {sceneMode === 'recite' ? (
                  <p className="brain-boundary-hint" style={{ color: '#c2410c', fontWeight: 600 }}>
                    背诵模式下搭档给画面线索与思路点拨，不报原句前几个字。
                  </p>
                ) : null}
              </div>
            ) : null}
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <Sparkles size={15} />
              <span>语音助手「小爱同学」</span>
              <b>唤醒词</b>
            </div>
            <p className="sheet-hint">说「小爱同学 + 指令」或直接说「跳过 / 重来 / 停」。</p>
            <div className="assistant-cmd-grid">
              <span><b>重新开始</b>从头讲 / 背</span>
              <span><b>从第二段开始</b>按序号定位</span>
              <span><b>从「研究背景」开始</b>按词定位</span>
              <span><b>提示一下</b>立即提示下一句</span>
              <span><b>下一句 / 上一句</b>跳转进度</span>
              <span><b>重来这句</b>回句首</span>
              <span><b>暂停</b>收起耳语</span>
            </div>
            <p className="sheet-hint">语音暂停保持待机，说「继续」即恢复；空格暂停需手动恢复。</p>
          </section>

          <section className="sheet-section">
            <div className="sheet-section-title">
              <SlidersHorizontal size={15} />
              <span>运行与演示</span>
            </div>
            <div className="sheet-row">
              <div>
                <b>演示模式（不占用麦克风）</b>
                <span>注入模拟语句，不占用麦克风</span>
              </div>
              <Switch checked={!!uiPrefs.demoMode} onChange={(v) => updateUiPrefs({ demoMode: v })} />
            </div>
            {uiPrefs.demoMode ? (
              <div className="sheet-callout">
                <Cpu size={15} />
                <p>当前不启用真实麦克风，切回后重新点「开始提词」。</p>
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
                <i className={cx('model-dot', (semanticModel.available || semanticModel.multilingual_available) && 'is-ready')} />
                <div>
                  <b>语义兜底</b>
                  <span>
                    中文 {semanticModel.available ? 'bge-small-zh 就绪' : (semanticModel.loading ? '加载中…' : '按需')}
                    {' · '}
                    英文/多语 {semanticModel.multilingual_available ? `${semanticModel.multilingual_model || 'bge-m3'} 就绪` : (semanticModel.multilingual_error ? '暂不可用（字面匹配兜底）' : '按需加载')}
                  </span>
                </div>
              </div>
            </div>

            {perfStats ? (
              <div className="perf-sheet-grid">
                <div><span>音频→ASR</span><b>{perfStats.last_asr_ms != null ? `${Math.round(perfStats.last_asr_ms)} ms` : '—'}</b></div>
                <div><span>识别→对齐</span><b>{perfStats.last_align_ms != null ? `${Math.round(perfStats.last_align_ms)} ms` : '—'}</b></div>
                <div><span>收音→对齐</span><b>{perfStats.last_e2e_ms != null ? `${Math.round(perfStats.last_e2e_ms)} ms` : '—'}</b></div>
                <div><span>提示→播放</span><b>{perfStats.last_play_ms != null ? `${Math.round(perfStats.last_play_ms)} ms` : '—'}</b></div>
                <div><span>进程 CPU</span><b>{perfStats.cpu_percent != null ? `${Number(perfStats.cpu_percent).toFixed(0)}%` : '—'}</b></div>
                <div><span>备路解码 / 音素推进</span><b>{perfStats.alt_decodes || 0} / {perfStats.phonetic_matches || 0}</b></div>
              </div>
            ) : null}

            <div className="cache-bar">
              <div className="cache-bar-copy">
                <b><HardDrive size={13} /> 耳语音频缓存</b>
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
