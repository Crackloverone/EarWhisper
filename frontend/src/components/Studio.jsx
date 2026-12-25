import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft, ArrowRight, Check, Clock, FileText, FileUp, Headphones, Layers, Pencil, Save, Scissors,
  Loader2, Mic, Sparkles, Trash2, Upload, Wand2, X,
} from 'lucide-react'
import Console from './Console'
import MyAccountScripts from './MyAccountScripts'
import { api } from '../lib/api'
import { useAuth } from '../lib/auth'
import { estimateFromText, fmtDate, fmtDuration } from '../lib/format'

const SCENES = ['答辩', '演讲', '致辞', '面试', '汇报', '背诵', '自定义']
const SCENE_HINTS = {
  答辩: '汇报开场、研究背景、系统设计、实验结果',
  演讲: '主题演讲、英文演讲、公开宣讲',
  致辞: '婚礼、毕业、聚会、感谢词',
  面试: '自我介绍、项目经历、求职陈述',
  汇报: '结项陈述、周报月报、路演',
  背诵: '课文古诗、政治大题、演讲稿默背（配合背诵助记模式）',
  自定义: '任何你要开口讲的稿子',
}

const ACCENT_MAP = {
  答辩: 'orange',
  演讲: 'rose',
  致辞: 'rose',
  面试: 'sage',
  汇报: 'ink',
  背诵: 'sage',
}

function readFileAsText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result || ''))
    reader.onerror = () => reject(new Error('文件读取失败'))
    reader.readAsText(file, 'utf-8')
  })
}

function cueUnits(text) {
  return Array.from(String(text || '').normalize('NFKC').matchAll(/[\p{L}\p{N}]/gu)).length
}

function splitLongCue(text) {
  const english = /^[\x00-\x7F]*$/.test(text)
  // 中文优先按完整句号/问号/感叹号成句，不在逗号/分号/冒号处强拆；仅对超长无句号文本做安全兜底
  const limit = english ? 96 : 240
  if (cueUnits(text) <= limit) return [text.trim()].filter(Boolean)
  const clauses = text.match(/[^，,；;：:]+[，,；;：:]?/g) || [text]
  const chunks = []
  let current = ''
  for (const clause of clauses) {
    if (current && cueUnits(current + clause) > limit) {
      chunks.push(current.trim())
      current = ''
    }
    if (cueUnits(clause) <= limit) {
      current += clause
      continue
    }
    let part = ''
    for (const ch of Array.from(clause)) {
      if (part && cueUnits(part + ch) > limit) {
        chunks.push(part.trim())
        part = ''
      }
      part += ch
    }
    current += part
  }
  if (current.trim()) chunks.push(current.trim())
  return chunks.filter((part) => cueUnits(part))
}

function autoSegmentText(text) {
  const result = []
  const endMarks = /[。！？!?…]+[”’"')\]】」』]?|\.{1,3}(?=\s|$)/g
  for (const block of String(text || '').replace(/\r\n/g, '\n').split(/\n\s*\n/)) {
    for (const line of block.split('\n')) {
      const source = cleanImportLine(line)
      if (!source) continue
      const matches = [...source.matchAll(endMarks)]
      let start = 0
      for (const match of matches) {
        const end = match.index + match[0].length
        const prefix = source.slice(Math.max(start, match.index - 6), match.index).toLowerCase()
        if (/\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|fig|eq|e\.g|i\.e)$/.test(prefix)) continue
        result.push(...splitLongCue(source.slice(start, end)))
        start = end
      }
      if (start < source.length) result.push(...splitLongCue(source.slice(start)))
    }
  }
  return result
}

function mergeCueText(left, right) {
  const a = String(left || '').trimEnd()
  const b = String(right || '').trimStart()
  return /[A-Za-z0-9]$/.test(a) && /^[A-Za-z0-9]/.test(b) ? `${a} ${b}` : `${a}${b}`
}

function splitPositions(text) {
  const chars = Array.from(text || '')
  const wordBoundaries = []
  const allBoundaries = []
  for (let i = 1; i < chars.length; i += 1) {
    if (/\s/.test(chars[i - 1])) continue
    const cursor = i
    allBoundaries.push(cursor)
    const left = chars[i - 1]
    const right = chars[i]
    if (/\s/.test(right) || !/[A-Za-z0-9]/.test(left) || !/[A-Za-z0-9]/.test(right)) wordBoundaries.push(cursor)
  }
  return wordBoundaries.length ? wordBoundaries : allBoundaries
}

function cutCue(text, position) {
  const chars = Array.from(text || '')
  return [chars.slice(0, position).join('').trim(), chars.slice(position).join('').trim()]
}

function cleanImportLine(line) {
  let value = String(line || '').trim()
  if (!value || /^\s{0,3}#{1,6}\s+/.test(value)) return ''
  value = value.replace(/^\s*(?:[-*+•·]|\d{1,2}[.、)])\s+/, '')
  value = value.replace(/\*\*|__|`/g, '').replace(/^>\s*/, '')
  value = value.replace(/[（(\[【]\s*(?:停顿|掌声|笑声|音乐|动作|提示|举手|翻页|切屏|pause|applause|laughter|music|gesture|silence|cue|slide|click|sigh)[^）)\]】]*[）)\]】]/gi, '')
  return value.trim()
}

function loadSavedSceneMode() {
  try {
    const raw = localStorage.getItem('ear_config')
    if (raw) {
      const obj = JSON.parse(raw)
      if (obj && ['speech', 'defense', 'recite'].includes(obj.scene_mode)) return obj.scene_mode
    }
  } catch (e) { /* ignore */ }
  return 'speech'
}

export default function Studio({ sampleId, workTool = '', onHome }) {
  const [scripts, setScripts] = useState([])
  const [samples, setSamples] = useState([])
  const [booting, setBooting] = useState(true)
  const [sceneMode, setSceneMode] = useState(loadSavedSceneMode)
  const [sceneScripts, setSceneScripts] = useState({ speech: null, defense: null, recite: null })
  const [revision, setRevision] = useState(0)
  const [toast, setToast] = useState(null)
  const toastTimer = useRef(null)
  const sceneModeRef = useRef(sceneMode)

  useEffect(() => { sceneModeRef.current = sceneMode }, [sceneMode])

  const notify = useCallback((text, tone = 'info') => {
    setToast({ text, tone, id: Date.now() })
    window.clearTimeout(toastTimer.current)
    toastTimer.current = window.setTimeout(() => setToast(null), 3200)
  }, [])

  useEffect(() => () => window.clearTimeout(toastTimer.current), [])

  const refreshLibrary = useCallback(async () => {
    try {
      const [libRes, smpRes] = await Promise.all([
        api.listScripts(),
        api.samples().catch(() => null),
      ])
      const list = (libRes && libRes.scripts) || []
      setScripts(list)
      if (smpRes && Array.isArray(smpRes.samples)) setSamples(smpRes.samples)
      return list
    } catch (e) {
      notify(e.message || '稿本库读取失败', 'error')
      return []
    }
  }, [notify])

  const openScript = useCallback((script, targetMode) => {
    if (!script) return
    const mode = ['speech', 'defense', 'recite'].includes(targetMode) ? targetMode : sceneModeRef.current
    setSceneScripts((prev) => ({ ...prev, [mode]: script }))
  }, [])

  const clearSceneScript = useCallback((targetMode) => {
    const mode = ['speech', 'defense', 'recite'].includes(targetMode) ? targetMode : sceneModeRef.current
    setSceneScripts((prev) => ({ ...prev, [mode]: null }))
  }, [])

  // 首次进入提词台默认无稿子；仅当首页明确带 sampleId 跳转时才加载该示例稿到当前场景
  useEffect(() => {
    let cancelled = false
    async function boot() {
      setBooting(true)
      try {
        await refreshLibrary()
        if (cancelled) return
        if (sampleId) {
          try {
            const res = await api.getScript(sampleId)
            if (!cancelled && res.script) {
              openScript(res.script, sceneModeRef.current)
            }
          } catch (e) {
            if (!cancelled) notify(e.message || '示例稿件读取失败', 'error')
          }
        }
      } finally {
        if (!cancelled) setBooting(false)
      }
    }
    boot()
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sampleId])

  // 账号登录/切换/退出后：立即刷新稿本列表，并清理不属于新账号的 usr_ 个人稿本引用，严格隔离
  useEffect(() => {
    const onAuthChanged = () => {
      refreshLibrary().then((list) => {
        const ids = new Set((list || []).map((m) => m.id))
        setSceneScripts((prev) => {
          const next = { ...prev }
          for (const k of ['speech', 'defense', 'recite']) {
            const cur = next[k]
            if (cur && String(cur.id || '').startsWith('usr_') && !ids.has(cur.id)) next[k] = null
          }
          return next
        })
      })
    }
    window.addEventListener('ear-auth-changed', onAuthChanged)
    return () => window.removeEventListener('ear-auth-changed', onAuthChanged)
  }, [refreshLibrary])

  const openLibraryInStudio = useCallback(() => {
    window.dispatchEvent(new CustomEvent('ear-open-studio-library'))
  }, [])

  const selectScriptById = useCallback(async (id, targetMode) => {
    if (!id) {
      clearSceneScript(targetMode)
      return null
    }
    try {
      const res = await api.getScript(id)
      if (res && res.script) {
        openScript(res.script, targetMode)
        return res.script
      }
    } catch (e) {
      notify(e.message || '稿件打开失败', 'error')
    }
    return null
  }, [clearSceneScript, notify, openScript])

  const handleSavedNew = useCallback(async (script) => {
    await refreshLibrary()
    if (script) {
      setRevision((r) => r + 1)
      // 同步更新所有正在使用同一稿本 ID 的场景，以及当前场景
      setSceneScripts((prev) => {
        const next = { ...prev, [sceneModeRef.current]: script }
        for (const k of ['speech', 'defense', 'recite']) {
          if (prev[k] && prev[k].id === script.id) next[k] = script
        }
        return next
      })
    }
  }, [refreshLibrary])

  const activeScript = sceneScripts[sceneMode] || null

  return (
    <>
      <Console
        script={activeScript}
        scriptRevision={revision}
        scripts={scripts}
        samples={samples}
        sceneScripts={sceneScripts}
        onHome={onHome}
        onBackToLibrary={openLibraryInStudio}
        onSelectScript={selectScriptById}
        onClearScript={clearSceneScript}
        onRefreshLibrary={refreshLibrary}
        onSceneModeChange={setSceneMode}
        onScriptSaved={handleSavedNew}
        notify={notify}
        workTool={workTool}
        renderLibraryView={({ close, openTool }) => (
          <LibraryWorkspace
            close={close}
            openTool={openTool}
            scripts={scripts}
            samples={samples}
            booting={booting}
            refreshLibrary={refreshLibrary}
            openScript={openScript}
            notify={notify}
          />
        )}
      />
      {toast && (
        <div className={`toast toast-${toast.tone}`} key={toast.id}>
          {toast.tone === 'error' ? <X size={15} /> : <Check size={15} />}
          <span>{toast.text}</span>
        </div>
      )}
    </>
  )
}

// 演讲台内嵌稿本库工作区（不脱离演讲台顶栏，可通过顶栏两组胶囊随时切换）
function LibraryWorkspace({ close, openTool, scripts, samples, booting, refreshLibrary, openScript, notify }) {
  const { user } = useAuth()
  const [tab, setTab] = useState(() => {
    try {
      const hint = sessionStorage.getItem('ear_library_tab_hint') || ''
      sessionStorage.removeItem('ear_library_tab_hint')
      return hint === 'account' ? 'account' : 'local'
    } catch (e) { return 'local' }
  })

  useEffect(() => {
    const onOpenAccountTab = (e) => {
      if (e.detail === 'account') setTab('account')
      else setTab('local')
    }
    window.addEventListener('ear-open-library-tab', onOpenAccountTab)
    return () => window.removeEventListener('ear-open-library-tab', onOpenAccountTab)
  }, [])

  return (
    <div className="embedded-library-host">
      <div className="lib-subbar">
        <div className="lib-subtabs" role="tablist">
          <button type="button" className={tab === 'local' ? 'is-on' : ''} onClick={() => setTab('local')}>本机稿本与导入</button>
          <button type="button" className={tab === 'account' ? 'is-on' : ''} onClick={() => setTab('account')}>
            我的个人稿本库 {user ? <span className="lib-user-pill">{user.username}</span> : <span className="lib-user-pill is-guest">登录可用</span>}
          </button>
        </div>
        <button type="button" className="v2-btn v2-btn-sm v2-btn-outline" onClick={close}>返回提词台</button>
      </div>
      {tab === 'local' ? (
        booting ? (
          <div className="picker-loading"><Loader2 size={26} className="spin" /><span>正在打开稿本…</span></div>
        ) : (
          <Importer
            scripts={scripts}
            samples={samples}
            refreshLibrary={refreshLibrary}
            openScript={(s, mode) => { openScript(s, mode); close() }}
            notify={notify}
          />
        )
      ) : (
        <MyAccountScripts
          localScripts={scripts}
          onRefreshShared={refreshLibrary}
          notify={notify}
          onUseScript={(s) => { openScript(s); close() }}
        />
      )}
    </div>
  )
}

function Importer({ scripts, samples, refreshLibrary, openScript, notify }) {
  const [title, setTitle] = useState('')
  const [scene, setScene] = useState('答辩')
  const [text, setText] = useState('')
  const [segments, setSegments] = useState([])
  const [manualSegments, setManualSegments] = useState(false)
  const [splitIndex, setSplitIndex] = useState(-1)
  const [splitPosition, setSplitPosition] = useState(0)
  const [busy, setBusy] = useState(false)
  const [reading, setReading] = useState(false)
  const [confirmId, setConfirmId] = useState(null)
  const [openingId, setOpeningId] = useState(null)
  const [editingScript, setEditingScript] = useState(null)
  const [loadingEditId, setLoadingEditId] = useState(null)
  const fileRef = useRef(null)
  const taRef = useRef(null)

  const estimate = useMemo(() => estimateFromText(text), [text])
  const splitOptions = splitIndex >= 0 ? splitPositions(segments[splitIndex]) : []
  const canSubmit = estimate.chars >= 8 && !busy

  function updateText(value) {
    setText(value)
    setSegments(autoSegmentText(value))
    setManualSegments(false)
    setSplitIndex(-1)
  }

  async function handleFile(e) {
    const file = e.target.files && e.target.files[0]
    e.target.value = ''
    if (!file) return
    setReading(true)
    try {
      let content = ''
      const lower = (file.name || '').toLowerCase()
      if (lower.endsWith('.docx')) {
        const mammoth = await import('mammoth')
        const buf = await file.arrayBuffer()
        const out = await mammoth.extractRawText({ arrayBuffer: buf })
        content = out.value || ''
      } else if (lower.endsWith('.doc')) {
        throw new Error('旧版 .doc 请先另存为 .docx 或 .txt 再读取')
      } else {
        content = await readFileAsText(file)
      }
      content = content.replace(/\r\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim()
      if (!content) throw new Error('这个文件里没有读到文字')
      updateText(content)
      if (!title.trim()) setTitle(file.name.replace(/\.[^.]+$/, '').slice(0, 40))
      notify(`已读入「${file.name}」`, 'ok')
      taRef.current && taRef.current.focus()
    } catch (err) {
      notify(err.message || '文件读取失败', 'error')
    } finally {
      setReading(false)
    }
  }

  function cancelEdit() {
    setEditingScript(null)
    setTitle('')
    setScene('答辩')
    updateText('')
  }

  async function saveScript({ openAfter = true } = {}) {
    if (!canSubmit) {
      if (!busy) notify('先把稿子正文放进来（至少一两句话）', 'error')
      return
    }
    setBusy(true)
    try {
      const cleanedText = text.trim()
      const autoTitle = cleanedText.replace(/\s+/g, ' ').replace(/[，。！？、；：,.!?;:]+.*$/, '').slice(0, 14).trim()
      const payload = {
        title: title.trim() || autoTitle || '未命名稿件',
        text: cleanedText,
        scene: SCENES.includes(scene) ? scene : '自定义',
        cue_segments: segments,
      }
      let res
      if (editingScript) {
        res = await api.updateScript(editingScript.id, payload)
        await refreshLibrary()
        if (res && res.script) {
          notify(`已保存「${res.script.title}」（${res.script.cues.length} 句）`, 'ok')
          if (openAfter) {
            setEditingScript(null)
            openScript(res.script)
          } else {
            setEditingScript({ id: res.script.id, title: res.script.title })
          }
        }
      } else {
        res = await api.createScript(payload)
        await refreshLibrary()
        if (res && res.script) {
          notify(`已切分成 ${res.script.cues.length} 句提词稿`, 'ok')
          openScript(res.script)
        }
      }
    } catch (err) {
      notify(err.message || (editingScript ? '保存修改失败' : '生成提词稿失败'), 'error')
    } finally {
      setBusy(false)
    }
  }

  async function handleSubmit(e) {
    e.preventDefault()
    await saveScript({ openAfter: true })
  }

  async function handleStartEdit(id) {
    setLoadingEditId(id)
    setConfirmId(null)
    try {
      const res = await api.getScript(id)
      const sc = res && res.script
      if (!sc) throw new Error('稿件读取失败')
      setEditingScript({ id: sc.id, title: sc.title })
      setTitle(sc.title || '')
      setScene(SCENES.includes(sc.scene) ? sc.scene : '自定义')
      const raw = sc.raw_text || ''
      setText(raw)
      const existingCues = (sc.cues || []).map((c) => c.text).filter(Boolean)
      const autoSegs = autoSegmentText(raw)
      const sameAsAuto = existingCues.length === autoSegs.length
        && existingCues.every((seg, i) => seg === autoSegs[i])
      setSegments(existingCues.length ? existingCues : autoSegs)
      setManualSegments(existingCues.length > 0 && !sameAsAuto)
      setSplitIndex(-1)
      notify(`正在修改「${sc.title}」，改完点右下角保存`, 'info')
      window.setTimeout(() => { taRef.current && taRef.current.focus() }, 30)
    } catch (err) {
      notify(err.message || '加载稿件失败', 'error')
    } finally {
      setLoadingEditId(null)
    }
  }

  async function handleOpen(id) {
    setOpeningId(id)
    try {
      const res = await api.getScript(id)
      if (res && res.script) openScript(res.script)
    } catch (err) {
      notify(err.message || '稿件打开失败', 'error')
    } finally {
      setOpeningId(null)
    }
  }

  async function handleDelete(id) {
    try {
      await api.deleteScript(id)
      setConfirmId(null)
      if (editingScript && editingScript.id === id) cancelEdit()
      await refreshLibrary()
      notify('已从稿本库删除', 'ok')
    } catch (err) {
      notify(err.message || '删除失败', 'error')
    }
  }

  return (
    <main className="picker-main">
      <section className="picker-head">
        <div>
          <span className="section-kicker">STEP 01 · 把稿子交给它</span>
          <h1>先放进一篇稿子，<br /><em>剩下的交给耳朵。</em></h1>
        </div>
        <div className="picker-head-side">
          <p>粘贴正文或导入文件后，系统会先自动分句。你可以拖动分隔位置，按自己的讲述节奏拆句或合并，再生成提词稿。</p>
          <ul className="picker-points">
            <li><Check size={14} /> 自动分句，拖动分隔位置自由调整</li>
            <li><Check size={14} /> 标点、Markdown 记号与舞台提示会被自动清理</li>
            <li><Check size={14} /> 稿子只保存在本机 <code>data/</code> 目录</li>
          </ul>
        </div>
      </section>

      <section className="picker-grid">
        <aside className="library-panel">
          <div className="panel-title-row">
            <div>
              <span className="panel-kicker">我的稿本</span>
              <h2>写过的稿子</h2>
            </div>
            <span className="pill pill-line">{scripts.length} 篇</span>
          </div>

          {scripts.length === 0 ? (
            <div className="library-empty">
              <div className="library-empty-icon"><FileText size={22} /></div>
              <b>稿本库还是空的</b>
              <p>在右边粘贴一段稿子，或者挑下面的示例稿，30 秒就能开始第一次耳语提词。</p>
            </div>
          ) : (
            <ul className="library-list">
              {scripts.map((s) => (
                <li key={s.id} className={`library-item${editingScript && editingScript.id === s.id ? ' is-editing' : ''}`}>
                  <button type="button" className="library-open" onClick={() => handleOpen(s.id)} disabled={!!openingId}>
                    <span className="library-title">{s.title}</span>
                    <span className="library-meta">
                      <span>{s.scene}</span>
                      <i />
                      <span>{s.cue_count} 句</span>
                      <i />
                      <span>{fmtDuration(s.estimated_seconds)}</span>
                      {s.updated_at ? (<><i /><span>{fmtDate(s.updated_at)}</span></>) : null}
                    </span>
                    <span className="library-go">
                      {openingId === s.id ? <Loader2 size={15} className="spin" /> : <ArrowRight size={15} />}
                    </span>
                  </button>
                  {confirmId === s.id ? (
                    <span className="library-confirm">
                      <button type="button" className="btn btn-sm lib-danger" onClick={() => handleDelete(s.id)}>确认删除</button>
                      <button type="button" className="btn btn-sm btn-quiet" onClick={() => setConfirmId(null)}>取消</button>
                    </span>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="icon-btn library-edit"
                        title="修改这份稿子"
                        aria-label={`修改 ${s.title}`}
                        onClick={() => handleStartEdit(s.id)}
                        disabled={loadingEditId === s.id}
                      >
                        {loadingEditId === s.id ? <Loader2 size={14} className="spin" /> : <Pencil size={14} />}
                      </button>
                      <button type="button" className="icon-btn library-del" title="删除这份稿子" onClick={() => setConfirmId(s.id)}>
                        <Trash2 size={15} />
                      </button>
                    </>
                  )}
                </li>
              ))}
            </ul>
          )}

          <div className="library-tip">
            <Headphones size={15} />
            <p>戴上任意一副带麦克风的耳机，点开始后正常讲就行。平时它是闭麦的，只有你停住才小声补下一句。</p>
          </div>
        </aside>

        <form className="importer-panel" onSubmit={handleSubmit}>
          {editingScript ? (
            <div className="importer-edit-banner">
              <span><Pencil size={14} /> 正在修改稿本：<b>{editingScript.title}</b></span>
              <button type="button" className="btn btn-sm btn-quiet" onClick={cancelEdit} disabled={busy}>
                <X size={14} /> 取消修改 / 新建稿子
              </button>
            </div>
          ) : null}
          <div className="importer-top">
            <div className="importer-title-field">
              <label htmlFor="imp-title">稿子标题</label>
              <input
                id="imp-title"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="例如：毕业答辩 · 开场陈述"
                maxLength={60}
                autoComplete="off"
              />
            </div>
            <div className="importer-scene">
              <span className="importer-label">使用场景</span>
              <div className="scene-chips">
                {SCENES.map((s) => (
                  <button
                    type="button"
                    key={s}
                    className={`scene-chip${scene === s ? ' is-on' : ''}`}
                    onClick={() => setScene(s)}
                  >
                    {s}
                  </button>
                ))}
              </div>
              <span className="scene-hint">{SCENE_HINTS[scene] || SCENE_HINTS['自定义']}</span>
            </div>
          </div>

          <div className="importer-body">
            <div className="importer-body-head">
              <label htmlFor="imp-text">正文</label>
              <div className="importer-tools">
                <input
                  ref={fileRef}
                  type="file"
                  accept=".txt,.md,.markdown,.docx"
                  onChange={handleFile}
                  hidden
                />
                <button type="button" className="btn btn-sm btn-ghost" onClick={() => fileRef.current && fileRef.current.click()} disabled={reading}>
                  {reading ? <Loader2 size={14} className="spin" /> : <Upload size={14} />}
                  读取文件
                </button>
                {text ? (
                  <button type="button" className="btn btn-sm btn-quiet" onClick={() => { updateText(''); setTitle(''); taRef.current && taRef.current.focus() }}>
                    <X size={14} /> 清空
                  </button>
                ) : null}
              </div>
            </div>
            <textarea
              id="imp-text"
              ref={taRef}
              value={text}
              onChange={(e) => updateText(e.target.value)}
              placeholder={'在这里粘贴你的稿子，或者点右上角「读取文件」导入 .txt / .md / .docx。\n\n系统会先自动分句，你可以在下方拖动分隔位置拆句，或把相邻句合并。'}
              spellCheck={false}
            />
            {text.trim() ? (
              <section className="segment-editor" aria-label="提词分段预览">
                <div className="segment-editor-head">
                  <div>
                    <span className="importer-label">分段预览</span>
                    <small>{manualSegments ? '已按你的调整分段' : '自动分句完成，可继续调整'}</small>
                  </div>
                  <span className="segment-count"><Layers size={13} /> {segments.length} 段</span>
                </div>
                <div className="segment-list">
                  {segments.map((segment, index) => {
                    const positions = splitPositions(segment)
                    const isOpen = splitIndex === index
                    const preview = isOpen && positions.length
                      ? cutCue(segment, positions[splitPosition] || positions[0])
                      : ['', '']
                    return (
                      <article className={`segment-item${isOpen ? ' is-editing' : ''}`} key={`${index}:${segment}`}>
                        <div className="segment-item-main">
                          <span className="segment-number">{String(index + 1).padStart(2, '0')}</span>
                          <p>{segment}</p>
                          <div className="segment-actions">
                            <button type="button" className="segment-action" onClick={() => {
                              if (!positions.length) return
                              setSplitIndex(isOpen ? -1 : index)
                              setSplitPosition(Math.floor(positions.length / 2))
                            }} disabled={!positions.length} title="拖动分隔位置拆成两段">
                              <Scissors size={14} /> 拆分
                            </button>
                            {index > 0 ? (
                              <button type="button" className="segment-action" onClick={() => {
                                setSegments((prev) => prev.map((part, i) => i === index - 1 ? mergeCueText(part, prev[index]) : part).filter((_, i) => i !== index))
                                setManualSegments(true)
                                setSplitIndex(-1)
                              }} title="与上一段合并">
                                合并上段
                              </button>
                            ) : null}
                          </div>
                        </div>
                        {isOpen && positions.length ? (
                          <div className="segment-splitter">
                            <div className="segment-split-preview">
                              <span>{preview[0] || '前半段'}</span>
                              <i aria-hidden="true" />
                              <span>{preview[1] || '后半段'}</span>
                            </div>
                            <label className="segment-range-label" htmlFor={`segment-range-${index}`}>
                              <span>拖动橙色分隔点，选择从哪里拆开</span>
                              <b>{splitPosition + 1} / {positions.length}</b>
                            </label>
                            <input
                              id={`segment-range-${index}`}
                              className="segment-range"
                              type="range"
                              min="0"
                              max={positions.length - 1}
                              value={Math.min(splitPosition, positions.length - 1)}
                              onChange={(e) => setSplitPosition(Number(e.target.value))}
                              aria-label="选择提词分段位置"
                            />
                            <div className="segment-split-actions">
                              <button type="button" className="btn btn-sm btn-quiet" onClick={() => setSplitIndex(-1)}>取消</button>
                              <button type="button" className="btn btn-sm btn-primary" disabled={!preview[0] || !preview[1]} onClick={() => {
                                setSegments((prev) => [...prev.slice(0, index), ...cutCue(prev[index], positions[splitPosition] || positions[0]), ...prev.slice(index + 1)])
                                setManualSegments(true)
                                setSplitIndex(-1)
                              }}>确认拆分</button>
                            </div>
                          </div>
                        ) : null}
                      </article>
                    )
                  })}
                </div>
              </section>
            ) : null}
            <div className="importer-foot">
              <div className="importer-estimate">
                <span><b>{segments.length}</b> 段提词</span>
                <i />
                <span><b>{estimate.chars}</b> 字</span>
                <i />
                <span><Clock size={12} /> 约 <b>{fmtDuration(estimate.seconds)}</b></span>
              </div>
              <div className="importer-submit-group">
                {editingScript ? (
                  <button
                    type="button"
                    className="btn btn-ghost btn-lg"
                    disabled={!canSubmit}
                    onClick={() => saveScript({ openAfter: false })}
                  >
                    <Save size={16} /> 仅保存修改
                  </button>
                ) : null}
                <button type="submit" className="btn btn-primary btn-lg importer-submit" disabled={!canSubmit}>
                  {busy ? <Loader2 size={17} className="spin" /> : (editingScript ? <Check size={17} /> : <Wand2 size={17} />)}
                  {busy ? '正在保存与切分…' : (editingScript ? '保存并进入提词台 →' : '生成提词稿 →')}
                </button>
              </div>
            </div>
          </div>
          <p className="importer-readme">
            <FileUp size={13} /> 支持纯文本、Markdown、Word（.docx）。不会上传到任何云端，模型与稿子都在本机。
          </p>
        </form>
      </section>

      <section className="picker-samples">
        <div className="picker-samples-head">
          <div>
            <span className="panel-kicker">没带稿子？</span>
            <h2>用一篇示例稿直接体验</h2>
          </div>
          <p>示例稿不会写进你的稿本库，点开就能进提词台。</p>
        </div>
        <div className="sample-grid">
          {samples.map((s) => {
            const accent = ACCENT_MAP[s.scene] || s.accent || 'ink'
            const line = (s.text || '').split(/\n+/).filter(Boolean)[0] || ''
            const langLabel = s.language === 'en' ? 'English' : s.language === 'mixed' ? '中英双语' : '中文'
            return (
              <article key={s.id} className={`sample-card accent-${accent}`}>
                <div className="sample-top">
                  <span className="sample-tag">{s.scene}</span>
                  <span className="sample-meta">{langLabel} · {s.cue_count} 句 · 约 {fmtDuration(s.estimated_seconds)}</span>
                </div>
                <h3>{s.title}</h3>
                <p>{line}</p>
                <button type="button" className="sample-go" onClick={() => handleOpen(s.id)} disabled={!!openingId}>
                  {openingId === s.id ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
                  用这篇试试
                  <ArrowRight size={14} />
                </button>
              </article>
            )
          })}
        </div>
      </section>
    </main>
  )
}