import { useEffect, useMemo, useState } from 'react'
import { Check, FileText, Loader2, Save, X } from 'lucide-react'
import { api } from '../lib/api'
import { cx, estimateFromText, fmtDuration } from '../lib/format'

const SCENES = ['答辩', '演讲', '致辞', '面试', '汇报', '背诵', '自定义']

export default function ScriptEditorModal({ script, onClose, onSaved, notify }) {
  const [title, setTitle] = useState(script.title || '')
  const [scene, setScene] = useState(script.scene || '自定义')
  const [text, setText] = useState(script.raw_text || '')
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    setTitle(script.title || '')
    setScene(script.scene || '自定义')
    setText(script.raw_text || '')
  }, [script.id, script.title, script.scene, script.raw_text])

  const estimate = useMemo(() => estimateFromText(text), [text])
  const isSample = script.source === 'sample'
  const canSave = estimate.chars >= 8 && !saving

  async function handleSave() {
    if (!canSave) {
      notify('正文太短了，至少写一两句话', 'error')
      return
    }
    setSaving(true)
    try {
      const cleanedText = text.trim()
      const autoTitle = cleanedText.replace(/\s+/g, ' ').replace(/[，。！？、；：,.!?;:]+.*$/, '').slice(0, 14).trim()
      const payload = {
        title: title.trim() || autoTitle || '未命名稿件',
        text: cleanedText,
        scene: SCENES.includes(scene) ? scene : '自定义',
      }
      let res
      if (isSample) {
        res = await api.createScript(payload)
        notify('示例稿已另存为你的新稿', 'ok')
      } else {
        res = await api.updateScript(script.id, payload)
        notify('稿子已更新，提词台将重新同步', 'ok')
      }
      if (res && res.script) onSaved(res.script)
    } catch (e) {
      notify(e.message || '保存失败', 'error')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="modal-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget && !saving) onClose() }}>
      <div className="editor-modal" role="dialog" aria-label="编辑稿件">
        <header className="modal-head">
          <div>
            <span className="panel-kicker">{isSample ? '示例稿 · 另存为新稿' : '编辑稿子'}</span>
            <h2>{isSample ? '改写示例稿' : '修改这篇稿子'}</h2>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} disabled={saving} aria-label="关闭">
            <X size={18} />
          </button>
        </header>

        {isSample ? (
          <div className="editor-note">
            <FileText size={14} />
            <span>内置示例不会被你改坏：保存时会复制成一篇属于你的新稿，并切到新稿的提词台。</span>
          </div>
        ) : null}

        <div className="editor-body">
          <div className="editor-row">
            <div className="editor-field editor-field-title">
              <label htmlFor="ed-title">标题</label>
              <input
                id="ed-title"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                maxLength={60}
                placeholder="这篇稿子叫什么"
              />
            </div>
            <div className="editor-field">
              <span className="editor-label">场景</span>
              <div className="scene-chips">
                {SCENES.map((s) => (
                  <button
                    type="button"
                    key={s}
                    className={cx('scene-chip', scene === s && 'is-on')}
                    onClick={() => setScene(s)}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          </div>
          <div className="editor-field">
            <div className="editor-label-row">
              <label htmlFor="ed-text">正文</label>
              <span className="editor-estimate">
                {estimate.cues} 句 · {estimate.chars} 字 · 约 {fmtDuration(estimate.seconds)}
              </span>
            </div>
            <textarea
              id="ed-text"
              value={text}
              onChange={(e) => setText(e.target.value)}
              spellCheck={false}
              placeholder="粘贴或修改稿件正文…"
            />
          </div>
          <p className="editor-hint">修改正文会重新断句并重置提词进度；建议在开始演讲前改好。</p>
        </div>

        <footer className="modal-foot">
          <button type="button" className="btn btn-quiet" onClick={onClose} disabled={saving}>取消</button>
          <button type="button" className="btn btn-primary" onClick={handleSave} disabled={!canSave}>
            {saving ? <Loader2 size={16} className="spin" /> : (isSample ? <Check size={16} /> : <Save size={16} />)}
            {saving ? '正在保存…' : (isSample ? '另存为新稿并打开' : '保存并重新同步')}
          </button>
        </footer>
      </div>
    </div>
  )
}