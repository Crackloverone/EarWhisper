import React, { useCallback, useEffect, useState } from 'react'
import {
  ArrowRight, BookOpen, Check, Download, FilePlus2, Library, Loader2, Lock, LogIn,
  Pencil, Plus, Save, Trash2, UserCheck,
} from 'lucide-react'
import { api } from '../lib/api'
import { useAuth } from '../lib/auth'

const SCENES = ['答辩', '演讲', '汇报', '面试', '背诵', '自定义']

export default function MyAccountScripts({ localScripts = [], onUseScript, onRefreshShared, notify }) {
  const { user, openAuth } = useAuth()
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(false)
  const [title, setTitle] = useState('')
  const [scene, setScene] = useState('演讲')
  const [text, setText] = useState('')
  const [editId, setEditId] = useState('')
  const [busy, setBusy] = useState(false)
  const [confirmDel, setConfirmDel] = useState('')
  const [importingId, setImportingId] = useState('')
  const [err, setErr] = useState('')

  const load = useCallback(async () => {
    if (!user) { setItems([]); return }
    setLoading(true)
    try {
      const res = await api.myScripts()
      setItems(res.scripts || [])
      if (onRefreshShared) await onRefreshShared()
    } catch (e) {
      setErr(e.message || '读取个人稿本失败')
    } finally {
      setLoading(false)
    }
  }, [user, onRefreshShared])

  useEffect(() => { setEditId(''); setTitle(''); setText(''); setConfirmDel(''); load() }, [load])

  const resetForm = () => { setEditId(''); setTitle(''); setText(''); setScene('演讲'); setErr('') }

  const startEdit = async (m) => {
    setErr('')
    try {
      const res = await api.getScript(m.id)
      const s = res.script
      setEditId(s.id)
      setTitle(s.title || '')
      setScene(s.scene || '演讲')
      setText(s.raw_text || s.text || (s.cues || []).map((c) => c.text || '').join('\n'))
    } catch (e) {
      setErr(e.message || '读取稿件详情失败')
    }
  }

  const save = async () => {
    if (!text.trim()) { setErr('请先粘贴或输入稿子正文'); return }
    setBusy(true)
    setErr('')
    try {
      if (editId) {
        await api.updateMyScript(editId, { title: title.trim() || '未命名稿件', text, scene })
      } else {
        await api.createMyScript({ title: title.trim() || '未命名稿件', text, scene })
      }
      resetForm()
      await load()
      if (notify) notify(editId ? '个人稿本已更新' : '已保存到我的个人稿本库', 'ok')
    } catch (e) {
      setErr(e.message || '保存失败')
    } finally {
      setBusy(false)
    }
  }

  const del = async (id) => {
    try {
      await api.deleteMyScript(id)
      setConfirmDel('')
      if (editId === id) resetForm()
      await load()
      if (notify) notify('已从个人稿本库删除', 'ok')
    } catch (e) {
      setErr(e.message || '删除失败')
    }
  }

  const useScript = async (m) => {
    try {
      const res = await api.getScript(m.id)
      if (res && res.script && onUseScript) onUseScript(res.script)
    } catch (e) {
      setErr(e.message || '打开稿件失败')
    }
  }

  const importLocal = async (localMeta) => {
    setImportingId(localMeta.id)
    try {
      await api.importLocalToMine(localMeta.id)
      await load()
      if (notify) notify(`已把「${localMeta.title}」复制进我的个人稿本库`, 'ok')
    } catch (e) {
      setErr(e.message || '导入失败')
    } finally {
      setImportingId('')
    }
  }

  if (!user) {
    return (
      <div className="user-gate-card">
        <span className="user-gate-icon"><Lock size={28} /></span>
        <h3>登录后拥有完全属于自己的个人稿本库</h3>
        <p>每个账号的稿本独立存储、互相不可见也不可改。登录后在这里新建的稿子自动进入你的个人库，并且会同步出现在演讲台「选择稿件」列表里，点开就能直接提词。</p>
        <div className="user-gate-actions">
          <button type="button" className="v2-btn v2-btn-primary" onClick={() => openAuth('login')}><LogIn size={17} /> 登录 / 注册账号</button>
          <button type="button" className="v2-btn v2-btn-outline" onClick={() => openAuth('register')}><UserCheck size={17} /> 免费注册新账号</button>
        </div>
      </div>
    )
  }

  return (
    <div className="my-scripts-wrap">
      <div className="my-scripts-banner">
        <UserCheck size={20} />
        <div>
          <b>{user.username} 的个人稿本库</b>
          <span>共 {items.length} 篇 · 仅你的账号可见，其他登录用户无法查看或修改</span>
        </div>
      </div>

      {err && <div className="v2-error-bar">{err}</div>}

      <div className="my-scripts-grid">
        <div className="my-script-editor">
          <div className="my-script-editor-head">
            <h4>{editId ? '编辑个人稿本' : '新建我的个人稿本'}</h4>
            {editId && <button type="button" className="v2-link-btn" onClick={resetForm}>取消编辑</button>}
          </div>
          <input className="my-script-input" value={title} onChange={(e) => setTitle(e.target.value)} placeholder="稿件标题（不填自动取首句）" maxLength={80} />
          <div className="my-script-scene-row">
            {SCENES.map((sc) => (
              <button key={sc} type="button" className={`v2-pill-btn ${scene === sc ? 'is-on' : ''}`} onClick={() => setScene(sc)}>{sc}</button>
            ))}
          </div>
          <textarea className="v2-textarea" rows={10} value={text} onChange={(e) => setText(e.target.value)} placeholder="在这里粘贴或输入你的讲稿正文（支持中文、英文、中英混合），保存后可直接在演讲台提词…" />
          <div className="v2-action-row">
            <button type="button" className="v2-btn v2-btn-primary" disabled={busy} onClick={save}>
              {busy ? <Loader2 size={16} className="spin" /> : (editId ? <Save size={16} /> : <Plus size={16} />)}
              {editId ? '保存修改' : '保存到我的个人稿本库'}
            </button>
          </div>

          {localScripts.length > 0 && (
            <div className="my-script-import-box">
              <h5><Download size={14} /> 把本机已有稿子复制一份进我的账号</h5>
              <div className="my-script-import-list">
                {localScripts.filter((s) => !s.owner_id).slice(0, 8).map((s) => (
                  <div key={s.id} className="my-script-import-item">
                    <span>{s.title}</span>
                    <button type="button" className="v2-link-btn" disabled={importingId === s.id} onClick={() => importLocal(s)}>
                      {importingId === s.id ? '导入中…' : '复制进账号'}
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="my-script-list-box">
          <div className="my-script-editor-head">
            <h4><Library size={16} /> 我的稿件（{items.length}）</h4>
            <button type="button" className="v2-link-btn" onClick={() => { resetForm(); setTitle('') }}><FilePlus2 size={14} /> 新建</button>
          </div>
          {loading ? (
            <div className="my-script-empty"><Loader2 size={20} className="spin" /> 正在读取你的个人稿本…</div>
          ) : items.length === 0 ? (
            <div className="my-script-empty">
              <BookOpen size={30} />
              <p>你的个人稿本库还是空的。在左边粘贴一篇稿子保存，或从下方本机稿本里复制一份进来。</p>
            </div>
          ) : (
            <div className="my-script-list">
              {items.map((m) => (
                <div key={m.id} className={`my-script-card ${editId === m.id ? 'is-editing' : ''}`}>
                  <div className="my-script-card-main">
                    <b>{m.title}</b>
                    <small>{m.scene} · {m.cue_count || 0} 句 · 约 {Math.round(m.total_chars || 0)} 字</small>
                  </div>
                  <div className="my-script-card-ops">
                    <button type="button" className="v2-btn v2-btn-sm v2-btn-primary" onClick={() => useScript(m)}>
                      去提词 <ArrowRight size={14} />
                    </button>
                    <button type="button" className="icon-btn" title="编辑" onClick={() => startEdit(m)}><Pencil size={15} /></button>
                    {confirmDel === m.id ? (
                      <>
                        <button type="button" className="my-del-confirm" onClick={() => del(m.id)}><Check size={13} /> 确认删除</button>
                        <button type="button" className="my-del-cancel" onClick={() => setConfirmDel('')}>取消</button>
                      </>
                    ) : (
                      <button type="button" className="icon-btn is-danger" title="删除" onClick={() => setConfirmDel(m.id)}><Trash2 size={15} /></button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
