import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { AlertCircle, Eye, EyeOff, Loader2, Lock, LogIn, ShieldCheck, User, UserPlus, X } from 'lucide-react'
import { api } from './api'

const TOKEN_KEY = 'ear_auth_token'
const USER_KEY = 'ear_auth_user'

export function getAuthToken() {
  try { return localStorage.getItem(TOKEN_KEY) || '' } catch (e) { return '' }
}

function saveSession(token, user) {
  try {
    localStorage.setItem(TOKEN_KEY, token)
    localStorage.setItem(USER_KEY, JSON.stringify(user))
  } catch (e) { /* ignore */ }
}

function clearSession() {
  try {
    localStorage.removeItem(TOKEN_KEY)
    localStorage.removeItem(USER_KEY)
  } catch (e) { /* ignore */ }
}

function readSavedUser() {
  try {
    const raw = localStorage.getItem(USER_KEY)
    return raw ? JSON.parse(raw) : null
  } catch (e) { return null }
}

const AuthContext = createContext(null)

export function useAuth() {
  const ctx = useContext(AuthContext)
  return ctx || {
    user: null, token: '', openAuth: () => {}, closeAuth: () => {},
    applySession: () => {}, logout: async () => {}, authModal: null,
  }
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => (getAuthToken() ? readSavedUser() : null))
  const [modal, setModal] = useState(null) // { mode: 'login' | 'register' }

  const openAuth = useCallback((mode = 'login') => setModal({ mode: mode === 'register' ? 'register' : 'login' }), [])
  const closeAuth = useCallback(() => setModal(null), [])

  const applySession = useCallback((token, u) => {
    saveSession(token, u)
    setUser(u)
    window.dispatchEvent(new CustomEvent('ear-auth-changed'))
    setModal(null)
  }, [])

  const logout = useCallback(async () => {
    try { await api.authLogout() } catch (e) { /* 忽略网络异常，本地强制登出 */ }
    clearSession()
    setUser(null)
    window.dispatchEvent(new CustomEvent('ear-auth-changed'))
  }, [])

  // 启动时若已有本地 token 但无缓存用户，向服务端确认一次有效性
  useEffect(() => {
    const tok = getAuthToken()
    if (!tok || readSavedUser()) return
    api.authMe()
      .then((r) => { if (r && r.user) { setUser(r.user); saveSession(tok, r.user) } })
      .catch(() => { clearSession(); setUser(null) })
  }, [])

  const value = useMemo(() => ({
    user,
    token: user ? getAuthToken() : '',
    openAuth,
    closeAuth,
    applySession,
    logout,
  }), [user, openAuth, closeAuth, applySession, logout])

  return (
    <AuthContext.Provider value={value}>
      {children}
      {modal ? <AuthModal mode={modal.mode} onSwitchMode={(m) => setModal({ mode: m })} onClose={closeAuth} onSuccess={applySession} /> : null}
    </AuthContext.Provider>
  )
}

function AuthModal({ mode: initialMode, onSwitchMode, onClose, onSuccess }) {
  const [tab, setTab] = useState(initialMode === 'register' ? 'register' : 'login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPwd, setConfirmPwd] = useState('')
  const [showPwd, setShowPwd] = useState(false)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')

  useEffect(() => { setTab(initialMode === 'register' ? 'register' : 'login') }, [initialMode])
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); onClose() } }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose])

  const submit = async (e) => {
    e.preventDefault()
    if (busy) return
    setErr('')
    const uname = username.trim()
    if (!uname) { setErr('请输入用户名'); return }
    if (password.length < 6) { setErr('密码至少需要 6 位'); return }
    if (tab === 'register' && password !== confirmPwd) { setErr('两次输入的密码不一致'); return }
    setBusy(true)
    try {
      const res = tab === 'register'
        ? await api.authRegister(uname, password)
        : await api.authLogin(uname, password)
      onSuccess(res.token, res.user)
    } catch (ex) {
      setErr(ex.message || (tab === 'register' ? '注册失败，请稍后再试' : '登录失败，请检查账号密码'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="auth-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="auth-modal" role="dialog" aria-modal="true" aria-label="账号登录与注册">
        <button type="button" className="auth-close" onClick={onClose} aria-label="关闭"><X size={20} /></button>
        <div className="auth-hero">
          <span className="auth-hero-icon">{tab === 'register' ? <UserPlus size={26} /> : <LogIn size={26} />}</span>
          <h2>{tab === 'register' ? '创建你的个人账号' : '欢迎回来，登录个人账号'}</h2>
          <p>登录后拥有<strong>专属个人稿本库</strong>和<strong>个人历史数据看板</strong>，模拟面试、模拟答辩与练习记录只归属于你。</p>
        </div>

        <div className="auth-tabs" role="tablist">
          <button type="button" className={tab === 'login' ? 'is-on' : ''} onClick={() => { setTab('login'); setErr('') }}>账号登录</button>
          <button type="button" className={tab === 'register' ? 'is-on' : ''} onClick={() => { setTab('register'); setErr('') }}>注册新账号</button>
        </div>

        <form className="auth-form" onSubmit={submit}>
          <label className="auth-field">
            <span><User size={14} /> 用户名</span>
            <input
              type="text" value={username} autoFocus autoComplete="username"
              onChange={(e) => setUsername(e.target.value)}
              placeholder="2~24 位中文、字母、数字（如：小明同学）"
              maxLength={24}
            />
          </label>
          <label className="auth-field">
            <span><Lock size={14} /> 密码</span>
            <div className="auth-pwd-wrap">
              <input
                type={showPwd ? 'text' : 'password'} value={password} autoComplete={tab === 'register' ? 'new-password' : 'current-password'}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="至少 6 位密码"
                maxLength={128}
              />
              <button type="button" onClick={() => setShowPwd((s) => !s)} aria-label="切换密码可见性" tabIndex={-1}>
                {showPwd ? <EyeOff size={16} /> : <Eye size={16} />}
              </button>
            </div>
          </label>
          {tab === 'register' && (
            <label className="auth-field">
              <span><Lock size={14} /> 确认密码</span>
              <input
                type={showPwd ? 'text' : 'password'} value={confirmPwd} autoComplete="new-password"
                onChange={(e) => setConfirmPwd(e.target.value)}
                placeholder="再输入一遍密码"
                maxLength={128}
              />
            </label>
          )}

          {err ? <div className="auth-error"><AlertCircle size={16} /> <span>{err}</span></div> : null}

          <button type="submit" className="auth-submit" disabled={busy}>
            {busy ? <Loader2 size={18} className="spin" /> : (tab === 'register' ? <UserPlus size={18} /> : <LogIn size={18} />)}
            {busy ? '请稍候…' : (tab === 'register' ? '注册并自动登录' : '登录我的账号')}
          </button>
        </form>

        <div className="auth-foot">
          <ShieldCheck size={15} />
          <span>密码经 PBKDF2 加盐哈希存储；数据保存在本机服务器，不上传云端。不登录也可照常使用演讲台。</span>
        </div>
      </div>
    </div>
  )
}
