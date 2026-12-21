import React from 'react'

export function BrandMark({ size = 36, className = '' }) {
  return (
    <span className={`brand-mark ${className}`} style={{ width: size, height: size, borderRadius: size * 0.31 }}>
      <svg viewBox="0 0 36 36" width={size} height={size} fill="none" aria-hidden="true">
        <path
          d="M13.2 22.6c0-6.1 4.2-10.4 9.1-10.4 3.3 0 5.4 2.1 5.4 4.9 0 2.4-1.6 3.7-3.4 3.7-1.5 0-2.5-.9-2.5-2.1 0-.9.6-1.6 1.5-1.7"
          stroke="currentColor"
          strokeWidth="2.5"
          strokeLinecap="round"
        />
        <path d="M18.4 24.4c-.5 2.6-2 4.2-4 4.6" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
        <path d="M9.7 13.6c1.2 2.4 1.2 6.9 0 9.6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity=".92" />
        <path d="M6.3 15.6c.8 1.6.8 4.2 0 5.8" stroke="currentColor" strokeWidth="2" strokeLinecap="round" opacity=".7" />
      </svg>
    </span>
  )
}

export function Brand({ dark = false, size = 36, compact = false, onClick }) {
  return (
    <button type="button" className={`brand ${dark ? 'brand-dark' : ''}`} onClick={onClick} aria-label="X EarWhisper 首页">
      <BrandMark size={size} />
      {!compact && (
        <span className="brand-words">
          <strong>X EarWhisper</strong>
          <em>EARWHISPER</em>
        </span>
      )}
    </button>
  )
}