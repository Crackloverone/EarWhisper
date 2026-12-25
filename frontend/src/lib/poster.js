// v2.0 纯 Canvas 成绩海报绘制（零第三方依赖）：口才体检卡 & 上台急救单

const COLORS = {
  bg: '#f6f1e7',
  card: '#fffdf9',
  ink: '#25201b',
  sub: '#6e6459',
  line: '#e6ddd0',
  brand: '#c8502c',
  brandSoft: '#f6e3da',
  green: '#2f7d54',
  greenSoft: '#e2f1e8',
  amber: '#b9770e',
  amberSoft: '#fbf0d8',
  red: '#b83b2a',
  redSoft: '#fbe5e1',
}

function font(size, weight = 400) {
  return `${weight} ${size}px "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif`
}

function roundRect(ctx, x, y, w, h, r, fill, stroke) {
  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.arcTo(x + w, y, x + w, y + h, r)
  ctx.arcTo(x + w, y + h, x, y + h, r)
  ctx.arcTo(x, y + h, x, y, r)
  ctx.arcTo(x, y, x + w, y, r)
  ctx.closePath()
  if (fill) {
    ctx.fillStyle = fill
    ctx.fill()
  }
  if (stroke) {
    ctx.strokeStyle = stroke
    ctx.lineWidth = 2
    ctx.stroke()
  }
}

function wrapLines(ctx, text, maxWidth) {
  const chars = Array.from(String(text || ''))
  const lines = []
  let cur = ''
  for (const ch of chars) {
    const test = cur + ch
    if (ctx.measureText(test).width > maxWidth && cur) {
      lines.push(cur)
      cur = ch
    } else {
      cur = test
    }
  }
  if (cur) lines.push(cur)
  return lines
}

function drawWrapped(ctx, text, x, y, maxWidth, lineHeight, maxLines = 4) {
  const lines = wrapLines(ctx, text, maxWidth)
  const shown = lines.slice(0, maxLines)
  shown.forEach((ln, idx) => {
    let s = ln
    if (idx === maxLines - 1 && lines.length > maxLines) s = s.slice(0, -1) + '…'
    ctx.fillText(s, x, y + idx * lineHeight)
  })
  return shown.length * lineHeight
}

function drawHeader(ctx, W, kicker, title, badgeText, badgeTone = 'green') {
  // 顶栏品牌
  roundRect(ctx, 64, 56, 46, 46, 14, COLORS.brand)
  ctx.fillStyle = '#fff'
  ctx.font = font(24, 800)
  ctx.fillText('X', 78, 88)
  ctx.fillStyle = COLORS.ink
  ctx.font = font(26, 700)
  ctx.fillText('X EarWhisper', 124, 88)
  ctx.font = font(20, 500)
  ctx.fillStyle = COLORS.sub
  ctx.fillText(kicker, 310, 87)
  if (badgeText) {
    const tones = {
      green: [COLORS.greenSoft, COLORS.green],
      amber: [COLORS.amberSoft, COLORS.amber],
      red: [COLORS.redSoft, COLORS.red],
    }
    const [bg, fg] = tones[badgeTone] || tones.green
    roundRect(ctx, W - 64 - 220, 62, 220, 38, 19, bg)
    ctx.fillStyle = fg
    ctx.font = font(18, 600)
    ctx.textAlign = 'center'
    ctx.fillText(badgeText, W - 64 - 110, 88)
    ctx.textAlign = 'left'
  }
  ctx.fillStyle = COLORS.ink
  ctx.font = font(48, 800)
  ctx.fillText(title, 64, 172)
}

function drawFooter(ctx, W, H, origin, slogan) {
  ctx.strokeStyle = COLORS.line
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.moveTo(64, H - 128)
  ctx.lineTo(W - 64, H - 128)
  ctx.stroke()
  ctx.fillStyle = COLORS.ink
  ctx.font = font(24, 700)
  ctx.fillText(origin, 64, H - 80)
  ctx.fillStyle = COLORS.sub
  ctx.font = font(20, 400)
  ctx.fillText(slogan, 64, H - 44)
  // 右下角小标
  ctx.fillStyle = COLORS.brand
  ctx.font = font(22, 700)
  ctx.textAlign = 'right'
  ctx.fillText('数据只存本机 · 不上传', W - 64, H - 62)
  ctx.textAlign = 'left'
}

// ------------------------------------------------------------------ 60 秒口才体检海报
export function renderChallengePosterDataUrl(result, origin = '') {
  const W = 1200
  const H = 1560
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = COLORS.bg
  ctx.fillRect(0, 0, W, H)

  drawHeader(ctx, W, '60 秒免传稿口才挑战', '我的口才体检卡', '纯本地测评 · 无需注册')

  // 分数圆环大卡
  roundRect(ctx, 64, 212, W - 128, 430, 28, COLORS.card, COLORS.line)
  const cx = 290
  const cy = 427
  const radius = 136
  ctx.beginPath()
  ctx.arc(cx, cy, radius, 0, Math.PI * 2)
  ctx.strokeStyle = COLORS.line
  ctx.lineWidth = 26
  ctx.stroke()
  const ratio = Math.max(0.05, Math.min(1, (result.score || 0) / 100))
  ctx.beginPath()
  ctx.arc(cx, cy, radius, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * ratio)
  ctx.strokeStyle = result.score >= 80 ? COLORS.green : (result.score >= 65 ? COLORS.brand : COLORS.red)
  ctx.lineCap = 'round'
  ctx.stroke()
  ctx.lineCap = 'butt'

  ctx.fillStyle = COLORS.ink
  ctx.font = font(100, 800)
  ctx.textAlign = 'center'
  ctx.fillText(String(result.score || 0), cx, cy + 18)
  ctx.font = font(24, 500)
  ctx.fillStyle = COLORS.sub
  ctx.fillText('口才流畅度', cx, cy + 64)
  ctx.textAlign = 'left'

  // 右侧标签与锐评
  roundRect(ctx, 480, 262, 620, 74, 37, COLORS.brandSoft)
  ctx.fillStyle = COLORS.brand
  ctx.font = font(34, 800)
  ctx.fillText(result.tag || '潜力股型选手', 510, 312)

  ctx.fillStyle = COLORS.ink
  ctx.font = font(28, 500)
  drawWrapped(ctx, result.roast || '', 480, 396, 610, 42, 3)

  ctx.fillStyle = COLORS.sub
  ctx.font = font(21, 400)
  drawWrapped(ctx, `挑战话题：${result.topic || '即兴发挥'}`, 480, 540, 610, 32, 2)

  // 四宫格核心指标
  const cells = [
    { label: '平均语速', val: `${result.cpm || 0}`, unit: '字 / 分', note: result.cpm > 265 ? '偏快，像赶火车' : (result.cpm < 140 ? '偏慢，注意冷场' : '节奏舒适区') },
    { label: '最长一次卡壳', val: `${Number(result.max_pause_s || 0).toFixed(1)}`, unit: '秒', note: result.max_pause_s >= 5 ? '沉默有点久' : '停顿控制不错' },
    { label: '口头禅次数', val: `${result.filler_count || 0}`, unit: '次', note: result.filler_count > 5 ? '换掉它，停顿半秒' : '废话很少' },
    { label: '逻辑连接词', val: `${(result.logic_categories || []).length}`, unit: '类命中', note: result.logic_label || '' },
  ]
  cells.forEach((c, i) => {
    const col = i % 2
    const row = Math.floor(i / 2)
    const x = 64 + col * 548
    const y = 676 + row * 190
    roundRect(ctx, x, y, 524, 168, 22, COLORS.card, COLORS.line)
    ctx.fillStyle = COLORS.sub
    ctx.font = font(22, 600)
    ctx.fillText(c.label, x + 30, y + 46)
    ctx.fillStyle = COLORS.ink
    ctx.font = font(56, 800)
    ctx.fillText(c.val, x + 30, y + 112)
    ctx.font = font(22, 500)
    ctx.fillStyle = COLORS.sub
    ctx.fillText(c.unit, x + 30 + ctx.measureText(c.val).width + 110, y + 110)
    ctx.font = font(20, 400)
    ctx.fillStyle = COLORS.brand
    ctx.fillText(String(c.note || '').slice(0, 14), x + 30, y + 146)
  })

  // 口头禅细节条
  roundRect(ctx, 64, 1076, W - 128, 106, 20, COLORS.amberSoft)
  ctx.fillStyle = COLORS.ink
  ctx.font = font(22, 600)
  const tops = (result.fillers && result.fillers.items || []).slice(0, 4).map((it) => `「${it.word}」×${it.count}`).join('   ')
  ctx.fillText(tops ? `口头禅明细：${tops}` : '口头禅明细：全场干净，没有明显口水词！', 92, 1138)

  // 建议与分享挑战文案
  roundRect(ctx, 64, 1210, W - 128, 180, 22, COLORS.card, COLORS.line)
  ctx.fillStyle = COLORS.brand
  ctx.font = font(22, 700)
  ctx.fillText('一句话改进建议', 92, 1256)
  ctx.fillStyle = COLORS.ink
  ctx.font = font(22, 400)
  drawWrapped(ctx, (result.advice && result.advice[0]) || '保持开口练习，形成自己的表达节奏。', 92, 1302, W - 184, 34, 2)

  ctx.fillStyle = COLORS.brand
  ctx.font = font(24, 700)
  drawWrapped(ctx, result.share_text || '', 92, 1426 - 32, W - 184, 32, 1)

  drawFooter(ctx, W, H, origin || window.location.origin, '不传稿 · 不登录 · 进来开口 60 秒，敢不敢测测你？')
  return canvas.toDataURL('image/png')
}

// ------------------------------------------------------------------ 汇报急救单海报
export function renderClinicPosterDataUrl(report, compress, origin = '') {
  const W = 1200
  const H = 1720
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = COLORS.bg
  ctx.fillRect(0, 0, W, H)

  const gradeTone = report.grade === 'A' || report.grade === 'B' ? 'green' : (report.grade === 'C' ? 'amber' : 'red')
  drawHeader(ctx, W, '汇报排练 · 急救成绩单', '上台急救单', `急救评级 ${report.grade || 'B'} 级`, gradeTone)

  // 目标 vs 实测大卡
  roundRect(ctx, 64, 212, W - 128, 290, 28, COLORS.card, COLORS.line)
  ctx.fillStyle = COLORS.sub
  ctx.font = font(24, 600)
  ctx.fillText('目标时长', 120, 272)
  ctx.fillText('实测用时', 430, 272)
  ctx.fillStyle = COLORS.ink
  ctx.font = font(78, 800)
  ctx.fillText(report.target_label || '5:00', 120, 372)
  ctx.fillStyle = report.time_level === 'good' ? COLORS.green : COLORS.red
  ctx.fillText(report.duration_label || '0:00', 430, 372)

  // 急救分徽章
  roundRect(ctx, 820, 252, 280, 180, 24, report.time_level === 'good' ? COLORS.greenSoft : COLORS.redSoft)
  ctx.fillStyle = report.time_level === 'good' ? COLORS.green : COLORS.red
  ctx.font = font(84, 800)
  ctx.textAlign = 'center'
  ctx.fillText(String(report.score || 0), 960, 350)
  ctx.font = font(22, 600)
  ctx.fillText('综合急救分', 960, 400)
  ctx.textAlign = 'left'

  ctx.fillStyle = report.time_level === 'good' ? COLORS.green : COLORS.brand
  ctx.font = font(25, 700)
  drawWrapped(ctx, report.time_verdict || '', 100, 456, W - 200, 36, 2)

  // 口水词审判榜
  roundRect(ctx, 64, 534, W - 128, 396, 26, COLORS.card, COLORS.line)
  ctx.fillStyle = COLORS.ink
  ctx.font = font(28, 800)
  ctx.fillText(`口水词审判：本场共说 ${report.fillers?.total || 0} 次（${report.fillers?.per_min || 0} 次/分）`, 96, 590)

  const items = (report.fillers && report.fillers.items || []).slice(0, 5)
  if (!items.length) {
    ctx.fillStyle = COLORS.green
    ctx.font = font(26, 600)
    ctx.fillText('干净得惊人！一个明显口水词都没抓到，继续保持！', 96, 668)
  } else {
    const maxCnt = Math.max(1, ...items.map((x) => x.count))
    items.forEach((it, idx) => {
      const y = 640 + idx * 54
      ctx.fillStyle = COLORS.ink
      ctx.font = font(24, 700)
      ctx.fillText(`「${it.word}」`, 96, y + 24)
      const barW = Math.max(18, (it.count / maxCnt) * 320)
      roundRect(ctx, 220, y + 4, barW, 26, 13, idx === 0 ? COLORS.brand : COLORS.brandSoft)
      ctx.fillStyle = COLORS.ink
      ctx.font = font(23, 700)
      ctx.fillText(`×${it.count}`, 560, y + 24)
      ctx.fillStyle = COLORS.sub
      ctx.font = font(20, 400)
      const ts = (it.times || []).slice(0, 4).map((t) => t.label).join('  ')
      ctx.fillText(ts ? `出现在：${ts}` : '', 650, y + 24)
    })
  }

  // 语速警报区
  roundRect(ctx, 64, 958, W - 128, 230, 24, COLORS.card, COLORS.line)
  ctx.fillStyle = COLORS.ink
  ctx.font = font(28, 800)
  ctx.fillText(`语速体检（全场平均 ${report.cpm || 0} 字/分）`, 96, 1014)
  const alerts = (report.rate_alerts || []).slice(0, 3)
  ctx.font = font(22, 400)
  if (!alerts.length) {
    ctx.fillStyle = COLORS.green
    ctx.fillText('没有发现极端飙车或长时间冷场的区间，整体节奏很稳。', 96, 1072)
  } else {
    alerts.forEach((a, i) => {
      ctx.fillStyle = a.kind === 'fast' ? COLORS.red : COLORS.amber
      drawWrapped(ctx, `• ${a.message}`, 96, 1070 + i * 38, W - 192, 34, 1)
    })
  }

  // 5 个极简提词关键词卡
  roundRect(ctx, 64, 1216, W - 128, 320, 26, '#2b241e')
  ctx.fillStyle = '#f3b39b'
  ctx.font = font(22, 700)
  const targetLabel = compress?.target_label || '4:40'
  ctx.fillText(`上台前只看这 5 个词（压稿目标 ${targetLabel}）`, 96, 1272)

  const kws = (compress && compress.keywords && compress.keywords.length ? compress.keywords : ['痛点引入', '核心方案', '关键数据', '落地效果', '总结展望']).slice(0, 5)
  kws.forEach((kw, i) => {
    const x = 96 + (i % 3) * 340
    const y = 1312 + Math.floor(i / 3) * 92
    roundRect(ctx, x, y, 316, 68, 16, '#3d332a')
    ctx.fillStyle = '#fff7f0'
    ctx.font = font(27, 700)
    ctx.textAlign = 'center'
    ctx.fillText(String(kw), x + 158, y + 45)
    ctx.textAlign = 'left'
  })
  ctx.fillStyle = '#cbbfb0'
  ctx.font = font(20, 400)
  ctx.fillText('只看关键词，把句子还给大脑自己组织。', 96, 1512)

  drawFooter(ctx, W, H, origin || window.location.origin, '5 分钟汇报急救室 · 超时审判 + 口水词统计 + AI 一键压稿')
  return canvas.toDataURL('image/png')
}

function _fmtSecCn(sec) {
  const n = Math.max(0, Math.round(Number(sec) || 0))
  const m = Math.floor(n / 60)
  const s = n % 60
  return `${m}:${String(s).padStart(2, '0')}`
}

function _parseLabelSec(label, fallback = 0) {
  const m = String(label || '').match(/(\d+)\s*[:分]\s*(\d+)?/)
  if (!m) return Number(fallback) || 0
  return Number(m[1]) * 60 + Number(m[2] || 0)
}

// P0-1 急救前后实战对比单海报（纯 Canvas，零第三方依赖）
export function renderClinicComparePosterDataUrl({ baseline = {}, after = {}, keywords = [], origin = '' }) {
  baseline = baseline || {}
  after = after || {}
  const W = 1200
  const H = 1720
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = COLORS.bg
  ctx.fillRect(0, 0, W, H)

  const beforeSec = Number(baseline.duration_s || 0) || _parseLabelSec(baseline.duration_label, 0)
  const afterSec = Number(after.duration_s || 0) || _parseLabelSec(after.duration_label, 0)
  const hasAfter = Boolean(afterSec > 0 || after.progress_ratio != null)
  const targetS = _parseLabelSec(baseline.target_label, 300)
  const deltaSec = afterSec - beforeSec
  const inSafeZone = hasAfter && afterSec > 0 && afterSec <= targetS + 5
  const badgeText = !hasAfter ? '精修稿已就绪 · 待实战' : (inSafeZone ? '已压回安全时长' : (deltaSec < 0 ? `缩短 ${Math.abs(Math.round(deltaSec))} 秒` : '实战复盘完成'))
  drawHeader(ctx, W, '急救室压稿 → 提词台实战', '精修稿前后对比单', badgeText, inSafeZone ? 'green' : 'amber')

  // 双栏对比大卡
  const colW = 510
  const xL = 64
  const xR = W - 64 - colW
  const yTop = 224
  const hCard = 620
  roundRect(ctx, xL, yTop, colW, hCard, 26, COLORS.card, COLORS.line)
  roundRect(ctx, xR, yTop, colW, hCard, 26, COLORS.card, COLORS.green)
  roundRect(ctx, xL + 28, yTop + 28, colW - 56, 52, 16, COLORS.redSoft)
  roundRect(ctx, xR + 28, yTop + 28, colW - 56, 52, 16, COLORS.greenSoft)
  ctx.fillStyle = COLORS.red
  ctx.font = font(24, 700)
  ctx.textAlign = 'center'
  ctx.fillText('BEFORE · 原稿试讲体检', xL + colW / 2, yTop + 63)
  ctx.fillStyle = COLORS.green
  ctx.fillText('AFTER · 精修稿提词实战', xR + colW / 2, yTop + 63)
  ctx.textAlign = 'left'

  const verdictShort = beforeSec > targetS + 5
    ? `超时 ${Math.round(beforeSec - targetS)} 秒`
    : (beforeSec > 0 && beforeSec < targetS - 30 ? `提前 ${Math.round(targetS - beforeSec)} 秒` : '时长达标')
  const leftRows = [
    { k: '实测讲读时长', v: beforeSec ? _fmtSecCn(beforeSec) : (baseline.duration_label || '—'), note: `目标 ${baseline.target_label || '5:00'}` },
    { k: '超时 / 达标判定', v: verdictShort, note: `急救分 ${baseline.score ?? '—'} 分（${baseline.grade || '—'} 级）` },
    { k: '口头禅 / 口水词', v: `${baseline.fillers?.total ?? 0} 次`, note: `平均语速 ${baseline.cpm || 0} 字/分` },
  ]
  const afterProgress = Math.round(Number(after.progress_ratio || 0) * 100)
  const rightRows = hasAfter ? [
    { k: '提词实战用时', v: afterSec ? _fmtSecCn(afterSec) : '—', note: `目标 ${baseline.target_label || '5:00'}` },
    { k: '完成讲稿进度', v: `${afterProgress}%`, note: `卡壳 ${after.stall_count ?? 0} 次 · 自我恢复 ${after.self_recoveries ?? 0} 次` },
    { k: '耳语提示次数', v: `${after.whisper_count ?? 0} 次`, note: '精炼关键词提示 · 不整句喂稿' },
  ] : [
    { k: '提词实战状态', v: '待开讲', note: '已载入提词台 · 精炼关键词模式' },
    { k: '完成讲稿进度', v: '—', note: '开讲结束后自动回填真实进度' },
    { k: '耳语提示次数', v: '—', note: '目标：少看提示，把句子留给大脑' },
  ]
  leftRows.forEach((r, i) => {
    const y = yTop + 138 + i * 156
    ctx.fillStyle = COLORS.sub
    ctx.font = font(21, 500)
    ctx.fillText(r.k, xL + 36, y)
    ctx.fillStyle = COLORS.ink
    ctx.font = font(46, 800)
    ctx.fillText(r.v, xL + 36, y + 62)
    ctx.fillStyle = COLORS.sub
    ctx.font = font(19, 400)
    ctx.fillText(r.note, xL + 36, y + 104)
  })
  rightRows.forEach((r, i) => {
    const y = yTop + 138 + i * 156
    ctx.fillStyle = COLORS.sub
    ctx.font = font(21, 500)
    ctx.fillText(r.k, xR + 36, y)
    ctx.fillStyle = COLORS.green
    ctx.font = font(46, 800)
    ctx.fillText(r.v, xR + 36, y + 62)
    ctx.fillStyle = COLORS.sub
    ctx.font = font(19, 400)
    ctx.fillText(r.note, xR + 36, y + 104)
  })
  // 中间箭头
  ctx.fillStyle = COLORS.brand
  ctx.font = font(44, 800)
  ctx.textAlign = 'center'
  ctx.fillText('→', W / 2, yTop + 320)
  ctx.textAlign = 'left'

  // 5 个极简关键词卡
  roundRect(ctx, 64, 884, W - 128, 380, 26, '#2b241e')
  ctx.fillStyle = '#f3b39b'
  ctx.font = font(23, 700)
  ctx.fillText('脱稿急救 · 上台前只看这 5 个词', 96, 940)
  const kws = (keywords && keywords.length ? keywords : ['开场痛点', '核心方案', '关键数据', '对比结果', '价值总结']).slice(0, 5)
  kws.forEach((kw, i) => {
    const x = 96 + (i % 3) * 340
    const y = 982 + Math.floor(i / 3) * 112
    roundRect(ctx, x, y, 316, 84, 18, '#3d332a')
    ctx.fillStyle = '#fff7f0'
    ctx.font = font(28, 700)
    ctx.textAlign = 'center'
    ctx.fillText(String(kw).slice(0, 10), x + 158, y + 54)
    ctx.textAlign = 'left'
  })

  // 教练锐评总结卡
  roundRect(ctx, 64, 1296, W - 128, 262, 24, COLORS.brandSoft)
  ctx.fillStyle = COLORS.brand
  ctx.font = font(22, 700)
  ctx.fillText('这次实战说明了什么', 96, 1352)
  ctx.fillStyle = COLORS.ink
  ctx.font = font(25, 600)
  let comment = ''
  if (!hasAfter) {
    comment = '精修稿已按目标时长压好，并切换为「精炼关键词」提词模式。去提词台开口讲一轮，这里会自动填入你的真实实战用时、耳语次数与自我恢复数据。'
  } else if (inSafeZone) {
    comment = `原稿讲到了 ${beforeSec ? _fmtSecCn(beforeSec) : '超时'}，精修后用耳语关键词提示顺利收在 ${_fmtSecCn(afterSec)}，不再依赖逐字死背。`
  } else if (deltaSec < -10) {
    comment = `精修后整场用时缩短 ${Math.abs(Math.round(deltaSec))} 秒，耳语只给关键词，句子由你自己说出口。`
  } else {
    comment = `本次精修稿讲读 ${afterSec ? _fmtSecCn(afterSec) : '一轮'}，耳语介入 ${after.whisper_count ?? 0} 次、自我恢复 ${after.self_recoveries ?? 0} 次，继续用关键词复述会比死背原文更稳。`
  }
  drawWrapped(ctx, comment, 96, 1412, W - 192, 40, 3)

  drawFooter(ctx, W, H, origin || 'X EarWhisper · 汇报急救室', 'X EarWhisper 汇报急救室 · 压稿-实战-复盘数据闭环')
  return canvas.toDataURL('image/png')
}

// P1-1 脱稿蜕变报告海报（纯 Canvas 双折线图 + 里程碑，零第三方依赖）
export function renderGrowthPosterDataUrl({ growth = {}, qaSummary = {}, username = '', origin = '' }) {
  const W = 1200
  const H = 2160
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = COLORS.bg
  ctx.fillRect(0, 0, W, H)

  const pts = Array.isArray(growth.points) ? growth.points : []
  drawHeader(ctx, W, `${username || '我'} · 个人脱稿训练档案`, '我的脱稿蜕变报告', `累计 ${growth.count || pts.length} 场实战`, 'green')

  // 顶部里程碑 KPI 四宫格
  const cards = [
    { label: '首 3 场均分', val: growth.first_score != null ? String(growth.first_score) : '—', sub: '起步基线' },
    { label: '最近 3 场均分', val: growth.last_score != null ? String(growth.last_score) : '—', sub: growth.score_delta != null ? `净变化 ${growth.score_delta >= 0 ? '+' : ''}${growth.score_delta} 分` : '持续记录中' },
    { label: '耳语依赖变化', val: growth.whisper_drop_pct != null ? `${growth.whisper_drop_pct > 0 ? '↓ ' : growth.whisper_drop_pct < 0 ? '↑ ' : ''}${Math.abs(growth.whisper_drop_pct)}%` : '—', sub: '↓ 耳语减少 · 越降越能脱稿' },
    { label: '累计自我恢复', val: `${growth.total_self_recoveries || 0}`, sub: `累计练习 ${(Number(growth.total_duration_s || 0) / 60).toFixed(1)} 分钟` },
  ]
  cards.forEach((c, i) => {
    const x = 64 + i * 272
    roundRect(ctx, x, 222, 254, 172, 22, COLORS.card, COLORS.line)
    ctx.fillStyle = COLORS.sub
    ctx.font = font(20, 600)
    ctx.fillText(c.label, x + 22, 266)
    ctx.fillStyle = i === 2 ? ((growth.whisper_drop_pct ?? 0) >= 0 ? COLORS.green : COLORS.brand) : (i === 1 ? COLORS.brand : COLORS.ink)
    ctx.font = font(48, 800)
    ctx.fillText(c.val, x + 22, 330)
    ctx.fillStyle = COLORS.sub
    ctx.font = font(17, 400)
    ctx.fillText(c.sub, x + 22, 366)
  })

  // 绘制通用折线图（Y 轴自适应或指定 max）
  function drawLineChart({ y0, y1, title, subTitle, values, labels, color, yMax }) {
    roundRect(ctx, 64, y0, W - 128, y1 - y0, 26, COLORS.card, COLORS.line)
    ctx.fillStyle = COLORS.ink
    ctx.font = font(26, 700)
    ctx.fillText(title, 96, y0 + 48)
    ctx.fillStyle = COLORS.sub
    ctx.font = font(18, 400)
    ctx.fillText(subTitle, 96, y0 + 80)
    const padL = 112
    const padR = W - 110
    const padT = y0 + 120
    const padB = y1 - 68
    const ih = padB - padT
    const iw = padR - padL
    const topVal = Math.max(1, yMax)
    const n = values.length
    const xAt = (i) => padL + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw)
    const yAt = (v) => padT + (1 - Math.max(0, Math.min(topVal, Number(v) || 0)) / topVal) * ih
    for (let g = 0; g <= 4; g += 1) {
      const gv = (topVal / 4) * g
      const yy = yAt(gv)
      ctx.strokeStyle = g === 0 ? COLORS.line : '#efe8dc'
      ctx.lineWidth = g === 0 ? 2 : 1.5
      ctx.beginPath()
      ctx.moveTo(padL, yy)
      ctx.lineTo(padR, yy)
      ctx.stroke()
      ctx.fillStyle = COLORS.sub
      ctx.font = font(17, 400)
      ctx.textAlign = 'right'
      ctx.fillText(String(Math.round(gv)), padL - 14, yy + 6)
      ctx.textAlign = 'left'
    }
    if (n === 0) {
      ctx.fillStyle = COLORS.sub
      ctx.font = font(22, 500)
      ctx.fillText('还没有带数据的提词实战记录，去演讲台开讲第一场就会出现在这里。', padL + 40, padT + ih / 2)
      return
    }
    // 折线
    ctx.strokeStyle = color
    ctx.lineWidth = 4
    ctx.lineJoin = 'round'
    ctx.lineCap = 'round'
    ctx.beginPath()
    values.forEach((v, i) => {
      const xx = xAt(i)
      const yy = yAt(v)
      if (i === 0) { ctx.moveTo(xx, yy) } else { ctx.lineTo(xx, yy) }
    })
    ctx.stroke()
    values.forEach((v, i) => {
      ctx.beginPath()
      ctx.arc(xAt(i), yAt(v), 6.5, 0, Math.PI * 2)
      ctx.fillStyle = color
      ctx.fill()
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 2.5
      ctx.stroke()
      if (i === 0 || i === n - 1 || i % Math.max(1, Math.ceil(n / 6)) === 0) {
        ctx.fillStyle = COLORS.sub
        ctx.font = font(16, 400)
        ctx.textAlign = 'center'
        ctx.fillText(labels[i] || '', xAt(i), padB + 30)
        ctx.fillStyle = COLORS.ink
        ctx.font = font(16, 700)
        ctx.fillText(String(Math.round(Number(v) || 0)), xAt(i), yAt(v) - 14)
        ctx.textAlign = 'left'
      }
    })
  }

  const scoredPts = pts.filter((p) => p.score != null)
  const scoreVals = scoredPts.map((p) => Number(p.score))
  const scoreLabels = scoredPts.map((p) => p.date || '')
  drawLineChart({
    y0: 430, y1: 940,
    title: '综合得分趋势（0–100 分）',
    subTitle: `最近 ${scoreVals.length} 次计分提词实战（演讲 / 自测 / 背诵 / 答辩）`,
    values: scoreVals, labels: scoreLabels, color: COLORS.green, yMax: 100,
  })

  const whisperVals = pts.map((p) => Number(p.whisper_count || 0))
  const whisperLabels = pts.map((p) => p.date || '')
  const maxWhisper = Math.max(5, ...whisperVals)
  drawLineChart({
    y0: 970, y1: 1480,
    title: '每场耳语提示次数（越少越能脱稿）',
    subTitle: `最近 ${pts.length} 次提词台场次 · 目标：曲线逐步走低，把话留给大脑自己说`,
    values: whisperVals, labels: whisperLabels, color: COLORS.brand, yMax: Math.ceil(maxWhisper * 1.2),
  })

  // 错题补考成果 + 成长标签
  roundRect(ctx, 64, 1512, W - 128, 460, 26, COLORS.card, COLORS.line)
  ctx.fillStyle = COLORS.ink
  ctx.font = font(26, 700)
  ctx.fillText('错题与薄弱点清除战绩', 96, 1570)
  const qaItems = [
    { k: '已稳过错题', v: qaSummary.passed || 0, c: COLORS.green, bg: COLORS.greenSoft },
    { k: '待补考错题', v: qaSummary.pending || 0, c: COLORS.amber, bg: COLORS.amberSoft },
    { k: '累计入库错题', v: qaSummary.total || 0, c: COLORS.brand, bg: COLORS.brandSoft },
  ]
  qaItems.forEach((it, i) => {
    const x = 96 + i * 342
    roundRect(ctx, x, 1608, 316, 112, 20, it.bg)
    ctx.fillStyle = it.c
    ctx.font = font(40, 800)
    ctx.fillText(String(it.v), x + 24, 1678)
    ctx.font = font(21, 600)
    ctx.fillText(it.k, x + 110, 1674)
  })

  const tags = []
  if (growth.score_delta != null && growth.score_delta > 2) tags.push(`得分稳步上扬 +${growth.score_delta}`)
  if (growth.whisper_drop_pct != null && growth.whisper_drop_pct > 5) tags.push(`耳语依赖下降 ${growth.whisper_drop_pct}%`)
  if ((growth.total_self_recoveries || 0) > 0) tags.push(`自我恢复 ${growth.total_self_recoveries} 次`)
  if ((qaSummary.passed || 0) > 0) tags.push(`补考销号 ${qaSummary.passed} 道`)
  if (!tags.length) tags.push('已开启个人脱稿训练档案', '数据全部保存在本机', '继续积累第 2 场对比')
  ctx.fillStyle = COLORS.sub
  ctx.font = font(20, 600)
  ctx.fillText('我的训练标签', 96, 1774)
  tags.slice(0, 4).forEach((t, i) => {
    const x = 96 + (i % 2) * 500
    const y = 1802 + Math.floor(i / 2) * 70
    roundRect(ctx, x, y, 470, 52, 26, i % 2 === 0 ? COLORS.brandSoft : COLORS.greenSoft)
    ctx.fillStyle = i % 2 === 0 ? COLORS.brand : COLORS.green
    ctx.font = font(21, 700)
    ctx.fillText(String(t).slice(0, 18), x + 24, y + 35)
  })

  drawFooter(ctx, W, H, origin || 'X EarWhisper · 个人脱稿训练档案', `统计周期：最近 ${growth.count || pts.length} 场提词台实战 · X EarWhisper 离线耳返教练`)
  return canvas.toDataURL('image/png')
}
