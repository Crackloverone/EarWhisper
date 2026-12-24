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
