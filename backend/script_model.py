"""稿本数据模型与解析：把任意文稿拆成适合耳返播报的短句（cues）。"""
from __future__ import annotations

import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field, asdict
from typing import Iterable

from .lang import detect_script_language, expand_english_segments, expand_english_spoken, is_english_dominant
from .project_qa import project_qa_script_text


SENTENCE_END = "。！？!?…"
SOFT_BREAK = "，,；;：:"
MAX_CUE_NORM = 36
MAX_CUE_NORM_EN = 96
_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no", "fig", "eq",
           "e.g", "i.e", "eg", "ie", "al", "approx", "vol", "pp"}
SAMPLE_SCRIPTS = [
    {
        "id": "sample-defense",
        "title": "毕业答辩 · 开场陈述",
        "scene": "答辩",
        "accent": "orange",
        "text": (
            "各位老师好，我是今天的答辩人。今天我答辩的题目是《基于深度学习的智能耳返提词系统》。\n\n"
            "首先，我想请大家想象一个场景：汇报讲到一半，突然大脑一片空白，台下安静得能听见自己的心跳。\n\n"
            "现有的屏幕提词器需要一直盯着屏幕，眼神会飘；而通用语音助手，又不知道你已经讲到了第几行。\n\n"
            "所以我做了这套只用耳朵听的提词系统。它会实时判断你讲到了哪里，平时保持安静，只有你停顿超过两秒，才会在耳机里轻轻提醒下一句。\n\n"
            "下面我将从研究背景、系统设计和实验结果三个方面进行汇报。"
        ),
    },
    {
        "id": "sample-wedding",
        "title": "婚礼致辞 · 致最好的朋友",
        "scene": "致辞",
        "accent": "rose",
        "text": (
            "各位来宾，大家好。今天站在这里，我比新郎还要紧张。\n\n"
            "我和新郎认识十二年，从同桌到室友，再到彼此婚礼上的伴郎。我见过他熬夜赶方案的样子，也见过他提起新娘时，眼睛里的光。\n\n"
            "婚姻不是一场盛大的仪式，而是很多个普通日子的相加。是下班后的一碗热汤，是争吵之后，仍然愿意先伸出的那双手。\n\n"
            "今天，我想把最朴素的一句祝福送给他们：愿你们永远有话可说，有事可做，有人可爱。谢谢大家。"
        ),
    },
    {
        "id": "sample-bilingual",
        "title": "答辩 · 中英双语开场",
        "scene": "答辩",
        "accent": "ink",
        "text": (
            "各位老师好，我是今天的答辩人。Good morning professors, and thank you for being here today.\n\n"
            "我的课题是实时耳返提词系统。Our project focuses on real-time speech alignment and whispered prompts in headset audio.\n\n"
            "系统会持续听取演讲进度，只在卡顿时提示下一句。It listens to the speaker, aligns the transcript with the script, and only speaks when the speaker pauses for more than two seconds.\n\n"
            "下面我将从研究背景、系统设计和实验结果三个方面进行汇报。Now let me walk you through the background, system design, and evaluation results."
        ),
    },
    {
        "id": "sample-interview",
        "title": "面试 · 一分钟自我介绍",
        "scene": "面试",
        "accent": "sage",
        "text": (
            "面试官您好，我是今天的第三位候选人。我本科就读于计算机科学与技术专业，主要方向是语音识别与前端交互。\n\n"
            "在校期间，我主导过两个完整项目。一个是课堂听讲助手，另一个就是今天想和您重点聊的耳语提词系统。我负责从语音采集、实时识别到界面呈现的完整链路。\n\n"
            "我是一个习惯把问题拆开、再一步步落地的人。遇到延时高、误触发多的问题，我会先做数据记录，再定位真正的原因。\n\n"
            "我希望能加入贵公司的产品团队，把技术做成用户真的愿意每天打开的产品。谢谢。"
        ),
    },
    {
        "id": "sample-report",
        "title": "项目汇报 · 结项陈述",
        "scene": "汇报",
        "accent": "ink",
        "text": (
            "各位领导、各位同事，下午好。下面由我汇报「耳语提词」项目的结项情况。\n\n"
            "这个项目要解决的痛点很具体：用户在演讲或汇报时突然忘词，而现有的提词工具都必须占用视觉注意力。\n\n"
            "我们的方案可以概括成三个关键词：实时听、模糊对齐、卡顿才提。系统通过麦克风持续收音，把识别出的文字与稿件做模糊匹配；只有当用户停顿超过阈值，才会触发一句简短提示。\n\n"
            "目前，系统已经完成端到端演示，语音识别、对齐、提示音合成都可以在本地离线运行。下一步，我们会继续优化不同口音下的识别准确率，以及多人环境里的抗噪能力。\n\n"
            "我的汇报到这里，谢谢大家。"
        ),
    },
    {
        "id": "sample-recitation",
        "title": "背诵 · 《岳阳楼记》节选",
        "scene": "背诵",
        "accent": "sage",
        "text": (
            "庆历四年春，滕子京谪守巴陵郡。越明年，政通人和，百废具兴。\n\n"
            "乃重修岳阳楼，增其旧制，刻唐贤今人诗赋于其上。属予作文以记之。\n\n"
            "予观夫巴陵胜状，在洞庭一湖。衔远山，吞长江，浩浩汤汤，横无际涯；朝晖夕阴，气象万千。\n\n"
            "此则岳阳楼之大观也，前人之述备矣。"
        ),
    },
    {
        "id": "sample-project-qa",
        "title": "答辩 · 项目问答库",
        "scene": "答辩",
        "accent": "ink",
        "text": project_qa_script_text(),
    },
]

_STAGE_DIRECTION_RE = re.compile(
    r"[（(\[【]\s*(?:停顿|掌声|笑声|音乐|动作|提示|举手|翻页|切屏|"
    r"pause|applause|laughter|music|gesture|silence|cue|slide|click|sigh)[^）)\]】]*[）)\]】]",
    re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"^\s*(?:[-*+•·]|\d{1,2}[.、)])\s+")


def normalize_text(text: str) -> str:
    """用于对齐的规范化：NFKC、转小写，仅保留文字与数字。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
    return "".join(out)


def clean_raw_text(raw: str) -> str:
    """去掉 Markdown 装饰、列表序号与舞台提示，保留正文。"""
    if not raw:
        return ""
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines: list[str] = []
    for line in raw.split("\n"):
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if _MD_HEADING_RE.match(s):
            # 标题行不是讲稿正文
            continue
        s = _MD_BULLET_RE.sub("", s)
        s = s.replace("**", "").replace("__", "").replace("`", "")
        s = s.lstrip("> ").strip()
        s = _STAGE_DIRECTION_RE.sub("", s)
        if s:
            lines.append(s)
    # 压缩连续空行
    cleaned: list[str] = []
    for line in lines:
        if line == "" and (not cleaned or cleaned[-1] == ""):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _is_sentence_end(text: str, i: int) -> bool:
    ch = text[i]
    if ch in SENTENCE_END:
        return True
    if ch != ".":
        return False
    # 英文句号：排除小数、省略号和常见缩写（Mr. / Dr. / e.g. 等）
    n = len(text)
    prev = text[i - 1] if i > 0 else ""
    nxt = text[i + 1] if i + 1 < n else ""
    if prev.isdigit() and nxt.isdigit():
        return False
    if prev == "." or nxt == ".":
        return False
    if nxt and not (nxt.isspace() or nxt in "\"'”’)]}"):
        return False
    j = i - 1
    while j >= 0 and (text[j].isalpha() or text[j] == "."):
        j -= 1
    word = text[j + 1:i].lower().strip(".")
    if word in _ABBREV:
        return False
    return True


def _split_sentences(paragraph: str) -> list[str]:
    """按句末标点切句，支持中英文；标点跟随前句。"""
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(paragraph)
    while i < n:
        ch = paragraph[i]
        buf.append(ch)
        if _is_sentence_end(paragraph, i):
            # 连续标点（如 ？！、……、...）并入当前句
            while i + 1 < n and (paragraph[i + 1] in SENTENCE_END + ".”’」』）)" or paragraph[i + 1] == "."):
                i += 1
                buf.append(paragraph[i])
            parts.append("".join(buf).strip())
            buf = []
        i += 1
    if buf:
        tail = "".join(buf).strip()
        if tail:
            parts.append(tail)
    return [p for p in parts if normalize_text(p)]


def _split_long_sentence(sentence: str, max_norm: int | None = None) -> list[str]:
    """把过长的句子在逗号等软停顿处拆成 1–2 个适合耳语的短句；英文使用更宽的上限。"""
    if max_norm is None:
        max_norm = MAX_CUE_NORM_EN if is_english_dominant(sentence) else MAX_CUE_NORM
    if len(normalize_text(sentence)) <= max_norm:
        return [sentence]
    # 先切成小分句（分隔符跟随前一个分句）
    clauses: list[str] = []
    buf: list[str] = []
    for ch in sentence:
        buf.append(ch)
        if ch in SOFT_BREAK:
            clauses.append("".join(buf).strip())
            buf = []
    if buf:
        tail = "".join(buf).strip()
        if tail:
            clauses.append(tail)

    # 合并相邻分句，使每段尽量接近但不超过 max_norm，且优先保持 2 段
    merged: list[str] = []
    cur = ""
    for c in clauses:
        if not cur:
            cur = c
        elif len(normalize_text(cur)) + len(normalize_text(c)) <= max_norm:
            cur += c
        else:
            merged.append(cur)
            cur = c
    if cur:
        merged.append(cur)

    # 单个分句仍然过长：硬切
    final: list[str] = []
    for piece in merged:
        norm_len = len(normalize_text(piece))
        if norm_len <= max_norm + 6:
            final.append(piece)
            continue
        step_chars = int(len(piece) * (max_norm / max(norm_len, 1)))
        step_chars = max(8, step_chars)
        start = 0
        while start < len(piece):
            end = min(len(piece), start + step_chars)
            if end < len(piece) and not is_english_dominant(piece):
                pass
            elif end < len(piece):
                # 英文尽量在空格处换行，避免把一个单词从中间切断
                sp = piece.rfind(" ", start + max(4, step_chars // 2), end)
                if sp > start:
                    end = sp + 1
            chunk = piece[start:end].strip()
            if chunk and normalize_text(chunk):
                final.append(chunk)
            start = end
    return final


def parse_paragraphs(raw: str) -> list[list[str]]:
    cleaned = clean_raw_text(raw)
    if not cleaned:
        return []
    paragraphs: list[list[str]] = []
    for block in re.split(r"\n\s*\n", cleaned):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        cues: list[str] = []
        for line in lines:
            for sent in _split_sentences(line):
                cues.extend(_split_long_sentence(sent))
        if cues:
            paragraphs.append(cues)
    return paragraphs


@dataclass
class Cue:
    index: int
    paragraph: int
    text: str
    norm: str
    char_start: int
    char_end: int

    @property
    def char_count(self) -> int:
        return self.char_end - self.char_start


@dataclass
class ScriptModel:
    id: str
    title: str
    raw_text: str
    cues: list[Cue]
    norm: str
    created_at: float
    updated_at: float
    scene: str = "自定义"
    source: str = "custom"
    paragraph_count: int = 0

    @property
    def total_chars(self) -> int:
        return len(self.norm)

    @property
    def language(self) -> str:
        """稿本语言：zh（中文）/ en（英文）/ mixed（中英双语）。"""
        return detect_script_language(self.raw_text or self.norm)

    @property
    def estimated_seconds(self) -> int:
        if self.language == "en":
            return max(10, round(self.total_chars / 11.5))
        if self.language == "mixed":
            return max(10, round(self.total_chars / 7.5))
        return max(10, round(self.total_chars / 3.8))

    def cue_index_at(self, pos: int) -> int:
        """返回光标 pos（已消费的规范化字符数）所在的 cue。"""
        if not self.cues:
            return 0
        pos = max(0, int(pos))
        for c in self.cues:
            if pos < c.char_end:
                return c.index
        return self.cues[-1].index

    def cue_progress_at(self, pos: int) -> float:
        if not self.cues:
            return 0.0
        c = self.cues[self.cue_index_at(pos)]
        if pos >= self.total_chars and c.index == len(self.cues) - 1:
            return 1.0
        return min(1.0, max(0.0, (pos - c.char_start) / max(1, c.char_count)))

    def overall_progress_at(self, pos: int) -> float:
        if self.total_chars <= 0:
            return 0.0
        return min(1.0, max(0.0, pos / self.total_chars))

    def spoken_prefix(self, cue_index: int, pos: int) -> str:
        """返回某 cue 中已讲到的原文前缀（按规范化字符数估算）。"""
        c = self.cues[cue_index]
        consumed = max(0, min(c.char_count, pos - c.char_start))
        if consumed <= 0:
            return ""
        if consumed >= c.char_count:
            return c.text
        if self.language in ("en", "mixed"):
            return _raw_prefix_by_norm(c.text, consumed, self.language)
        count = 0
        out: list[str] = []
        for ch in c.text:
            if ch.isalnum():
                if count >= consumed:
                    break
                count += 1
            out.append(ch)
        return "".join(out)

    def remaining_text(self, cue_index: int, pos: int) -> str:
        c = self.cues[cue_index]
        prefix = self.spoken_prefix(cue_index, pos)
        if prefix and c.text.startswith(prefix):
            return c.text[len(prefix):].strip()
        # 近似回退
        consumed = max(0, min(c.char_count, pos - c.char_start))
        return c.text if consumed < c.char_count * 0.25 else ""

    def cue_start(self, cue_index: int) -> int:
        cue_index = max(0, min(len(self.cues) - 1, cue_index))
        return self.cues[cue_index].char_start

    def cue_end(self, cue_index: int) -> int:
        cue_index = max(0, min(len(self.cues) - 1, cue_index))
        return self.cues[cue_index].char_end

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "scene": self.scene,
            "source": self.source,
            "raw_text": self.raw_text,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "total_chars": self.total_chars,
            "estimated_seconds": self.estimated_seconds,
            "language": self.language,
            "paragraph_count": self.paragraph_count,
            "cues": [asdict(c) for c in self.cues],
        }

    def meta_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "scene": self.scene,
            "source": self.source,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "total_chars": self.total_chars,
            "estimated_seconds": self.estimated_seconds,
            "language": self.language,
            "cue_count": len(self.cues),
            "paragraph_count": self.paragraph_count,
        }


def _raw_prefix_by_norm(text: str, consumed: int, script_language: str) -> str:
    """按规范化字符数（可能因 $500→fivehundreddollars 变长）反推原文已讲前缀。"""
    if consumed <= 0 or not text:
        return ""
    best = 0
    for i in range(1, len(text) + 1):
        if len(normalize_for_script(text[:i], script_language)) <= consumed:
            best = i
    return text[:best]


def normalize_for_script(text: str, script_language: str) -> str:
    """按稿本语言规范化：英文稿/双语稿把 $500、20%、C++ 等展开成口播词，与英文 ASR 输出对齐。"""
    if script_language == "en":
        return normalize_text(expand_english_spoken(text))
    if script_language == "mixed":
        return normalize_text(expand_english_segments(text))
    return normalize_text(text)


def build_script(raw_text: str, title: str | None = None, scene: str = "自定义",
                 source: str = "custom", script_id: str | None = None,
                 cue_segments: list[str] | None = None) -> ScriptModel:
    if cue_segments is None:
        paragraphs = parse_paragraphs(raw_text)
    else:
        if len(cue_segments) > 500 or sum(len(part) for part in cue_segments) > 20000:
            raise ValueError("自定义分段数量或长度超出限制")
        cleaned_segments = [clean_raw_text(part).replace("\n", " ").strip() for part in cue_segments]
        cleaned_segments = [part for part in cleaned_segments if normalize_text(part)]
        script_lang = detect_script_language(raw_text)
        expected = normalize_for_script(clean_raw_text(raw_text), script_lang)
        actual = "".join(normalize_for_script(part, script_lang) for part in cleaned_segments)
        if not cleaned_segments or actual != expected:
            raise ValueError("分段内容与正文不一致，请重新调整分段")
        paragraphs = [cleaned_segments]
    script_lang = detect_script_language(raw_text)
    cues: list[Cue] = []
    cursor = 0
    for p_idx, para in enumerate(paragraphs):
        for text in para:
            norm = normalize_for_script(text, script_lang)
            if not norm:
                continue
            cue = Cue(
                index=len(cues),
                paragraph=p_idx,
                text=text,
                norm=norm,
                char_start=cursor,
                char_end=cursor + len(norm),
            )
            cues.append(cue)
            cursor += len(norm)
    norm_all = "".join(c.norm for c in cues)
    now = time.time()
    if not title:
        first = cues[0].text if cues else "未命名稿件"
        title = first[:16] + ("…" if len(first) > 16 else "")
    return ScriptModel(
        id=script_id or uuid.uuid4().hex[:12],
        title=title.strip() or "未命名稿件",
        raw_text=raw_text.strip(),
        cues=cues,
        norm=norm_all,
        created_at=now,
        updated_at=now,
        scene=scene or "自定义",
        source=source,
        paragraph_count=len(paragraphs),
    )


def script_from_dict(data: dict) -> ScriptModel:
    cues = [Cue(**c) for c in data.get("cues", [])]
    model = ScriptModel(
        id=data["id"],
        title=data.get("title", "未命名稿件"),
        raw_text=data.get("raw_text", ""),
        cues=cues,
        norm=data.get("norm", "".join(c.norm for c in cues)),
        created_at=data.get("created_at", time.time()),
        updated_at=data.get("updated_at", time.time()),
        scene=data.get("scene", "自定义"),
        source=data.get("source", "custom"),
        paragraph_count=data.get("paragraph_count", 0),
    )
    # 兼容旧版保存的英文/双语稿：重新按口播词展开规范化文本（中文稿保持原样）
    lang = model.language
    if lang in ("en", "mixed") and cues:
        cursor = 0
        for c in cues:
            norm = normalize_for_script(c.text, lang)
            c.norm = norm
            c.char_start = cursor
            c.char_end = cursor + len(norm)
            cursor += len(norm)
        model.norm = "".join(c.norm for c in cues)
    return model
