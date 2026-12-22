"""Render both chart languages from the same data, without changing global locale."""

from functools import lru_cache
import os
import re
from pathlib import Path

REPORT_FORMAT = """
可见控球只代表观测到的控制时间。未判定帧不能分配给任一队，禁止将已知部分归一化为整场控球率。
最终输出格式（优先于前面的单语要求）：先输出完整中文 Markdown 报告，随后独立一行
<!-- FOOTNOVA_EN -->
再输出同一报告的完整英文译文，含英文标题，不含汉字。两版数字、队伍、时间戳和不确定性必须一致。
"""


def split_reports(markdown):
    zh, sep, en = markdown.partition("<!-- FOOTNOVA_EN -->")
    if (
        not sep
        or not re.search(r"[一-鿿]", zh)
        or not re.search("[A-Za-z]", en)
        or re.search(r"[一-鿿]", en)
    ):
        raise ValueError("Incomplete bilingual report")
    return {"zh": zh.strip(), "en": en.strip()}


def chinese_font():
    for name in (
        os.getenv("FOOTNOVA_CJK_FONT"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        if name and Path(name).is_file():
            return name
    return None


_LABELS = {
    "P(Home Control)": "主队控制概率",
    "Line Break Penetration": "突破防线",
    "Trajectory": "移动轨迹",
    "Attacking Direction": "进攻方向",
    "Team 1": "一队",
    "Team 2": "二队",
    "Team assignment coverage": "球队球权可判定时间占比",
    "Share of assigned time": "仅比较可判定时段",
    "Insufficient coverage for a team split": "覆盖不足，不展示两队控球比例",
    "Visible control": "可见控球",
    "Ball Possession": "控球率",
    "Possession time": "控球时间",
    "Possession by Time": "控球时长对比",
    "Player Heatmap (Metric Spatial Fidelity)": "球员位置热力图",
    "Pitch Length": "球场长度",
    "Pitch Width": "球场宽度",
    "Insufficient Tracking Data for Heatmap": "追踪数据不足，无法生成热力图",
    "Tracked Player": "追踪球员",
    "Speed & Distance Profile": "速度与距离变化",
    "Speed & Distance": "速度与距离",
    "Speed": "速度",
    "Cumulative Distance": "累计距离",
    "Cumulative distance": "累计距离",
    "Distance": "距离",
    "Time": "时间",
    "Sprint zone": "冲刺区",
    "Sprint": "冲刺",
    "Walking": "步行",
    "Jogging": "慢跑",
    "HSR": "高速跑",
    "Total": "总计",
    "Avg": "平均",
    "Max": "最大",
    "High-Intensity Sprint Burst Analysis": "高强度冲刺分析",
    "Burst(s)": "次冲刺",
    "Sprint Analysis": "冲刺分析",
    "Sprint Bursts": "冲刺次数",
    "Max Speed": "最高速度",
    "Player Trajectory": "球员轨迹",
    "Opponent Defense Line": "对方防线",
    "ATTACK DIRECTION": "进攻方向",
    "Defensive Line Penetration Analysis": "防线突破分析",
    "Break(s)": "次突破",
    "Attack": "进攻",
    "Defensive Line Penetration": "防线突破",
    "penetration(s)": "次突破",
    "Penetration": "突破",
    "Avg defense line": "平均防线",
    "RIGHT": "向右",
    "LEFT": "向左",
    "Right": "向右",
    "Left": "向左",
    "20-Zone Juego de Posición (JDP) Spatial Profile": "球场二十区位置分布",
    "Presence Percentage": "区域占比",
    "Def 3rd": "后场",
    "Mid 3rd": "中场",
    "Att 3rd": "前场",
    "Zone 14": "第14区",
    "Half-spaces": "肋部",
    "Pitch Control & Territory": "球场区域控制",
    "Home": "主队",
    "Away": "客队",
    "Contested": "争夺中",
    "Passing Network": "传球网络",
    "Total Passes": "总传球",
    "Completed": "成功",
    "Acc": "成功率",
    "Tactical Shot Map & xG Analysis": "射门分布与预期进球",
    "Shots": "射门",
    "Goals": "进球",
    "Goal": "进球",
    "Saved by GK": "门将扑救",
    "Blocked": "被封堵",
    "Off Target": "射偏",
    "Defensive Pressing Duels & Opposition 60% Territory": "防守逼抢与对方半场延伸区域（60%）",
    "Lower=Higher Press": "越低逼抢越强",
    "Passes Per Defensive Action": "每次防守动作对应的传球次数",
    "PPDA Pressing Intensity Comparison": "逼抢强度对比（PPDA）",
    "Tactical Pressing & PPDA Analysis": "战术逼抢与 PPDA 分析",
    "Total Pressures": "逼抢次数",
    "Pressures": "逼抢",
    "Aggressive Gegenpressing": "积极反抢",
    "Active Mid-High Block": "中高位压迫",
    "Moderate Containment Block": "中位防守",
    "Deep Passive Low Block": "低位防守",
    "Counter!": "反击！",
    "Turnover Won": "夺回球权",
    "Defensive Turnover & Transition Map": "球权转换分布",
    "Total Turnovers": "转换总数",
    "No pass release frames available for VAR evaluation": "缺少传球出脚画面，无法判断越位",
    "Offside Line": "越位线",
    "Ball (Kick-point)": "出球点",
    "2nd-Last Def": "倒数第二名防守球员",
    "2nd Last": "倒数第二人",
    "Receiver": "接球人",
    "VAR OFFSIDE ANALYSIS": "VAR 越位分析",
    "OFFSIDE": "越位",
    "ONSIDE": "未越位",
    "Decision": "判定",
    "Def": "防守球员",
    "GK": "门将",
    "TACTICAL CONVEX HULL & TEAM COMPACTNESS": "球队覆盖范围与紧凑度",
    "Frame": "帧",
    "Convex Hull Area": "凸包面积",
    "Centroid Distance": "重心距离",
    "Centroid Gap": "重心间距",
    "Match Time (seconds)": "比赛时间（秒）",
    "Hull": "凸包",
    "Area": "面积",
    "TEMPORAL COMPACTNESS DYNAMICS (Compression vs Expansion)": "紧凑度变化（收缩与展开）",
}
_PATTERN = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(map(re.escape, sorted(_LABELS, key=len, reverse=True)))
    + r")(?![A-Za-z])"
)


def translate_label(text):
    return _PATTERN.sub(lambda match: _LABELS[match.group()], text)


def save_chart(fig, output_path, **kwargs):
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter, FixedLocator

    path = Path(output_path)
    sibling = path.with_suffix(".zh" + path.suffix)
    sibling.unlink(missing_ok=True)
    fig.savefig(path, **kwargs)
    font = chinese_font()
    if not font:
        return  # Keep English usable in minimal developer environments.
    # Matplotlib regenerates categorical tick text on each draw.
    ticks, texts = [], []
    try:
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                labels = [tick.get_text() for tick in axis.get_ticklabels()]
                translated = list(map(translate_label, labels))
                if translated != labels:
                    ticks.append(
                        (axis, axis.get_major_locator(), axis.get_major_formatter())
                    )
                    axis.set_major_locator(FixedLocator(axis.get_majorticklocs()))
                    axis.set_major_formatter(FixedFormatter(translated))
        for artist in fig.findobj(Text):
            original = artist.get_text()
            translated = translate_label(original)
            if original != translated or re.search("[一-鿿]", original):
                props = artist.get_fontproperties().copy()
                texts.append((artist, original, props))
                localized = props.copy()
                localized.set_file(font)
                artist.set_fontproperties(localized)
                artist.set_text(translated)
        fig.savefig(sibling, **kwargs)
    finally:
        for axis, locator, formatter in ticks:
            axis.set_major_locator(locator)
            axis.set_major_formatter(formatter)
        for artist, text, props in texts:
            artist.set_text(text)
            artist.set_fontproperties(props)


@lru_cache(maxsize=128)
def control_badge(language, coverage, first):
    """Cache the small overlay only. Most adjacent frames have the same rounded values."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    panel = Image.new("RGB", (334, 52), "#101828")
    draw = ImageDraw.Draw(panel)
    font_path = chinese_font()
    if font_path:
        font = ImageFont.truetype(font_path, 16)
    else:
        font = ImageFont.load_default()
    if language == "zh" and font_path:
        title = f"球队球权可判定时间占比  {coverage:.1f}%"
        line = "覆盖不足，暂不显示控球比例" if first is None else f"可判定时段   一队 {first}%    二队 {100-first}%"
    else:
        title = f"Team assignment coverage  {coverage:.1f}%"
        line = "Insufficient coverage for a team split" if first is None else f"Assigned time   Team 1 {first}%   Team 2 {100-first}%"
    draw.text((10, 2), title, fill="#a3b5ce", font=font)
    draw.text((10, 25), line, fill="white", font=font)
    return np.asarray(panel)[:, :, ::-1]
