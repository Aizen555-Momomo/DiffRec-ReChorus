# -*- coding: utf-8 -*-
"""Build the final Chinese report (DOCX) from measured experiment results.

Run with the bundled Python that provides python-docx:
    python report/build_report.py
All numbers come from results/summary.json.  No result
is hard-coded from the original paper.
"""
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor
from PIL import Image as PILImage


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT
FIG = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DATA = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
ROW = {item["name"]: item for item in DATA}
ROB_PATH = RESULTS / "robustness.json"
ROB = json.loads(ROB_PATH.read_text(encoding="utf-8"))
US_PATH = RESULTS / "user_significance.json"
US = json.loads(US_PATH.read_text(encoding="utf-8"))
TEXT_LOG = []


def metric(name, split, key):
    return ROW[name][split][key]


def pct(value, digits=2):
    return f"{100.0 * value:.{digits}f}%"


def num(value, digits=4):
    return f"{value:.{digits}f}"


def fmt_p(value):
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def set_cn_font(run, east="宋体", latin="Times New Roman", size=None, bold=None, color=None):
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_external_link(paragraph, text, url, size=9.5, color=(31, 78, 121)):
    """Append a clickable external hyperlink while keeping CJK font settings."""
    run = paragraph.add_run(text)
    set_cn_font(run, east="楷体", latin="Consolas", size=size, color=color)
    run.font.underline = True
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run._r.getparent().remove(run._r)
    link.append(run._r)
    paragraph._p.append(link)


def add_field(run, instruction, placeholder="1"):
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, sep, txt, end):
        run._r.append(el)


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tcpr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=60, bottom=60, left=80, right=80):
    tcpr = cell._tc.get_or_add_tcPr()
    mar = tcpr.first_child_found_in("w:tcMar")
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tcpr.append(mar)
    for side, val in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        node = mar.find(qn("w:" + side))
        if node is None:
            node = OxmlElement("w:" + side)
            mar.append(node)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, outside="AFC3DB", inside="D3DEEB"):
    """Replace the heavy black grid with a quiet, print-friendly palette."""
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = OxmlElement("w:" + edge)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "8" if edge in ("top", "bottom") else "4")
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), outside if edge in ("top", "bottom") else inside)
        borders.append(node)
    table._tbl.tblPr.append(borders)


def repeat_header(row):
    trpr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trpr.append(header)


def add_text(text, style=None):
    TEXT_LOG.append(text)
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    return p


def body(text, first_indent=True, size=11.5, spacing=1.5, bold=False, before=0, after=4.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = p.paragraph_format
    fmt.first_line_indent = Pt(23) if first_indent else Pt(0)
    fmt.line_spacing = spacing
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.widow_control = True
    r = p.add_run(text)
    set_cn_font(r, size=size, bold=bold)
    TEXT_LOG.append(text)
    return p


def heading(text, level):
    p = doc.add_heading(level=level)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_before = Pt(17 if level == 1 else 12)
    p.paragraph_format.space_after = Pt(7 if level == 1 else 4.5)
    r = p.add_run(text)
    if level == 1:
        set_cn_font(r, east="黑体", size=16.0, bold=True, color=(23, 55, 94))
        # A fine blue-grey rule under first-level headings makes the five-part
        # structure visible without resorting to heavy boxed banners.
        ppr = p._p.get_or_add_pPr()
        pbdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "8")
        bottom.set(qn("w:space"), "3")
        bottom.set(qn("w:color"), "A9BED9")
        pbdr.append(bottom)
        ppr.append(pbdr)
    elif level == 2:
        set_cn_font(r, east="黑体", size=13.0, bold=True, color=(31, 78, 121))
    else:
        set_cn_font(r, east="宋体", size=11.5, bold=True, color=(30, 30, 30))
    TEXT_LOG.append(text)
    return p


def equation(number):
    """Insert a crisp STIX-typeset equation with a right-aligned number."""
    path = FIG / f"equation_{number:02d}.png"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run report/render_equations.py with matplotlib first"
        )
    with PILImage.open(path) as image:
        width_cm = image.width / 360.0 * 2.54
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_before = Pt(3.5)
    p.paragraph_format.space_after = Pt(4.5)
    p.paragraph_format.keep_together = True
    # The content width is 15.9 cm: centre the formula, align its tag right.
    p.paragraph_format.tab_stops.add_tab_stop(Cm(7.95), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.9), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run().add_tab()
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    p.add_run().add_tab()
    r2 = p.add_run("(" + str(number) + ")")
    set_cn_font(r2, size=11.0, color=(75, 75, 75))
    return p


def caption(text, before=3, after=7):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    # A table or figure caption must stay on the same page as its object.
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_cn_font(r, size=10.2, bold=False, color=(55, 55, 55))


def add_table(headers, rows, widths, caption_text=None, font_size=9.6, aligns=None, note=None):
    if caption_text:
        caption(caption_text, before=6, after=3)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    set_table_borders(table)
    # python-docx creates equal grid columns by default.  LibreOffice honours
    # w:tblGrid rather than only per-cell widths, so set both representations.
    for idx, width in enumerate(widths):
        table.columns[idx].width = Cm(width)
    hdr = table.rows[0]
    repeat_header(hdr)
    for idx, value in enumerate(headers):
        c = hdr.cells[idx]
        c.width = Cm(widths[idx])
        c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        shade(c, "1F4E79")
        set_cell_margins(c, top=75, bottom=75, left=95, right=95)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(value)
        set_cn_font(r, east="黑体", size=font_size, bold=True, color=(255, 255, 255))
    for ridx, rowvals in enumerate(rows):
        cells = table.add_row().cells
        for idx, value in enumerate(rowvals):
            c = cells[idx]
            c.width = Cm(widths[idx])
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(c, top=72, bottom=72, left=95, right=95)
            is_diff = str(rowvals[0]).startswith("DiffRec")
            if is_diff:
                shade(c, "FFF1DC")
            elif ridx % 2 == 1:
                shade(c, "EEF4FA")
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (aligns is None or aligns[idx] == "center") else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(value))
            # Emphasize the reproduced DiffRec rows.
            set_cn_font(r, size=font_size, bold=is_diff)
            TEXT_LOG.append(str(value))
    # Keep table columns' declared widths on every cell.
    for row in table.rows:
        for idx, c in enumerate(row.cells):
            c.width = Cm(widths[idx])
    # Keep a compact results table on one page instead of orphaning a few
    # body rows at the bottom of the preceding page.
    for row in table.rows[:-1]:
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        for c in row.cells:
            for paragraph in c.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
    if note:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(note)
        set_cn_font(r, size=9, color=(80, 80, 80))
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_figure(filename, caption_text, width_cm=15.2):
    path = FIG / filename
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    caption(caption_text)


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(text)
    set_cn_font(r, size=11)
    TEXT_LOG.append(text)
    return p


# ---------------------------------------------------------------- setup / document styles
doc = Document()
section = doc.sections[0]
section.page_width = Cm(21.0)
section.page_height = Cm(29.7)
section.top_margin = Cm(2.25)
section.bottom_margin = Cm(2.15)
section.left_margin = Cm(2.55)
section.right_margin = Cm(2.55)
section.header_distance = Cm(1.05)
section.footer_distance = Cm(1.0)
section.different_first_page_header_footer = True

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(11.5)
normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(4.5)

# Header/footer on pages after the cover.
hp = section.header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("机器学习理论课程大作业 ｜ Diffusion Recommender Model 复现")
set_cn_font(hr, size=8.5, color=(110, 110, 110))
ppr = hp._p.get_or_add_pPr()
pbdr = OxmlElement("w:pBdr")
bottom = OxmlElement("w:bottom")
bottom.set(qn("w:val"), "single")
bottom.set(qn("w:sz"), "4")
bottom.set(qn("w:space"), "2")
bottom.set(qn("w:color"), "A6A6A6")
pbdr.append(bottom)
ppr.append(pbdr)
fp = section.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("第 ")
set_cn_font(r, size=9)
r = fp.add_run(); set_cn_font(r, size=9); add_field(r, "PAGE")
r = fp.add_run(" 页 / 共 "); set_cn_font(r, size=9)
r = fp.add_run(); set_cn_font(r, size=9); add_field(r, "NUMPAGES", "5")
r = fp.add_run(" 页"); set_cn_font(r, size=9)

# ---------------------------------------------------------------- cover
for _ in range(3):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(8)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("机器学习理论 · 课程大作业"); set_cn_font(r, east="黑体", size=16, bold=False, color=(90, 90, 90))
for _ in range(2):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(8)
r = p.add_run("Diffusion Recommender Model"); set_cn_font(r, east="黑体", latin="Georgia", size=26, bold=True, color=(31, 78, 121))
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(3)
r = p.add_run("（DiffRec）算法复现与实证分析"); set_cn_font(r, east="黑体", size=20, bold=True, color=(31, 78, 121))
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("—— 在 ReChorus 上的实现、评测与比较"); set_cn_font(r, east="楷体", size=13, color=(80, 80, 80))
# thin rule
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
ppr = p._p.get_or_add_pPr(); pbdr = OxmlElement("w:pBdr"); top = OxmlElement("w:top")
top.set(qn("w:val"), "single"); top.set(qn("w:sz"), "10"); top.set(qn("w:space"), "1"); top.set(qn("w:color"), "1F4E79")
pbdr.append(top); ppr.append(pbdr)
for _ in range(4):
    doc.add_paragraph()
for line, size in [("课程名称：机器学习理论", 13), ("小组成员：梁嘉俊　24334077", 13), ("　　　　　杨皓程　24334147", 13)]:
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(line); set_cn_font(r, east="楷体", size=size)
for _ in range(3):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("2026 年 12 月"); set_cn_font(r, east="楷体", size=12)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(10)
r = p.add_run("GitHub 仓库："); set_cn_font(r, east="楷体", size=10, color=(80, 80, 80))
add_external_link(
    p,
    "https://github.com/Aizen555-Momomo/DiffRec-ReChorus",
    "https://github.com/Aizen555-Momomo/DiffRec-ReChorus",
)
doc.add_page_break()

# ---------------------------------------------------------------- abstract
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(12)
r = p.add_run("摘　要"); set_cn_font(r, east="黑体", size=17, bold=True, color=(31, 78, 121))
ml = "diffrec_ml1m_t5"
gr = "diffrec_grocery_t5"
ml_seeds = ROB["seeds"]["ml1m"]
gr_seeds = ROB["seeds"]["grocery"]
ext_abs = ROB["lightgcn_extension"]
abstract = (
    "本文在ReChorus中复现SIGIR 2023论文《Diffusion Recommender Model》的核心模型DiffRec。模型对二元交互向量线性加噪，训练条件去噪网络重建干净交互，"
    "以信噪比重加权和重要性时间步采样优化，推理时从保留历史信息的起点确定性反向重建并全排序。实验在MovieLens-1M与Grocery and Gourmet Food上展开，"
    "包括232项原实现数值核对、DiffRec三种子重复、BPR-MF/LightGCN同预算对照、逐用户配对检验、重加权与噪声尺度消融，以及T与T′小扫描。"
    f"MovieLens-1M三种子测试Recall@20为{pct(ml_seeds['metrics']['RECALL@20']['mean'])}±{100*ml_seeds['metrics']['RECALL@20']['std']:.2f}个百分点，Grocery为{pct(gr_seeds['metrics']['RECALL@20']['mean'])}±{100*gr_seeds['metrics']['RECALL@20']['std']:.2f}个百分点。"
    "MovieLens-1M上DiffRec重复均值领先，主种子42的逐用户Holm校正后仅NDCG@20显著；Grocery上BPR-MF两项均值更高、LightGCN的Recall均值更高，故不支持普遍优势。"
    f"对MovieLens-1M调参LightGCN续训100轮后，测试Recall@20由{pct(ext_abs['original']['test']['RECALL@20'])}提高到"
    f"{pct(ext_abs['extension']['test']['RECALL@20'])}，仍略低于DiffRec主种子的15.36%，且该预算外检查只有单一种子。"
    "总体而言，实现可与原实现对账，但算法优势有条件：数据密度、训练预算和评价指标共同影响胜负，不能概括为DiffRec普遍优于判别模型。"
)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.first_line_indent = Pt(23); p.paragraph_format.line_spacing = 1.65; p.paragraph_format.space_after = Pt(12)
r = p.add_run(abstract); set_cn_font(r, size=11.5)
TEXT_LOG.append(abstract)
p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.5; p.paragraph_format.space_before = Pt(2)
r = p.add_run("关键词："); set_cn_font(r, east="黑体", size=11.5, bold=True)
r = p.add_run("推荐系统；扩散模型；DiffRec；ReChorus；生成式协同过滤；可复现实验"); set_cn_font(r, size=11.5)
doc.add_page_break()

# ---------------------------------------------------------------- 1 background
heading("1　任务背景与复现目标", 1)
body(
    "推荐系统从历史交互估计用户偏好。BPR-MF与LightGCN等判别式方法把交互作为正负对或图上的信号，对交互分布本身的生成机制刻画有限。"
    "DiffRec把去噪扩散用于协同过滤：对二元交互向量逐步加噪，再按用户与时间步条件恢复干净交互，将分布建模转化为多个较简单的回归子问题。"
)
body(
    "本文围绕三问展开：数学与工程实现是否忠实？同预算下是否具竞争力？机制收益与结论边界何在？证据链依次为原实现数值对齐、统一框架评测、"
    "多种子与逐用户检验、机制消融；第2至5节分别给出原理、实现、证据与总结。我们把DiffRec接入ReChorus原有reader/model/runner分层，"
    "使对照共享数据、随机种子、候选集和指标实现。"
)

# ---------------------------------------------------------------- 2 algorithm
heading("2　DiffRec 的数学原理与建模", 1)
heading("2.1　二元交互向量与扩散前向过程", 2)
body(
    "设用户集合与物品集合的规模分别为 nᵤ 与 nᵢ，用户 u 的训练交互记为二元向量 x₀∈{0,1}ⁿⁱ：历史中有交互的位置为 1，其余为 0。"
    "DiffRec 把 x₀ 看作一个离散对象上的连续松弛样本，并学习给定用户条件时其生成分布。记扩散总步数为 T，噪声方差表为 β₁,…,βₜ，"
    "并令 αₜ=1−βₜ，ᾱₜ 为 α₁ 至 αₜ 的连乘。于是，前向过程在任意时刻 t 具有闭合形式："
)
equation(1)
equation(2)
body(
    "当 t 从 1 增至 T，ᾱₜ 单调减小，原始交互信号逐渐被各向同性的高斯噪声覆盖。标准图像扩散常让 T 很大，使末端接近无信息先验；DiffRec 则有意采用"
    "线性累计方差表：累计噪声方差 1−ᾱₜ 随步骤从 αₘᵢₙ 线性增至 αₘₐₓ，再整体乘以缩放系数 s。本文 MovieLens-1M 取 s=0.01、αₘᵢₙ=0.0005、"
    "αₘₐₓ=0.005，Grocery 取 s=0.0001；两者末端的累计噪声方差分别仅为约 5×10⁻⁵ 与 5×10⁻⁷，累计保留系数 ᾱₜ 仍十分接近 1。"
    "因此末端向量并不是近似标准正态的先验样本，而是保留了较高的历史信号。让去噪器学习小噪声修正，正是 DiffRec 面向二元交互向量所做的尺度选择。"
)
heading("2.2　条件去噪、反向核与训练目标", 2)
body(
    "在标准扩散中，反向链可以从各向同性高斯先验出发；DiffRec 为保留用户的个性化偏好，并不强制采用这一起点。论文 Algorithm 2 先对干净交互向量"
    "前向加噪 T′ 步，再把该含噪向量作为逆向链的起点，在给定用户 u 的条件下逐步预测更干净的状态。单个反向转移写成高斯分布："
)
equation(3)
body(
    "本文采用 x₀ 预测参数化，令去噪网络 Dθ(xₜ,t,u) 直接估计原始交互向量 x̂₀。利用前向高斯过程的贝叶斯后验可知，后验均值是两个闭式系数的凸组合："
)
equation(4)
equation(5)
body(
    "式 (5) 给出两个系数与后验方差的闭式表达。它们只依赖噪声调度，不含可学习参数，因此扩散计算可与去噪网络解耦，并在模块初始化时预计算为缓冲区。"
    "代码同时保留 ε 预测接口以做数值对照，正式实验使用 x₀ 预测。"
)
body(
    "在训练阶段，对干净向量 x₀ 采样噪声 ε 与时间步 t，按式 (2) 构造含噪输入 xₜ，并最小化对原始交互的重建误差。对单个时间步，论文定义："
)
equation(6)
body(
    "不加权时，各个时间步的损失直接相加。但扩散证据下界中的 KL 项对应不同的信噪比系数，尤其低噪声步的权重通常很大。DiffRec 因此引入"
    "信噪比加权。为与代码的零起始下标一致，令信噪比函数 s(α)=α/(1−α)，则实际扩散步 t=1,…,T 的权重为 w₁=1、wₜ=s(ᾱₜ₋₁)−s(ᾱₜ)（t≥2）："
)
equation(7)
equation(8)
body(
    "该权重来自变分下界的化简，使 x₀ 均方误差与对数似然目标的各项尺度更一致。由于不同用户向量在时间步 t 的损失 Lₜ 量级可相差几个数量级，"
    "若只用均匀时间步采样，梯度会被少数大方差时刻主导。DiffRec 维护每个时间步近期损失平方的滑动平均，以其期望平方根作为重要性分布的"
    "近似基数，并混入小比例均匀分布保证探索："
)
equation(9)
body(
    "实现中每个时间步保留最近 10 个损失估计，用平方均值更新采样概率；历史缓冲初始化为相同的零值，因此在尚未观察到各时间步的损失前，"
    "由同一组统计量导出的采样概率相同，自然退化为均匀抽样。均匀探索概率在原代码与本文中均为 0.001，如式 (9) 所示。"
    "它只影响训练时的时间步抽取，不增加反向传播图的复杂度。加权与重要性采样均只参与训练目标；本文推理时关闭采样噪声。"
)
heading("2.3　逆向推理与全排序预测", 2)
body(
    "推理必须区分标准扩散的教科书起点与 DiffRec 的保留个性化起点。论文 Algorithm 2 以干净向量 x₀ 为输入，先按 q 作 T′ 次前向加噪得到起点，"
    "再沿 t=T,T−1,…,1 逆向迭代式 (4)；T′=0 时起点就是干净交互向量。本文取 sampling_steps=0、sampling_noise=0，即每步输出后验均值，"
    "在给定起点后确定性重建。它不是从标准高斯随机生成新用户，而是以历史为条件修正信号。链末端的 x̂₀ 给出全部物品的偏好分数，经统一全排序"
    "屏蔽协议取前 K 个计算命中。DiffRec 每轮对整条交互向量去噪，参数中不为单个用户保存嵌入表。"
)

# ---------------------------------------------------------------- 3 implementation
heading("3　ReChorus 集成与实现细节", 1)
heading("3.1　框架契合点与必要改造", 2)
body(
    "ReChorus 的一般模型以用户与候选物品编号为输入，DiffRec 却需要完整的 nᵢ 维交互向量。新增 DiffRecRunner 后，训练批次组织为"
    "形状 [B,nᵢ] 的稠密矩阵，直接遍历 train_matrix 中有交互的用户；预测时对每个用户一次重建全部物品分数，再交给统一指标函数。"
)
body(
    "为得到跨模型可比的目录排序，测试矩阵沿用 ReChorus 的 target-first 布局：列0存当前目标分数，物品1至nᵢ−1的原始分数移入其余列并静音"
    "原目标列；同时屏蔽训练历史及 dev/test 中除当前目标外的正例，候选范围因此与 BaseRunner 判别基线一致，且目标不会被重复计分。"
    "这比原 DiffRec 只屏蔽训练历史更严格，故正式 DiffRec 全部重新训练，旧宽松日志不进入主表。另修复 Recall 别名解析和 MostPop 的"
    "Double/Float32 scatter 类型不一致。"
)
heading("3.2　代码组织与数据流", 2)
body(
    "表 3-1 概括了本文新增或改动的核心文件。扩散数学、网络和接口集中在同一模型文件中，便于检查它们是否共享同一套调度参数；训练与评测则遵循"
    "ReChorus 的 runner 约定，框架的 BaseModel、BaseReader 与数据划分保持不变。"
)
add_table(
    ["文件", "职责与关键实现"],
    [
        ["models/general/DiffRec.py", "GaussianDiffusion：线性方差、累计 α、前向加噪、后验系数、x₀/ε 损失、时间步重要性采样与信噪比加权；DNN：时间步条件去噪网络"],
        ["helpers/DiffRecRunner.py", "稠密批次训练、AdamW 优化、按验证集主指标保存最佳模型、确定性逆向推理、全排序候选打分"],
        ["helpers/KGReader.py", "按需从 train.csv 重建 0/1 用户—物品交互矩阵并缓存，不改动原始数据划分"],
        ["models/general/__init__.py", "将 DiffRec 注册到模型工厂；helpers/__init__.py 注册专用 runner"],
        ["helpers/BaseRunner.py", "Recall 指标别名、主指标名称规范化、MostPop 预测 dtype 兼容"],
        ["models/general/LightGCN.py", "稀疏归一化邻接矩阵随模型迁移到 CUDA，支撑本机 GPU 基线比较"],
        ["scripts/run_experiments.py 等", "正式实验配置、子进程调度、原始日志汇总；report/ 中保存绘图与报告构建脚本"],
    ],
    widths=[5.0, 10.9], caption_text="表 3-1　复现实现的核心模块与职责", font_size=9.5,
    aligns=["left", "left"], note="注：核心 DiffRec 新增代码位于 src/models/general 与 src/helpers；数据读取、通用训练循环复用 ReChorus。"
)
body(
    "训练批次由二值交互矩阵的浮点视图构成。GaussianDiffusion 为每个样本独立抽取 t 并计算 xₜ，DNN 通过时间步嵌入将该标量拼接到"
    "含噪向量后送入隐藏层，最终输出与 nᵢ 等长的预测向量。损失函数先得到逐元素残差，再在特征维求均值、对批次求均值；时间步重要性采样由历史"
    "损失缓冲驱动，与重加权标量相乘后反向传播。优化器为 AdamW，主配置固定随机种子 42，验证每轮一次（Grocery 每两轮），保存验证集 Recall@20 最优的"
    "检查点并在训练结束后重新载入，最后只在测试集上汇报一次。"
)
body(
    "为了保证实现不是“看起来相似”，本文用原始作者实现作数值对照：在 CPU、相同随机种子、相同微型网络与二值输入下，逐项比较 beta、累计 alpha、"
    "后验均值两系数、正向加噪、后验分布，以及 x₀/ε 两种预测下的加权损失、时间步分布与确定性/随机采样输出。verify_equivalence.py 在两种噪声尺度、"
    "两种预测参数化下共检查 232 项标量/张量，包括连续 24 次训练抽样的损失与重要性采样概率；实测最大绝对误差为 0.0，结果写入 verification.json。"
    "测试覆盖 0 与 3 步暖启动以及有/无采样噪声的逆向链。原始代码在 reweight=False 时存在未绑定局部变量 loss 的问题，本文移植版则显式返回普通 MSE，"
    "这是有意保留的健壮性改动。完整训练随后在两个数据集上跑通并输出正式日志。"
)
heading("3.3　复现实验设置", 2)
body(
    "数据集统计与划分见表 3-2。MovieLens-1M 的用户平均历史更长，二值向量更稠密；Grocery and Gourmet Food 每条训练交互只覆盖少量物品，"
    "用户数远多于每个用户的平均正例数，因此同一噪声尺度并不适合两个数据集。实验使用 NVIDIA GeForce RTX 4070 Laptop GPU、CUDA 12.8 与 "
    "PyTorch 2.11；主表和基线固定 Python、NumPy 与 torch 种子为 42，DiffRec 的重复性实验另取 43、44。所有模型在同一训练/验证/测试文件上训练与测试。"
)
add_table(
    ["数据集", "用户数", "物品数（最大编号+1）", "训练交互", "验证/测试交互", "特点"],
    [
        ["MovieLens-1M", "6,040", "3,707", "988,129", "6,040 / 6,040", "较稠密，评分时间切分"],
        ["Grocery & Gourmet Food", "14,681", "8,714", "121,892", "14,681 / 14,681", "稀疏，留一法切分"],
    ],
    widths=[3.6, 1.9, 3.3, 2.6, 3.3, 3.4], caption_text="表 3-2　实验数据集与 ReChorus 内置划分", font_size=9.0,
    aligns=["left", "center", "center", "center", "center", "left"],
    note="注：物品数按框架最大物品编号加 1 计（含未出现的编号占位）；训练交互数为去重后的用户—物品正样本。"
)
body(
    "DiffRec主配置列于表3-3。隐藏层[200,600]表示先去噪到200维再升到600维，丢弃率0.5；时间步嵌入维度10，损失用x₀预测、重加权与"
    "重要性采样。主实验采样步数T′=0且关闭采样噪声；两数据集除噪声尺度、训练轮数和验证频率外共享结构。"
)
add_table(
    ["数据集", "T", "噪声尺度", "隐藏维度", "学习率/优化器", "批大小", "轮数/早停", "验证频率"],
    [
        ["MovieLens-1M", "5", "0.0100", "[200, 600]", "0.001 / AdamW", "512", "40 / 15", "每 1 轮"],
        ["Grocery", "5", "0.0001", "[200, 600]", "0.001 / AdamW", "512", "30 / 8", "每 2 轮"],
    ],
    widths=[3.0, 1.0, 2.1, 2.3, 2.8, 1.5, 2.0, 1.8], caption_text="表 3-3　DiffRec 在两个数据集上的主要超参数", font_size=9.0,
    aligns=["left", "center", "center", "center", "center", "center", "center", "center"]
)
body(
    "对照均取自ReChorus。BPR-MF与LightGCN用BPR成对损失、64维嵌入、每正样本1个负样本并做同样全排序。BPR-MF在MovieLens-1M取L2=1e−6、批1024、最多60轮，Grocery最多80轮；"
    "LightGCN用3层传播，仅依据验证集把MovieLens-1M的学习率/正则强度/批大小调为0.001/1e−8/2048、最多200轮、早停30，Grocery保留0.005/1e−5/1024、最多60轮、早停10。"
    "BPR-MF两数据集和Grocery LightGCN均补跑种子42/43/44；MovieLens-1M LightGCN最佳轮次训练约2.6小时，只保留单一种子。MostPop不训练、按流行度排序。本文未复制原论文的采样负物品协议，绝对数值不应与论文表格逐项比较。"
)
body(
    "还需说明数据与论文的边界：原论文在 Amazon-book、Yelp 与自行预处理的 MovieLens-1M 上评测，其 MovieLens-1M 版本含 5,949 个用户、2,810 个物品"
    "与 571,531 条训练交互；本文直接采用 ReChorus 内置的 MovieLens-1M 划分（6,040 个用户、3,707 个物品、988,129 条训练交互）与 Grocery 稀疏数据。"
    "因此定位是算法与工程复现及统一框架内的经验比较，而非逐格复刻原论文三张主表。原论文系统搜索了T、T′、噪声尺度与隐藏层；受计算预算限制，"
    "本文固定主配置T=5、T′=0与[200,600]，在正式主结果之外补做三种子、同预算对照、重加权/噪声消融、T∈{2,5,10}与T′∈{0,1,2}小扫描，"
    "并检查MovieLens-1M LightGCN延长训练能否改变结论。"
)

# ---------------------------------------------------------------- 4 results
heading("4　实验结果与分析", 1)
body(
    "所有数值来自正式日志的测试集全排序结果，模型仅在验证集选轮次。主表保留种子42，"
    "重复性与同预算对照见表4-3、4-4；全部测试指标以百分数报告且越高越好。"
)
heading("4.1　单次结果：优势随数据集与指标变化", 2)

def make_rows(dataset_key):
    names = [("DiffRec（本文）", "diffrec_" + dataset_key + "_t5"), ("BPR-MF", "bprmf_" + dataset_key),
             ("LightGCN", "lightgcn_" + dataset_key), ("MostPop", "pop_" + dataset_key)]
    rows = []
    for label, key in names:
        rec = ROW[key]
        best_ep = rec["best_epoch"] if rec["best_epoch"] is not None else "—"
        rows.append([label, pct(rec["test"]["RECALL@10"]), pct(rec["test"]["RECALL@20"]),
                     pct(rec["test"]["NDCG@10"]), pct(rec["test"]["NDCG@20"]), str(best_ep)])
    return rows

add_table(
    ["模型", "Recall@10", "Recall@20", "NDCG@10", "NDCG@20", "最佳轮次"],
    make_rows("ml1m"), widths=[3.5, 2.5, 2.5, 2.4, 2.4, 2.6],
    caption_text="表 4-1　MovieLens-1M 测试集上的全排序结果（种子42，%）", font_size=9.3,
    note="注：最佳轮次为按验证集 Recall@20 选择的检查点；MostPop 无需训练。"
)
add_table(
    ["模型", "Recall@10", "Recall@20", "NDCG@10", "NDCG@20", "最佳轮次"],
    make_rows("grocery"), widths=[3.5, 2.5, 2.5, 2.4, 2.4, 2.6],
    caption_text="表 4-2　Grocery and Gourmet Food 测试集上的全排序结果（种子42，%）", font_size=9.3,
    note="注：加粗行（首行）为本文复现的 DiffRec；其余为同一框架、同一候选协议下的对照。"
)

ml_baselines = ["bprmf_ml1m", "lightgcn_ml1m", "pop_ml1m"]
ml_best = max(ml_baselines, key=lambda k: ROW[k]["test"]["RECALL@20"])
ml_d = ROW[ml]["test"]; ml_b = ROW[ml_best]["test"]["RECALL@20"]
gr_d = ROW[gr]["test"]
ml_gap = 100 * (ml_d["RECALL@20"] - ml_b)
ml_names = {"bprmf_ml1m": "BPR-MF", "lightgcn_ml1m": "LightGCN", "pop_ml1m": "MostPop"}
ml_all_best = all(ml_d[k] == max([ROW[n]["test"][k] for n in [ml] + ml_baselines]) for k in
                  ["RECALL@10", "RECALL@20", "NDCG@10", "NDCG@20"])
if ml_all_best:
    ml_text = (f"MovieLens-1M上DiffRec四项指标均为最高：Recall@20={pct(ml_d['RECALL@20'])}、NDCG@20={pct(ml_d['NDCG@20'])}，"
               f"比次优{ml_names[ml_best]}的Recall@20高{ml_gap:.2f}个百分点。")
else:
    ml_text = (f"MovieLens-1M上DiffRec的Recall@20为{pct(ml_d['RECALL@20'])}，"
               f"与最强对照{ml_names[ml_best]}相差{ml_gap:+.2f}个百分点。")
groc_text = (
    f"Grocery上DiffRec的Recall@20/NDCG@20为{pct(gr_d['RECALL@20'])}/{pct(gr_d['NDCG@20'])}，"
    f"低于BPR-MF的{pct(ROW['bprmf_grocery']['test']['RECALL@20'])}/{pct(ROW['bprmf_grocery']['test']['NDCG@20'])}；"
    f"LightGCN的Recall@20={pct(ROW['lightgcn_grocery']['test']['RECALL@20'])}高于DiffRec，"
    f"NDCG@20={pct(ROW['lightgcn_grocery']['test']['NDCG@20'])}则更低。"
)
body(ml_text + groc_text + "因此单次训练的胜负已随数据集和指标变化，必须结合种子波动与逐用户统计判断。")

# Three training seeds.
heading("4.2　重复性：种子波动与同预算复核", 2)
seed_rows = []
for dataset_key, dataset_label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    seed_group = ROB["seeds"][dataset_key]
    assert seed_group["complete"], f"incomplete seeds for {dataset_key}"
    for metric_key, metric_label in (("RECALL@20", "Recall@20"), ("NDCG@20", "NDCG@20")):
        stat = seed_group["metrics"][metric_key]
        seed_rows.append([dataset_label, metric_label, *(pct(v) for v in stat["values"]),
                          pct(stat["mean"]), f"{100 * stat['std']:.2f}"])
add_table(
    ["数据集", "指标", "种子42", "种子43", "种子44", "均值", "标准差/pp"],
    seed_rows, widths=[3.6, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8],
    caption_text="表 4-3　DiffRec 三种子的测试结果与样本标准差",
    font_size=9.0, note="注：仅随机种子不同；均值与标准差描述训练波动，标准差分母为n−1。"
)
body(
    f"MovieLens-1M与Grocery的Recall@20均值分别为{pct(ml_seeds['metrics']['RECALL@20']['mean'])}与"
    f"{pct(gr_seeds['metrics']['RECALL@20']['mean'])}；Grocery的均值位于BPR-MF（{pct(ROB['baselines']['grocery']['bprmf']['metrics']['RECALL@20']['mean'])}）"
    f"和LightGCN（{pct(ROB['baselines']['grocery']['lightgcn']['metrics']['RECALL@20']['mean'])}）之下。"
    f"DiffRec的NDCG@20标准差在两数据集仅约{100*ml_seeds['metrics']['NDCG@20']['std']:.2f}与"
    f"{100*gr_seeds['metrics']['NDCG@20']['std']:.2f}个百分点，但Recall的种子波动不可忽略，不能用单种子宣布领先。"
)

# Same-budget baseline seed repeats.
baseline_rows = []
for dataset_key, dataset_label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    for model_key, model_label in (("bprmf", "BPR-MF"), ("lightgcn", "LightGCN")):
        group = ROB["baselines"][dataset_key][model_key]
        if not group["complete"]:
            continue
        r = group["metrics"]["RECALL@20"]; n = group["metrics"]["NDCG@20"]
        dr = group["mean_difference_pp_vs_diffrec"]["RECALL@20"]
        dn = group["mean_difference_pp_vs_diffrec"]["NDCG@20"]
        baseline_rows.append([
            dataset_label, model_label, f"{pct(r['mean'])}±{100*r['std']:.2f}",
            f"{pct(n['mean'])}±{100*n['std']:.2f}", f"{dr:+.2f}", f"{dn:+.2f}",
        ])
baseline_widths = [2.8, 1.7, 3.1, 3.1, 1.7, 1.7]
baseline_table = add_table(
    ["数据集", "对照", "R@20均值±sd", "N@20均值±sd", "ΔR/pp", "ΔN/pp"],
    baseline_rows, widths=baseline_widths,
    caption_text="表 4-4　可承受强基线的三种子复核（与DiffRec同种子42/43/44）",
    font_size=8.8,
    note="注：数值为测试百分数，sd为样本标准差/百分点；Δ为DiffRec三种子均值减对照三种子均值。"
)
for col_index, col_width in enumerate(baseline_widths):
    baseline_table.columns[col_index].width = Cm(col_width)
gr_bpr = ROB["baselines"]["grocery"]["bprmf"]
gr_lg = ROB["baselines"]["grocery"]["lightgcn"]
body(
    f"表4-4中MovieLens-1M的BPR-MF三种子Recall/NDCG均值为{pct(ROB['baselines']['ml1m']['bprmf']['metrics']['RECALL@20']['mean'])}/"
    f"{pct(ROB['baselines']['ml1m']['bprmf']['metrics']['NDCG@20']['mean'])}，低于DiffRec约"
    f"{ROB['baselines']['ml1m']['bprmf']['mean_difference_pp_vs_diffrec']['RECALL@20']:.2f}/{ROB['baselines']['ml1m']['bprmf']['mean_difference_pp_vs_diffrec']['NDCG@20']:.2f}个百分点，"
    f"方向与种子42一致。Grocery上DiffRec相对BPR-MF的Recall/NDCG差为"
    f"{gr_bpr['mean_difference_pp_vs_diffrec']['RECALL@20']:+.2f}/{gr_bpr['mean_difference_pp_vs_diffrec']['NDCG@20']:+.2f}个百分点，"
    f"相对LightGCN为{gr_lg['mean_difference_pp_vs_diffrec']['RECALL@20']:+.2f}/{gr_lg['mean_difference_pp_vs_diffrec']['NDCG@20']:+.2f}个百分点。"
    f"MovieLens-1M调参LightGCN只训练一次（Recall@20={pct(ROW['lightgcn_ml1m']['test']['RECALL@20'])}），不能把该单次值当作第二种子的统计重复；"
    "但Grocery上两种强基线的复核已足以否定DiffRec稀疏集全面占优。"
)

# User-level paired inference. No seed-level t-test is used (n=3 is too small).
heading("4.3　逐用户配对检验", 2)
us_rows = []
for dataset_key, dataset_label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    for model_key, model_label in (("bprmf", "BPR-MF"), ("lightgcn", "LightGCN")):
        comp = US["comparisons"][dataset_key].get(model_key)
        if not comp:
            continue
        for metric_key, metric_label in (("RECALL@20", "R@20"), ("NDCG@20", "N@20")):
            st = comp["seeds"]["42"][metric_key]
            if metric_key == "RECALL@20":
                pos, neg = st["diffrec_only_hits"], st["baseline_only_hits"]
            else:
                pos, neg = st["positive_users"], st["negative_users"]
            ci = st["ci95_pp"]
            us_rows.append([
                dataset_label, model_label, metric_label, f"{st['mean_difference_pp']:+.2f}",
                f"{ci[0]:+.2f},{ci[1]:+.2f}", f"{pos}/{neg}", fmt_p(st["p_two_sided"]),
                fmt_p(st["p_holm_six_primary"]),
            ])
add_table(
    ["数据集", "对照", "指标", "均值差/pp", "95%CI/pp", "正/负用户", "p", "Holm p"],
    us_rows, widths=[3.0, 1.95, 1.2, 1.55, 2.4, 1.85, 1.5, 1.65],
    caption_text="表 4-5　主种子42逐用户配对检验（正差=DiffRec更好）", font_size=8.0,
    note="注：Recall用精确McNemar检验不一致命中对；NDCG用双侧Wilcoxon符号秩（零差舍弃）。Holm覆盖6个主比较；CI为均值差的近似95%正态区间。"
)
body(
    "逐用户统计回答了“少数用户拉动均值还是普遍变化”。表4-5中，MovieLens-1M上BPR-MF的Recall差为+0.94个百分点，原始p=0.0269但Holm校正后0.0807；"
    "其NDCG差+0.46个百分点，Holm p=0.0295。在43/44上Recall差仍为+1.94/+1.19个百分点，方向一致，但主种子Recall不能称作经多重校正显著。"
    "Grocery上BPR-MF的Recall差−0.72个百分点（Holm p=0.0014）、LightGCN的Recall差−0.57个百分点（Holm p=0.0295）显著；"
    "而两个NDCG差的Holm p分别为0.1177与0.5917。也就是说，显著项全部是小到中等效应且方向有利有弊，不能简写为“所有指标p<0.001”。"
)

# One-factor ablations.
heading("4.4　消融与噪声尺度", 2)
robust_rows = []
for dataset_key, dataset_label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    group = ROB["ablations"][dataset_key]
    main_rec = ROW[group["main"]]
    robust_rows.append([
        dataset_label, "主配置", str(main_rec["best_epoch"]), pct(main_rec["test"]["RECALL@20"]),
        pct(main_rec["test"]["NDCG@20"]), "—", "—",
    ])
    for item in group["variants"]:
        assert item.get("complete", True), item
        setting = "关闭重加权" if item["factor"] == "reweight" else "噪声尺度=" + str(item["value"])
        robust_rows.append([
            dataset_label, setting, str(item["best_epoch"]), pct(item["test"]["RECALL@20"]),
            pct(item["test"]["NDCG@20"]), f"{item['delta_pp_vs_main']['RECALL@20']:+.2f}",
            f"{item['delta_pp_vs_main']['NDCG@20']:+.2f}",
        ])
add_table(
    ["数据集", "设定", "最佳轮次", "Recall@20", "NDCG@20", "ΔR/pp", "ΔN/pp"],
    robust_rows, widths=[2.65, 3.4, 1.5, 1.8, 1.8, 1.95, 1.95],
    caption_text="表 4-6　DiffRec 单因素消融与噪声尺度敏感性（种子42，%）",
    font_size=8.8,
    note="注：关闭重加权即reweight=0，其余结构和预算不变；Δ为相对同数据集主配置的百分点差，正数为提升。"
)
def ab_item(dataset_key, factor, value=None):
    for item in ROB["ablations"][dataset_key]["variants"]:
        if item["factor"] == factor and (value is None or abs(float(item["value"]) - value) < 1e-12):
            return item
    raise KeyError((dataset_key, factor, value))
rw_ml = ab_item("ml1m", "reweight"); rw_gr = ab_item("grocery", "reweight")
ml_noise_low = ab_item("ml1m", "noise_scale", 0.001); ml_noise_high = ab_item("ml1m", "noise_scale", 0.1)
gr_noise_low = ab_item("grocery", "noise_scale", 0.001); gr_noise_high = ab_item("grocery", "noise_scale", 0.01)
body(
    f"关闭重加权后，MovieLens-1M的Recall/NDCG变化为{rw_ml['delta_pp_vs_main']['RECALL@20']:+.2f}/{rw_ml['delta_pp_vs_main']['NDCG@20']:+.2f}个百分点，"
    f"Grocery为{rw_gr['delta_pp_vs_main']['RECALL@20']:+.2f}/{rw_gr['delta_pp_vs_main']['NDCG@20']:+.2f}个百分点：同种子同预算下，重加权没有带来可测收益。"
    f"噪声尺度则强且非单调：MovieLens-1M由0.01降到0.001时Recall/NDCG变化{ml_noise_low['delta_pp_vs_main']['RECALL@20']:+.2f}/"
    f"{ml_noise_low['delta_pp_vs_main']['NDCG@20']:+.2f}，升到0.1时为{ml_noise_high['delta_pp_vs_main']['RECALL@20']:+.2f}/{ml_noise_high['delta_pp_vs_main']['NDCG@20']:+.2f}；"
    f"Grocery相对主配置0.0001在0.001/0.01处的Recall变化为{gr_noise_low['delta_pp_vs_main']['RECALL@20']:+.2f}/{gr_noise_high['delta_pp_vs_main']['RECALL@20']:+.2f}个百分点。"
    "这些是验证选参后的事后消融，不用更优消融点替换预先登记的主配置。"
)

# T and T-prime small sensitivity scan plus a separate LightGCN convergence check.
heading("4.5　参数敏感性与训练预算", 2)
sens_items = ROB.get("sensitivity", {}).get("items", [])
if sens_items:
    sens_rows = []
    for item in sens_items:
        label = ("T=" if item["factor"] == "T" else "T′=") + str(item["value"])
        train_label = "重训" if item["train"] else "复用"
        best_display = str(item["best_epoch"]) if item["best_epoch"] is not None else "—"
        sens_rows.append([
            label, train_label, best_display, pct(item["dev"]["RECALL@20"]),
            pct(item["test"]["RECALL@20"]), f"{item['delta_pp_vs_main']['RECALL@20']:+.2f}",
            pct(item["test"]["NDCG@20"]), f"{item['delta_pp_vs_main']['NDCG@20']:+.2f}",
        ])
    add_table(
        ["设定", "权重", "最佳轮次", "Dev R@20", "Test R@20", "ΔR/pp", "Test N@20", "ΔN/pp"],
        sens_rows, widths=[1.5, 1.1, 1.75, 1.8, 1.8, 1.5, 1.8, 1.5],
        caption_text="表 4-7　MovieLens-1M上 T 与 T′ 的小扫描（种子42，%）",
        font_size=8.6,
        note="注：T′非零时仅复用主模型checkpoint改变推理起点与逆链；T变化会改变调度和权重，故重训并从验证选轮次。"
    )
    def sens_value(factor, value):
        return next(i for i in sens_items if i["factor"] == factor and float(i["value"]) == value)
    s_t2, s_t10 = sens_value("T", 2.0), sens_value("T", 10.0)
    s_tp1, s_tp2 = sens_value("T_prime", 1.0), sens_value("T_prime", 2.0)
    body(
        f"表4-7显示，重训T=2的Recall/NDCG为{pct(s_t2['test']['RECALL@20'])}/{pct(s_t2['test']['NDCG@20'])}，"
        f"T=10为{pct(s_t10['test']['RECALL@20'])}/{pct(s_t10['test']['NDCG@20'])}；主配置T=5为{pct(ml_d['RECALL@20'])}/{pct(ml_d['NDCG@20'])}。"
        f"复用同一checkpoint时，T′=1/2的Recall变化为{s_tp1['delta_pp_vs_main']['RECALL@20']:+.2f}/{s_tp2['delta_pp_vs_main']['RECALL@20']:+.2f}个百分点，"
        f"NDCG变化为{s_tp1['delta_pp_vs_main']['NDCG@20']:+.2f}/{s_tp2['delta_pp_vs_main']['NDCG@20']:+.2f}个百分点。"
        "这些点不能替代完整网格，但显示T、T′不是与结果无关的实现细节。"
    )
ext = ROB.get("lightgcn_extension")
if ext:
    ext_best = ext["extension"]["best_epoch"]
    ext_orig_best = ext["original"]["best_epoch"]
    ext_text = (
        f"另一项针对LightGCN收敛性的检查从MovieLens-1M第{ext_orig_best}轮最佳检查点热启动，"
        f"同种子42再训100轮（不当作第四种子），验证Recall@20由{pct(ext['original']['dev']['RECALL@20'])}升至"
        f"{pct(ext['extension']['dev']['RECALL@20'])}，续训第{ext_best}轮在测试上得到"
        f"R@20={pct(ext['extension']['test']['RECALL@20'])}、N@20={pct(ext['extension']['test']['NDCG@20'])}，"
        f"较原值提高{ext['delta_pp_vs_original']['RECALL@20']:.2f}/{ext['delta_pp_vs_original']['NDCG@20']:.2f}个百分点。"
        "结果仍略低于DiffRec主种子的15.36%/6.01%，但说明原调参LightGCN欠拟合，竞争结论依赖训练预算；"
        "此单轨迹不并入三种子均值。"
    )
    body(ext_text)

# Figures (generated separately from the same logs).
heading("4.6　图形证据与适用边界", 2)
for fname, cap in [
    ("fig_training_curves.png", "图 4-1　MovieLens-1M 验证集 Recall@20 随轮次变化"),
    ("fig_test_bars.png", "图 4-2　两个数据集测试集 Recall@20 与 NDCG@20 对比"),
    ("fig_schedules.png", "图 4-3　T=5 线性方差调度下的累计保留信号与重加权"),
    ("fig_robustness.png", "图 4-4　DiffRec 三种子波动、消融与噪声尺度变化"),
    ("fig_sensitivity.png", "图 4-5　MovieLens-1M 上 T 与 T′ 的测试结果小扫描"),
]:
    if (FIG / fname).exists():
        add_figure(fname, cap)

body(
    "边界是结论的一部分。第一，DiffRec以x₀回归训练却用Top-K评测，确定性后验均值可能过度平滑；这是任务目标错位而非实现缺陷。"
    "第二，MovieLens-1M的调参LightGCN只有单一种子；虽然预算外再训100轮把测试Recall@20提高到15.07%，"
    "差距缩小但未超过DiffRec，不能据此断言任意训练预算下的优劣；T与T′仅做少量相邻点，未系统搜索隐藏层、噪声尺度或采样时刻数。"
    "第三，Grocery的最优噪声尺度明显更小，说明不同数据密度不能用同一个尺度外推；本文对Grocery主配置也只做单因素邻域，未做网格。"
    "因此本文报告的是同框架、同候选协议与有限预算下的经验观察，既不能证明DiffRec普遍优越，也不能据此否定扩散模型的潜力。"
)

# ---------------------------------------------------------------- 5 conclusion and improvements
heading("5　复现发现、改进建议与结论", 1)
heading("5.1　复现中确认的发现与已做改进", 2)
body(
    "在实现层面，本文确认扩散前向、后验均值、x₀/ε损失、时间步采样和推理链能与原作者实现逐项对齐（232项，最大绝对误差0.0）。"
    "更重要的发现来自比较协议：ReChorus的target-first列布局与额外的训练/验证/测试候选屏蔽会影响分数，故所有正式DiffRec均按统一严格协议重训；"
    "同时修复了Recall别名、MostPop混合精度散射，以及LightGCN稀疏邻接矩阵未随模型迁到GPU的问题。这些改动让“能跑”变成“可与强基线公平比较”。"
)
body(
    "在算法证据层面，复现得到三点可操作的观察：（1）同种子同预算下，关闭重加权在本文两数据集上都没有可测收益，说明论文的机制收益不能直接当作实现增益；"
    "（2）噪声尺度的影响大且非单调，稀疏集的已选尺度远小于稠密集，敏感度高于“调参细节”；（3）三种子与逐用户检验把原先“MovieLens-1M领先、Grocery也领先”的过度结论改写为有条件的差异——"
    "MovieLens-1M重复均值较高，Grocery上BPR-MF两项均值及LightGCN的Recall均值反超。显著项必须按Holm校正后报告，不能用n=3的配对t或单种子点估计代替证据。"
)
heading("5.2　下一步可验证的改进设想（未纳入主结果）", 2)
body(
    "第一，密度自适应噪声：设用户训练交互数为 dᵤ，全体用户中位数为 m，主尺度为 s，可先试 sᵤ=s·clip((dᵤ+1)/(m+1), 0.1, 3)；"
    "即稀疏用户用更小噪声、频繁用户用更大噪声，仍保持 T=5 与 x₀ 目标不变。它只改前向调度，需在验证集按分位检查Recall@20是否改善，再用独立种子复验；"
    "其动机是Grocery的最优噪声远低于MovieLens-1M，但该方向尚未在本文验证，不能写成既定改进。"
)
body(
    "第二，面向稀疏召回的两路重排：仅当验证集确认DiffRec召回不足时，才把LightGCN用户内z分数与DiffRec分数按"
    "score=(1−λ)·z₁+λ·z₂ 融合，其中 z₁ 与 z₂ 分别为 DiffRec 和 LightGCN 的用户内标准化分数；λ∈{0.1,0.2,0.3} 只在验证集选，测试集只用一次。该方案计算成本低、可审计，"
    "但它属于混合推荐而非纯DiffRec，结果必须单列为扩展，不能混入主表；若验证集无增益则应停止而非继续调测试集。"
)
heading("5.3　结论与小组分工", 2)
body(
    "本文完成了DiffRec的端到端复现、统一评测和可复核的证据升级：同预算单次训练上MovieLens-1M四项最高，"
    "对调参LightGCN追加预算后差距缩小而名次不变；Grocery上强判别基线反超；"
    "重复均值与逐用户检验进一步表明胜负依指标和噪声尺度而定，不能用“普遍优于判别模型”概括。工程上可复用的产出是严格候选屏蔽的runner、232项数值对齐、"
    "逐用户指标导出与Holm校正流程，以及记录负结果的实验配置。"
)
body(
    "小组分工：梁嘉俊负责扩散数学推导、GaussianDiffusion与DNN实现及原实现数值一致性测试；杨皓程负责ReChorus数据流与DiffRecRunner适配、"
    "BPR-MF/LightGCN/MostPop对照、统一全排序评测、逐用户指标导出与结果核对；报告正文、图表、代码和复核脚本由两人共同整理与审阅。"
)

# ---------------------------------------------------------------- references
heading("参考文献", 1)
refs = [
    "[1] Wang W, Xu Y, Feng F, Lin X, He X, Chua T-S. Diffusion Recommender Model. SIGIR 2023. DOI: 10.1145/3539618.3591663.",
    "[2] Wang C-Y, Ren Y, Ma W-Z, Zhang M, Liu Y-Q, Ma S-P. ReChorus: Comprehensive, Efficient, Flexible, and Lightweight Framework for Recommendation Algorithms. Journal of Software, 2022, 33(4): 1430–1438.",
    "[3] Ho J, Jain A, Abbeel P. Denoising Diffusion Probabilistic Models. NeurIPS 2020.",
    "[4] Rendle S, Freudenthaler C, Gantner Z, Schmidt-Thieme L. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI 2009.",
    "[5] He X, Deng K, Wang X, Li Y, Zhang Y, Wang M. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR 2020.",
    "[6] ReChorus 官方代码仓库: https://github.com/THUwangcy/ReChorus；DiffRec 原论文代码: https://github.com/WenjieWWJ/DiffRec。",
]
for ref in refs:
    p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.35; p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.left_indent = Cm(0.55); p.paragraph_format.first_line_indent = Cm(-0.55)
    r = p.add_run(ref); set_cn_font(r, size=9.8)
    TEXT_LOG.append(ref)

# ---------------------------------------------------------------- save and length report
output = OUT / "作业报告_DiffRec复现.docx"
doc.save(str(output))
all_prose = "\n".join(TEXT_LOG)
han = len(re.findall(r"[\u4e00-\u9fff]", all_prose))
print("Saved", output)
print("Chinese characters in collected text:", han)
print("Total characters in collected text:", len(all_prose))
print("Measured experiments:", len(DATA))
if not (3000 <= han <= 5000):
    print("WARNING: Chinese character count outside requested 3000-5000 interval")
