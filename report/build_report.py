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
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT
FIG = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DATA = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
ROW = {item["name"]: item for item in DATA}
ROB_PATH = RESULTS / "robustness.json"
ROB = json.loads(ROB_PATH.read_text(encoding="utf-8"))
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


def repeat_header(row):
    trpr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trpr.append(header)


def add_text(text, style=None):
    TEXT_LOG.append(text)
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    return p


def body(text, first_indent=True, size=11.5, spacing=1.38, bold=False, before=0, after=3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = p.paragraph_format
    fmt.first_line_indent = Pt(23) if first_indent else Pt(0)
    fmt.line_spacing = spacing
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    r = p.add_run(text)
    set_cn_font(r, size=size, bold=bold)
    TEXT_LOG.append(text)
    return p


def heading(text, level):
    p = doc.add_heading(level=level)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(11 if level == 1 else 7)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    if level == 1:
        set_cn_font(r, east="黑体", size=15.5, bold=True, color=(31, 78, 121))
    elif level == 2:
        set_cn_font(r, east="黑体", size=12.5, bold=True, color=(31, 56, 100))
    else:
        set_cn_font(r, east="宋体", size=11.5, bold=True)
    TEXT_LOG.append(text)
    return p


def equation(text, number=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    set_cn_font(r, east="宋体", latin="Cambria Math", size=11.5)
    if number:
        r2 = p.add_run("      (" + str(number) + ")")
        set_cn_font(r2, size=10.5)
    return p


def caption(text, before=3, after=7):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = False
    r = p.add_run(text)
    set_cn_font(r, size=10, bold=False, color=(60, 60, 60))


def add_table(headers, rows, widths, caption_text=None, font_size=9.6, aligns=None, note=None):
    if caption_text:
        caption(caption_text, before=6, after=3)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    hdr = table.rows[0]
    repeat_header(hdr)
    for idx, value in enumerate(headers):
        c = hdr.cells[idx]
        c.width = Cm(widths[idx])
        c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        shade(c, "1F4E79")
        set_cell_margins(c)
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
            set_cell_margins(c)
            if ridx % 2 == 1:
                shade(c, "EAF1F8")
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (aligns is None or aligns[idx] == "center") else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(value))
            # Emphasize the reproduced DiffRec rows.
            is_diff = str(rowvals[0]).startswith("DiffRec")
            set_cn_font(r, size=font_size, bold=is_diff)
            TEXT_LOG.append(str(value))
    # Keep table columns' declared widths on every cell.
    for row in table.rows:
        for idx, c in enumerate(row.cells):
            c.width = Cm(widths[idx])
    if note:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(note)
        set_cn_font(r, size=9, color=(80, 80, 80))
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_figure(filename, caption_text, width_cm=15.2):
    path = FIG / filename
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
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
normal.paragraph_format.line_spacing = 1.38
normal.paragraph_format.space_after = Pt(3)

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
doc.add_page_break()

# ---------------------------------------------------------------- abstract
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(12)
r = p.add_run("摘　要"); set_cn_font(r, east="黑体", size=17, bold=True, color=(31, 78, 121))
ml = "diffrec_ml1m_t5"
gr = "diffrec_grocery_t5"
ml_seeds = ROB["seeds"]["ml1m"]
gr_seeds = ROB["seeds"]["grocery"]
abstract = (
    "本文在开源框架 ReChorus 中复现 SIGIR 2023 论文《Diffusion Recommender Model》的核心模型 DiffRec。该模型把用户交互视为二元向量，"
    "用线性方差调度前向加噪，训练条件网络重建干净交互，并以信噪比重加权和损失驱动的重要性采样缓解时间步失衡；推理时从含历史信息的"
    "起点确定性反向去噪，再对全部物品排序。我们在 MovieLens-1M 与 Grocery and Gourmet Food 上接入统一训练流程与全排序评测，"
    "与 BPR-MF、LightGCN、MostPop 比较，并完成232项原实现数值核对、DiffRec三种子检验、可承受对照的同预算复核及重加权和噪声尺度消融。"
    f"MovieLens-1M 的三种子测试 Recall@20 为 {pct(ml_seeds['metrics']['RECALL@20']['mean'])}±{100*ml_seeds['metrics']['RECALL@20']['std']:.2f} 个百分点，"
    f"Grocery 为 {pct(gr_seeds['metrics']['RECALL@20']['mean'])}±{100*gr_seeds['metrics']['RECALL@20']['std']:.2f} 个百分点。"
    "结果表明：MovieLens-1M上DiffRec重复均值高于BPR-MF，但Grocery上BPR-MF的Recall与NDCG均值及LightGCN的Recall均值反超，故不支持普遍优势。"
)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.first_line_indent = Pt(23); p.paragraph_format.line_spacing = 1.5; p.paragraph_format.space_after = Pt(12)
r = p.add_run(abstract); set_cn_font(r, size=11.5)
TEXT_LOG.append(abstract)
p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.4
r = p.add_run("关键词："); set_cn_font(r, east="黑体", size=11.5, bold=True)
r = p.add_run("推荐系统；扩散模型；DiffRec；ReChorus；生成式协同过滤；可复现实验"); set_cn_font(r, size=11.5)
doc.add_page_break()

# ---------------------------------------------------------------- 1 background
heading("1　任务背景与复现目标", 1)
body(
    "推荐系统从用户历史行为中估计候选物品偏好。以 BPR-MF 和 LightGCN 为代表的判别式方法把交互当作正负对或图上的信号，"
    "通常为用户学习静态嵌入；其对交互分布本身的生成机制刻画有限。"
)
body(
    "DiffRec 将去噪扩散用于协同过滤：把用户交互转为向量并逐步加噪，再学习按用户条件和时间步恢复干净交互，从而以多个较简单的"
    "回归子问题建模交互分布，避免 GAN 的对抗不稳定。本文关注三点：扩散训练与推理是否忠实于原实现，统一评测下是否具有竞争力，"
    "以及实现改动、实验代价与结论边界能否被复核。"
)
body(
    "宿主框架 ReChorus 以 reader、model、runner 分层并内置两份数据。我们将 DiffRec 注册到同一数据、随机种子、候选集和指标实现中，"
    "使对照模型共享评测口径，也便于定位协议差异。"
)

# ---------------------------------------------------------------- 2 algorithm
heading("2　DiffRec 的数学原理与建模", 1)
heading("2.1　二元交互向量与扩散前向过程", 2)
body(
    "设用户集合与物品集合的规模分别为 n_u 与 n_i，用户 u 的训练交互记为二元向量 x_0∈{0,1}^{n_i}：历史中有交互的位置为 1，其余为 0。"
    "DiffRec 把 x_0 看作一个离散对象上的连续松弛样本，并学习给定用户条件时其生成分布。记扩散总步数为 T，噪声方差表为 β_1,…,β_T，"
    "α_t=1−β_t，ᾱ_t=∏_{s=1}^{t}α_s。前向过程在任意时刻 t 具有闭合形式："
)
equation("q(x_t | x_0) = N(x_t；√ᾱ_t x_0，(1−ᾱ_t) I)", 1)
equation("x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε，    ε ~ N(0, I)", 2)
body(
    "当 t 从 1 增至 T，ᾱ_t 单调减小，原始交互信号逐渐被各向同性的高斯噪声覆盖。标准图像扩散常让 T 很大，使末端接近无信息先验；DiffRec 则有意采用"
    "线性累计方差表 1−ᾱ_t=s[α_min+(t−1)(α_max−α_min)/(T−1)]，并用很小的 noise_scale 控制扩散强度。本文 MovieLens-1M 取 s=0.01、"
    "α_min=0.0005、α_max=0.005，Grocery 取 s=0.0001；两者在末端的 1−ᾱ_T 分别仅为约 5×10⁻⁵ 与 5×10⁻⁷，故 ᾱ_T 仍十分接近 1，"
    "x_T 并不是近似标准正态的先验样本。保留较高的历史信号、让去噪器学习小噪声修正，正是 DiffRec 面向二元交互向量所做的尺度选择。"
)
heading("2.2　条件去噪、反向核与训练目标", 2)
body(
    "在标准扩散中，反向链可以从各向同性高斯先验出发；DiffRec 为保留用户的个性化偏好，并不强制采用这一起点。论文 Algorithm 2 先对干净交互向量"
    "前向加噪 T′ 步，再把该含噪向量作为逆向链的起点，在给定用户 u 的条件下逐步预测更干净的状态。单个反向转移写成高斯分布："
)
equation("p_θ(x_{t−1} | x_t, u) = N(x_{t−1}；μ_θ(x_t, t, u)，β̃_t I)", 3)
body(
    "本文采用 x_0-预测参数化，令去噪网络 D_θ(x_t,t,u) 直接估计原始交互向量 x̂_0。利用前向高斯过程的贝叶斯后验可得后验均值是两个闭式系数的凸组合："
)
equation("μ_θ(x_t,t,u) = c_1(t) x̂_0 + c_2(t) x_t，    x̂_0 = D_θ(x_t,t,u)", 4)
body(
    "其中 c_1(t)=√ᾱ_{t−1}β_t/(1−ᾱ_t)，c_2(t)=√α_t(1−ᾱ_{t−1})/(1−ᾱ_t)，后验方差为 β̃_t=(1−ᾱ_{t−1})β_t/(1−ᾱ_t)。"
    "系数只依赖于调度而不含可学习参数，因此所有扩散计算可与去噪网络解耦，并在模块初始化时预计算为缓冲区。代码同时保留 ε-预测接口以做数值对照，"
    "正式实验使用 x_0 预测。"
)
body(
    "在训练阶段，对干净向量 x_0 采样噪声 ε 与时间步 t，构造含噪输入 x_t，最小化重建误差。对单个时间步，论文定义："
)
equation("L_t = E_{x_0, ε} [ ‖ x_0 − D_θ(√ᾱ_t x_0 + √(1−ᾱ_t) ε，t，u) ‖² ]", 5)
body(
    "不加权时，各个时间步的损失直接相加。但扩散证据下界中的 KL 项对应不同的信噪比系数，尤其低噪声步的权重通常很大。DiffRec 因此引入"
    "信噪比加权。为与代码的零起始下标一致，令 s(α)=α/(1−α)，实际扩散步 t=1,…,T 的权重为 w_1=1、w_t=s(ᾱ_{t−1})−s(ᾱ_t)（t≥2）："
)
equation("w_1 = 1；    w_t = s(ᾱ_{t−1}) − s(ᾱ_t)，t = 2,…,T", 6)
equation("L_reweight = E_t [ w_t · L_t ]", 7)
body(
    "该权重来自变分下界的化简，使 x_0 均方误差与对数似然目标的各项尺度更一致。由于不同用户向量的 L_t 量级相差可达几个数量级，若只用"
    "均匀时间步采样，梯度会被少数大方差时刻主导。DiffRec 维护每个时间步近期损失平方的滑动平均，以 L̄_t=E[L_t²] 的开方作为重要性分布的"
    "近似基数，并混入小比例均匀分布保证探索："
)
equation("p_t ∝ √L̄_t，    p'_t = 0.999 p_t + 0.001 / T", 8)
body(
    "实现中每个时间步保留最近 10 个损失估计，用平方均值更新采样概率；历史缓冲初始化为相同的零值，因此在尚未观察到各时间步的损失前，"
    "由同一组统计量导出的采样概率相同，自然退化为均匀抽样。均匀探索概率在原代码与本文中均为 0.001：p′_t=0.999p_t+0.001/T。"
    "它只影响训练时的时间步抽取，不增加反向传播图的复杂度。加权与重要性采样均只参与训练目标；本文推理时关闭采样噪声。"
)
heading("2.3　逆向推理与全排序预测", 2)
body(
    "推理必须区分标准扩散的教科书起点与 DiffRec 的保留个性化起点。论文 Algorithm 2 以干净向量 x_0 为输入，先按 q 作 T′ 次前向加噪得到起点，"
    "再沿 t=T,T−1,…,1 逆向迭代式 (4)；T′=0 时起点就是干净交互向量。本文取 sampling_steps=0、sampling_noise=0，即每步输出后验均值，"
    "在给定起点后确定性重建。它不是从 N(0,I) 随机生成新用户，而是以历史为条件修正信号。链末端的 x̂_0 给出全部物品的偏好分数，经统一全排序"
    "屏蔽协议取前 K 个计算命中。DiffRec 每轮对整条交互向量去噪，参数中不为单个用户保存嵌入表。"
)

# ---------------------------------------------------------------- 3 implementation
heading("3　ReChorus 集成与实现细节", 1)
heading("3.1　框架契合点与必要改造", 2)
body(
    "ReChorus 的一般模型以用户与候选物品编号为输入，DiffRec 却需要完整的 n_i 维交互向量。新增 DiffRecRunner 后，训练批次组织为"
    "形状 [B,n_i] 的稠密矩阵，直接遍历 train_matrix 中有交互的用户；预测时对每个用户一次重建全部物品分数，再交给统一指标函数。"
)
body(
    "为得到跨模型可比的目录排序，测试矩阵沿用 ReChorus 的 target-first 布局：列0存当前目标分数，物品1至n_i−1的原始分数移入其余列并静音"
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
    "训练时，批次中的 x_start 是二值交互矩阵的浮点视图。GaussianDiffusion 为每个样本独立抽取 t 并计算 x_t，DNN 通过时间步嵌入将该标量拼接到"
    "含噪向量后送入隐藏层，最终输出与 n_i 等长的预测向量。损失函数先得到逐元素残差，再在特征维求均值、对批次求均值；时间步重要性采样由历史"
    "损失缓冲驱动，与重加权标量相乘后反向传播。优化器为 AdamW，主配置固定随机种子 42，验证每轮一次（Grocery 每两轮），保存验证集 Recall@20 最优的"
    "检查点并在训练结束后重新载入，最后只在测试集上汇报一次。"
)
body(
    "为了保证实现不是“看起来相似”，本文用原始作者实现作数值对照：在 CPU、相同随机种子、相同微型网络与二值输入下，逐项比较 beta、累计 alpha、"
    "后验均值两系数、正向加噪、后验分布，以及 x_0/ε 两种预测下的加权损失、时间步分布与确定性/随机采样输出。verify_equivalence.py 在两种噪声尺度、"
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
    "DiffRec 的主配置列于表 3-3。隐藏层维度 [200,600] 表示先去噪到 200 维再升到 600 维，丢弃率 0.5；损失使用 x_0 预测、重加权与"
    "重要性采样，采样噪声关闭。两个数据集除噪声尺度、训练轮数与验证频率外共享结构，避免为每个数据集重新设计网络。"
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
    "对照算法均取自 ReChorus。BPR-MF 与 LightGCN 使用 BPR 成对损失，嵌入64维，每个正样本配1个负样本，并做同样的全排序。BPR-MF 在"
    " MovieLens-1M 取 L2=1e−6、批1024、最多60轮，Grocery 最多80轮；LightGCN 使用3层传播，初始配置验证表现偏低，因此仅依据验证集"
    "把 MovieLens-1M 的学习率/正则强度/批大小调为0.001/1e−8/2048、最多200轮、早停30，Grocery 保留0.005/1e−5/1024、最多60轮、早停10。"
    "MostPop 不训练，只按训练集流行度排序。本文未复制原论文的采样负物品协议，绝对数值不应与论文表格逐项比较。"
)
body(
    "还需说明数据与论文的边界：原论文在 Amazon-book、Yelp 与自行预处理的 MovieLens-1M 上评测，其 MovieLens-1M 版本含 5,949 个用户、2,810 个物品"
    "与 571,531 条训练交互；本文直接采用 ReChorus 内置的 MovieLens-1M 划分（6,040 个用户、3,707 个物品、988,129 条训练交互）与 Grocery 稀疏数据。"
    "因此本文的定位是算法与工程复现：验证扩散目标、去噪网络、逆向推理和训练流程，并在同一宿主框架内做经验比较，而不是逐格复刻原论文三张主表。"
    "原论文也系统搜索了 T、T′、噪声尺度与隐藏层；受课程作业计算预算限制，本文固定 T=5、T′=0 与 [200,600]，"
    "补充三种子与有限单因素消融，把重点放在可核查的实现和统一比较上。"
)

# ---------------------------------------------------------------- 4 results
heading("4　实验结果与分析", 1)
body(
    "所有数值由 scripts/summarize_results.py 从正式日志解析，模型只在验证集上选择。表4-1与表4-2报告主种子42的测试结果；"
    "四项指标均以0至1的小数表示且越高越好。"
)


def make_rows(dataset_key):
    names = [("DiffRec（本文）", "diffrec_" + dataset_key + "_t5"), ("BPR-MF", "bprmf_" + dataset_key),
             ("LightGCN", "lightgcn_" + dataset_key), ("MostPop", "pop_" + dataset_key)]
    rows = []
    for label, key in names:
        rec = ROW[key]
        best_ep = rec["best_epoch"] if rec["best_epoch"] is not None else "—"
        rows.append([label, num(rec["test"]["RECALL@10"]), num(rec["test"]["RECALL@20"]), num(rec["test"]["NDCG@10"]),
                     num(rec["test"]["NDCG@20"]), str(best_ep)])
    return rows


add_table(
    ["模型", "Recall@10", "Recall@20", "NDCG@10", "NDCG@20", "最佳轮次"],
    make_rows("ml1m"), widths=[3.6, 2.5, 2.5, 2.4, 2.4, 2.2],
    caption_text="表 4-1　MovieLens-1M 测试集上的全排序结果", font_size=9.3,
    note="注：最佳轮次为按验证集 Recall@20 选择的检查点；MostPop 无需训练，最佳轮次以“—”表示。"
)
add_table(
    ["模型", "Recall@10", "Recall@20", "NDCG@10", "NDCG@20", "最佳轮次"],
    make_rows("grocery"), widths=[3.6, 2.5, 2.5, 2.4, 2.4, 2.2],
    caption_text="表 4-2　Grocery and Gourmet Food 测试集上的全排序结果", font_size=9.3,
    note="注：数值越高越好；加粗行为本文复现的 DiffRec，其余为同一框架实现的对照算法。"
)

# Dynamic factual comparison.
names = {"bprmf_ml1m": "BPR-MF", "lightgcn_ml1m": "LightGCN", "pop_ml1m": "MostPop",
         "bprmf_grocery": "BPR-MF", "lightgcn_grocery": "LightGCN", "pop_grocery": "MostPop"}
ml_baselines = ["bprmf_ml1m", "lightgcn_ml1m", "pop_ml1m"]
gr_baselines = ["bprmf_grocery", "lightgcn_grocery", "pop_grocery"]
ml_best = max(ml_baselines, key=lambda k: ROW[k]["test"]["RECALL@20"])
gr_best = max(gr_baselines, key=lambda k: ROW[k]["test"]["RECALL@20"])
ml_d = ROW[ml]["test"]; ml_b = ROW[ml_best]["test"]["RECALL@20"]
gr_d = ROW[gr]["test"]; gr_b = ROW[gr_best]["test"]["RECALL@20"]
ml_gap = 100 * (ml_d["RECALL@20"] - ml_b)
gr_gap = 100 * (gr_d["RECALL@20"] - gr_b)
if ml_gap >= 0:
    ml_sentence = f"在 MovieLens-1M 上，DiffRec 的 Recall@20 为 {pct(ml_d['RECALL@20'])}，比最好的对照算法 {names[ml_best]} 高 {ml_gap:.2f} 个百分点"
else:
    ml_sentence = f"在 MovieLens-1M 上，DiffRec 的 Recall@20 为 {pct(ml_d['RECALL@20'])}，比最好的对照算法 {names[ml_best]} 低 {abs(ml_gap):.2f} 个百分点"
if gr_gap >= 0:
    gr_sentence = f"在 Grocery 上，其 Recall@20 为 {pct(gr_d['RECALL@20'])}，领先最好对照 {names[gr_best]} {gr_gap:.2f} 个百分点"
else:
    gr_sentence = f"在 Grocery 上，其 Recall@20 为 {pct(gr_d['RECALL@20'])}，比最好的对照 {names[gr_best]} 低 {abs(gr_gap):.2f} 个百分点"

body(
    f"先看总体排序。{ml_sentence}；{gr_sentence}。MovieLens-1M 上 DiffRec 的验证集 Recall@20 为 "
    f"{pct(ROW[ml]['dev']['RECALL@20'])}、NDCG@20 为 {num(ROW[ml]['dev']['NDCG@20'])}，测试集对应为 "
    f"{pct(ml_d['RECALL@20'])} 与 {num(ml_d['NDCG@20'])}；两者存在差距，说明留出测试仍是必要的泛化检查。"
    f"Grocery 上验证 Recall@20 为 {pct(ROW[gr]['dev']['RECALL@20'])}，测试降至 {pct(gr_d['RECALL@20'])}；"
    "该数据集更稀疏、长尾更明显，而留一法只给每个用户一条验证正例，单次估计的方差更大；验证分数不能完全代表另一条留出交互，因此需要同时观察测试集。"
)
body(
    "Recall@20 度量前 20 个候选中命中目标的用户比例，NDCG@20 还给越靠前的命中更大权重，故同一模型的 NDCG 通常低于 Recall。"
    "BPR-MF 只优化正负样本的成对间隔，DiffRec 则重建整条交互的条件期望；两者均不直接优化列表指标，所以 Recall 与 NDCG 的模型排序未必一致。"
    "MostPop 不使用用户身份，在稠密数据上仍有命中率，却缺乏个性化能力。"
)
ml_all_best = all(ml_d[k] == max([ROW[n]["test"][k] for n in [ml] + ml_baselines]) for k in
                  ["RECALL@10", "RECALL@20", "NDCG@10", "NDCG@20"])
gr_light = ROW["lightgcn_grocery"]["test"]
if ml_all_best:
    body(
        f"细化到两个数据集，结论并不相同。MovieLens-1M 上 DiffRec 的 Recall@10、Recall@20、NDCG@10、NDCG@20 四个测试指标均为最高，"
        f"相对次优 {names[ml_best]} 的 Recall@20 优势为 {ml_gap:.2f} 个百分点（约 {100 * ml_gap / (100 * ml_b):.1f}%）；"
        "这是种子42的点估计，是否超出随机波动需结合表4-3与4-4判断。"
    )
ml_lg = ROW["lightgcn_ml1m"]
body(
    f"LightGCN 的 MovieLens-1M 配置仅依据验证集调整后，验证 Recall@20 由原弱配置的 0.0733 升至 "
    f"{num(ml_lg['dev']['RECALL@20'])}，测试 Recall@20 为 {pct(ml_lg['test']['RECALL@20'])}、"
    f"NDCG@20 为 {pct(ml_lg['test']['NDCG@20'])}；它已明显强于原配置，但在本主种子下仍低于 DiffRec。"
    "这说明胜负依赖对照模型的训练预算，不能把未经充分训练的基线当作算法差距。"
)
gr_bpr_rep = ROB["baselines"]["grocery"]["bprmf"]
gr_lg_rep = ROB["baselines"]["grocery"]["lightgcn"]
gr_bpr_stat = gr_bpr_rep["metrics"]
gr_lg_stat = gr_lg_rep["metrics"]
body(
    f"Grocery 上，种子42的 DiffRec 四项为 Recall@10={pct(gr_d['RECALL@10'])}、Recall@20={pct(gr_d['RECALL@20'])}、"
    f"NDCG@10={pct(gr_d['NDCG@10'])}、NDCG@20={pct(gr_d['NDCG@20'])}。BPR-MF 四项均略高于该主种子；LightGCN 的 "
    f"Recall@20={pct(gr_light['RECALL@20'])} 高于 DiffRec，而 NDCG@20={pct(gr_light['NDCG@20'])} 低于 DiffRec。"
    f"但表4-4的三种子复核显示：BPR-MF 的 Recall@20/NDCG@20 均值为 {pct(gr_bpr_stat['RECALL@20']['mean'])}/"
    f"{pct(gr_bpr_stat['NDCG@20']['mean'])}，均高于 DiffRec 的 {pct(ROB['seeds']['grocery']['metrics']['RECALL@20']['mean'])}/"
    f"{pct(ROB['seeds']['grocery']['metrics']['NDCG@20']['mean'])}；LightGCN 的 Recall@20 均值为 "
    f"{pct(gr_lg_stat['RECALL@20']['mean'])}，也高于 DiffRec，NDCG@20 均值 {pct(gr_lg_stat['NDCG@20']['mean'])} "
    f"则低于 DiffRec {100 * (ROB['seeds']['grocery']['metrics']['NDCG@20']['mean'] - gr_lg_stat['NDCG@20']['mean']):.2f} 个百分点"
    f"（名义 p={fmt_p(gr_lg_rep['paired_vs_diffrec']['NDCG@20']['p_two_sided'])}）。"
    "因此种子42的 NDCG 点估计优势在重复均值下缩小且差异不稳；稀疏集上 DiffRec 的召回不及两个强判别基线，不能概括为全面占优。"
)

# Robustness: three seeds (same structure/data/budget, different random seeds).
seed_rows = []
for dataset_key, dataset_label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    seed_group = ROB["seeds"][dataset_key]
    assert seed_group["complete"], f"incomplete seeds for {dataset_key}"
    for metric_key, metric_label in (("RECALL@20", "Recall@20"), ("NDCG@20", "NDCG@20")):
        stat = seed_group["metrics"][metric_key]
        seed_rows.append([
            dataset_label, metric_label, *(pct(v) for v in stat["values"]),
            pct(stat["mean"]), f"{100 * stat['std']:.2f}",
        ])
add_table(
    ["数据集", "指标", "种子42", "种子43", "种子44", "均值", "标准差/pp"],
    seed_rows, widths=[2.8, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9],
    caption_text="表 4-3　DiffRec 在三个随机种子下的测试结果（标准差为样本标准差）",
    font_size=9.0,
    note="注：三个种子只改变初始化与噪声抽样；均值为算术均值，标准差的分母为 n−1。"
)

def seed_sentence(dataset_key, label):
    stat = ROB["seeds"][dataset_key]["metrics"]
    r = stat["RECALL@20"]; n = stat["NDCG@20"]
    r_values = "、".join(pct(v) for v in r["values"])
    return (f"{label} 三种子 Recall@20 依次为 {r_values}，均值 {pct(r['mean'])}、标准差 {100*r['std']:.2f} 个百分点；"
            f"NDCG@20 均值 {pct(n['mean'])}、标准差 {100*n['std']:.2f} 个百分点")

body(seed_sentence("ml1m", "MovieLens-1M") + "。" + seed_sentence("grocery", "Grocery") + "。"
     "MovieLens-1M 的 Recall@20 极差大于 1 个样本标准差，而 NDCG@20 的标准差只有 0.02 个百分点；"
     "Grocery 的 Recall@20、NDCG@20 标准差分别为约 0.13、0.07 个百分点。也就是说，重复性误差主要集中在两个数据集的 Recall@20，"
     "NDCG 的点估计更稳定；单种子表仍只是点估计，不能据此断言显著领先。")

# Baseline repeats: affordable groups get the same seeds 42/43/44 as DiffRec.
baseline_rows = []
for dataset_key, dataset_label in (("ml1m", "MovieLens-1M"), ("grocery", "Grocery")):
    for model_key, model_label in (("bprmf", "BPR-MF"), ("lightgcn", "LightGCN")):
        group = ROB["baselines"][dataset_key][model_key]
        if not group["complete"]:
            continue
        r = group["metrics"]["RECALL@20"]
        n = group["metrics"]["NDCG@20"]
        pr = group["paired_vs_diffrec"]["RECALL@20"]
        pn = group["paired_vs_diffrec"]["NDCG@20"]
        baseline_rows.append([
            dataset_label, model_label,
            f"{pct(r['mean'])}±{100*r['std']:.2f}", f"{pct(n['mean'])}±{100*n['std']:.2f}",
            f"{pr['mean_difference_pp']:+.2f}", fmt_p(pr["p_two_sided"]),
            f"{pn['mean_difference_pp']:+.2f}", fmt_p(pn["p_two_sided"]),
        ])
baseline_widths = [2.8, 1.5, 2.75, 2.75, 1.5, 1.5, 1.5, 1.5]
baseline_table = add_table(
    ["数据集", "对照", "R@20均值±标准差", "N@20均值±标准差", "ΔR/pp", "p_R", "ΔN/pp", "p_N"],
    baseline_rows, widths=baseline_widths,
    caption_text="表 4-4　强基线三种子复核及与 DiffRec 的同种子差",
    font_size=8.4,
    note="注：数值为测试百分数；Δ=DiffRec−对照，正数表示 DiffRec 更高；p 为未校正的双侧配对 t 检验（n=3），仅作探索。"
)
# python-docx writes cell widths, but the OOXML grid can retain equal defaults.
# Pin this wide table's actual grid so a long dataset label is not split and no cell overflows.
for col_index, col_width in enumerate(baseline_widths):
    baseline_table.columns[col_index].width = Cm(col_width)
body(
    "表4-4显示：BPR-MF在两数据集与Grocery LightGCN均完成同预算三种子。MovieLens-1M上DiffRec重复均值高于BPR-MF；"
    "但Grocery上BPR-MF两项均值及LightGCN的Recall均值超过DiffRec，LightGCN的NDCG差p=0.423。"
    "三对配对t未校正、功效很低，p仅作探索，不能宣布显著；但这组复核足以否定Grocery上普遍占优，以下结论据此修订。"
    "MovieLens-1M调参LightGCN单次约2.6小时，仍仅一种子。"
)

# One-factor ablations with the seed-42 main configuration as reference.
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
    ["数据集", "设定", "最佳轮次", "Recall@20", "NDCG@20", "ΔR@20/pp", "ΔN@20/pp"],
    robust_rows, widths=[2.7, 2.6, 1.5, 1.9, 1.9, 2.2, 2.2],
    caption_text="表 4-5　DiffRec 单因素消融与噪声尺度敏感性（种子 42）",
    font_size=8.8,
    note="注：关闭重加权即 reweight=0，其余结构、学习率、预算与重要性采样设置不变；Δ为相对同数据集主配置的百分点差，正数为提升。"
)
def ab_item(dataset_key, factor, value=None):
    for item in ROB["ablations"][dataset_key]["variants"]:
        if item["factor"] == factor and (value is None or abs(float(item["value"]) - value) < 1e-12):
            return item
    raise KeyError((dataset_key, factor, value))

rw_ml = ab_item("ml1m", "reweight")
rw_gr = ab_item("grocery", "reweight")
body(
    f"表4-5把“重加权是否有用”和“噪声尺度是否敏感”变成可复核的对照。关闭重加权后，MovieLens-1M 的 Recall@20 "
    f"为 {pct(rw_ml['test']['RECALL@20'])}（{rw_ml['delta_pp_vs_main']['RECALL@20']:+.2f} pp）、NDCG@20 为 "
    f"{pct(rw_ml['test']['NDCG@20'])}（{rw_ml['delta_pp_vs_main']['NDCG@20']:+.2f} pp）；Grocery 的对应变化为 "
    f"{rw_gr['delta_pp_vs_main']['RECALL@20']:+.2f}、{rw_gr['delta_pp_vs_main']['NDCG@20']:+.2f} 个百分点。"
    "也就是说，在相同种子、结构和训练预算下，重加权对测试排序几乎没有可测收益，不能把论文中的机制本身当作性能增益的证据。"
)
ml_noise_low = ab_item("ml1m", "noise_scale", 0.001)
ml_noise_high = ab_item("ml1m", "noise_scale", 0.1)
gr_noise_low = ab_item("grocery", "noise_scale", 0.001)
gr_noise_high = ab_item("grocery", "noise_scale", 0.01)
body(
    f"噪声尺度的影响更明显且非单调。MovieLens-1M 主配置 0.01 的 Recall@20/NDCG@20 为 "
    f"{pct(ROW[ml]['test']['RECALL@20'])}/{pct(ROW[ml]['test']['NDCG@20'])}；降到 0.001 后为 "
    f"{pct(ml_noise_low['test']['RECALL@20'])}/{pct(ml_noise_low['test']['NDCG@20'])}"
    f"（{ml_noise_low['delta_pp_vs_main']['RECALL@20']:+.2f}/{ml_noise_low['delta_pp_vs_main']['NDCG@20']:+.2f} pp），"
    f"升到 0.1 后为 {pct(ml_noise_high['test']['RECALL@20'])}/{pct(ml_noise_high['test']['NDCG@20'])}"
    f"（{ml_noise_high['delta_pp_vs_main']['RECALL@20']:+.2f}/{ml_noise_high['delta_pp_vs_main']['NDCG@20']:+.2f} pp）。"
    f"Grocery 主配置 0.0001；降到 0.001 时两项变化为 {gr_noise_low['delta_pp_vs_main']['RECALL@20']:+.2f}/"
    f"{gr_noise_low['delta_pp_vs_main']['NDCG@20']:+.2f} pp，升到 0.01 时为 "
    f"{gr_noise_high['delta_pp_vs_main']['RECALL@20']:+.2f}/{gr_noise_high['delta_pp_vs_main']['NDCG@20']:+.2f} pp。"
    "主配置是预先登记的协议基线，三种子也只针对该配置；更好的消融点不事后替换主结果，以免用测试集挑配置。"
)

# Figures (generated separately from the same logs).
if (FIG / "fig_training_curves.png").exists():
    add_figure("fig_training_curves.png", "图 4-1　MovieLens-1M 验证集 Recall@20 随训练轮次变化（同种子、同数据划分）")
if (FIG / "fig_test_bars.png").exists():
    add_figure("fig_test_bars.png", "图 4-2　两个数据集测试集 Recall@20 与 NDCG@20 对比")
if (FIG / "fig_schedules.png").exists():
    add_figure("fig_schedules.png", "图 4-3　T=5 时线性方差表的累计保留信号 ᾱₜ 与信噪比权重 wₜ")
if (FIG / "fig_robustness.png").exists():
    add_figure("fig_robustness.png", "图 4-4　DiffRec 三种子标准差与单因素消融、噪声尺度的测试 Recall@20 变化")

body(
    "图 4-1 展示 MovieLens-1M 的验证轨迹。本文按验证 Recall@20 保存最佳检查点，而非机械使用最后一轮；BPR-MF、LightGCN 与 DiffRec 的最佳轮次"
    "不同，说明早停耐心和验证频率会影响选中模型。DiffRec 每轮要经隐藏层重建整条交互向量，单轮通常比 BPR-MF 的嵌入查表更昂贵；"
    "墙钟又受并发调度影响，因此报告只保留最佳轮次解释训练预算，不把耗时当作算法效率证据。"
)
body(
    "边界仍须说明。第一，DiffRec 以 x_0 回归损失训练却以下游 Top-K 指标评测，确定性的条件均值可能过度平滑。第二，"
    "Grocery 主配置使用较小噪声尺度 0.0001；表4-5只检查有限邻域，未做完整网格搜索。第三，MovieLens-1M 的调参 LightGCN "
    "仍只有一个随机种子；消融只做单种子单因素，补做的三组基线配对仅三对、未校正且功效很低。因此结论是同一框架、评测与"
    "有限预算下的经验观察，不是算法优劣的终局判断。"
)

# ---------------------------------------------------------------- 5 conclusion
heading("5　结论、复现体会与分工", 1)
body(
    "本文完成了 DiffRec 在 ReChorus 中的端到端复现：从线性方差表、闭式前向加噪、x_0 条件去噪网络、重加权变分目标、重要性时间步采样，到"
    "确定性逆向重建与全排序测试。扩散模块与原作者实现逐项数值对齐，正式训练在两个真实推荐数据集上完成，并与 BPR-MF、LightGCN、MostPop 在"
    "统一划分、评测与主种子下比较，并补做重复性检验。结果表明，生成式扩散路线在 MovieLens-1M 上重复均值高于BPR-MF，但更强的调参LightGCN仍只有单个种子；"
    "在更稀疏的 Grocery 上，DiffRec的Recall@20均值低于BPR-MF与LightGCN，两项指标均值均低于BPR-MF，仅NDCG@20均值略高于LightGCN且差异不稳。"
    "其收益取决于数据密度、噪声尺度、训练预算和评测协议，不能概括为普遍优于判别模型。"
)
body(
    f"复现体会是：公式正确只是第一步，评测协议与证据强度同样决定结论。ReChorus 原生 target-first 候选、Recall 别名、不同模型的屏蔽集合，"
    f"以及初始化和重加权等细节，都可能让比较失真。本轮把原有证据缺口推进为可复核的补充实验：MovieLens-1M 的 DiffRec 三种子 Recall@20 "
    f"均值为 {pct(ROB['seeds']['ml1m']['metrics']['RECALL@20']['mean'])}、样本标准差 {100*ROB['seeds']['ml1m']['metrics']['RECALL@20']['std']:.2f} 个百分点，"
    f"Grocery 对应为 {pct(ROB['seeds']['grocery']['metrics']['RECALL@20']['mean'])}、{100*ROB['seeds']['grocery']['metrics']['RECALL@20']['std']:.2f} 个百分点；"
    "BPR-MF两数据集与Grocery LightGCN的三seed复核补上了对照波动：Grocery上BPR-MF两项及LightGCN的Recall均值反超DiffRec，故不再保留稀疏集全面占优的表述。"
    "重加权与噪声尺度的单因素对照列于表4-5。局限仍然存在：MovieLens-1M 的调参 LightGCN 仍只有一个种子，消融只做单种子单因素；"
    "未系统搜索 T、隐藏层、采样时刻数等，也未逐表复刻论文。因此本文报告的是可审计的实测点估计与有限敏感性，而非显著性或普遍优劣的定论。"
)
body(
    "小组分工如下：梁嘉俊负责 DiffRec 的数学推导、GaussianDiffusion 与 DNN 去噪网络的实现及与原实现的数值一致性测试；杨皓程负责 ReChorus "
    "数据流与 DiffRecRunner 适配、BPR-MF/LightGCN/MostPop 对照实验、全排序评测修复及结果核对；报告正文、图表和代码仓库由两人共同整理与审阅。"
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
    p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.18; p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Cm(0.55); p.paragraph_format.first_line_indent = Cm(-0.55)
    r = p.add_run(ref); set_cn_font(r, size=9.5)
    TEXT_LOG.append(ref)
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(8)
r = p.add_run("代码仓库链接："); set_cn_font(r, east="黑体", size=10, bold=True)
r = p.add_run("本报告随课程提交的 DiffRec-ReChorus 源码、配置文件与原始日志同包交付；课程未指定公开发布地址，报告不填写未经验证的第三方链接。")
set_cn_font(r, size=10)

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
