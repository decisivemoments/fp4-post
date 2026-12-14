"""Small, dependency-free chart for the offline K sweep."""
import csv
import sys
from pathlib import Path

folder = Path(sys.argv[1])
with (folder / "fixed_width_summary.csv").open() as file:
    data = {(r["group"], r["mode"]): r for r in csv.DictReader(file)}

series = ["fixed", "bias8", "bias16", "bias32", "bias64", "bias128", "all"]
models = ["Qwen2.5-0.5B-Instruct", "Qwen3-0.6B-Base", "Qwen2.5-Math-1.5B",
          "Qwen3-1.7B-Base", "Qwen3-4B", "Qwen2.5-Math-7B", "Qwen3-0.6B"]
ink, accent, grey = "#162f44", "#006e68", "#506779"
parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="900" viewBox="0 0 1100 900">',
         '<rect width="1100" height="900" fill="white"/>',
         '<g font-family="Helvetica Neue, PingFang SC, Noto Sans CJK SC, sans-serif">']


def label(x, y, text, size=17, color=ink, bold=False, center=False):
    anchor = "middle" if center else "start"
    weight = 650 if bold else 400
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" fill="{color}">{text}</text>')


def rect(x, y, w, h, fill, radius=3):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')


def x_at(i):
    return 351+109*i


label(45, 52, "固定 Amax 后，保留多少个均值通道？", 29, bold=True)
label(45, 86, "Native NVFP4   /   直接量化权重   /   离线校准   /   三个输入域   /   K = 0 仅固定 Amax", 16, grey)
label(45, 141, "保留的均值能量", 21, bold=True)
label(45, 172, "原六模型各层代表投影", 16, grey)
label(45, 197, "的中位数，越高越好", 16, grey)
for i, k in enumerate(series):
    x = x_at(i)
    pct = 100*float(data["original_six", k]["energy_median"])
    rect(x-31, 139, 62, 131, "#eff4f6")
    rect(x-31, 270-1.31*pct, 62, 1.31*pct, accent)
    label(x, 260-1.31*pct, f"{pct:.1f}%", 16, ink, True, True)
    label(x, 297, ["0", "8", "16", "32", "64", "128", "全部"][i], 17, ink, True, True)
label(45, 297, "通道数 K", 17, bold=True)
rect(45, 326, 1005, 1, "#cfdae1")
label(45, 368, "Decode 对 BF16 的 log-prob 平均绝对误差，相对 K = 0 的变化", 21, bold=True)
label(45, 397, "各模型取三个域的配对变化中位数。绿色为误差下降，橙色为误差上升。", 16, grey)
for j, name in enumerate(models[:6]+["original_six", models[-1]]):
    y = 416 + 48*j + (10 if j == 7 else 0)
    if j == 7:
        rect(45, y-9, 1005, 1, "#cfdae1")
    title = "原六模型合计（18 组）" if j == 6 else name
    if j == 7:
        title += "（非 Base 扩展）"
    label(45, y+27, title, 17, ink, j == 6)
    for i, k in enumerate(series):
        v = 100*(float(data[name, k]["decode_over_fixed"])-1)
        x = x_at(i)
        bg, fg = ("#d4f1e9", accent) if v < 0 else ("#ffebd9", "#8b3e0b")
        if i == 0 or abs(v) < .05:
            bg, fg = "#f0f4f7", grey
        rect(x-51, y, 102, 42, bg)
        label(x, y+27, f"{v:+.1f}%" if abs(v) >= .05 else "0.0%", 17, fg, j == 6, True)
label(45, 861, "同一批 BF16 冻结轨迹，按模型和域等权汇总。误差降低不能直接推断自由生成正答率。", 16, grey)
parts.append("</g></svg>")
(folder/"fixed_width.svg").write_text("\n".join(parts)+"\n")
