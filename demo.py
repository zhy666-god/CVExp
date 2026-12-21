"""Interactive classroom demo. Run with no arguments for the menu."""

import argparse
import html
import json
import webbrowser
from pathlib import Path

from labs import ROOT, FILES, load, filters, lanes, digits, bikes, scaled

LABS = [
    (
        "图像滤波与特征提取",
        filters,
        [
            ("输入图像", "input.jpg"),
            ("Sobel 双方向梯度幅值", "sobel.png"),
            ("给定卷积核的有符号响应（灰色为零）", "kernel.png"),
            ("RGB 三通道颜色直方图", "histogram.png"),
            ("局部二值模式编码图", "lbp.png"),
        ],
    ),
    (
        "霍夫变换车道线检测",
        lanes,
        [
            ("输入图像", "input.jpg"),
            ("道路区域内的标线候选边缘", "edges.png"),
            ("检测到的车道边界", "lanes.jpg"),
        ],
    ),
    (
        "手写学号识别",
        digits,
        [
            ("输入图像", "input.jpg"),
            ("分割并居中后的数字", "patches.png"),
            ("逐位预测", "digits.jpg"),
        ],
    ),
    (
        "校园共享单车检测",
        bikes,
        [("输入图像", "input.jpg"), ("自行车检测框及编号", "bikes.jpg")],
    ),
]


def run(number, show):
    title, operation, figures = LABS[number - 1]
    print(f"正在运行实验 {number} · {title}", flush=True)
    im = load(number - 1)
    out = ROOT / "results" / str(number)
    out.mkdir(parents=True, exist_ok=True)
    if number != 1:
        scaled(im, 1400).save(out / "input.jpg", quality=90)
    if number >= 3:
        import torch

        torch.set_num_threads(4)
    result = operation(im, out)
    summary = {"输入": FILES[number - 1], "原图宽高": list(im.size), **result}
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    (out / "result.json").write_text(summary_text, encoding="utf-8")
    gallery = "".join(
        f'<figure><figcaption>{label}</figcaption><a href="{file}"><img src="{file}" alt="{label}"></a></figure>'
        for label, file in figures
    )
    headline = (
        f'学号 {result["学号"]}'
        if number == 3
        else (
            f'检测到 {result["检测框数"]} 个自行车框'
            if number == 4
            else (
                f'检测到 {len(result["车道边界"])} 条边界'
                if number == 2
                else "Sobel、方向卷积、RGB 直方图与 LBP 纹理"
            )
        )
    )
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{title}</title>
<style>*{{box-sizing:border-box}}body{{margin:2rem auto;padding:0 1rem;max-width:1200px;font:16px/1.55 system-ui;color:#172a38;background:#f6f8fa}}h1{{margin:0}}.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr));gap:16px}}figure,pre{{margin:0;background:white;border:1px solid #c9d4d9;border-radius:8px;padding:12px}}figcaption{{font-weight:600;margin-bottom:8px}}img{{width:100%;height:clamp(160px,43vh,430px);object-fit:contain}}pre{{overflow:auto}}</style>
<main><small>机器视觉课程 · 实验 {number}</small><h1>{title}</h1><p>{headline}</p><section class="gallery">{gallery}</section><h2>运行数据</h2><pre>{html.escape(summary_text)}</pre></main></html>"""
    page_path = out / "index.html"
    page_path.write_text(page, encoding="utf-8")
    print(headline, "\n结果文件夹", out, flush=True)
    if show:
        webbrowser.open(page_path.as_uri())


def main():
    parser = argparse.ArgumentParser(description="机器视觉课程实验演示")
    parser.add_argument("experiment", nargs="?", choices=["1", "2", "3", "4", "all"])
    parser.add_argument("--no-open", action="store_true", help="保存结果，不启动浏览器")
    args = parser.parse_args()
    if args.experiment:
        for n in range(1, 5) if args.experiment == "all" else [int(args.experiment)]:
            run(n, not args.no_open)
        return
    while True:
        print(
            "\n机器视觉课程实验\n"
            + "\n".join(f"{i}  {lab[0]}" for i, lab in enumerate(LABS, 1))
            + "\n0  退出"
        )
        choice = input("请输入实验编号：").strip()
        if choice == "0":
            break
        if choice in ("1", "2", "3", "4"):
            run(int(choice), not args.no_open)
        else:
            print("请输入 0 到 4 之间的编号。")


if __name__ == "__main__":
    main()
