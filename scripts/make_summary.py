#!/usr/bin/env python3
"""汇总历史评估（base / v1 bf16 / v2 Q4_K_M）为一张总览图 + 汇总表"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 130

OLD = '/workspace/eval_report/eval_report.json'
ACL = '/workspace/eval_acl/eval_acl.json'
OUT = '/workspace/eval_summary'
GROUP_GGUF = '/workspace/eval_report_gguf/eval_report.json'


def load(p):
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}


def main():
    os.makedirs(OUT, exist_ok=True)
    old, acl = load(OLD), load(ACL)
    base, v1 = old.get('base') or {}, old.get('finetuned') or {}
    agg = acl.get('aggregate') or {}

    models = ['Base (HF)', 'v1 bf16 (HF)', 'v2 Q4_K_M (GGUF)']
    pick = lambda name, k: (v1.get(k) if name == 1 else base.get(k) if name == 0
                            else (agg.get(k) or {}).get('mean'))
    metrics = [('ROUGE-L', 'rouge_l'), ('Char-F1', 'char_f1'), ('BLEU', 'bleu')]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [1.35, 1]})

    ax = axes[0]
    x = np.arange(len(metrics))
    w = 0.26
    colors = ['#b0b0b0', '#4c78a8', '#e45756']
    for i, m in enumerate(models):
        vals = [pick(i, k) or 0 for _, k in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.3f}', ha='center',
                    va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in metrics])
    ax.set_ylim(0, 0.4)
    ax.set_title('Generation Quality: base vs v1 vs v2', fontweight='bold')
    ax.set_ylabel('Score')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    lat_base = base.get('latency_p50') or 0
    lat_v1 = v1.get('latency_p50') or 0
    lat_v2 = (agg.get('latency_p50') or {}).get('mean') or 0
    bars = ax.bar(models, [lat_base, lat_v1, lat_v2], color=colors, width=0.55)
    for b, v in zip(bars, [lat_base, lat_v1, lat_v2]):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.1f}s', ha='center',
                va='bottom', fontsize=10)
    ax.set_title('Latency P50 (lower is better)', fontweight='bold')
    ax.set_ylabel('Seconds')
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(f'{OUT}/00_overview.png', bbox_inches='tight')
    plt.close(fig)

    rows = []
    for name, k in metrics + [('School-Fact-Hit', 'school_fact_hit_rate'),
                              ('Grounding', 'grounding_precision'),
                              ('Leak ↓', 'cross_school_leak_rate'),
                              ('Latency P50 ↓', 'latency_p50')]:
        f = (lambda v: f'{v:.2f}') if 'Latency' in name else (lambda v: f'{v:.4f}')
        rows.append(f"| {name} | {f(base.get(k)) if base.get(k) is not None else '—'} "
                    f"| {f(v1.get(k)) if v1.get(k) is not None else '—'} "
                    f"| {f((agg.get(k) or {}).get('mean')) if (agg.get(k) or {}).get('mean') is not None else '—'} |")

    md = ['# 评估汇总（base / v1 bf16 / v2 Q4_K_M）\n',
          '| 指标 | Base (HF) | v1 bf16 (HF) | v2 Q4_K_M (GGUF, ACL 3-seed) |',
          '|---|---|---|---|'] + rows + [
          '',
          '> v2 列为 3 seed × 30 样本的均值；base / v1 为历史单轮 30 样本结果，',
          '> 且运行环境不同（HF/NPU vs llama.cpp/CPU），属跨实现对照。',
          '', '![overview](00_overview.png)']
    open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(md))
    print('\n'.join(md[:14]))


if __name__ == '__main__':
    main()
