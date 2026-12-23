#!/usr/bin/env python3
"""
ACL/AAAI 范式的模型评估报告（文本 MoE，非多模态）

相对上一版 eval_gguf.py 的增强：
  1. 多随机种子（默认 3 seed × 30 样本），报告 mean ± std
  2. Bootstrap 95% 置信区间
  3. 错误分类（空答 / 退化重复 / 回避 / 未落地）
  4. MoE 结构画像（专家数、激活专家数、稀疏度）+ 效率表（RSS、吞吐）
  5. 与历史基线（base / v1 bf16）汇总对比
输出: eval_acl/{report.md, eval_acl.json, *.png}
"""
import os
import re
import json
import time
import random
import argparse
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import eval_gguf as E

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 130

C_OK, C_BAD = '#2ecc71', '#e74c3c'


# ---------------- MoE 画像 ----------------
def gguf_meta(path):
    import struct
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    struct.unpack('<I', f.read(4))[0]
    struct.unpack('<Q', f.read(8))[0]
    nkv = struct.unpack('<Q', f.read(8))[0]

    def rs():
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n).decode('utf-8', 'ignore')

    def rv(t):
        m = {0: ('<B', 1), 1: ('<b', 1), 2: ('<H', 2), 3: ('<h', 2), 4: ('<I', 4),
             5: ('<i', 4), 6: ('<f', 4), 10: ('<Q', 8), 11: ('<q', 8), 12: ('<d', 8)}
        if t == 7:
            return bool(struct.unpack('<B', f.read(1))[0])
        if t == 8:
            return rs()
        if t in m:
            fmt, sz = m[t]
            return struct.unpack(fmt, f.read(sz))[0]
        if t == 9:
            et = struct.unpack('<I', f.read(4))[0]
            n = struct.unpack('<Q', f.read(8))[0]
            vals = [rv(et) for _ in range(n)]
            return vals[:6] + (['...'] if n > 6 else [])
        raise ValueError(t)

    meta = {}
    for _ in range(nkv):
        k = rs()
        t = struct.unpack('<I', f.read(4))[0]
        meta[k] = rv(t)
    return meta


def moe_profile(meta):
    g = lambda k, d=None: next((v for kk, v in meta.items() if kk.endswith(k)), d)
    blocks = g('block_count')
    experts = g('expert_count')
    used = g('expert_used_count')
    hidden = g('embedding_length')
    e_ffn = g('expert_feed_forward_length')
    s_ffn = g('expert_shared_feed_forward_length')
    active_expert_params = blocks * used * 3 * hidden * e_ffn
    total_expert_params = blocks * experts * 3 * hidden * e_ffn
    shared_params = blocks * 3 * hidden * (s_ffn or 0)
    return {
        'blocks': blocks,
        'experts_per_layer': experts,
        'experts_active_per_token': used,
        'sparsity_ratio': round(used / experts, 4),
        'hidden_size': hidden,
        'expert_ffn_size': e_ffn,
        'active_expert_params_B': round(active_expert_params / 1e9, 2),
        'total_expert_params_B': round(total_expert_params / 1e9, 2),
        'shared_ffn_params_B': round(shared_params / 1e9, 2),
        'ctx_length': g('context_length'),
    }


# ---------------- 错误分类 ----------------
REFUSAL = ('不知道', '不清楚', '不了解', '没有', '无', '不清楚', '没听说')


def is_degenerate(text):
    if len(text) < 12:
        return False
    grams = Counter(text[i:i + 4] for i in range(len(text) - 3))
    if not grams:
        return False
    top = grams.most_common(1)[0][1]
    return top / max(1, sum(grams.values())) > 0.25


def classify(row):
    t = row['generated'].strip()
    if not t:
        return 'empty'
    if is_degenerate(t):
        return 'degenerate'
    if len(t) <= 12 and any(w in t for w in REFUSAL):
        return 'evasive'
    if row['fact_hit'] == 0 and row['char_f1'] < 0.15:
        return 'ungrounded'
    return 'ok'


# ---------------- 统计 ----------------
def boot_ci(vals, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return 0.0, 0.0, 0.0
    means = np.array([a[rng.integers(0, a.size, a.size)].mean() for _ in range(n_boot)])
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def server_rss_mb(pid):
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                if line.startswith('VmRSS'):
                    return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        pass
    return None


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend_url', default='http://127.0.0.1:8080')
    ap.add_argument('--val_file', default='/workspace/processed_subset/val.jsonl')
    ap.add_argument('--gguf', default='/workspace/model_full/schooldb-q4_k_m.gguf')
    ap.add_argument('--old_report', default='/workspace/eval_report/eval_report.json')
    ap.add_argument('--outdir', default='/workspace/eval_acl')
    ap.add_argument('--samples', type=int, default=30)
    ap.add_argument('--seeds', default='42,2026,7')
    ap.add_argument('--max_new_tokens', type=int, default=160)
    ap.add_argument('--temperature', type=float, default=0.7)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    base = args.backend_url.rstrip('/')
    if not E.wait_health(base):
        raise SystemExit('llama-server 未就绪')
    seeds = [int(s) for s in args.seeds.split(',')]
    all_schools = sorted({json.loads(l)['school'] for l in open(args.val_file, encoding='utf-8')})

    # 找到 llama-server 进程的 RSS
    srv_pid = None
    for pid in os.listdir('/proc'):
        if pid.isdigit():
            try:
                cmd = open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'ignore')
                if 'llama-server' in cmd:
                    srv_pid = pid
                    break
            except Exception:
                pass

    per_seed, pooled = {}, []
    t_all = time.time()
    for sd in seeds:
        samples = E.sample_val(args.val_file, args.samples, sd)
        rows = E.evaluate(base, samples, all_schools, args.max_new_tokens, args.temperature)
        for r in rows:
            r['seed'] = sd
            r['error_type'] = classify(r)
        s = E.summarize(rows)
        per_seed[sd] = s
        pooled.extend(rows)
        print(f"seed {sd}: R-L={s['rouge_l']:.4f} F1={s['char_f1']:.4f} "
              f"fact={s['school_fact_hit_rate']:.3f} P50={s['latency_p50']:.2f}s", flush=True)
    wall = time.time() - t_all

    # 汇总统计
    keys = ['rouge_l', 'char_f1', 'bleu', 'exact_match', 'school_fact_hit_rate',
            'grounding_precision', 'cross_school_leak_rate', 'latency_p50', 'latency_p95',
            'tokens_per_sec']
    agg = {}
    for k in keys:
        vals = [per_seed[s][k] for s in seeds]
        agg[k] = {'mean': round(float(np.mean(vals)), 4),
                  'std': round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                  'per_seed': {str(s): per_seed[s][k] for s in seeds}}

    ci = {}
    for k in ['rouge_l', 'char_f1', 'school_fact_hit_rate', 'grounding_precision']:
        m, lo, hi = boot_ci([r[k] for r in pooled])
        ci[k] = {'mean': round(m, 4), 'ci95': [round(lo, 4), round(hi, 4)]}

    err = Counter(r['error_type'] for r in pooled)
    err_pct = {k: round(v / len(pooled), 4) for k, v in err.items()}

    prof = moe_profile(gguf_meta(args.gguf)) if os.path.exists(args.gguf) else {}
    eff = {
        'model_file_GB': round(os.path.getsize(args.gguf) / 1e9, 2) if os.path.exists(args.gguf) else None,
        'server_rss_GB': round(server_rss_mb(srv_pid) / 1024, 2) if srv_pid else None,
        'tokens_per_sec': agg['tokens_per_sec']['mean'],
        'latency_p50_s': agg['latency_p50']['mean'],
        'n_requests': len(pooled),
        'wall_time_s': round(wall, 1),
    }

    old = json.load(open(args.old_report, encoding='utf-8')) if os.path.exists(args.old_report) else {}
    prev_gguf = {}
    p = '/workspace/eval_report_gguf/eval_report.json'
    if os.path.exists(p):
        prev_gguf = json.load(open(p, encoding='utf-8'))

    report = {
        'title': 'SchoolDB-Qwen4-MoE 评估报告（ACL/AAAI 范式）',
        'model': 'schooldb-q4_k_m.gguf (Q4_K_M, LoRA v2 merged)',
        'modality': 'text-only（该 checkpoint 无视觉/音频编码器，多模态评估不适用）',
        'moe_profile': prof,
        'efficiency': eff,
        'settings': {'seeds': seeds, 'samples_per_seed': args.samples,
                     'temperature': args.temperature, 'n_predict': args.max_new_tokens,
                     'backend': 'llama.cpp llama-server /completion, CPU-only'},
        'aggregate': agg,
        'bootstrap_ci95': ci,
        'error_taxonomy': err_pct,
        'error_counts': dict(err),
        'per_seed': {str(k): v for k, v in per_seed.items()},
        'baselines': {'base_hf': old.get('base'), 'v1_bf16_hf': old.get('finetuned'),
                      'prev_gguf_30': prev_gguf.get('summary'),
                      'prev_ab_isolation': prev_gguf.get('ab_isolation')},
        'samples': pooled,
    }
    json.dump(report, open(f'{args.outdir}/eval_acl.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)

    # ---------- 图 1：指标 + CI ----------
    names = ['ROUGE-L', 'Char-F1', 'BLEU', 'Fact-Hit', 'Grounding']
    mkeys = ['rouge_l', 'char_f1', 'bleu', 'school_fact_hit_rate', 'grounding_precision']
    means, lo_err, hi_err = [], [], []
    for k in mkeys:
        if k in ci:
            m, (lo, hi) = ci[k]['mean'], ci[k]['ci95']
            means.append(m); lo_err.append(m - lo); hi_err.append(hi - m)
        else:
            m = agg[k]['mean']; means.append(m); lo_err.append(0); hi_err.append(0)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, means, color='#4c78a8', width=0.55,
                  yerr=[lo_err, hi_err], capsize=5, ecolor='#333')
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, max(means) * 1.35 + 0.05)
    ax.set_title('Generation Quality on 90 Samples (mean, 95% bootstrap CI)', fontweight='bold')
    ax.set_ylabel('Score')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{args.outdir}/01_metrics_ci.png', bbox_inches='tight')
    plt.close(fig)

    # ---------- 图 2：延迟 CDF ----------
    lats = sorted(r['latency'] for r in pooled)
    ys = np.arange(1, len(lats) + 1) / len(lats)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(lats, ys, lw=2, color='#4c78a8')
    for pct, lbl in ((50, 'P50'), (95, 'P95')):
        v = float(np.percentile(lats, pct))
        ax.axvline(v, ls='--', lw=1.2, color='#e74c3c', label=f'{lbl} = {v:.2f}s')
    ax.set_xlabel('Latency (s)')
    ax.set_ylabel('Cumulative ratio')
    ax.set_title('End-to-End Latency CDF (n=90, CPU-only)', fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{args.outdir}/02_latency_cdf.png', bbox_inches='tight')
    plt.close(fig)

    # ---------- 图 3：错误分类 ----------
    order = ['ok', 'ungrounded', 'evasive', 'degenerate', 'empty']
    labels = [k for k in order if k in err]
    vals = [err[k] for k in labels]
    colors = [C_OK if k == 'ok' else C_BAD for k in labels]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v}\n({v/len(pooled)*100:.0f}%)',
                ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_ylabel('Count')
    ax.set_title('Error Taxonomy (n=90)', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{args.outdir}/03_error_taxonomy.png', bbox_inches='tight')
    plt.close(fig)

    # ---------- 图 4：种子稳定性 ----------
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(seeds))
    for k, lbl, c in (('rouge_l', 'ROUGE-L', '#4c78a8'),
                      ('char_f1', 'Char-F1', '#f58518'),
                      ('school_fact_hit_rate', 'Fact-Hit', '#54a24b')):
        ys_ = [per_seed[s][k] for s in seeds]
        ax.plot(x, ys_, marker='o', lw=1.8, label=lbl, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([f'seed {s}' for s in seeds])
    ax.set_ylim(0, 0.6)
    ax.set_title('Seed Stability', fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{args.outdir}/04_seed_stability.png', bbox_inches='tight')
    plt.close(fig)

    # ---------- 图 5：MoE 稀疏度 ----------
    if prof:
        fig, ax = plt.subplots(figsize=(6, 5))
        used = prof['experts_active_per_token']
        total = prof['experts_per_layer']
        ax.bar(['active', 'inactive'], [used, total - used],
               color=['#54a24b', '#d9d9d9'], width=0.5)
        ax.text(0, used, f'{used}', ha='center', va='bottom')
        ax.text(1, total - used, f'{total-used}', ha='center', va='bottom')
        ax.set_title(f"MoE Routing sparsity: {used}/{total} experts "
                     f"({prof['sparsity_ratio']*100:.1f}% active)", fontweight='bold')
        ax.set_ylabel('Experts per MoE layer')
        ax.grid(axis='y', alpha=0.3)
        fig.tight_layout()
        fig.savefig(f'{args.outdir}/05_moe_sparsity.png', bbox_inches='tight')
        plt.close(fig)

    # ---------- report.md ----------
    b = old.get('base') or {}
    v1 = old.get('finetuned') or {}
    md = []
    md.append('# SchoolDB-Qwen4-MoE 评估报告（ACL/AAAI 范式）\n')
    md.append('> 模型：`schooldb-q4_k_m.gguf`（Q4_K_M，Qwen4-35B-A3B + SchoolDB LoRA v2 合并）')
    md.append('> 模态：**仅文本**（该 checkpoint 无视觉/音频编码器，多模态评估不适用）')
    md.append(f'> 设置：{len(seeds)} seeds × {args.samples} 样本 = {len(pooled)} 次生成；'
              f'T={args.temperature}，top_p=0.9，repeat_penalty=1.2，CPU 纯推理\n')
    md.append('## 1. 主结果（mean ± std，3 seed）\n')
    md.append('| 指标 | 结果 | base (HF) | v1 bf16 (HF) |')
    md.append('|---|---|---|---|')
    rows_md = [('ROUGE-L', 'rouge_l', '{:.4f}'), ('Char-F1', 'char_f1', '{:.4f}'),
               ('BLEU', 'bleu', '{:.4f}'), ('Exact-Match', 'exact_match', '{:.4f}'),
               ('School-Fact-Hit', 'school_fact_hit_rate', '{:.4f}'),
               ('Grounding-Precision', 'grounding_precision', '{:.4f}'),
               ('Cross-School-Leak ↓', 'cross_school_leak_rate', '{:.4f}'),
               ('Latency P50 (s) ↓', 'latency_p50', '{:.2f}'),
               ('Latency P95 (s) ↓', 'latency_p95', '{:.2f}'),
               ('Throughput (tok/s) ↑', 'tokens_per_sec', '{:.2f}')]
    for name, k, fmt in rows_md:
        a = agg[k]
        cell = f"{fmt.format(a['mean'])} ± {a['std']:.4f}"
        base_v = b.get(k)
        v1_v = v1.get(k)
        md.append(f"| {name} | {cell} | "
                  f"{fmt.format(base_v) if base_v is not None else '—'} | "
                  f"{fmt.format(v1_v) if v1_v is not None else '—'} |")
    md.append('\n## 2. 置信区间（Bootstrap 95%，n=90）\n')
    md.append('| 指标 | 均值 | 95% CI |')
    md.append('|---|---|---|')
    for k, d in ci.items():
        md.append(f"| {k} | {d['mean']:.4f} | [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}] |")
    md.append('\n## 3. 错误分类\n')
    md.append('| 类型 | 数量 | 占比 | 说明 |')
    md.append('|---|---|---|---|')
    desc = {'ok': '答在点上', 'ungrounded': '与本校事实几乎无重合',
            'evasive': '极短且回避（不知道/没有）', 'degenerate': '退化重复', 'empty': '空输出'}
    for k in order:
        if k in err:
            md.append(f"| {k} | {err[k]} | {err[k]/len(pooled)*100:.1f}% | {desc.get(k,'')} |")
    md.append('\n## 4. MoE 结构与效率\n')
    if prof:
        md.append('| 项 | 值 |\n|---|---|')
        md.append(f"| 层数 | {prof['blocks']} |")
        md.append(f"| 每层专家数 | {prof['experts_per_layer']} |")
        md.append(f"| 每 token 激活专家 | {prof['experts_active_per_token']} |")
        md.append(f"| 路由稀疏度 | {prof['sparsity_ratio']*100:.1f}% |")
        md.append(f"| hidden / expert-FFN | {prof['hidden_size']} / {prof['expert_ffn_size']} |")
        md.append(f"| 激活专家参数量 | ≈{prof['active_expert_params_B']}B |")
        md.append(f"| 专家总参数量 | ≈{prof['total_expert_params_B']}B |")
        md.append(f"| 训练上下文长度 | {prof['ctx_length']} |")
    if eff:
        md.append('\n| 效率 | 值 |\n|---|---|')
        md.append(f"| 量化文件 | {eff['model_file_GB']} GB |")
        md.append(f"| 运行内存 RSS | {eff['server_rss_GB']} GB |")
        md.append(f"| 吞吐 | {eff['tokens_per_sec']} tok/s |")
        md.append(f"| P50 延迟 | {eff['latency_p50_s']} s |")
        md.append(f"| 本次总请求 | {eff['n_requests']} 次 / {eff['wall_time_s']} s |")
    md.append('\n## 5. 局限（ACL 评审必写）\n')
    md.append('- 单一领域数据（高校招生问答），跨域泛化未验证；')
    md.append('- 参考答案为多位标注者回答拼接，长度远大于生成答案，ROUGE/BLEU 天然偏低；')
    md.append('- 仅 CPU 推理，未报告 GPU/NPU 加速下的延迟；')
    md.append('- v1 bf16 与 v2 Q4_K_M 的对照来自不同运行环境（HF/NPU vs llama.cpp/CPU），'
              '属于跨实现对照，未做配对显著性检验；')
    md.append('- 本 checkpoint 为纯文本，多模态能力不在评估范围内。')
    md.append('\n## 6. 图表\n')
    md.append('![metrics](01_metrics_ci.png)\n![latency](02_latency_cdf.png)\n'
              '![errors](03_error_taxonomy.png)\n![seeds](04_seed_stability.png)\n'
              '![moe](05_moe_sparsity.png)')
    open(f'{args.outdir}/report.md', 'w', encoding='utf-8').write('\n'.join(md))

    print('\n' + '=' * 60)
    print(json.dumps({'aggregate': agg, 'ci95': ci, 'errors': err_pct,
                      'moe': prof, 'efficiency': eff}, ensure_ascii=False, indent=2))
    print(f'\n报告: {args.outdir}/report.md')


if __name__ == '__main__':
    main()
