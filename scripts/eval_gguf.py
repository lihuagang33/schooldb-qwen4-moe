#!/usr/bin/env python3
"""
交付物评估：对 GGUF（llama-server 后端）跑 val 抽样，输出指标 + 图表
指标:
  1. ROUGE-L / BLEU / Char-F1 / Exact-Match   生成质量
  2. School-Fact-Hit                           答案是否命中本校自身事实（修复旧指标）
  3. Cross-School-Leak                         答案是否出现他校信息（学校隔离泄漏）
  4. Latency P50/P95 + tokens/s                性能

旧指标 school_recognition_rate 作废原因：只判"生成里有没有校名前 3 字"，
长报告复述校名即得 1.0、短答得 0.0，完全反向。现改为事实命中 + 泄漏双判据。

输出: /workspace/eval_report_gguf/eval_report.json + PNG
"""
import os
import re
import json
import time
import math
import random
import difflib
import argparse
from collections import Counter

import numpy as np
import requests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120

FACT_SEP = re.compile(r'[；;，,。！!？?\n]+')


# ---------------- prompt ----------------
def build_prompt(system, user):
    """与训练数据逐字一致的原始 prompt（含 Reasoning effort 块 + 空 think 块）"""
    return (
        '<|im_start|>system\n'
        'Reasoning effort is set to off.<|im_end|>\n'
        f'<|im_start|>system\n{system}<|im_end|>\n'
        f'<|im_start|>user\n{user}<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>'
    )


def strip_think(text):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return text.replace('<think>', '').replace('</think>', '').strip()


# ---------------- 文本指标 ----------------
def rouge_l(pred, ref):
    a, b = list(pred), list(ref)
    if not a or not b:
        return 0.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    lcs = sum(bl.size for bl in sm.get_matching_blocks())
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def char_f1(pred, ref):
    p = ''.join(pred.split())
    r = ''.join(ref.split())
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred, ref):
    return 1.0 if ''.join(pred.split()) == ''.join(ref.split()) else 0.0


def grounding_precision(pred, ref):
    """答案中有多少比例能在本校参考答案里找到依据（LCS / len(pred)）"""
    a, b = list(pred), list(ref)
    if not a or not b:
        return 0.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    lcs = sum(bl.size for bl in sm.get_matching_blocks())
    return lcs / len(a)


def bleu_score(preds, refs):
    try:
        import sacrebleu
        return float(sacrebleu.corpus_bleu(preds, [refs], tokenize='zh').score) / 100.0
    except Exception:
        return 0.0


# ---------------- 学校事实/隔离判据 ----------------
def bigrams(s):
    s = ''.join(s.split())
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def fact_units(ref):
    """把参考答案切成事实单元，过滤纯语气/过短项"""
    units = [u.strip(' 　') for u in FACT_SEP.split(ref)]
    units = [u for u in units if len(u) >= 2]
    return units or [ref.strip()]


def fact_hit(pred, ref, thresh=0.5):
    """答案是否覆盖了本校参考答案中至少一个事实单元（>=thresh 的字符二元组）"""
    if not pred.strip():
        return 0.0
    pb = bigrams(pred)
    best = 0.0
    for u in fact_units(ref):
        ub = bigrams(u)
        if not ub:
            continue
        best = max(best, len(ub & pb) / len(ub))
        if best >= thresh:
            return 1.0
    return 0.0


def school_core(name):
    for suf in ('大学', '学院', '学校', '校区'):
        if name.endswith(suf):
            return name[:-len(suf)]
    return name


def leak_count(pred, own_school, all_schools):
    """答案里提到别的学校（完整校名或 >=3 字核心名）即视为跨校泄漏"""
    hits = []
    own_core = school_core(own_school)
    for s in all_schools:
        if s == own_school:
            continue
        core = school_core(s)
        # 完整校名最容易判断
        if s in pred:
            hits.append(s)
            continue
        # 核心名（如"东北"）容易与地名撞车，要求 >=3 字且不是本校核心名子串
        if len(core) >= 3 and core in pred and core not in own_core:
            hits.append(core)
    return hits


# ---------------- llama-server ----------------
def wait_health(base, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(f'{base}/health', timeout=5)
            if r.ok and r.json().get('status') in ('ok', 'no slot available'):
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def complete(base, prompt, n_predict, temperature, timeout=300):
    payload = {
        'prompt': prompt,
        'n_predict': n_predict,
        'temperature': temperature,
        'top_p': 0.9,
        'repeat_penalty': 1.2,
        'stop': ['<|im_end|>'],
        'stream': False,
        'cache_prompt': False,
    }
    t0 = time.time()
    r = requests.post(f'{base}/completion', json=payload, timeout=timeout)
    r.raise_for_status()
    d = r.json()
    lat = time.time() - t0
    return strip_think(d.get('content') or ''), lat, d.get('tokens_predicted', 0), d.get('tokens_evaluated', 0)


# ---------------- 抽样 ----------------
def sample_val(path, n, seed=42):
    rows = [json.loads(l) for l in open(path, encoding='utf-8')]
    by_school = {}
    for r in rows:
        by_school.setdefault(r['school'], []).append(r)
    rng = random.Random(seed)
    schools = sorted(by_school)
    rng.shuffle(schools)
    picked, i = [], 0
    # 轮转抽样，保证学校尽量分散
    while len(picked) < n and i < n * 5:
        for s in schools:
            if len(picked) >= n:
                break
            pool = by_school[s]
            if pool:
                picked.append(pool.pop(rng.randrange(len(pool))))
            i += 1
    return picked


# ---------------- 评估 ----------------
def evaluate(base, samples, all_schools, max_new_tokens, temperature):
    out = []
    for k, s in enumerate(samples, 1):
        msgs = s['messages']
        system, user, ref = msgs[0]['content'], msgs[1]['content'], msgs[2]['content']
        school = s['school']
        prompt = build_prompt(system, user)
        text, lat, ntok, nprompt = complete(base, prompt, max_new_tokens, temperature)
        leaks = leak_count(text, school, all_schools)
        row = {
            'school': school,
            'question': user.split(']', 1)[-1].strip()[:80],
            'reference': ref[:300],
            'generated': text[:300],
            'rouge_l': round(rouge_l(text, ref), 4),
            'char_f1': round(char_f1(text, ref), 4),
            'em': exact_match(text, ref),
            'fact_hit': fact_hit(text, ref),
            'grounding': round(grounding_precision(text, ref), 4),
            'leak': 1.0 if leaks else 0.0,
            'leak_schools': leaks,
            'latency': round(lat, 3),
            'n_new_tokens': int(ntok),
            'n_prompt_tokens': int(nprompt),
        }
        out.append(row)
        print(f"[{k}/{len(samples)}] {school} | R-L={row['rouge_l']:.3f} "
              f"F1={row['char_f1']:.3f} fact={row['fact_hit']:.0f} leak={row['leak']:.0f} "
              f"{lat:.2f}s {ntok}tok | {text[:50]!r}", flush=True)
    return out


def summarize(rows):
    lats = [r['latency'] for r in rows]
    toks = [r['n_new_tokens'] for r in rows]
    return {
        'n_samples': len(rows),
        'rouge_l': round(float(np.mean([r['rouge_l'] for r in rows])), 4),
        'char_f1': round(float(np.mean([r['char_f1'] for r in rows])), 4),
        'exact_match': round(float(np.mean([r['em'] for r in rows])), 4),
        'bleu': round(bleu_score([r['generated'] for r in rows], [r['reference'] for r in rows]), 4),
        'school_fact_hit_rate': round(float(np.mean([r['fact_hit'] for r in rows])), 4),
        'grounding_precision': round(float(np.mean([r.get('grounding', 0) for r in rows])), 4),
        'cross_school_leak_rate': round(float(np.mean([r['leak'] for r in rows])), 4),
        'latency_mean': round(float(np.mean(lats)), 3),
        'latency_p50': round(float(np.percentile(lats, 50)), 3),
        'latency_p95': round(float(np.percentile(lats, 95)), 3),
        'tokens_per_sec': round(float(sum(toks) / max(1e-6, sum(lats))), 2),
        'latencies': [round(x, 3) for x in lats],
    }


def legacy_metrics(samples, all_schools):
    """对旧 HF 评估里保存的样本重算同一套事实/泄漏判据（旧指标不可比）"""
    if not samples:
        return None
    rows = []
    for s in samples:
        gen, ref, school = s.get('generated', ''), s.get('reference', ''), s.get('school', '')
        rows.append({
            'fact_hit': fact_hit(gen, ref),
            'grounding': grounding_precision(gen, ref),
            'leak': 1.0 if leak_count(gen, school, all_schools) else 0.0,
            'rouge_l': rouge_l(gen, ref),
            'char_f1': char_f1(gen, ref),
        })
    return {
        'n_samples': len(rows),
        'school_fact_hit_rate': round(float(np.mean([r['fact_hit'] for r in rows])), 4),
        'grounding_precision': round(float(np.mean([r['grounding'] for r in rows])), 4),
        'cross_school_leak_rate': round(float(np.mean([r['leak'] for r in rows])), 4),
        'rouge_l': round(float(np.mean([r['rouge_l'] for r in rows])), 4),
        'char_f1': round(float(np.mean([r['char_f1'] for r in rows])), 4),
    }


# ---------------- 图表 ----------------
def plot_quality(gguf, old_ft, outdir):
    metrics = ['rouge_l', 'bleu', 'char_f1', 'exact_match']
    names = ['ROUGE-L', 'BLEU', 'Char-F1', 'Exact-Match']
    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    if old_ft:
        ax.bar(x - w / 2, [old_ft.get(k, 0) or 0 for k in metrics], w,
               label='v1 bf16 (HF, n=30)', color='#3498db')
    ax.bar(x + w / 2, [gguf[k] for k in metrics], w,
           label=f"v2 Q4_K_M (GGUF, n={gguf['n_samples']})", color='#e74c3c')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title('Generation Quality: v1 bf16 vs v2 Q4_K_M', fontweight='bold')
    ax.set_ylabel('Score')
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    for i, k in enumerate(metrics):
        off = w / 2 if old_ft else 0
        ax.text(i + off, gguf[k], f'{gguf[k]:.3f}', ha='center', va='bottom', fontsize=9)
        if old_ft:
            ax.text(i - w / 2, old_ft.get(k, 0) or 0, f'{old_ft.get(k,0):.3f}',
                    ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{outdir}/01_quality.png', bbox_inches='tight')
    plt.close(fig)


def plot_isolation(gguf, old_ft, old_base, outdir):
    labels, fact, leak = [], [], []
    for name, d in (('Base', old_base), ('v1 bf16', old_ft), ('v2 Q4_K_M', gguf)):
        if d and 'school_fact_hit_rate' in d:
            labels.append(name)
            fact.append(d['school_fact_hit_rate'])
            leak.append(d['cross_school_leak_rate'])
    if not labels:
        return
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, fact, w, label='School-Fact-Hit (higher better)', color='#27ae60')
    ax.bar(x + w / 2, leak, w, label='Cross-School-Leak (lower better)', color='#e67e22')
    for i, (f, l) in enumerate(zip(fact, leak)):
        ax.text(i - w / 2, f, f'{f:.2f}', ha='center', va='bottom', fontsize=9)
        ax.text(i + w / 2, l, f'{l:.2f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_title('School Isolation (fixed metric)', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{outdir}/02_school_isolation.png', bbox_inches='tight')
    plt.close(fig)


def plot_latency(summary, outdir):
    lats = summary['latencies']
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(lats, bins=min(12, max(5, len(lats) // 2)), color='#5b8ff9', edgecolor='white')
    for v, c, lbl in ((summary['latency_p50'], '#27ae60', 'P50'),
                      (summary['latency_p95'], '#e74c3c', 'P95')):
        ax.axvline(v, ls='--', lw=1.4, color=c, label=f'{lbl} = {v:.2f}s')
    ax.set_title('End-to-End Latency (llama-server /completion)', fontweight='bold')
    ax.set_xlabel('Seconds')
    ax.set_ylabel('Samples')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{outdir}/03_latency.png', bbox_inches='tight')
    plt.close(fig)


# ---------------- 同题异校隔离实验 ----------------
SYS_TPL = ('你是「{school}」的专属招生咨询助手。你熟悉这所学校的专业设置、校园生活、地理位置、交通、'
           '周边配套等信息。请基于学生的问题，提供准确、友好、具体的回答。如果问题超出本校范围，请礼貌说明。')


def ab_isolation(base, samples, all_schools, n_questions, n_predict, temperature, n_other=2):
    """同一问题分别问不同学校，答案应当不同：区分率 = 1 - 平均相似度"""
    import difflib as dl
    rng = random.Random(7)
    picked = samples[:n_questions]
    others_pool = [s for s in all_schools]
    records = []
    for s in picked:
        own = s['school']
        question = s['messages'][1]['content'].split(']', 1)[-1].strip()
        cand = [x for x in others_pool if x != own]
        rng.shuffle(cand)
        schools = [own] + cand[:n_other]
        answers = {}
        for sc in schools:
            prompt = build_prompt(SYS_TPL.format(school=sc), f'[学校: {sc}] {question}')
            text, lat, ntok, _ = complete(base, prompt, n_predict, temperature)
            answers[sc] = text
        sims = []
        keys = list(answers)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                sims.append(dl.SequenceMatcher(None, answers[keys[i]], answers[keys[j]],
                                               autojunk=False).ratio())
        records.append({
            'question': question,
            'schools': schools,
            'answers': answers,
            'mean_pair_similarity': round(float(np.mean(sims)), 4) if sims else 0.0,
            'fact_hit_own': fact_hit(answers[own], s['messages'][2]['content']),
        })
        print(f"[AB] {question[:24]} | 相似度={records[-1]['mean_pair_similarity']:.3f}", flush=True)
    return {
        'n_questions': len(records),
        'n_schools_each': n_other + 1,
        'mean_pair_similarity': round(float(np.mean([r['mean_pair_similarity'] for r in records])), 4),
        'distinct_rate': round(float(np.mean([1.0 if r['mean_pair_similarity'] < 0.5 else 0.0
                                              for r in records])), 4),
        'fact_hit_own_rate': round(float(np.mean([r['fact_hit_own'] for r in records])), 4),
        'records': records,
    }


def plot_ab(ab, outdir):
    if not ab or not ab.get('records'):
        return
    labels = [f'Q{i + 1}' for i in range(len(ab['records']))]
    vals = [r['mean_pair_similarity'] for r in ab['records']]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(vals)), vals, color='#5b8ff9', width=0.6)
    ax.axhline(0.5, ls='--', lw=1.2, color='#e74c3c', label='threshold 0.5')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Mean pairwise similarity')
    ax.set_title('Same Question, Different Schools (lower = better isolation)', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{outdir}/04_ab_isolation.png', bbox_inches='tight')
    plt.close(fig)


# ---------------- main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend_url', default='http://127.0.0.1:8080')
    p.add_argument('--val_file', default='/workspace/processed_subset/val.jsonl')
    p.add_argument('--old_report', default='/workspace/eval_report/eval_report.json')
    p.add_argument('--output_dir', default='/workspace/eval_report_gguf')
    p.add_argument('--max_samples', type=int, default=30)
    p.add_argument('--max_new_tokens', type=int, default=200)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ab_questions', type=int, default=6, help='同题异校隔离实验题数，0=关闭')
    p.add_argument('--ab_new_tokens', type=int, default=120)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    base = args.backend_url.rstrip('/')
    print(f'等待 llama-server: {base}')
    if not wait_health(base):
        raise SystemExit('llama-server 未就绪，先启动后端')

    samples = sample_val(args.val_file, args.max_samples, args.seed)
    all_schools = sorted({json.loads(l)['school'] for l in open(args.val_file, encoding='utf-8')})
    print(f'抽样 {len(samples)} 条，覆盖 {len({s["school"] for s in samples})} 所学校')

    rows = evaluate(base, samples, all_schools, args.max_new_tokens, args.temperature)
    summary = summarize(rows)

    ab = None
    if args.ab_questions > 0:
        print(f'\n同题异校隔离实验：{args.ab_questions} 题 × {3} 校')
        ab = ab_isolation(base, samples, all_schools, args.ab_questions,
                          args.ab_new_tokens, args.temperature)

    old_ft = old_base = None
    old_agg = {}
    if os.path.isfile(args.old_report):
        old = json.load(open(args.old_report, encoding='utf-8'))
        old_agg = {'finetuned': old.get('finetuned'), 'base': old.get('base')}
        old_ft = legacy_metrics(old.get('finetuned_samples'), all_schools)
        old_base = legacy_metrics(old.get('base_samples'), all_schools)
        if old_agg.get('finetuned'):
            old_ft = {**old_agg['finetuned'], **(old_ft or {})}
        if old_agg.get('base'):
            old_base = {**old_agg['base'], **(old_base or {})}
        if old_ft:
            old_ft['n_samples_full'] = old_agg['finetuned']['n_samples']

    report = {
        'model': 'schooldb-q4_k_m.gguf (Q4_K_M, v2 LoRA merged)',
        'backend': 'llama.cpp llama-server /completion (CPU)',
        'val_file': args.val_file,
        'decode': {'temperature': args.temperature, 'top_p': 0.9,
                   'repeat_penalty': 1.2, 'n_predict': args.max_new_tokens},
        'summary': summary,
        'ab_isolation': ab,
        'legacy_v1_bf16': old_ft,
        'legacy_base': old_base,
        'samples': rows,
    }
    with open(f'{args.output_dir}/eval_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    plot_quality(summary, old_agg.get('finetuned'), args.output_dir)
    plot_isolation(summary, old_ft, old_base, args.output_dir)
    plot_latency(summary, args.output_dir)
    plot_ab(ab, args.output_dir)

    print('\n' + '=' * 60)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'报告: {args.output_dir}/eval_report.json')


if __name__ == '__main__':
    main()
