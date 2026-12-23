#!/usr/bin/env python3
"""
Step 5-2: 模型评估 —— ACL/AI 领域标准指标
指标:
  1. Perplexity (PPL)               语言模型基础指标
  2. ROUGE-L                        生成重合度（LCS）
  3. BLEU (sacrebleu, zh)           生成质量
  4. Token-F1 / Exact-Match         问答对精确率
  5. School Recognition Rate        学校隔离/识别能力（小程序核心）
  6. Latency P50/P95 + 吞吐         性能指标

输出: eval_report.json + 多张 matplotlib 专业图表
升腾 NPU 版：模型 device_map 映射到 2×NPU，顺序加载避免 OOM
"""
import os
import re
import json
import time
import random
import difflib
import argparse
from collections import Counter

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120

BASE_MODEL = '/workspace/models/Qwen4-35B-A3B/models/Qwen--Qwen4-35B-A3B/snapshots/master'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', default='/workspace/merged_model/Qwen4-35B-A3B-schooldb')
    p.add_argument('--base_model', default=BASE_MODEL, help='微调前基座，用于对比')
    p.add_argument('--val_file', default='/workspace/processed_full/val_chatml.jsonl')
    p.add_argument('--train_log', default='/workspace/lora_train_planB.log')
    p.add_argument('--output_dir', default='/workspace/eval_report')
    p.add_argument('--max_samples', type=int, default=30)
    p.add_argument('--max_new_tokens', type=int, default=128)
    p.add_argument('--skip_base', action='store_true', help='跳过基座对比，省一半时间')
    return p.parse_args()


# ---------------- 指标实现 ----------------
def rouge_l(pred, ref):
    a, b = list(pred), list(ref)
    if not a or not b:
        return 0.0, 0.0, 0.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    lcs = sum(bl.size for bl in sm.get_matching_blocks())
    p = lcs / len(a)
    r = lcs / len(b)
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def char_f1(pred, ref):
    p = ''.join(pred.split())
    r = ''.join(ref.split())
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(r)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred, ref):
    return 1.0 if ''.join(pred.split()) == ''.join(ref.split()) else 0.0


def bleu_score(preds, refs):
    try:
        import sacrebleu
        return float(sacrebleu.corpus_bleu(preds, [refs], tokenize='zh').score) / 100.0
    except Exception:
        return 0.0


# ---------------- 模型加载 ----------------
def load_model(path):
    import torch_npu  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer

    npu_cnt = torch.npu.device_count()
    max_memory = {i: '55GiB' for i in range(npu_cnt)}
    max_memory['cpu'] = '4GiB'

    print(f'  加载: {path}')
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'

    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map='auto',
        max_memory=max_memory,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    return model, tok


def free_model(model):
    del model
    import gc
    gc.collect()
    try:
        torch.npu.empty_cache()
    except Exception:
        pass


# ---------------- 评估主体 ----------------
def build_prompt(tok, msgs):
    # enable_thinking=False 与训练数据格式严格一致（prompt 末尾自动补 <think></think>）
    try:
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    except TypeError:
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if p.rstrip().endswith('<think>'):
            p = p.rstrip()[:-len('<think>')] + '<think></think>'
    return p


def strip_think(text):
    """剥离 think 思考块，只保留最终回答"""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return text.replace('<think>', '').replace('</think>', '').strip()


def input_device(model):
    """分片模型下，输入必须落在 embedding 所在设备"""
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


@torch.no_grad()
def compute_perplexity(model, tok, texts, max_len=1024):
    total_loss, total_tok = 0.0, 0
    dev = input_device(model)
    for t in tqdm(texts, desc='PPL', ncols=80):
        enc = tok(t, max_length=max_len, truncation=True, return_tensors='pt')
        enc = {k: v.to(dev) for k, v in enc.items()}
        out = model(**enc, labels=enc['input_ids'])
        n = enc['input_ids'].shape[1]
        total_loss += out.loss.item() * n
        total_tok += n
    avg = total_loss / max(1, total_tok)
    return float(np.exp(avg)), float(avg)


@torch.no_grad()
def generate_eval(model, tok, samples, max_new_tokens):
    rows = []
    for s in tqdm(samples, desc='Gen', ncols=80):
        msgs = s['messages']
        ref = msgs[2]['content']
        school = s.get('school', '')
        prompt = build_prompt(tok, msgs[:2])
        inputs = tok(prompt, return_tensors='pt').to(input_device(model))
        t0 = time.time()
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            # 必须用采样：贪心解码会陷入 "是；是；是…" 死循环（已验证）
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tok.pad_token_id,
        )
        lat = time.time() - t0
        out_ids = gen[0, inputs['input_ids'].shape[1]:]
        text = strip_think(tok.decode(out_ids, skip_special_tokens=True))
        p, r, f = rouge_l(text, ref)
        rows.append({
            'school': school,
            'reference': ref[:200],
            'generated': text[:200],
            'rouge_l': f,
            'char_f1': char_f1(text, ref),
            'em': exact_match(text, ref),
            'latency': lat,
            'n_new_tokens': int(out_ids.numel()),
        })
    return rows


def summarize(rows):
    gen = [r['generated'] for r in rows]
    ref = [r['reference'] for r in rows]
    lats = [r['latency'] for r in rows]
    toks = [r['n_new_tokens'] for r in rows]
    hit = [1.0 if (r['school'][:3] and r['school'][:3] in r['generated']) else 0.0 for r in rows]
    return {
        'n_samples': len(rows),
        'rouge_l': float(np.mean([r['rouge_l'] for r in rows])),
        'char_f1': float(np.mean([r['char_f1'] for r in rows])),
        'exact_match': float(np.mean([r['em'] for r in rows])),
        'bleu': bleu_score(gen, ref),
        'latency_mean': float(np.mean(lats)),
        'latency_p50': float(np.percentile(lats, 50)),
        'latency_p95': float(np.percentile(lats, 95)),
        'tokens_per_sec': float(sum(toks) / max(1e-6, sum(lats))),
        'school_recognition_rate': float(np.mean(hit)),
        'latencies': [round(x, 4) for x in lats],
    }


# ---------------- 绘图 ----------------
def plot_all(base, ft, train_log, outdir):
    os.makedirs(outdir, exist_ok=True)
    has_base = base is not None
    labels = ['Base', 'Fine-tuned'] if has_base else ['Fine-tuned']
    palette = ['#3498db', '#e74c3c']

    def series(key):
        return [base.get(key, 0), ft.get(key, 0)] if has_base else [ft.get(key, 0)]

    # ---- 图1: 训练 loss 曲线 ----
    steps, losses = [], []
    if train_log and os.path.isfile(train_log):
        with open(train_log, errors='ignore') as f:
            txt = f.read()
        for m in re.finditer(r"\{'loss': '([\d.]+)',[^}]*'epoch': '([\d.]+)'\}", txt):
            losses.append(float(m.group(1)))
        steps = [10 * (i + 1) for i in range(len(losses))]
    if losses:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(steps, losses, marker='o', ms=3, lw=1.8, color='#e74c3c')
        ax.set_title('LoRA Fine-tuning Loss Curve', fontweight='bold')
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.grid(alpha=0.3)
        ax.axhline(min(losses), ls='--', lw=1, color='gray',
                   label=f'min = {min(losses):.3f}')
        ax.legend()
        fig.tight_layout()
        fig.savefig(f'{outdir}/01_training_loss.png', bbox_inches='tight')
        plt.close(fig)

    # ---- 图2: Perplexity 对比 ----
    fig, ax = plt.subplots(figsize=(6, 5))
    vals = series('perplexity')
    bars = ax.bar(labels, vals, color=palette[:len(labels)], width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{v:.2f}',
                ha='center', va='bottom', fontsize=11)
    ax.set_title('Perplexity (lower is better)', fontweight='bold')
    ax.set_ylabel('PPL')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{outdir}/02_perplexity.png', bbox_inches='tight')
    plt.close(fig)

    # ---- 图3: 生成质量指标分组柱状 ----
    metrics = ['rouge_l', 'bleu', 'char_f1', 'exact_match']
    names = ['ROUGE-L', 'BLEU', 'Char-F1', 'Exact-Match']
    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    if has_base:
        ax.bar(x - w / 2, [base.get(k, 0) for k in metrics], w, label='Base', color='#3498db')
        ax.bar(x + w / 2, [ft.get(k, 0) for k in metrics], w, label='Fine-tuned', color='#e74c3c')
    else:
        ax.bar(x, [ft.get(k, 0) for k in metrics], w, label='Fine-tuned', color='#e74c3c')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title('Generation Quality (higher is better)', fontweight='bold')
    ax.set_ylabel('Score')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for i, k in enumerate(metrics):
        ax.text(i + (w / 2 if has_base else 0), ft.get(k, 0), f'{ft.get(k,0):.3f}',
                ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{outdir}/03_generation_quality.png', bbox_inches='tight')
    plt.close(fig)

    # ---- 图4: 延迟分布 ----
    lats = ft.get('latencies', [])
    if lats:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].hist(lats, bins=min(20, max(5, len(lats))), color='#9b59b6',
                     alpha=0.85, edgecolor='white')
        axes[0].axvline(ft['latency_p50'], color='green', ls='--', label=f"P50 {ft['latency_p50']:.2f}s")
        axes[0].axvline(ft['latency_p95'], color='red', ls='--', label=f"P95 {ft['latency_p95']:.2f}s")
        axes[0].set_title('Latency Distribution', fontweight='bold')
        axes[0].set_xlabel('Seconds / request')
        axes[0].set_ylabel('Count')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        s = np.sort(lats)
        cdf = np.arange(1, len(s) + 1) / len(s)
        axes[1].plot(s, cdf, marker='o', ms=3, color='#e67e22')
        axes[1].set_title('Latency CDF', fontweight='bold')
        axes[1].set_xlabel('Seconds')
        axes[1].set_ylabel('Cumulative ratio')
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f'{outdir}/04_latency.png', bbox_inches='tight')
        plt.close(fig)

    # ---- 图5: 学校识别率 ----
    fig, ax = plt.subplots(figsize=(5.5, 5))
    rate = ft.get('school_recognition_rate', 0)
    ax.pie([rate, max(0.0, 1 - rate)],
           labels=['School-aware', 'Miss'],
           colors=['#27ae60' if rate >= 0.6 else '#e67e22', '#bdc3c7'],
           autopct='%1.1f%%', startangle=90)
    ax.set_title(f'School Recognition Rate: {rate:.1%}', fontweight='bold')
    fig.tight_layout()
    fig.savefig(f'{outdir}/05_school_isolation.png', bbox_inches='tight')
    plt.close(fig)

    # ---- 图6: 综合仪表盘 ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle('SchoolDB-LoRA Evaluation Dashboard (ACL/AI Standard)',
                 fontsize=14, fontweight='bold')

    ax = axes[0, 0]
    v = series('perplexity')
    ax.bar(labels, v, color=palette[:len(labels)])
    ax.set_title('Perplexity ↓')
    ax.grid(axis='y', alpha=0.3)

    ax = axes[0, 1]
    if has_base:
        ax.bar(x - w / 2, [base.get(k, 0) for k in metrics], w, label='Base', color='#3498db')
        ax.bar(x + w / 2, [ft.get(k, 0) for k in metrics], w, label='FT', color='#e74c3c')
    else:
        ax.bar(x, [ft.get(k, 0) for k in metrics], w, color='#e74c3c')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_title('Generation Quality ↑')
    if has_base:
        ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1, 0]
    if lats:
        ax.hist(lats, bins=min(20, max(5, len(lats))), color='#9b59b6', alpha=0.85)
        ax.set_title(f"Latency (P50 {ft.get('latency_p50',0):.2f}s)")
        ax.set_xlabel('Seconds')
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.barh(['School-aware'], [rate], color='#27ae60')
    ax.barh(['School-aware'], [max(0, 1 - rate)], left=[rate], color='#bdc3c7')
    ax.set_xlim(0, 1)
    ax.set_title(f'School Recognition {rate:.1%}')
    ax.grid(axis='x', alpha=0.3)

    fig.tight_layout()
    fig.savefig(f'{outdir}/06_dashboard.png', bbox_inches='tight')
    plt.close(fig)
    print(f'图表已输出到: {outdir}')


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(42)
    np.random.seed(42)

    with open(args.val_file, encoding='utf-8') as f:
        val = [json.loads(l) for l in f if l.strip()]
    print(f'验证集: {len(val)} 条')
    samples = random.sample(val, min(args.max_samples, len(val)))

    report = {}

    # ---------- 微调后 ----------
    print('\n' + '=' * 50)
    print('评估 Fine-tuned 模型')
    print('=' * 50)
    ft_model, ft_tok = load_model(args.model_path)

    # PPL 文本用完整 chat template，与训练格式严格对齐（关闭 thinking）
    eval_texts = [ft_tok.apply_chat_template(s['messages'], tokenize=False,
                  add_generation_prompt=False, enable_thinking=False) for s in samples]

    ppl, avg_loss = compute_perplexity(ft_model, ft_tok, eval_texts)
    print(f'  PPL={ppl:.3f}  avg_loss={avg_loss:.4f}')
    rows_ft = generate_eval(ft_model, ft_tok, samples, args.max_new_tokens)
    ft = summarize(rows_ft)
    ft['perplexity'] = ppl
    ft['avg_loss'] = avg_loss
    report['finetuned'] = ft
    report['finetuned_samples'] = rows_ft[:10]   # 存样本便于人工核查
    free_model(ft_model)
    ft_model = None
    import gc
    gc.collect()
    try:
        torch.npu.empty_cache()
    except Exception:
        pass

    # ---------- 基座 ----------
    base = None
    if not args.skip_base:
        print('\n' + '=' * 50)
        print('评估 Base 模型（对比）')
        print('=' * 50)
        try:
            b_model, b_tok = load_model(args.base_model)
            b_ppl, b_loss = compute_perplexity(b_model, b_tok, eval_texts[:max(5, len(eval_texts) // 2)])
            rows_b = generate_eval(b_model, b_tok, samples[:max(5, len(samples) // 2)], args.max_new_tokens)
            base = summarize(rows_b)
            base['perplexity'] = b_ppl
            base['avg_loss'] = b_loss
            report['base_samples'] = rows_b[:10]
            free_model(b_model)
            b_model = None
            gc.collect()
            try:
                torch.npu.empty_cache()
            except Exception:
                pass
        except Exception as e:
            print(f'  ⚠️ 基座评估失败，跳过: {type(e).__name__}: {e}')
            base = {'perplexity': 0.0, 'rouge_l': 0.0, 'bleu': 0.0,
                    'char_f1': 0.0, 'exact_match': 0.0,
                    'school_recognition_rate': 0.0,
                    'latency_p50': 0.0, 'latency_p95': 0.0, 'latencies': []}
            report['base_error'] = str(e)
    report['base'] = base

    # ---------- 终端汇总 ----------
    print('\n' + '=' * 62)
    print('评估结果汇总')
    print('=' * 62)
    print(f"{'Metric':<26}{'Base':>14}{'Fine-tuned':>16}")
    print('-' * 62)
    for k in ['perplexity', 'rouge_l', 'bleu', 'char_f1', 'exact_match',
              'school_recognition_rate', 'latency_p50', 'latency_p95']:
        b = (base or {}).get(k, None)
        f = ft.get(k, None)
        bs = f'{b:.4f}' if isinstance(b, (int, float)) and b is not None else '—'
        fs = f'{f:.4f}' if isinstance(f, (int, float)) else '—'
        print(f'{k:<26}{bs:>14}{fs:>16}')

    # ---------- 图表 + JSON ----------
    plot_all(base, ft, args.train_log, args.output_dir)
    with open(f'{args.output_dir}/eval_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'JSON 报告: {args.output_dir}/eval_report.json')


if __name__ == '__main__':
    main()
