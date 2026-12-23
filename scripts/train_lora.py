#!/usr/bin/env python3
"""正式训练：修复版配置（enable_thinking=False + prompt 掩码）
相对 smoke_train.py 的改进：
- 加大 batch 提升 NPU 利用率
- 关闭 gradient_checkpointing（seq 短，无需重算，省 30% 算力）
- 支持断点续传、限样本数、可指定 max_steps 控制时长
"""
import os, sys, json, time, argparse, glob
import torch, torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType

BASE = '/workspace/models/Qwen4-35B-A3B/models/Qwen--Qwen4-35B-A3B/snapshots/master'
TRAIN = '/workspace/processed_subset/train.jsonl'
VAL = '/workspace/processed_subset/val.jsonl'

p = argparse.ArgumentParser()
p.add_argument('--out', default='/workspace/lora_fixed')
p.add_argument('--limit', type=int, default=5000, help='训练样本数，0=全部')
p.add_argument('--batch', type=int, default=8)
p.add_argument('--grad_accum', type=int, default=1)
p.add_argument('--lr', type=float, default=3e-5)
p.add_argument('--max_steps', type=int, default=0, help='0=按 epoch 跑完')
p.add_argument('--max_seq_len', type=int, default=512)
p.add_argument('--save_steps', type=int, default=100)
p.add_argument('--lora_r', type=int, default=64)
p.add_argument('--lora_alpha', type=int, default=128)
p.add_argument('--n_test', type=int, default=3)
p.add_argument('--grad_ckpt', type=int, default=0)
p.add_argument('--init_adapter', default='', help='从已有 adapter 初始化（续训）')
a = p.parse_args()

mm = {0: '55GiB', 1: '55GiB', 'cpu': '2GiB'}

print(f'加载 tokenizer... batch={a.batch} grad_accum={a.grad_accum} limit={a.limit}', flush=True)
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

print('加载模型...', flush=True)
t_load = time.time()
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16,
    device_map='auto', max_memory=mm, low_cpu_mem_usage=True, trust_remote_code=True)
print(f'模型加载完成，用时 {(time.time()-t_load)/60:.1f} 分钟', flush=True)
print(f'device_map: {model.hf_device_map}', flush=True)

model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM,
    r=a.lora_r, lora_alpha=a.lora_alpha,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    lora_dropout=0.0, bias='none'))
model.print_trainable_parameters()

if a.init_adapter:
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    sd = load_file(os.path.join(a.init_adapter, 'adapter_model.safetensors'))
    res = set_peft_model_state_dict(model, sd)
    print(f'已从 {a.init_adapter} 初始化权重: {res}', flush=True)


def tokenize_sft(msgs):
    """enable_thinking=False + prompt 掩码：loss 只算答案部分"""
    prompt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)['input_ids']
    f_ids = tok(full, add_special_tokens=False)['input_ids']
    f_ids = f_ids[:a.max_seq_len]
    labels = [-100]*len(p_ids) + f_ids[len(p_ids):]
    labels = labels[:len(f_ids)]
    if len(labels) < len(f_ids):  # prompt 被截断，答案全丢，跳过
        labels = [-100]*len(f_ids)
    return {'input_ids': f_ids, 'labels': labels}


def read_jsonl(path, limit=0):
    recs = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            recs.append(json.loads(line))
            if limit and len(recs) >= limit:
                break
    return recs

print('加载并 tokenize 数据...', flush=True)
recs = read_jsonl(TRAIN, a.limit)
data = [tokenize_sft(r['messages']) for r in recs]
lens = [len(d['input_ids']) for d in data]
ans = [sum(1 for x in d['labels'] if x != -100) for d in data]
print(f'训练样本 {len(data)} 条 | 长度 min={min(lens)} 中位={sorted(lens)[len(lens)//2]} max={max(lens)}', flush=True)
print(f'答案 token 数 min={min(ans)} 中位={sorted(ans)[len(ans)//2]} max={max(ans)}', flush=True)

from torch.utils.data import Dataset
class DS(Dataset):
    def __init__(self, d): self.data = d
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

def collate(batch):
    maxlen = max(len(b['input_ids']) for b in batch)
    pad = tok.pad_token_id
    ii, ll, am = [], [], []
    for b in batch:
        ids, lab = b['input_ids'], b['labels']
        n = maxlen - len(ids)
        ii.append(ids + [pad]*n)
        ll.append(lab + [-100]*n)
        am.append([1]*len(ids) + [0]*n)
    return {'input_ids': torch.tensor(ii), 'labels': torch.tensor(ll), 'attention_mask': torch.tensor(am)}

os.makedirs(a.out, exist_ok=True)
steps_per_epoch = len(data) // a.batch
total_steps = a.max_steps if a.max_steps > 0 else steps_per_epoch
args = TrainingArguments(
    output_dir=a.out,
    per_device_train_batch_size=a.batch,
    gradient_accumulation_steps=a.grad_accum,
    num_train_epochs=1,
    max_steps=a.max_steps if a.max_steps > 0 else -1,
    learning_rate=a.lr,
    lr_scheduler_type='cosine',
    warmup_steps=max(5, int(total_steps * 0.03)),
    logging_steps=5,
    save_steps=a.save_steps,
    save_total_limit=2,
    bf16=True,
    gradient_checkpointing=bool(a.grad_ckpt),
    dataloader_num_workers=2,
    report_to=[],
)

trainer = Trainer(model=model, args=args, train_dataset=DS(data), data_collator=collate)

# 断点续传
resume = None
ckpts = sorted(glob.glob(os.path.join(a.out, 'checkpoint-*')),
               key=lambda x: int(x.split('-')[-1]))
if ckpts:
    resume = ckpts[-1]
    print(f'发现断点，续传: {resume}', flush=True)

print(f'\n=== 开始正式训练 | {len(data)} 条 | batch={a.batch} | 每 epoch {steps_per_epoch} 步 ===', flush=True)
t0 = time.time()
trainer.train(resume_from_checkpoint=resume)
elapsed = (time.time()-t0)/60
print(f'\n训练完成，用时 {elapsed:.1f} 分钟', flush=True)

ad = os.path.join(a.out, 'lora_adapter')
model.save_pretrained(ad)
tok.save_pretrained(ad)
print(f'adapter 已保存: {ad}', flush=True)

# ---- 生成测试 ----
vals = read_jsonl(VAL, a.n_test)
print(f'\n=== 生成测试（{len(vals)} 条）===', flush=True)
model.eval()
for i, s in enumerate(vals):
    msgs = s['messages']
    print(f'\n--- [{i+1}] {s.get("school","")} ---', flush=True)
    print(f'问: {msgs[1]["content"][:80]}', flush=True)
    print(f'参考: {msgs[2]["content"][:120]}', flush=True)
    prompt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    dev = model.get_input_embeddings().weight.device
    inputs = tok(prompt, return_tensors='pt').to(dev)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
    gen = tok.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f'生成: {gen}', flush=True)

print('\n正式训练流程完成', flush=True)
