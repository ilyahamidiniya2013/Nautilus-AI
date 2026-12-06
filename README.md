# Nautilus-AI
An AI model, no AI server, no connecting with other AIs, completely by itself. by Ilia Hamidiniya.

---

# 🐚 Nautilus-LLM — ساخت یک مدل زبانی از صفر

پروژه‌ی آموزشی و واقعی: یک LLM کامل (GPT) که از **صفر** ساخته شده — بدون
کتابخانه‌ی آماده‌ی مدل، بدون کتابخانه‌ی آماده‌ی توکنایزر. همان معماری‌ای که
GPT-2/GPT-3/GPT-4 استفاده می‌کنند، در مقیاس کوچک و قابل فهم.

> این مدل با پرسونای «ناتیلوس» (گوگولی، کمی خجالتی، ناز) همراه است —
> اما اول باید تربیتش کنی! 🐣

---

## ساختار پروژه

```
nautilus-llm/
├── nautilus/
│   ├── bpe.py          # توکنایزر Byte-Pair Encoding از صفر (ترین/انکود/دیکود)
│   ├── model.py        # مدل GPT از صفر: Attention، MLP، Block، Sampling
│   ├── persona.py      # پرسونای ناتیلوس + قالب چت
│   └── __init__.py
├── data/
│   └── prepare_data.py # دانلود و آماده‌سازی TinyStories
├── sample_data/
│   └── tiny_corpus.txt # کورپوس کوچک آفلاین برای اسموک‌تست
├── train.py            # حلقه‌ی کامل ترین (schedule، چک‌پوینت، resume)
├── generate.py         # تولید متن از چک‌پوینت
├── chat.py             # چت ترمینالی با ناتیلوس
├── checkpoints/        # چک‌پوینت‌ها اینجا ذخیره می‌شوند
└── requirements.txt
```

## نصب

```bash
pip install -r requirements.txt          # فقط torch و numpy
# روی CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## مسیر اجرا (۳ قدم)

### ۱. دیتا

```bash
# دیتای واقعی: TinyStories — داستان‌های ساده انگلیسی، ایده‌آل برای مدل‌های کوچک
python3 data/prepare_data.py --n-stories 50000

# یا بدون اینترنت (فقط برای تست صحت کد):
python3 data/prepare_data.py --use-sample
```

### ۲. ترین

```bash
# روی GPU رایگان کولب (T4) — مدل ~۱۰M پارامتری:
python3 train.py \
  --data data \
  --vocab-size 4096 \
  --n-layer 6 --n-head 6 --n-embd 384 \
  --block-size 256 \
  --batch-size 64 \
  --max-iters 30000 \
  --max-lr 6e-4

# روی CPU خودت (تست سریع):
python3 train.py --data sample --max-iters 200 --n-layer 2 --n-embd 64 --block-size 64
```

اگر ترین قطع شد، با `--resume checkpoints/ckpt.pt` ادامه بده.

### ۳. تولید و چت

```bash
python3 generate.py --prompt "Once upon a time there was a little" --max-new-tokens 300
python3 chat.py    # گفتگو با ناتیلوس در ترمینال
```

---

## نقشه‌ی واقع‌بینانه‌ی مقیاس 💰

| مقیاس | مدل | سخت‌افزار | زمان | نتیجه |
|---|---|---|---|---|
| اسموک‌تست | ~۱M پارامتر | CPU | چند دقیقه | خنده‌دار و بی‌معنی 🙂 |
| **TinyStories** | ~۱۰–۳۰M | GPU رایگان کولب | ۲–۶ ساعت | داستان انگلیسیِ منسجم و بامزه ✅ |
| متوسط | ~۱۰۰M–۲۵۰M | ۱×A100 کرایه‌ای | چند روز، ده‌ها دلار | متن عمومی روان، کم‌دانه |
| GPT-2 (۱.۲B) | ۱.۲B | ۸×A100 | هفته‌ها، هزاران دلار | شروع جدی بودن |

**توصیه:** از TinyStories شروع کن. با مدل ~۱۰M پارامتری واقعاً متنِ
داستان‌گونه و منسجم تولید می‌شود و کل چرخه‌ی ساخت یک LLM را لمس می‌کنی.

## دادن شخصیت ناتیلوس به مدل 🎭

سه راه، از ساده به سخت:

1. **همین حالا (بدون ترین):** `persona.py` قالب چت را می‌سازد؛ چون مدل پایه
   فقط داستان دیده، شخصیت‌ها را تقلید می‌کند — برای سرگرمی خوب است.
2. **فاین‌تیون:** چند صد نمونه‌ی چت با پرسونا (سوال جواب) بساز، روی
   `ckpt_best.pt` با learning rate پایین (`--max-lr 1e-4 --max-iters 2000`)
   ادامه بده. شخصیت واقعاً می‌چسبد.
3. **دیتای شخصیت در ترین اصلی:** بخشی از کورپوس را با نمودار گفتگوی
   `<human>/<nautilus>` مخلوط کن.

## چه چیزهایی اینجا از صفر نوشته شده؟

- **توکنایزر BPE:** استخراج بایت‌ها، پیدا کردن پرتکرارترین جفت‌ها، ذخیره‌ی
  mergeها، انکود با رتبه‌ی mergeها (همان الگوریتم GPT-2) — بدون tiktoken.
- **مدل:** Attention علّی چندسر، MLP با GELU، Pre-LayerNorm، weight tying،
  init سبک GPT-2 — بدون `nn.Transformer`.
- **ترین:** AdamW با گروه‌بندی weight decay، warmup + cosine schedule،
  gradient clipping و accumulation، ارزیابی train/val با perplexity،
  چک‌پوینت و resume — بدون `Trainer` هیچ کتابخانه‌ای.

## مراجع

- Eldan & Li, 2023 — *TinyStories: How Small Can Language Models Be?*
- Karpathy — *nanoGPT* و ویدیوی «Let's build GPT from scratch»
- Sennrich et al., 2016 — *Neural Machine Translation of Rare Words with Subword Units* (BPE)
