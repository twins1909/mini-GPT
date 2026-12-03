# Mini GPT

**Building a Mini GPT from Scratch using PyTorch**

PyTorch를 사용하여 GPT(Generative Pre-trained Transformer)의 핵심 구조를 처음부터 구현하고, 하이퍼파라미터 튜닝·토크나이저 개선·아키텍처 최적화를 단계적으로 실험하는 프로젝트입니다.

Transformer의 작동 원리를 이해하고, 직접 모델을 구현하고 학습시키면서 언어 모델의 구조와 성능 변화를 탐구합니다.

---

## 1. Project Overview

| 항목 | 내용 |
| :--- | :--- |
| **Project** | Mini GPT |
| **Framework** | PyTorch |
| **Language** | Python |
| **Environment** | Google Colab (Tesla T4 GPU) |
| **Architecture** | Decoder-Only Transformer |
| **Dataset** | Tiny Shakespeare |
| **Tokenizer** | Character-level (`65`) / Custom Byte-Level BPE (`1,000`) |
| **Training** | From Scratch |

### Project Goals

- Transformer(Decoder-Only)의 핵심 구조 이해 및 직접 구현
- Self-Attention, Multi-Head Attention, Feed Forward Network 설계
- 모델 크기 확장 및 Dropout 정규화를 통한 과적합 제어
- Learning Rate 탐색 및 Custom BPE Subword Tokenizer 도입 비교
- 학습 파이프라인 최적화(FlashAttention, Weight Tying, LR Scheduler) 및 최신 LLM 구조 확장

---

## 2. Model Architecture

본 프로젝트는 GPT와 같은 Decoder-Only Transformer 구조를 기반으로 합니다.

### Architecture Components

1. **Tokenizer**
   - **Character-level Tokenizer (`vocab_size=65`)**: 문자 단위 정수 인코딩 및 복원
   - **Custom BPE Tokenizer (`vocab_size=1,000`)**: HuggingFace `tokenizers` 기반 학습 데이터 전용 Byte-Level BPE 서브워드 토크나이저
2. **Embedding & Regularization**
   - Token Embedding + Position Embedding
   - Embedding Dropout (`0.2`)
3. **Causal Multi-Head Self-Attention**
   - Query, Key, Value 선형 변환 및 Scaled Dot-Product Attention (`F.scaled_dot_product_attention`)
   - 미래 토큰 참조를 차단하는 Causal Masking 적용
4. **Feed Forward Network (FFN)**
   - Linear (`n_embd` → `4 * n_embd` → `n_embd`), 활성화 함수(`ReLU` / `GELU`), Dropout (`0.2`)
5. **Transformer Block (Pre-LN)**
   - Layer Normalization → Attention / FFN → Residual Connection
6. **Language Model Head**
   - Weight Tying(입력 임베딩·출력층 가중치 공유) 적용 및 Autoregressive Text Generation (`Temperature` 샘플링)

---

## 3. Model Configuration

실험 단계별 주요 모델 설정 비교입니다.

| Parameter | Baseline | Scaled (Char) | Custom BPE (`#8`) | Optimized BPE (`#9`) |
| :--- | :---: | :---: | :---: | :---: |
| **Tokenizer** | Character | Character | Byte-Level BPE | Byte-Level BPE |
| **Vocabulary Size** | 65 | 65 | 1,000 | 1,000 |
| **Embedding Dimension (`n_embd`)** | 128 | 256 | 256 | 256 |
| **Attention Heads (`num_heads`)** | 4 | 8 | 8 | 8 |
| **Transformer Blocks (`num_layers`)** | 4 | 6 | 6 | 6 |
| **FFN Activation** | ReLU | ReLU | ReLU | **GELU** |
| **Weight Tying** | X | X | X | **O** |
| **Learning Rate** | 3e-4 | 3e-4 | 3e-4 | **3e-4 → 3e-5 (Cosine)** |
| **Parameters** | 824,897 | 4,800,577 | 5,280,232 | **5,024,232** |

---

## 4. Experiments & Results

### 4.1 Iteration Comparison (Baseline)
동일한 Baseline 모델(`824,897` 파라미터)에서 학습 반복 횟수에 따른 성능을 비교했습니다.

| Metric | 3,000 Iterations | 10,000 Iterations |
| :--- | :---: | :---: |
| **Parameters** | 824,897 | 824,897 |
| **Train Loss** | 1.5702 | 1.3212 |
| **Validation Loss** | 1.7422 | 1.5480 |
| **Training Time** | 143.77 sec | 408.92 sec |

- 학습 횟수를 10,000회로 늘리면서 Validation Loss가 약 **11.15% 개선**되었습니다.

---

### 4.2 Model Scaling & Dropout Regularization
모델 용량을 `n_embd=256`, `num_heads=8`, `num_layers=6` (`4,800,577` 파라미터)로 확장하고, 과적합을 억제하기 위해 **Dropout(`0.2`) 및 Embedding Dropout(`0.2`)**을 적용했습니다.

- **결과**: `lr=3e-4`, `10,000 Iterations` 기준 Best Validation Loss **`1.4774` (Step 8,500)** 달성

---

### 4.3 Learning Rate Comparison (`#7`)
확장된 모델(`4,800,577` 파라미터, `Seed=1337`)을 기준으로 Learning Rate 3종(`1e-4`, `3e-4`, `5e-4`)을 비교했습니다.

| Learning Rate | Final Train Loss | Final Val Loss | Best Val Loss (Step) | Training Time | 특징 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1e-4** | 1.3613 | 1.5697 | 1.5697 (Step 10,000) | 1,615.74 sec | 안정적이나 수렴 속도가 느림 |
| **3e-4** | 1.1658 | **1.4810** | 1.4774 (Step 8,500) | 1,613.84 sec | **수렴 속도와 후반부 안정성의 최적 균형** |
| **5e-4** | **1.0889** | 1.4876 | **1.4694 (Step 8,500)** | 1,547.55 sec | 초반 수렴이 가장 빠르나 후반부 손실 반등 |

- **결론**: 고정 학습률 환경에서 후반부 안정성과 일반화 성능(Train/Val 격차)이 가장 우수한 **`3e-4`를 최적 Learning Rate로 선정**했습니다.

---

### 4.4 Custom BPE Tokenizer (`#8`)
기존 Character-level 토크나이저의 문맥 길이 제약과 철자 오류를 개선하기 위해, 검증 데이터 누수(Data Leakage)를 차단한 **Train Split 전용 Byte-Level BPE(`vocab_size=1,000`)**를 학습·적용했습니다.

| Metric | Character-level (`#7`) | Custom BPE (`#8`) | 변화 및 분석 |
| :--- | :---: | :---: | :--- |
| **Vocabulary Size** | 65 | **1,000** | 서브워드 사전 구축 |
| **Total Parameters** | 4,800,577 | **5,280,232** | 임베딩·출력층 확장 (+9.99%) |
| **Total Tokens** | 1,115,394 | **463,623** | **2.41배 토큰 압축** (1토큰 ≈ 2.41글자) |
| **Effective Context (`block_size=128`)** | 128 chars | **~308 chars** | 동일 창문 내 처리 문맥 **2.41배 확장** |
| **Best Validation Loss** | 1.4774 (Step 8,500) | **3.3234 (Step 4,000)** | 실질 Epoch 증가로 조기 수렴 |
| **Final Train / Val Loss** | 1.1658 / 1.4810 | **1.6512 / 3.6030** | Step 4,000 이후 과적합 진행 |
| **Training Time** | 1,613.84 sec | **1,796.31 sec** | 출력층 연산 증가 (+11.3%) |

- **핵심 분석**:
  - 토큰 압축(2.41배)으로 `block_size=128`당 참조 문맥이 약 308자로 늘어나면서, 생성 텍스트의 **철자 오류가 대폭 감소하고 등장인물·대사 맥락의 일관성이 크게 향상**되었습니다.
  - 동시에 10,000 Iteration당 실질 데이터 반복(Epoch)이 증가하여 Step 4,000에서 조기 수렴 후 후반부 과적합이 관찰되었으며, 이를 해결하기 위한 **최적화 및 경량화 실험(`#9`)**을 이어서 진행했습니다.

---

### 4.5 Training Optimization & Model Lightweighting (`#9`)
이슈 `#8`에서 확인된 학습 시간 저하, 파라미터 증가, 후반부 과적합 문제를 해결하기 위해 **FlashAttention(`F.scaled_dot_product_attention`), Weight Tying, `GELU`, `CosineAnnealingLR`, Gradient Clipping, Best Checkpoint 저장(`best_bpe_model.pt`)**을 적용했습니다.

| Metric | Custom BPE (`#8`) | Optimized BPE (`#9`) | Improvement |
| :--- | :---: | :---: | :--- |
| **Total Parameters** | 5,280,232 | **5,024,232** | **-4.85% (-256,000 params)** |
| **Best Validation Loss** | 3.3234 (Step 4,000) | **3.3071 (Step 2,500)** | **최저점 갱신 및 조기 달성** |
| **Training Time (10,000 Iter)** | 1,796.31 sec | **1,287.38 sec** | **-28.3% 속도 개선** |
| **Inference Checkpoint** | Step 10,000 | **Step 2,500 (Best)** | 과적합 전 최적 모델 사용 |

- **결론**: 병렬 어텐션과 가중치 공유를 통해 더 적은 파라미터와 짧은 학습 시간으로 최고 검증 손실을 갱신하고, 최적 시점 가중치 복원 파이프라인을 확립했습니다.

---

## 5. Project Structure

```text
mini-GPT/
│
├── notebooks/
│   ├── mini_gpt_baseline_3000.ipynb
│   ├── mini_gpt_train_10000.ipynb
│   ├── mini_gpt_learning_rate_3e-4.ipynb
│   ├── mini_gpt_learning_rate_5e-4.ipynb
│   ├── mini_gpt_bpe.ipynb
│   └── mini_gpt_bpe_opt.ipynb
│
├── bpe_tokenizer/
│   ├── vocab.json
│   └── merges.txt
│
├── results/
│
├── README.md
│
└── requirements.txt
```

---

## 6. Development Environment

- **Language & Framework**: Python 3, PyTorch
- **Tokenizer**: HuggingFace `tokenizers`
- **Hardware / Platform**: Google Colab (Tesla T4 GPU, CUDA)
- **Version Control**: Git / GitHub

### Dataset

Tiny Shakespeare (`1,115,394` characters)  
[https://github.com/karpathy/char-rnn](https://github.com/karpathy/char-rnn)

---

## 7. Roadmap

### Phase 1: Pre-Training & Architecture (사전학습 및 구조 고도화)
- [x] Tiny Shakespeare 데이터셋 준비
- [x] Character-level Tokenizer 구현
- [x] Self-Attention & Multi-Head Attention 구현
- [x] Feed Forward Network & Transformer Block 구현
- [x] GPT Language Model 구현
- [x] 3,000회 / 10,000회 Baseline 학습 실험
- [x] 모델 크기 변경 및 Dropout 정규화 실험
- [x] Learning Rate 비교 실험 (`1e-4`, `3e-4`, `5e-4`) (`#7`)
- [x] Custom BPE Tokenizer 도입 및 성능 비교 (`#8`)
- [x] 학습 최적화 및 모델 경량화 (FlashAttention, Weight Tying, Cosine Annealing, Best Checkpoint) (`#9`)
- [ ] 최신 LLM 아키텍처 현대화 (RoPE, RMSNorm, SwiGLU) (`#10`, 진행 중)
- [ ] 한국어 데이터셋 학습 적용
- [ ] 최종 모델 성능 종합 비교 및 분석

### Phase 2: Post-Training & Engineering (추론 최적화 및 확장 계획)
- [ ] **추론 엔진 고도화**: KV Cache 구현 및 Top-k / Top-p (Nucleus) 샘플링, Repetition Penalty 적용
- [ ] **대화형 모델 파인튜닝**: 한국어 Q&A 데이터셋 기반 SFT(Supervised Fine-Tuning) 및 LoRA 직접 구현
- [ ] **선호도 정렬 심화**: 보상 모델 없는 DPO(Direct Preference Optimization) 손실 함수 구현 및 실험
- [ ] **코드 모듈화 및 웹 데모**: 노트북(`.ipynb`) 코드를 `.py` 모듈(`model.py`, `train.py`, `generate.py`)로 리팩토링 및 경량 웹 UI(Gradio/Streamlit) 연동

---

## 8. Future Plans

### 단기 로드맵 (Pre-Training 마무리)
1. **최신 LLM 아키텍처 현대화 (`#10`)**: RoPE(Rotary Position Embedding), RMSNorm, SwiGLU를 적용하여 현대 오픈소스 LLM(Llama/Gemma 계열) 구조로 업그레이드 및 성능 검증
2. **한국어 말뭉치 사전학습**: 완성된 아키텍처와 한국어 전용 Custom BPE(`vocab_size` 확장)를 적용한 한국어 텍스트 생성 실험
3. **최종 모델 종합 비교**: 초기 Baseline부터 최신 아키텍처 적용 모델까지의 성능·효율 변화 종합 정리

### 중장기 확장 계획 (Post-Training & Serving)
4. **추론 최적화 (KV Cache & 디코딩 전략)**: 과거 토큰의 Key·Value 텐서를 캐싱하여 토큰 생성 속도를 개선하고, **Top-k / Top-p 샘플링**과 **Repetition Penalty**를 적용해 문장 품질 향상
5. **SFT & LoRA 직접 구현**: 질문 구간 Loss Masking이 적용된 **SFT(지도 미세조정)**와 저차원 행렬 분해 기반 **LoRA(`LoRALinear`)**를 PyTorch로 직접 구현하여 대화형 챗봇 모델로 확장
6. **DPO (Direct Preference Optimization) 실험**: Chosen/Rejected 응답 쌍을 활용한 선호도 정렬 손실 함수 구현
7. **프로젝트 모듈화 및 인터랙티브 데모**: 학습·추론 파이프라인을 `.py` 모듈로 분리하고 **Gradio / Streamlit** 기반 실시간 텍스트 생성 데모 구축

---

## 9. References

- [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)
- [Language Models are Unsupervised Multitask Learners (GPT-2, 2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)](https://arxiv.org/abs/2104.09864)
- [GLU Variants Improve Transformer (SwiGLU, 2020)](https://arxiv.org/abs/2002.05202)
- [LoRA: Low-Rank Adaptation of Large Language Models (2021)](https://arxiv.org/abs/2106.09685)
- [Direct Preference Optimization (DPO, 2023)](https://arxiv.org/abs/2305.18290)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [HuggingFace Tokenizers Documentation](https://huggingface.co/docs/tokenizers)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

---

**This project is developed for educational purposes to understand and implement GPT architecture from scratch.**
