# 논문 번역 KTO 실험 실행 가이드

이 README는 “무슨 명령어를 어떤 순서로 치면 되는지” 기준으로 정리했습니다. 명령어는 Windows PowerShell 기준입니다.

## 0. 이 프로젝트가 하는 일

목표는 영어 논문 PDF를 한국어로 번역하는 모델을 조금 더 좋게 만드는 것입니다.

현재 파이프라인은 이렇게 동작합니다.

```text
원본 논문 PDF + GPT 번역 PDF
  -> source/reference 청크 데이터셋 생성
  -> SFT LoRA 학습
  -> base Llama가 번역한 결과 생성
  -> GPT 번역은 positive, base Llama 번역은 negative로 KTO 데이터셋 생성
  -> KTO LoRA 학습
  -> base 모델과 KTO 모델을 BLEU/chrF++/TER로 비교
```

요약 PDF도 `data/summary`에 보관되어 있지만, 현재 번역 학습/평가에는 사용하지 않습니다.

## 1. 먼저 PowerShell에서 프로젝트 폴더로 이동하세요

```powershell
cd path\to\stf_kto
```

이후 명령어는 전부 이 폴더에서 실행한다고 보면 됩니다.

## 2. 가상환경 준비

이미 만들어둔 conda 환경을 쓰려면 아래처럼 실행하세요. 환경 이름은 본인 PC에 맞게 바꾸면 됩니다.

```powershell
conda activate paper-kto
$env:PY=(Get-Command python).Source
& $env:PY -X utf8 --version
```

새 가상환경을 만들고 싶으면 아래처럼 치세요. 이후 README의 모든 Python 명령은 `$env:PY`를 사용합니다.

```powershell
conda create -n paper-kto python=3.11 -y
conda activate paper-kto
$env:PY=(Get-Command python).Source
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CUDA용 PyTorch 설치가 실패하면 PyTorch 공식 CUDA wheel을 먼저 설치한 뒤 다시 아래를 실행하면 됩니다.

```powershell
python -m pip install -r requirements.txt
```

## GitHub에 올라가는 것과 안 올라가는 것

GitHub에는 코드, README, requirements, 작은 JSONL 데이터셋/평가 결과만 올립니다.

아래 파일은 용량과 라이선스 문제 때문에 로컬에만 둡니다.

- `paper_dataset/models/`의 모델 가중치
- PDF 원본/번역/요약 파일
- LoRA adapter `.safetensors`
- checkpoint, optimizer, log, smoke-test 결과

따라서 GitHub에서 새로 클론한 뒤 실제 학습/평가를 돌리려면 README의 모델 다운로드 단계와 PDF 준비 단계가 필요합니다.

## 로컬 모델 폴더

모델은 GitHub에 올리지 않고 로컬에만 둡니다. 여러 모델을 바꿔가며 실험할 때는 아래처럼 환경변수만 바꾸면 됩니다.

```powershell
$env:LLAMA_MODEL="paper_dataset/models/Meta-Llama-3.1-8B-Instruct"
$env:QWEN3_MODEL="paper_dataset/models/Qwen3-8B"
$env:QWEN25_MODEL="paper_dataset/models/Qwen2.5-7B-Instruct"
$env:EXAONE_MODEL="paper_dataset/models/EXAONE-3.5-7.8B-Instruct"
```

예를 들어 Qwen3-8B로 돌리고 싶으면:

```powershell
$env:ALT_MODEL=$env:QWEN3_MODEL
```

EXAONE으로 돌리고 싶으면:

```powershell
$env:ALT_MODEL=$env:EXAONE_MODEL
```

## 3. 이미 나온 결과만 보고 싶으면

전체 실험을 다시 돌리지 않고 마지막 결과만 확인하려면 아래를 치세요.

```powershell
Get-Content paper_dataset/gpt_paper_translation_chunk300_eval_llama_base_vs_kto/metrics_summary.json
```

현재 최종 결과는 다음과 같습니다.

| system | BLEU | chrF++ | TER |
|---|---:|---:|---:|
| llama_base | 4.1740 | 16.2370 | 118.8383 |
| llama_kto | 4.3615 | 16.6593 | 117.3994 |

KTO - base 변화량:

| metric | delta |
|---|---:|
| BLEU | +0.1875 |
| chrF++ | +0.4223 |
| TER | -1.4389 |

BLEU/chrF++는 높을수록 좋고, TER는 낮을수록 좋습니다. 현재는 KTO가 base보다 약간 개선된 결과입니다.

## 4. 처음부터 다시 돌리는 순서

아래 순서대로 실행하면 됩니다.

### 4-1. PDF에서 번역 데이터셋 만들기

이 명령어는 `data/raw`의 원본 논문 PDF와 `data/answer`의 GPT 번역 PDF를 읽어서 번역 청크 데이터셋을 만듭니다.

```powershell
& $env:PY -X utf8 build_gpt_paper_translation_dataset.py `
  --raw-dir data/raw `
  --answer-dir data/answer `
  --output-dir paper_dataset/gpt_paper_translation_chunk300 `
  --max-chars 300
```

생성되는 핵심 파일은 아래입니다.

```text
paper_dataset/gpt_paper_translation_chunk300/reference_train.jsonl
paper_dataset/gpt_paper_translation_chunk300/reference_valid.jsonl
paper_dataset/gpt_paper_translation_chunk300/reference_test.jsonl
```

이 파일들이 SFT용 데이터셋입니다. 각 줄은 대략 이렇게 생겼습니다.

```json
{
  "source": "English paper chunk...",
  "reference": "GPT Korean translation...",
  "split": "train",
  "paper_id": "paper01"
}
```

즉 SFT는 `source -> reference` 형태로 학습합니다. 이 학습은 `train_reference_sft_lora_ascii.py`로 실행합니다.

### 4-2. SFT LoRA 학습하기

SFT는 GPT 번역본을 정답으로 보고, 모델이 영어 논문 청크를 한국어로 바로 번역하도록 먼저 맞추는 단계입니다.

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 14500 `
  --poll-seconds 10 `
  --max-violations 2 `
  --stdout-log paper_dataset/llama31_8b_sft_lora_gpt_paper_chunk300_safe512_b2/stdout.log `
  --stderr-log paper_dataset/llama31_8b_sft_lora_gpt_paper_chunk300_safe512_b2/stderr.log `
  --summary-json paper_dataset/llama31_8b_sft_lora_gpt_paper_chunk300_safe512_b2/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 train_reference_sft_lora_ascii.py `
    --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
    --train-file paper_dataset/gpt_paper_translation_chunk300/reference_train.jsonl `
    --valid-file paper_dataset/gpt_paper_translation_chunk300/reference_valid.jsonl `
    --output-dir paper_dataset/llama31_8b_sft_lora_gpt_paper_chunk300_safe512_b2 `
    --max-length 512 `
    --num-train-epochs 1 `
    --learning-rate 1e-5 `
    --per-device-train-batch-size 2 `
    --gradient-accumulation-steps 8 `
    --logging-steps 5 `
    --save-steps 999 `
    --save-total-limit 1 `
    --no-eval `
    --lora-r 8 `
    --lora-alpha 16 `
    --lora-target-modules q_proj,k_proj,v_proj,o_proj
```

학습된 SFT adapter는 여기에 저장됩니다.

```text
paper_dataset/llama31_8b_sft_lora_gpt_paper_chunk300_safe512_b2
```

마지막 완료 결과는 SFT 없이 base Llama에서 바로 KTO를 붙인 비교였습니다. 새로 더 제대로 실험하려면 SFT adapter를 만든 다음, 그 adapter의 출력으로 KTO negative를 만들고 KTO 학습도 SFT adapter 위에서 이어가는 흐름이 더 자연스럽습니다.

### 4-3. KTO용 번역 결과 만들기

KTO에는 좋은 답과 나쁜 답이 필요합니다. 여기서는 base Llama가 `reference_train.jsonl`의 영어 청크를 번역하게 만들고, 그 결과를 negative 후보로 사용합니다.

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 14500 `
  --poll-seconds 10 `
  --max-violations 2 `
  --stdout-log paper_dataset/gpt_paper_translation_chunk300_train_outputs_llama31_8b/stdout.log `
  --stderr-log paper_dataset/gpt_paper_translation_chunk300_train_outputs_llama31_8b/stderr.log `
  --summary-json paper_dataset/gpt_paper_translation_chunk300_train_outputs_llama31_8b/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 generate_reference_mt_outputs_qwen3_ascii.py `
    --input-file paper_dataset/gpt_paper_translation_chunk300/reference_train.jsonl `
    --output-dir paper_dataset/gpt_paper_translation_chunk300_train_outputs_llama31_8b `
    --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
    --max-input-tokens 768 `
    --max-new-tokens 220 `
    --max-generation-seconds 45 `
    --request-delay 0
```

결과는 여기에 저장됩니다.

```text
paper_dataset/gpt_paper_translation_chunk300_train_outputs_llama31_8b/mt_outputs.jsonl
```

`run_with_gpu_guard_ascii.py`는 GPU 메모리가 너무 높게 올라가면 실행을 중단하는 안전장치입니다. 컴퓨터가 멈추는 문제를 줄이려고 넣어둔 래퍼입니다.

SFT adapter의 오답을 KTO negative로 쓰고 싶으면 위 명령에서 `--output-dir`을 새 폴더로 바꾸고, 아래 옵션을 추가하세요.

```powershell
--adapter-path paper_dataset/llama31_8b_sft_lora_gpt_paper_chunk300_safe512_b2
```

### 4-4. KTO 데이터셋 만들기

이 단계에서는 GPT 번역본을 positive, base Llama 번역 결과를 negative로 만듭니다.

```powershell
& $env:PY -X utf8 build_gpt_paper_kto_dataset.py `
  --reference-file paper_dataset/gpt_paper_translation_chunk300/reference_train.jsonl `
  --model-output-file paper_dataset/gpt_paper_translation_chunk300_train_outputs_llama31_8b/mt_outputs.jsonl `
  --output-dir paper_dataset/kto_gpt_paper_translation_chunk300_llama31_8b_negative `
  --max-negative-chrf 70 `
  --min-reference-chars 80 `
  --min-prediction-chars 50
```

생성되는 파일:

```text
paper_dataset/kto_gpt_paper_translation_chunk300_llama31_8b_negative/paper_kto_train.jsonl
paper_dataset/kto_gpt_paper_translation_chunk300_llama31_8b_negative/kto_dataset_summary.json
```

현재 만들어진 KTO 데이터는 다음과 같습니다.

- 전체 row: 598개
- positive: 299개
- negative: 299개
- negative chrF++ 평균: 17.0382

### 4-5. KTO LoRA 학습하기

아래 설정은 컴퓨터가 멈추지 않도록 보수적으로 잡은 값입니다.

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 14500 `
  --poll-seconds 10 `
  --max-violations 2 `
  --stdout-log paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2/stdout.log `
  --stderr-log paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2/stderr.log `
  --summary-json paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 train_qwen3_14b_kto_lora_ascii.py `
    --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
    --train-file paper_dataset/kto_gpt_paper_translation_chunk300_llama31_8b_negative/paper_kto_train.jsonl `
    --valid-file paper_dataset/kto_gpt_paper_translation_chunk300_llama31_8b_negative/paper_kto_train.jsonl `
    --output-dir paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2 `
    --max-length 512 `
    --num-train-epochs 1 `
    --learning-rate 1e-6 `
    --per-device-train-batch-size 2 `
    --gradient-accumulation-steps 8 `
    --logging-steps 5 `
    --save-steps 999 `
    --save-total-limit 1 `
    --no-eval `
    --lora-r 8 `
    --lora-alpha 16 `
    --lora-target-modules q_proj,k_proj,v_proj,o_proj `
    --beta 0.1
```

학습된 adapter는 여기에 저장됩니다.

```text
paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2
```

중요한 설정 의미:

| 옵션 | 의미 |
|---|---|
| `--max-length 512` | 한 번에 모델에 넣는 최대 토큰 길이. 낮출수록 메모리를 덜 씀 |
| `--learning-rate 1e-6` | KTO 학습률. 너무 높으면 번역 품질이 흔들릴 수 있음 |
| `--num-train-epochs 1` | 전체 데이터를 1번 학습 |
| `--per-device-train-batch-size 2` | GPU에 한 번에 올리는 batch 크기 |
| `--gradient-accumulation-steps 8` | 작은 batch를 누적해서 실질 batch를 키움 |
| `--lora-r 8` | LoRA rank. 낮을수록 가볍고, 높을수록 표현력은 커짐 |
| `--lora-target-modules q_proj,k_proj,v_proj,o_proj` | attention projection만 LoRA 학습 |
| `--beta 0.1` | KTO 손실에서 preference 강도 |

실험 당시 학습 peak GPU 메모리는 약 15.7 GiB였고, 추론은 약 6.6 GiB였습니다.

SFT adapter 위에서 KTO를 이어 학습하려면 KTO 학습 명령에 아래 옵션을 추가하고, `--output-dir`은 새 이름으로 잡으세요.

```powershell
--adapter-path paper_dataset/llama31_8b_sft_lora_gpt_paper_chunk300_safe512_b2
```

### 4-6. base 모델 평가 출력 만들기

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 14500 `
  --poll-seconds 10 `
  --max-violations 2 `
  --stdout-log paper_dataset/gpt_paper_translation_chunk300_eval_llama_base/stdout.log `
  --stderr-log paper_dataset/gpt_paper_translation_chunk300_eval_llama_base/stderr.log `
  --summary-json paper_dataset/gpt_paper_translation_chunk300_eval_llama_base/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 generate_reference_mt_outputs_qwen3_ascii.py `
    --input-file paper_dataset/gpt_paper_translation_chunk300/reference_test.jsonl `
    --output-dir paper_dataset/gpt_paper_translation_chunk300_eval_llama_base `
    --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
    --max-input-tokens 768 `
    --max-new-tokens 220 `
    --max-generation-seconds 45 `
    --request-delay 0
```

### 4-7. KTO 모델 평가 출력 만들기

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 14500 `
  --poll-seconds 10 `
  --max-violations 2 `
  --stdout-log paper_dataset/gpt_paper_translation_chunk300_eval_llama_kto/stdout.log `
  --stderr-log paper_dataset/gpt_paper_translation_chunk300_eval_llama_kto/stderr.log `
  --summary-json paper_dataset/gpt_paper_translation_chunk300_eval_llama_kto/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 generate_reference_mt_outputs_qwen3_ascii.py `
    --input-file paper_dataset/gpt_paper_translation_chunk300/reference_test.jsonl `
    --output-dir paper_dataset/gpt_paper_translation_chunk300_eval_llama_kto `
    --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
    --adapter-path paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2 `
    --max-input-tokens 768 `
    --max-new-tokens 220 `
    --max-generation-seconds 45 `
    --request-delay 0
```

### 4-8. BLEU/chrF++/TER 평가하기

```powershell
& $env:PY -X utf8 evaluate_reference_mt_metrics_ascii.py `
  --output-prefix paper_dataset/gpt_paper_translation_chunk300_eval_llama_base_vs_kto/metrics `
  --system llama_base=paper_dataset/gpt_paper_translation_chunk300_eval_llama_base/mt_outputs.jsonl `
  --system llama_kto=paper_dataset/gpt_paper_translation_chunk300_eval_llama_kto/mt_outputs.jsonl
```

평가 결과는 여기에 생깁니다.

```text
paper_dataset/gpt_paper_translation_chunk300_eval_llama_base_vs_kto/metrics_summary.json
paper_dataset/gpt_paper_translation_chunk300_eval_llama_base_vs_kto/metrics_summary.csv
```

## 5. 다른 7~8B 모델로도 돌리고 싶을 때

기본 최종 실험은 Llama 3.1 8B 기준입니다. 다른 7~8B 모델도 같은 스크립트로 돌릴 수 있습니다. 아래 예시는 Qwen3-8B 기준입니다.

먼저 모델 경로를 변수로 잡으세요.

```powershell
$env:ALT_MODEL="paper_dataset/models/Qwen3-8B"
```

모델이 아직 없다면 Hugging Face에서 받아야 합니다.

```powershell
hf download Qwen/Qwen3-8B --local-dir paper_dataset/models/Qwen3-8B
hf download Qwen/Qwen2.5-7B-Instruct --local-dir paper_dataset/models/Qwen2.5-7B-Instruct
hf download LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct --local-dir paper_dataset/models/EXAONE-3.5-7.8B-Instruct
```

선택한 모델로 train set 번역 결과를 만들려면 아래처럼 치세요.

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 13500 `
  --poll-seconds 10 `
  --max-violations 1 `
  --stdout-log paper_dataset/gpt_paper_translation_chunk300_train_outputs_qwen3_8b/stdout.log `
  --stderr-log paper_dataset/gpt_paper_translation_chunk300_train_outputs_qwen3_8b/stderr.log `
  --summary-json paper_dataset/gpt_paper_translation_chunk300_train_outputs_qwen3_8b/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 generate_reference_mt_outputs_qwen3_ascii.py `
    --input-file paper_dataset/gpt_paper_translation_chunk300/reference_train.jsonl `
    --output-dir paper_dataset/gpt_paper_translation_chunk300_train_outputs_qwen3_8b `
    --model-id $env:ALT_MODEL `
    --max-input-tokens 640 `
    --max-new-tokens 180 `
    --max-generation-seconds 60 `
    --request-delay 0
```

선택한 모델로 SFT LoRA를 먼저 학습하고 싶으면 같은 SFT trainer에 모델 경로만 넣으면 됩니다. 처음에는 아래처럼 작게 시작하세요.

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 13500 `
  --poll-seconds 10 `
  --max-violations 1 `
  --stdout-log paper_dataset/qwen3_8b_sft_lora_gpt_paper_chunk300_safe384_b1/stdout.log `
  --stderr-log paper_dataset/qwen3_8b_sft_lora_gpt_paper_chunk300_safe384_b1/stderr.log `
  --summary-json paper_dataset/qwen3_8b_sft_lora_gpt_paper_chunk300_safe384_b1/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 train_reference_sft_lora_ascii.py `
    --model-id $env:ALT_MODEL `
    --train-file paper_dataset/gpt_paper_translation_chunk300/reference_train.jsonl `
    --valid-file paper_dataset/gpt_paper_translation_chunk300/reference_valid.jsonl `
    --output-dir paper_dataset/qwen3_8b_sft_lora_gpt_paper_chunk300_safe384_b1 `
    --max-length 384 `
    --num-train-epochs 1 `
    --learning-rate 5e-6 `
    --per-device-train-batch-size 1 `
    --gradient-accumulation-steps 16 `
    --logging-steps 5 `
    --save-steps 999 `
    --save-total-limit 1 `
    --no-eval `
    --lora-r 4 `
    --lora-alpha 8 `
    --lora-target-modules q_proj,k_proj,v_proj,o_proj
```

선택한 모델 출력으로 KTO 데이터셋을 만들려면 아래처럼 치세요.

```powershell
& $env:PY -X utf8 build_gpt_paper_kto_dataset.py `
  --reference-file paper_dataset/gpt_paper_translation_chunk300/reference_train.jsonl `
  --model-output-file paper_dataset/gpt_paper_translation_chunk300_train_outputs_qwen3_8b/mt_outputs.jsonl `
  --output-dir paper_dataset/kto_gpt_paper_translation_chunk300_qwen3_8b_negative `
  --max-negative-chrf 70 `
  --min-reference-chars 80 `
  --min-prediction-chars 50
```

선택한 모델 KTO LoRA 학습은 아래처럼 더 작게 돌리는 것을 권장합니다.

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 13500 `
  --poll-seconds 10 `
  --max-violations 1 `
  --stdout-log paper_dataset/qwen3_8b_kto_lora_gpt_paper_chunk300_safe384_b1/stdout.log `
  --stderr-log paper_dataset/qwen3_8b_kto_lora_gpt_paper_chunk300_safe384_b1/stderr.log `
  --summary-json paper_dataset/qwen3_8b_kto_lora_gpt_paper_chunk300_safe384_b1/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 train_qwen3_14b_kto_lora_ascii.py `
    --model-id $env:ALT_MODEL `
    --train-file paper_dataset/kto_gpt_paper_translation_chunk300_qwen3_8b_negative/paper_kto_train.jsonl `
    --valid-file paper_dataset/kto_gpt_paper_translation_chunk300_qwen3_8b_negative/paper_kto_train.jsonl `
    --output-dir paper_dataset/qwen3_8b_kto_lora_gpt_paper_chunk300_safe384_b1 `
    --max-length 384 `
    --num-train-epochs 1 `
    --learning-rate 5e-7 `
    --per-device-train-batch-size 1 `
    --gradient-accumulation-steps 16 `
    --logging-steps 5 `
    --save-steps 999 `
    --save-total-limit 1 `
    --no-eval `
    --lora-r 4 `
    --lora-alpha 8 `
    --lora-target-modules q_proj,k_proj,v_proj,o_proj `
    --beta 0.1
```

선택한 모델 base test 출력을 만들려면 아래처럼 치세요.

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 13500 `
  --poll-seconds 10 `
  --max-violations 1 `
  --stdout-log paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_base/stdout.log `
  --stderr-log paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_base/stderr.log `
  --summary-json paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_base/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 generate_reference_mt_outputs_qwen3_ascii.py `
    --input-file paper_dataset/gpt_paper_translation_chunk300/reference_test.jsonl `
    --output-dir paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_base `
    --model-id $env:ALT_MODEL `
    --max-input-tokens 640 `
    --max-new-tokens 180 `
    --max-generation-seconds 60 `
    --request-delay 0
```

선택한 모델 KTO adapter test 출력을 만들려면 아래처럼 치세요.

```powershell
& $env:PY -X utf8 run_with_gpu_guard_ascii.py `
  --max-gpu-memory-mib 13500 `
  --poll-seconds 10 `
  --max-violations 1 `
  --stdout-log paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_kto/stdout.log `
  --stderr-log paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_kto/stderr.log `
  --summary-json paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_kto/guard_summary.json `
  --cwd . `
  -- `
  $env:PY -X utf8 generate_reference_mt_outputs_qwen3_ascii.py `
    --input-file paper_dataset/gpt_paper_translation_chunk300/reference_test.jsonl `
    --output-dir paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_kto `
    --model-id $env:ALT_MODEL `
    --adapter-path paper_dataset/qwen3_8b_kto_lora_gpt_paper_chunk300_safe384_b1 `
    --max-input-tokens 640 `
    --max-new-tokens 180 `
    --max-generation-seconds 60 `
    --request-delay 0
```

선택한 모델 base와 KTO를 비교하려면 아래처럼 치세요.

```powershell
& $env:PY -X utf8 evaluate_reference_mt_metrics_ascii.py `
  --output-prefix paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_base_vs_kto/metrics `
  --system qwen3_8b_base=paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_base/mt_outputs.jsonl `
  --system qwen3_8b_kto=paper_dataset/gpt_paper_translation_chunk300_eval_qwen3_8b_kto/mt_outputs.jsonl
```

다른 모델에서 또 멈추면 아래 순서로 더 줄이세요.

- `--max-input-tokens 640`을 `512`로 낮추기
- `--max-new-tokens 180`을 `140`으로 낮추기
- `--max-length 384`를 `320`으로 낮추기
- `--max-gpu-memory-mib 13500`을 `12500`으로 낮추기

## 6. 코드가 각각 무슨 일을 하는지

### `build_gpt_paper_translation_dataset.py`

PDF에서 텍스트를 뽑아 번역 데이터셋을 만듭니다.

- `data/raw/paperXX.pdf`에서 영어 원문 페이지를 추출합니다.
- `data/answer/paperXX_translation.pdf`에서 GPT 한국어 번역 페이지를 추출합니다.
- 같은 page 번호끼리 맞춘 뒤 너무 긴 문장은 `--max-chars` 기준으로 청크로 나눕니다.
- `reference_train.jsonl`, `reference_valid.jsonl`, `reference_test.jsonl`을 만듭니다.

### `generate_reference_mt_outputs_qwen3_ascii.py`

모델에게 번역을 시키고 결과를 저장합니다.

- 입력: `reference_train.jsonl` 또는 `reference_test.jsonl`
- 출력: `mt_outputs.jsonl`, `mt_outputs.csv`
- base 모델만 쓸 수도 있고, `--adapter-path`를 넣어서 KTO LoRA adapter를 붙일 수도 있습니다.

파일명에 `qwen3`가 들어가 있지만 현재 Llama 모델에도 사용하고 있습니다. 예전 실험 이름이 남아 있는 것입니다.

### `train_reference_sft_lora_ascii.py`

SFT LoRA 학습을 실행합니다.

- 입력: `reference_train.jsonl`, `reference_valid.jsonl`
- 학습 목표: 영어 `source`를 넣었을 때 GPT 한국어 번역 `reference`를 출력하도록 학습
- 방식: 4bit base model 위에 LoRA adapter만 학습
- 출력: SFT LoRA adapter directory

KTO 전에 번역 스타일과 기본 출력 형식을 먼저 맞추고 싶을 때 이 스크립트를 사용합니다.

### `build_gpt_paper_kto_dataset.py`

KTO 학습용 positive/negative 데이터를 만듭니다.

- positive: GPT 한국어 번역 reference
- negative: base Llama가 실제로 만든 번역
- negative가 reference와 너무 비슷하면 KTO에 도움이 덜 되므로 `--max-negative-chrf` 기준으로 제외합니다.

### `train_qwen3_14b_kto_lora_ascii.py`

KTO LoRA 학습을 실행합니다.

- 모델은 4bit로 로드합니다.
- 전체 모델을 다 학습하지 않고 LoRA adapter만 학습합니다.
- 현재는 attention projection인 `q_proj,k_proj,v_proj,o_proj`만 학습하도록 제한했습니다.

파일명에 `qwen3_14b`가 들어가 있지만 현재 Llama 모델에도 사용하고 있습니다.

### `evaluate_reference_mt_metrics_ascii.py`

번역 결과를 reference와 비교해서 점수를 냅니다.

- BLEU: n-gram이 얼마나 겹치는지 보는 지표
- chrF++: 문자 n-gram과 단어 n-gram 기반 지표. 한국어 번역에서는 BLEU보다 덜 거칠게 볼 때가 많음
- TER: reference에 맞추기 위해 얼마나 고쳐야 하는지 보는 지표

### `run_with_gpu_guard_ascii.py`

긴 학습/추론 명령을 감싸는 안전장치입니다.

- `nvidia-smi`로 GPU 메모리 사용량을 주기적으로 확인합니다.
- `--max-gpu-memory-mib`를 넘는 상태가 `--max-violations`번 이어지면 프로세스를 멈춥니다.
- 컴퓨터가 멈추는 문제를 줄이기 위한 용도입니다.

## 7. 데이터 위치 정리

```text
data/raw/
  원본 논문 PDF

data/answer/
  GPT 한국어 번역 PDF

data/summary/
  GPT 요약 PDF
  현재 번역 학습/평가에는 사용하지 않음

paper_dataset/gpt_paper_translation_chunk300/
  SFT/reference 데이터셋

paper_dataset/kto_gpt_paper_translation_chunk300_llama31_8b_negative/
  KTO 학습 데이터셋

paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2/
  최종 KTO LoRA adapter

paper_dataset/gpt_paper_translation_chunk300_eval_llama_base_vs_kto/
  최종 평가 결과
```

## 8. 자주 볼 파일

KTO 데이터셋 요약:

```powershell
Get-Content paper_dataset/kto_gpt_paper_translation_chunk300_llama31_8b_negative/kto_dataset_summary.json
```

데이터셋 분할 요약:

```powershell
Get-Content paper_dataset/gpt_paper_translation_chunk300/dataset_summary.json
```

학습 로그:

```powershell
Get-Content paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2/stdout.log
```

GPU guard 요약:

```powershell
Get-Content paper_dataset/llama31_8b_kto_lora_gpt_paper_chunk300_safe512_b2/guard_summary.json
```

## 9. 주의할 점

- 새 output directory를 쓰지 않고 기존 directory에 다시 실행하면, `mt_outputs.jsonl`에 이미 있는 sample은 건너뜁니다.
- 완전히 새 결과를 만들고 싶으면 output directory 이름을 새로 잡는 것이 안전합니다.
- `summary` PDF는 보관 중이지만 현재 번역 실험에는 들어가지 않습니다.
- 현재 비교 기준은 “학습 전 base Llama”와 “KTO LoRA를 붙인 Llama”입니다.
- SFT 학습은 `train_reference_sft_lora_ascii.py`로 실행합니다.
