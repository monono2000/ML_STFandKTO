# PDF-based Thesis Learning

```text
PDF-based thesis learning/
  stf_kto_translation_summary/   # 번역/요약 데이터셋, SFT, KTO, 평가
  llm_testtime_scaling/          # 논문 기반 문제 생성, 답안 생성, 해설 생성
```

## 1. 번역/요약 폴더

```powershell
cd "C:\Users\dhkdd\Desktop\PDF-based thesis learning\stf_kto_translation_summary"
```

### 환경 세팅

```powershell
conda create -n stf-kto python=3.11 -y
conda activate stf-kto
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 번역 데이터셋 생성

```powershell
python -X utf8 build_gpt_paper_translation_dataset.py `
  --raw-dir data/raw `
  --answer-dir data/answer `
  --output-dir paper_dataset/gpt_paper_translation_chunk300_expanded_clean `
  --max-chars 1200
```

### 요약 데이터셋 생성

```powershell
python -X utf8 build_gpt_paper_summary_dataset.py `
  --raw-dir data/raw `
  --summary-dir data/summary `
  --output-dir paper_dataset/gpt_paper_summary `
  --summary-section one_paragraph
```

### 번역 SFT 학습

```powershell
python -X utf8 train_reference_sft_lora_ascii.py `
  --task translation `
  --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
  --train-file paper_dataset/gpt_paper_translation_chunk300_expanded_clean/reference_train.jsonl `
  --valid-file paper_dataset/gpt_paper_translation_chunk300_expanded_clean/reference_valid.jsonl `
  --output-dir paper_dataset/llama31_8b_translation_sft_adapter
```

### 요약 SFT 학습

```powershell
python -X utf8 train_reference_sft_lora_ascii.py `
  --task summary `
  --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
  --train-file paper_dataset/gpt_paper_summary/reference_train.jsonl `
  --valid-file paper_dataset/gpt_paper_summary/reference_valid.jsonl `
  --output-dir paper_dataset/llama31_8b_summary_sft_adapter `
  --max-length 2048
```

### 번역 출력 생성

```powershell
python -X utf8 generate_reference_mt_outputs_qwen3_ascii.py `
  --task translation `
  --input-file paper_dataset/gpt_paper_translation_chunk300_expanded_clean/reference_test.jsonl `
  --output-dir paper_dataset/llama31_8b_translation_eval `
  --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
  --adapter-path paper_dataset/llama31_8b_translation_sft_adapter
```

### 요약 출력 생성

```powershell
python -X utf8 generate_reference_mt_outputs_qwen3_ascii.py `
  --task summary `
  --input-file paper_dataset/gpt_paper_summary/reference_test.jsonl `
  --output-dir paper_dataset/llama31_8b_summary_eval `
  --model-id paper_dataset/models/Meta-Llama-3.1-8B-Instruct `
  --adapter-path paper_dataset/llama31_8b_summary_sft_adapter `
  --max-input-tokens 4096 `
  --max-new-tokens 512
```

### KTO 데이터 생성

```powershell
python -X utf8 build_gpt_paper_kto_dataset.py `
  --task translation `
  --reference-file paper_dataset/gpt_paper_translation_chunk300_expanded_clean/reference_train.jsonl `
  --model-output-file paper_dataset/llama31_8b_translation_train_outputs/mt_outputs.jsonl `
  --output-dir paper_dataset/llama31_8b_translation_kto_data
```

### 3모델 x 4조건 전체 실험

```powershell
$env:STF_KTO_EXP_DIR="paper_dataset/exp_new_3models_4conditions"
python -X utf8 run_3model_4condition_experiment.py
```

### LLaMA 단일 모델 SFT + hard-negative KTO

```powershell
python -X utf8 run_sft_kto_hard_negative_experiment.py `
  --experiment-dir paper_dataset/exp_new_llama31_8b_sft_kto
```

### 결과 요약 재생성

```powershell
python -X utf8 summarize_experiment.py `
  --experiment-dir paper_dataset/exp_refined_positive_kto_3model
```

## 2. 문제 생성/해설 폴더

```powershell
cd "C:\Users\dhkdd\Desktop\PDF-based thesis learning\llm_testtime_scaling"
```

### 문제/답안/해설 생성

```powershell
python -X utf8 testtimescaling.py `
  --pdf attention_is_all_you_need.pdf `
  --output-dir llm_experiment_attention_cases `
  --explanation-language korean
```

### 영어 해설

```powershell
python -X utf8 testtimescaling.py `
  --pdf attention_is_all_you_need.pdf `
  --output-dir llm_experiment_attention_cases `
  --explanation-language english
```

### 문제 언어 기준 해설

```powershell
python -X utf8 testtimescaling.py `
  --pdf attention_is_all_you_need.pdf `
  --output-dir llm_experiment_attention_cases `
  --explanation-language same-as-task
```
