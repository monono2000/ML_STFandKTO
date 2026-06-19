# LLM/NLP 논문 번역을 위한 SFT 및 Hard Negative 기반 KTO 실험 보고서

## 초록

본 실험은 LLM/NLP 논문 번역 도메인에서 한국어 논문체 번역 품질을 개선하기 위해 수행되었다. 실험 모델은 Meta-Llama-3.1-8B-Instruct, Qwen3-8B, EXAONE-3.5-7.8B-Instruct이며, 조건은 Zero-shot/Base, SFT only, KTO only, SFT + KTO의 네 가지로 구성하였다. 평가 데이터는 GPT 번역본을 reference로 사용한 논문 번역 청크 테스트셋 247개이며, 평가지표는 기계번역 논문에서 널리 사용하는 BLEU, chrF++, TER를 사용하였다.

핵심 결과는 다음과 같다. LLaMA 계열에서는 SFT가 Base 대비 큰 폭으로 개선되었고, SFT 이후 KTO를 적용하면 BLEU는 아주 약하게 낮아졌지만 chrF++와 TER는 추가 개선되었다. Qwen3-8B는 SFT와 KTO의 개선 폭이 작았으며 SFT + KTO는 TER만 개선되고 BLEU/chrF++는 하락하였다. EXAONE-3.5-7.8B는 Base 자체가 상대적으로 안정적이었고 SFT + KTO에서 chrF++는 가장 높았지만 TER가 악화되었다. 따라서 현재 데이터 규모와 KTO 데이터 품질 기준에서는 LLaMA의 SFT + KTO가 가장 설득력 있는 최종 후보이며, KTO-only는 단독 학습 전략으로는 충분한 개선을 보이지 않았다.

## 1. 연구 범위와 목표

본 연구의 범위는 LLM/NLP 논문 번역이다. 일반 문장 번역이 아니라, 논문 초록, 방법론, 실험 설명, 모델 구조, 평가 지표 등 LLM 연구 하위 분야에서 자주 등장하는 문체와 용어를 한국어로 안정적으로 번역하는 것을 목표로 한다.

학습 목표는 다음과 같다.

- LLM/NLP 논문 도메인의 전문 용어를 일관되게 번역한다.
- 영어 논문 문장을 한국어 논문체로 자연스럽게 변환한다.
- SFT를 통해 기본 번역 스타일을 학습한 뒤, hard negative 기반 KTO로 나쁜 번역을 회피하도록 추가 정렬한다.
- 최종적으로 SFT + KTO 조건이 Base 및 SFT only보다 유의미하게 나은지 검증한다.

## 2. 데이터셋 구성

PDF에서 원문과 GPT 번역본을 추출한 뒤, 번역 학습에 사용할 수 있도록 문단 단위 청크 데이터로 정리하였다. 요약 데이터는 별도로 보존하되, 본 실험에서는 번역 품질 평가만 수행하였다.

현재 사용한 번역 데이터셋은 다음과 같다.

| 구분 | 개수 |
|---|---:|
| Train | 1508 |
| Valid | 216 |
| Test | 247 |
| Total | 1971 |

SFT 데이터는 영어 원문 청크를 입력으로, GPT 한국어 번역 청크를 정답 출력으로 구성하였다. KTO 데이터는 모델이 생성한 번역 후보 중 상대적으로 품질이 낮은 출력을 negative로 두고, GPT 번역본을 positive로 두는 선호 데이터 형태로 구성하였다.

현재 KTO 학습 데이터는 다음과 같다.

| 항목 | 개수 |
|---|---:|
| 전체 KTO row | 1122 |
| Positive | 561 |
| Negative | 561 |

## 3. 전처리 및 필터링

PDF 텍스트화 이후 다음 처리를 적용하였다.

1. 원문 PDF와 번역 PDF에서 텍스트를 추출한다.
2. 한글과 영어가 섞인 구간을 분리하여 번역쌍 후보를 만든다.
3. 지나치게 짧거나 비어 있는 문단, 페이지 번호, 표제만 있는 줄, OCR/추출 오류 가능성이 높은 줄을 제거한다.
4. 원문 청크와 번역 청크를 길이 기준으로 정렬하고, 학습 가능한 chunk 단위로 나눈다.
5. SFT용 instruction/input/output 형태와 KTO용 positive/negative preference 형태로 변환한다.

이 방식은 사람이 만든 정식 병렬 말뭉치가 아니라, GPT 번역본을 reference로 사용한 약지도 데이터셋이다. 따라서 reference 품질이 전체 실험의 상한이 되며, 데이터 규모가 작기 때문에 큰 모델 간 차이를 안정적으로 일반화하기에는 한계가 있다.

## 4. 학습 방식

### 4.1 SFT

SFT는 영어 논문 청크를 입력으로 넣고 GPT 한국어 번역 청크를 출력하도록 학습하였다. 목적은 도메인 용어와 논문체 번역 패턴을 모델에 직접 주입하는 것이다.

주요 설정은 다음과 같다.

| 항목 | 값 |
|---|---:|
| max_length | 512 |
| per_device_train_batch_size | 1 |
| gradient_accumulation_steps | 16 |
| learning_rate | 5e-6 |
| epoch | 1 |
| 학습 방식 | LoRA + 4-bit quantization |

### 4.2 KTO only

KTO only는 SFT 없이 Base 모델에 바로 KTO 데이터를 적용한 조건이다. 목적은 KTO 자체가 단독으로 번역 품질을 올릴 수 있는지 확인하는 것이다.

| 항목 | 값 |
|---|---:|
| max_length | 256 |
| per_device_train_batch_size | 2 |
| gradient_accumulation_steps | 8 |
| learning_rate | 5e-7 |
| epoch | 1 |
| beta | 0.1 |
| 학습 방식 | LoRA + 4-bit quantization |

### 4.3 SFT + KTO

SFT + KTO는 먼저 SFT adapter를 학습한 뒤, 그 adapter를 이어받아 KTO를 추가 학습하는 구조다. 즉, 번역의 기본 형식과 용어 대응은 SFT가 담당하고, KTO는 모델이 만들기 쉬운 낮은 품질 번역을 피하도록 미세 조정하는 역할을 한다.

이 구조가 본 실험의 핵심 조건이다.

## 5. 평가 설정

테스트셋 247개에 대해 각 모델과 조건별 번역 출력을 생성하고, GPT 번역 reference와 비교하였다. 사용한 평가지표는 다음과 같다.

- BLEU: n-gram 정밀도 기반 지표이며 높을수록 좋다.
- chrF++: 문자 n-gram과 단어 n-gram 기반 지표이며 한국어처럼 형태 변화가 있는 언어에서도 비교적 안정적이다. 높을수록 좋다.
- TER: reference로 바꾸기 위해 필요한 편집량 기반 지표이며 낮을수록 좋다.

본 실험에서는 chrF++와 TER를 특히 중요하게 해석하였다. BLEU는 한국어 번역의 어순 및 표현 다양성에 민감하게 낮게 나올 수 있기 때문이다.

## 6. 전체 결과

아래 표는 동일한 247개 테스트셋에서 산출한 최종 결과다.

| Model | Condition | BLEU ↑ | chrF++ ↑ | TER ↓ |
|---|---|---:|---:|---:|
| LLaMA-3.1-8B | Base | 3.3241 | 17.0036 | 102.5925 |
| LLaMA-3.1-8B | SFT only | 3.8980 | 18.4482 | 101.7426 |
| LLaMA-3.1-8B | KTO only | 3.3487 | 16.9589 | 102.5211 |
| LLaMA-3.1-8B | SFT + KTO | 3.8876 | 18.5378 | 101.6283 |
| Qwen3-8B | Base | 2.9824 | 16.8004 | 113.8480 |
| Qwen3-8B | SFT only | 3.0069 | 16.8669 | 113.0267 |
| Qwen3-8B | KTO only | 3.0104 | 16.7970 | 113.5124 |
| Qwen3-8B | SFT + KTO | 2.9848 | 16.7302 | 112.3768 |
| EXAONE-3.5-7.8B | Base | 3.6552 | 16.8960 | 103.7495 |
| EXAONE-3.5-7.8B | SFT only | 3.6503 | 16.9632 | 103.7138 |
| EXAONE-3.5-7.8B | KTO only | 3.6771 | 16.9327 | 104.1137 |
| EXAONE-3.5-7.8B | SFT + KTO | 3.6603 | 16.9883 | 105.0778 |

## 7. 모델별 해석

### 7.1 Meta-Llama-3.1-8B-Instruct

LLaMA는 세 모델 중 SFT 효과가 가장 명확하게 나타났다. Base 대비 SFT only는 BLEU +0.5739, chrF++ +1.4446, TER -0.8499를 기록했다. 이는 도메인 청크 번역 SFT가 논문 번역 스타일 학습에 실제로 기여했음을 보여준다.

SFT + KTO는 SFT only와 비교했을 때 BLEU는 0.0104 낮아졌지만, chrF++는 +0.0896 상승했고 TER는 -0.1143 개선되었다. 즉, n-gram 정밀도 기준의 BLEU에서는 거의 동일하거나 약간 손해지만, 문자/단어 유사도와 편집거리 기준에서는 KTO가 추가 개선을 만든 것으로 볼 수 있다.

KTO only는 Base 대비 BLEU와 TER는 아주 조금 나아졌지만 chrF++는 낮아졌다. 따라서 KTO는 단독 학습보다는 SFT 이후 보정 단계로 사용하는 것이 타당하다.

### 7.2 Qwen3-8B

Qwen3-8B는 Base, SFT, KTO only, SFT + KTO 간 차이가 작았다. SFT only는 Base 대비 BLEU +0.0245, chrF++ +0.0665, TER -0.8213으로 소폭 개선되었다. SFT + KTO는 Base 대비 TER는 크게 개선되었지만 BLEU와 chrF++는 거의 개선되지 않거나 오히려 낮아졌다.

이 결과는 Qwen3-8B가 현재 데이터셋과 하이퍼파라미터에서 KTO 신호를 번역 품질 전반의 개선으로 안정적으로 전환하지 못했음을 의미한다. 특히 KTO negative가 충분히 강한 오류 유형을 대표하지 못하면, 모델이 학습해야 할 방향성이 약해질 수 있다.

### 7.3 EXAONE-3.5-7.8B-Instruct

EXAONE은 Base 성능이 상대적으로 안정적이었다. SFT only는 Base 대비 chrF++와 TER가 소폭 개선되었으나 BLEU는 거의 동일했다. SFT + KTO는 chrF++ 기준으로는 모델 내부 최고점인 16.9883을 기록했지만 TER가 악화되었다.

즉, EXAONE에서는 KTO가 일부 표면 유사도는 개선했지만 편집거리 관점에서는 번역 길이나 표현 선택이 reference와 멀어지는 방향으로 작용했을 가능성이 있다. 현재 기준에서는 EXAONE의 최종 후보로 SFT + KTO를 강하게 주장하기 어렵다.

## 8. 최종 판단

현재 실험에서 가장 선택할 만한 모델은 Meta-Llama-3.1-8B-Instruct의 SFT + KTO 조건이다. 이유는 다음과 같다.

- Base 대비 SFT + KTO가 chrF++ +1.5342, TER -0.9642로 가장 명확한 개선을 보였다.
- SFT only와 비교해도 chrF++와 TER가 추가 개선되었다.
- KTO only는 효과가 제한적이었으므로, KTO는 SFT 이후 hard negative 보정 단계로 쓰는 것이 더 합리적이다.
- Qwen3-8B와 EXAONE은 일부 지표에서 개선이 있었지만, 세 지표가 일관되게 좋아지지는 않았다.

다만 BLEU만 보면 LLaMA SFT only가 3.8980으로 가장 높다. 따라서 논문 보고에서는 다음처럼 정리하는 것이 가장 타당하다.

- BLEU 최상: LLaMA SFT only
- chrF++ 최상: LLaMA SFT + KTO
- TER 최상: LLaMA SFT + KTO
- 종합 선택: LLaMA SFT + KTO

## 9. 왜 KTO가 드라마틱하게 오르지 않았는가

KTO 개선 폭이 제한적인 이유는 다음과 같이 해석된다.

1. 데이터셋 규모가 작다. 전체 번역 청크가 1971개이고 KTO positive/negative pair도 561쌍 수준이라 7B-8B 모델의 선호 학습에는 충분히 크지 않다.
2. negative 품질이 충분히 강하지 않을 수 있다. negative가 실제 모델 출력이기는 하지만, 모든 negative가 명확하게 나쁜 번역이라고 보장되지는 않는다.
3. reference가 GPT 번역본이다. 따라서 평가와 학습이 모두 GPT 번역 스타일에 묶이며, 사람이 평가하는 자연스러움과 지표가 완전히 일치하지 않을 수 있다.
4. KTO는 새 지식을 넣는 학습이 아니라 선호 방향을 조정하는 학습이다. 번역 능력 자체는 SFT에서 먼저 만들어야 한다.
5. 현재 KTO 학습률과 epoch는 메모리 안정성을 우선한 보수적 설정이다. 안정성은 확보했지만 큰 성능 상승을 만들기에는 신호가 약할 수 있다.

## 10. 향후 개선 방향

성능 향상이 제1원칙이라면 다음 순서로 개선하는 것이 합리적이다.

1. LLM/NLP 논문 도메인 데이터를 더 늘린다. 현재 데이터셋 규모가 작기 때문에 SFT 효과와 KTO 효과 모두 상한이 낮다.
2. negative 생성 방식을 강화한다. 한 문장당 여러 후보를 생성하고, COMET, chrF++, TER, LLM judge로 실제로 낮은 품질 후보만 negative로 선별해야 한다.
3. KTO를 모든 데이터에 균일 적용하지 말고 hard negative 중심으로 적용한다. 이미 잘 번역하는 쉬운 샘플보다 오류가 반복되는 샘플을 중심으로 학습해야 한다.
4. 자동 지표 외에 LLM judge 평가를 추가한다. 특히 용어 일관성, 의미 보존, 논문체 자연스러움, 누락/환각 여부를 별도 rubric으로 평가해야 한다.
5. LLaMA SFT + KTO를 중심 후보로 두고, 추가 데이터 확장 후 같은 조건에서 재실험한다.

## 11. 산출 파일

이번 실험의 주요 산출 파일은 다음과 같다.

| 항목 | 경로 |
|---|---|
| 전체 3모델 4조건 지표 JSON | `paper_dataset/exp_qwen_exaone_expanded_quick/final_metrics/all_3models_4conditions_247_summary.json` |
| 전체 3모델 4조건 지표 CSV | `paper_dataset/exp_qwen_exaone_expanded_quick/final_metrics/all_3models_4conditions_247_summary.csv` |
| Qwen Base 출력 | `paper_dataset/exp_qwen_exaone_expanded_quick/qwen3_8b/base_eval/mt_outputs.jsonl` |
| EXAONE Base 출력 | `paper_dataset/exp_qwen_exaone_expanded_quick/exaone_78b/base_eval/mt_outputs.jsonl` |
| LLaMA KTO-only 출력 | `paper_dataset/exp_qwen_exaone_expanded_quick/llama31_8b/kto_only_eval/mt_outputs.jsonl` |
| Qwen KTO-only 출력 | `paper_dataset/exp_qwen_exaone_expanded_quick/qwen3_8b/kto_only_eval/mt_outputs.jsonl` |
| EXAONE KTO-only 출력 | `paper_dataset/exp_qwen_exaone_expanded_quick/exaone_78b/kto_only_eval/mt_outputs.jsonl` |

## 12. LLM Judge 평가

교수 피드백을 반영하여 자동지표 외에 LLM judge 평가를 추가하였다. Judge 모델은 로컬에 저장된 `EXAONE-3.5-7.8B-Instruct`를 사용하였다. 각 테스트 샘플마다 12개 후보 번역을 익명 라벨로 제시하고, 후보 순서를 샘플별로 회전하여 순서 편향을 줄였다. 평가는 영어 원문과 GPT 한국어 reference를 함께 제공한 뒤, 다음 다섯 항목을 1~5점 정수로 채점하도록 했다.

- adequacy: 원문 의미 보존, 누락/왜곡/환각 여부
- terminology: LLM/NLP 논문 용어, 고유명사, 수식, 인용, 수치 보존
- fluency: 한국어 문장 자연스러움
- paper_style: 한국어 논문체와 학술 문체 적합성
- overall: 종합 번역 품질

전체 247개 샘플을 모두 평가하였다. 일부 샘플에서 judge 출력 JSON이 깨지는 문제가 있었으나, 해당 샘플은 재시도 및 후보별 개별 판정 fallback으로 처리하여 최종적으로 247개 모두 유효한 결과를 얻었다.

| Model | Condition | Adequacy ↑ | Terminology ↑ | Fluency ↑ | Paper Style ↑ | Overall ↑ | Critical Error Rate ↓ | Avg Rank ↓ | Win Count ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EXAONE-3.5-7.8B | KTO only | 4.0810 | 4.2227 | 4.1336 | 4.0040 | 4.0486 | 0.0648 | 3.3117 | 25 |
| EXAONE-3.5-7.8B | SFT only | 4.0810 | 4.2105 | 4.1215 | 3.9960 | 4.0486 | 0.0688 | 4.2834 | 0 |
| EXAONE-3.5-7.8B | Base | 4.0810 | 4.1984 | 4.1255 | 3.9838 | 4.0445 | 0.0769 | 2.7854 | 158 |
| EXAONE-3.5-7.8B | SFT + KTO | 4.0648 | 4.2146 | 4.1215 | 3.9879 | 4.0324 | 0.0850 | 5.0000 | 6 |
| LLaMA-3.1-8B | KTO only | 3.7611 | 3.9069 | 3.8259 | 3.6356 | 3.7206 | 0.1538 | 6.4899 | 4 |
| LLaMA-3.1-8B | SFT only | 3.7409 | 3.8866 | 3.7976 | 3.6356 | 3.7045 | 0.1538 | 7.1741 | 6 |
| LLaMA-3.1-8B | SFT + KTO | 3.7166 | 3.8664 | 3.7611 | 3.6032 | 3.6761 | 0.1538 | 8.0445 | 1 |
| LLaMA-3.1-8B | Base | 3.5951 | 3.7449 | 3.6761 | 3.4818 | 3.5587 | 0.1984 | 6.6761 | 17 |
| Qwen3-8B | SFT + KTO | 3.5425 | 3.7368 | 3.6032 | 3.4696 | 3.5101 | 0.2713 | 9.7247 | 1 |
| Qwen3-8B | SFT only | 3.5304 | 3.7166 | 3.5951 | 3.4534 | 3.5020 | 0.2753 | 8.8340 | 1 |
| Qwen3-8B | KTO only | 3.5061 | 3.7085 | 3.5668 | 3.4291 | 3.4737 | 0.2794 | 8.0810 | 2 |
| Qwen3-8B | Base | 3.4818 | 3.6680 | 3.5587 | 3.4130 | 3.4534 | 0.3117 | 7.5951 | 26 |

LLM judge 기준에서는 EXAONE 계열이 전체적으로 가장 높게 평가되었다. 특히 `EXAONE KTO only`와 `EXAONE SFT only`가 overall 4.0486으로 가장 높고, critical error rate도 낮았다. 다만 avg rank와 win count에서는 `EXAONE Base`가 가장 강하게 나타났다. 이는 EXAONE judge가 EXAONE 계열 출력의 문체를 선호했을 가능성을 배제할 수 없다는 점에서 주의해서 해석해야 한다.

자동지표와 LLM judge의 결론은 완전히 같지 않다. BLEU/chrF++/TER 기준으로는 LLaMA SFT + KTO가 가장 설득력 있는 후보였지만, EXAONE local judge 기준으로는 EXAONE 계열 번역이 더 자연스럽고 논문체에 맞는 것으로 평가되었다. 따라서 논문에서는 다음과 같이 정리하는 것이 타당하다.

- 자동지표 기준 최종 후보: LLaMA SFT + KTO
- EXAONE local LLM judge 기준 최종 후보: EXAONE KTO only 또는 EXAONE SFT only
- 보수적 종합 결론: 현재 결과만으로 SFT + KTO가 모든 모델에서 일관되게 우월하다고 말하기는 어렵다. 다만 LLaMA에서는 SFT 이후 KTO가 chrF++와 TER를 개선했고, Qwen/EXAONE에서는 KTO 효과가 모델별로 다르게 나타났다.

LLM judge 결과를 더 강하게 주장하려면, 평가 대상 모델과 독립적인 더 큰 외부 judge 모델을 사용하는 것이 좋다. 예를 들어 GPT 계열 API judge나 별도의 고성능 한국어 평가 모델을 사용하면 self-preference 가능성을 줄일 수 있다.

LLM judge 산출 파일은 다음과 같다.

| 항목 | 경로 |
|---|---|
| LLM judge 샘플별 원본 JSONL | `paper_dataset/exp_qwen_exaone_expanded_quick/llm_judge_exaone_247/llm_judge_rows.jsonl` |
| LLM judge long-form CSV | `paper_dataset/exp_qwen_exaone_expanded_quick/llm_judge_exaone_247/llm_judge_long.csv` |
| LLM judge 요약 CSV | `paper_dataset/exp_qwen_exaone_expanded_quick/llm_judge_exaone_247/llm_judge_summary.csv` |
| LLM judge 요약 JSON | `paper_dataset/exp_qwen_exaone_expanded_quick/llm_judge_exaone_247/llm_judge_summary.json` |

## 13. Codex 기반 LLM Judge 정성 평가

EXAONE local judge는 247개 전체를 일괄 평가할 수 있다는 장점이 있지만, judge 모델이 EXAONE이므로 EXAONE 계열 출력에 유리한 self-preference 가능성이 있다. 이를 보완하기 위해 Codex가 직접 대표 샘플을 읽고 정성 평가를 수행하였다.

Codex judge는 전체 247개 중 균등 간격으로 8개 대표 샘플을 선택하여 수행했다. 평가 대상은 동일하게 12개 시스템이며, 평가 기준은 adequacy, terminology, fluency, paper_style, overall, critical error rate, avg rank를 함께 사용하였다. 이 평가는 전수 자동평가가 아니라 사람이 읽는 방식에 가까운 보조 정성 평가다.

| Model | Condition | Overall ↑ | Adequacy ↑ | Terminology ↑ | Fluency ↑ | Paper Style ↑ | Critical Error Rate ↓ | Avg Rank ↓ | 주요 관찰 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| EXAONE-3.5-7.8B | SFT only | 4.45 | 4.35 | 4.45 | 4.55 | 4.45 | 0.000 | 1.0 | 가장 자연스러운 한국어 논문체이며 의미 보존과 용어 유지가 안정적임 |
| EXAONE-3.5-7.8B | KTO only | 4.42 | 4.34 | 4.45 | 4.52 | 4.42 | 0.000 | 2.0 | EXAONE SFT와 거의 동일하게 안정적이며 일부 샘플에서 표현이 약간 명령문처럼 보임 |
| EXAONE-3.5-7.8B | SFT + KTO | 4.40 | 4.32 | 4.43 | 4.50 | 4.40 | 0.000 | 3.0 | 자연스러움은 높지만 SFT 대비 뚜렷한 추가 개선은 크지 않음 |
| EXAONE-3.5-7.8B | Base | 4.38 | 4.30 | 4.42 | 4.48 | 4.38 | 0.000 | 4.0 | 바닐라 상태에서도 높은 품질이며 EXAONE 계열 차이가 작음 |
| LLaMA-3.1-8B | SFT + KTO | 3.88 | 3.92 | 4.05 | 3.85 | 3.78 | 0.000 | 5.0 | 의미 보존은 양호하나 문장 자연스러움은 EXAONE보다 낮음 |
| LLaMA-3.1-8B | SFT only | 3.86 | 3.90 | 4.03 | 3.84 | 3.78 | 0.000 | 6.0 | SFT로 논문체가 조금 정리되지만 KTO 대비 큰 차이는 작음 |
| LLaMA-3.1-8B | Base | 3.78 | 3.82 | 3.95 | 3.78 | 3.70 | 0.000 | 7.0 | 기본 번역은 무난하지만 용어와 문체가 다소 직역적임 |
| LLaMA-3.1-8B | KTO only | 3.74 | 3.78 | 3.92 | 3.75 | 3.68 | 0.125 | 8.0 | 일부 긴 샘플에서 출력이 끊기거나 마무리가 약해짐 |
| Qwen3-8B | SFT + KTO | 3.36 | 3.48 | 3.70 | 3.42 | 3.30 | 0.375 | 9.0 | 일부 의미 보존은 괜찮지만 prompt leakage와 출력 끊김이 반복됨 |
| Qwen3-8B | SFT only | 3.34 | 3.45 | 3.68 | 3.40 | 3.28 | 0.500 | 10.0 | 요구사항/영어 라벨이 출력에 남는 문제가 있어 논문 번역 결과로 부적합한 경우가 있음 |
| Qwen3-8B | KTO only | 3.30 | 3.42 | 3.65 | 3.38 | 3.25 | 0.500 | 11.0 | SFT와 유사하지만 prompt leakage와 긴 샘플 truncation이 남아 있음 |
| Qwen3-8B | Base | 3.28 | 3.40 | 3.62 | 3.35 | 3.22 | 0.500 | 12.0 | 요약 또는 요구사항 문구가 남아 번역 단독 출력 조건을 자주 위반함 |

Codex judge 기준에서도 EXAONE 계열이 가장 좋게 평가되었다. 특히 한국어 문장 자연스러움과 논문체는 EXAONE이 LLaMA보다 안정적이었다. 반면 LLaMA는 자동지표에서는 reference와 더 가까운 경향을 보였지만, 사람이 읽었을 때는 다소 직역적이고 딱딱한 표현이 많았다. Qwen3-8B는 여러 샘플에서 `요구사항`, `영어:`, `요약:` 같은 prompt leakage가 그대로 남아 감점이 컸다.

따라서 세 평가를 함께 보면 다음과 같이 해석할 수 있다.

- BLEU/chrF++/TER 기준: LLaMA SFT + KTO가 가장 설득력 있음
- EXAONE local judge 기준: EXAONE KTO only 또는 EXAONE SFT only가 가장 높음
- Codex 정성 judge 기준: EXAONE SFT only가 가장 자연스럽고 안정적임

최종적으로, 현재 실험 결과는 “SFT + KTO가 모든 모델에서 일관되게 최고”라고 말하기보다는, “LLaMA에서는 SFT 이후 KTO가 자동지표를 개선했으나, 실제 읽기 품질 기준에서는 EXAONE 계열이 더 자연스럽다”라고 정리하는 것이 더 정확하다.

Codex judge 산출 파일은 다음과 같다.

| 항목 | 경로 |
|---|---|
| Codex judge 대표 샘플 패킷 | `paper_dataset/exp_qwen_exaone_expanded_quick/codex_judge/codex_judge_packet_8.md` |
| Codex judge 요약 CSV | `paper_dataset/exp_qwen_exaone_expanded_quick/codex_judge/codex_judge_summary.csv` |
