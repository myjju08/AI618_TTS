# Qwen3-TTS 감정 연기 지시 유전 탐색

**100문장 확장 실험:** [MELD 감정별 100문장 결과와 0~10세대 그래프](GA100.md). 탐색 자체는 20세대까지 수행했습니다. 아래의 8문장 GA10과는 탐색 문장 수와 결과 파일이 다릅니다.

## 100문장 탐색 코드 안내

목표는 Qwen3-TTS의 `instruct`에 넣을 감정별 연기 지시문을 자동으로 고르는 것입니다. 모델 가중치는 바꾸지 않습니다. `anger`, `happiness`, `sadness`를 각각 독립적으로 20세대까지 탐색했습니다. 공개 그래프는 요청에 따라 **0~10세대만 표시**합니다. 이는 완료된 실행의 앞부분을 사후에 보여주는 것이며, 10세대만 실행한 독립 실험은 아닙니다.

| 파일 | 하는 일 |
| --- | --- |
| [`ga_search.py`](ga_search.py) | 감정별 초기 지시문 6개, 3개 문구 슬롯, 토너먼트 선발, 교차·변이 규칙과 MELD 문장 확인을 정의합니다. |
| [`ga100.py`](ga100.py) | 후보마다 탐색용 100문장 점수를 평균 내고, 20세대 동안 감정별 자식 4개씩 만듭니다. 개발용 12문장으로 최종 지시문을 선정합니다. |
| [`audio_evaluator.py`](audio_evaluator.py) | 새 음성을 만들 때 Qwen3-TTS로 합성하고 emotion2vec, Whisper, 발화 속도로 점수를 계산합니다. |
| [`plot_ga100.py`](plot_ga100.py) | 20세대 결과 JSON에서 0~10세대 누적 최고 탐색 점수를 읽어 감정별·합본 그래프와 CSV를 만듭니다. |
| [`data/ga100_split_manifest.json`](data/ga100_split_manifest.json) | 사용한 MELD 문장 ID·감정·텍스트 해시를 고정합니다. 문장 원문은 담지 않습니다. |
| [`data/ga100_replay_scores.jsonl.gz`](data/ga100_replay_scores.jsonl.gz) | 기록된 발화별 평가 점수입니다. GPU 없이 동일한 후보 탐색을 재생할 때 사용합니다. |

실행 흐름은 `ga100.py` → `ga_search.initial/child` → `CompressedReplayScores` 또는 `LiveEvaluator` → 결과 JSON → `plot_ga100.py`입니다. 후보 지시문은 **감정 표현 / 전달 방식 / 명료도**의 세 문구를 조합합니다. 세 후보 토너먼트로 부모 둘을 고르고, 두 부모의 문구와 새 명료도 문구를 합친 다음 한 슬롯을 변이합니다. 중복 문장은 다시 뽑습니다. 난수 시드는 탐색 `20261129`, 음성 생성 `2027`입니다.

각 발화의 탐색 점수는 `목표 감정 확률 − 1.5×max(0, WER−0.05) − max(0, WPM−230)/120 − max(0, 100−WPM)/100`입니다. 후보 점수는 100문장 평균입니다. 개발용 12문장에서는 상위 후보 4개와 기존 `strong`을 비교해, 기존보다 적합도 `+0.05` 이상·감정 확률 증가·WER 악화 `+0.03` 이내를 모두 만족하는 후보만 채택합니다. 탐색 점수는 자동 평가 지표이며 사람의 청취 선호를 직접 측정하지 않습니다.

저장소 루트에서 아래 명령으로 기록 점수 위의 탐색과 그래프를 재현할 수 있습니다. 그래프 명령에는 Matplotlib이 필요합니다.

```bash
python -m experiments.acting_ga.ga100 --backend replay --output-dir outputs/ga100_replay
python -m experiments.acting_ga.plot_ga100 \
  --input-dir outputs/ga100_replay --output-dir outputs/ga100_charts
```

첫 명령의 결과는 `ga_result_{emotion}.json` 세 개입니다. 각 JSON의 `population`에는 후보의 문구, 부모, 탐색·개발 점수가 있고, `winner`에는 **20세대 실행 후** 선정된 지시문의 이름이 있습니다. 두 번째 명령은 `ga100_g10_*` 그래프 4개와 CSV 1개를 만듭니다. `--max-generation 10`이 기본값이며 다른 범위를 볼 때 지정할 수 있습니다. 새 음성으로 평가하려면 [100문장 실험의 실행 안내](GA100.md#새-음성으로-재실행)를 따르세요. 기록 점수 재생은 음성을 다시 만들거나 평가모델을 실행하지 않습니다.

## 이전 8문장 GA10 실험

Qwen3-TTS 1.7B CustomVoice의 `instruct` 문장을 유전 알고리즘으로 탐색한 **GA10 실험(2026-11-29)**입니다. `Scenario TTS` 앱과 별도로 실행됩니다. 모델을 학습하거나 LoRA를 적용하지 않았고, 문장별 음성을 여러 번 만들어 프롬프트를 평가했습니다.

## 빠른 재생: GPU·모델 다운로드 불필요

저장소 루트에서 Python 3.10 이상으로 실행합니다.

```bash
python -m experiments.acting_ga.ga_search \
  --backend replay --output-dir outputs/ga10_replay
python -m experiments.acting_ga.report
python -m pytest -q tests/test_acting_ga.py  # pytest가 설치된 경우
```

첫 명령은 공개한 1,620개 발화별 점수를 다시 읽어 **교차·돌연변이·선발을 처음부터 실행**합니다. 세 결과 파일의 `winner`가 각각 `anger: g9_c2`, `happiness: variant_1`, `sadness: g3_c0`이면 원본과 일치합니다. `replay`는 원래 생성된 소리나 평가모델의 출력을 다시 계산하지 않습니다. 결과를 재현하는 범위는 **저장된 점수 위의 탐색 절차**입니다.

## 방법

감정별로 3개 슬롯을 사용했습니다: **감정 표현**, **전달 방식**, **명료도**. 각 슬롯은 5개 문구를 갖습니다. 처음 후보는 기존 강한 지시, 이전 GEPA 탐색 지시, 수작업 조합 4개로 총 6개입니다. 감정별 난수 시드 `20261129`를 사용합니다.

1. MELD train 24문장/감정에서 고정된 8문장을 선별해 모든 후보를 평가합니다.
2. 매 세대 현재 전체 후보에서 크기 3의 토너먼트로 부모 둘을 뽑습니다. 첫 부모의 감정 슬롯, 둘째 부모의 전달 슬롯, 무작위 명료도 슬롯을 결합한 뒤 무작위 슬롯 하나를 변이시킵니다. 중복 지시는 버립니다.
3. 세대당 자식 4개를 추가해 최대 10세대, 감정별 46개 후보를 평가합니다. 5세대에서 예비 개선 기준을 못 넘으면 조기 중단하는 규칙이 있으나 이 기록에서는 세 감정 모두 10세대를 완료했습니다.
4. 화면 점수 상위 6개와 기준 지시를 train 24문장/감정에서 평가합니다. 그중 상위 4개와 기준 지시를 dev 12문장/감정에서 평가합니다.
5. dev에서 기준보다 적합도 `+0.05` 이상, 감정 확률 증가, WER 악화 `+0.03` 이내를 동시에 만족하는 후보 중 최고점을 선택합니다. 없으면 기준 지시를 유지합니다.

음성 생성은 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, 화자 `Ryan`, 언어 `English`, 생성 시드 `2027`입니다. 평가 점수는 `emotion2vec_plus_base`의 목표 감정 확률에서 Whisper `base.en` WER와 발화 속도 벌점을 뺀 값입니다.

```text
fitness = P(target emotion)
          - 1.5 × max(0, WER - 0.05)
          - max(0, WPM - 230) / 120
          - max(0, 100 - WPM) / 100
```

이 점수는 탐색용 대리 지표입니다. 음성을 사람이 들었을 때의 연기력과 같다고 해석하면 안 됩니다.

## 결과

| 감정 | 최종 선택 | 원래 기준 대비 내부 dev 적합도 | 내부 dev 목표 감정 확률 | 내부 dev WER |
| --- | --- | ---: | ---: | ---: |
| 분노 | `g9_c2` (9세대) | 0.297 → 0.363 | 0.389 → 0.441 | 0.082 → 0.072 |
| 기쁨 | `variant_1` (초기 후보) | 0.808 → 0.868 | 0.910 → 0.964 | 0.058 → 0.046 |
| 슬픔 | `g3_c0` (3세대) | 0.470 → 0.601 | 0.671 → 0.746 | 0.109 → 0.085 |

같은 dev **36문장**의 출력 음성을 탐색에 쓰지 않은 두 감정 분류기(RAVDESS 기반 Wav2Vec2, SUPERB ER)까지 포함한 3개 분류기 평균으로 재평가했습니다. 독립적인 것은 **평가모델**이며, dev 문장 자체는 선발에도 사용했습니다.

| 지표 | 기준 지시 | GA 선택 | 차이 |
| --- | ---: | ---: | ---: |
| 3개 분류기 평균 목표 감정 확률 | 0.4890 | 0.5154 | +0.0263 |
| emotion2vec 목표 감정 확률 | 0.6565 | 0.7169 | +0.0603 |
| Whisper WER | 0.0830 | 0.0678 | −0.0152 |
| Ryan 화자 유사도(코사인) | 0.8299 | 0.8176 | −0.0123 |

짝지은 문장 단위 부트스트랩 10,000회(시드 `20261129`)의 연기 점수 차이 95% 구간은 **[−0.0261, +0.0804]**입니다. 사전 설정한 `+0.03` 개선 기준은 **달성하지 못했습니다**. 기쁨의 승자는 진화 중 새로 만들어진 자식이 아닌 초기 후보입니다. 별도 미사용 테스트셋에서 확정한 개선이라고 주장하지 않습니다.

승리한 지시는 [`results/ga10_summary.json`](results/ga10_summary.json)의 `winner_text`에 있고, 모든 후보의 유전자·부모·단계별 집계도 같은 파일에 있습니다. [`results/independent_dev_pairs.jsonl`](results/independent_dev_pairs.jsonl)은 외부 평가의 문장별 짝점수입니다. `python -m experiments.acting_ga.report`로 표의 평균과 신뢰구간을 재계산할 수 있습니다.

## 실제 음성으로 새 탐색 실행

1. [MELD 공식 저장소](https://github.com/declare-lab/MELD)의 `train_sent_emo.csv`와 `dev_sent_emo.csv`를 한 디렉터리에 둡니다. 공개 [`data/split_manifest.json`](data/split_manifest.json)에는 실험에 쓴 ID·감정·문장 SHA-256만 있습니다. 실험 중 사용한 MELD 문장은 저장소에 복사하지 않았습니다. CSV 버전이 달라 텍스트 해시가 다르면 실행을 중단합니다.
2. NVIDIA GPU와 맞는 [PyTorch/torchaudio](https://pytorch.org/get-started/locally/)를 설치하고 `pip install -r experiments/acting_ga/requirements.txt`를 실행합니다. 처음 실행 시 Qwen, Whisper, emotion2vec 모델을 다운로드합니다. 모델 사용 조건과 접근 권한도 각각 확인하세요.
3. 저장소 루트에서 아래 명령을 실행합니다. `--output-dir` 아래에 WAV, `live_scores.jsonl`, 감정별 JSON을 저장하며 같은 디렉터리로 재실행하면 이미 평가한 조합을 재사용합니다.

```bash
python -m experiments.acting_ga.ga_search \
  --backend live \
  --meld-dir /path/to/meld_csv \
  --device cuda:0 \
  --output-dir outputs/ga10_live
```

한 감정만 실행하려면 `--emotion anger`처럼 지정합니다. 원본과 동일한 기본 설정은 감정별 6+4×10=46후보, 총 **1,620개 고유 (문장, 지시) 음성 평가**를 요구하므로 GPU 시간과 저장 공간이 많이 듭니다. `--generations`와 `--children`은 새 **live** 탐색에서 조정할 수 있습니다. 공개 replay 점수에는 기본 GA10 후보만 들어 있으므로 replay는 기본값으로 실행하세요.

사용한 모델: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [emotion2vec+ base](https://www.modelscope.cn/models/iic/emotion2vec_plus_base), [Whisper](https://huggingface.co/openai/whisper-base.en). 외부 평가의 두 추가 분류기는 [`sbh013/wav2vec2-ser-ravdess-optimized`](https://huggingface.co/sbh013/wav2vec2-ser-ravdess-optimized), [`superb/wav2vec2-base-superb-er`](https://huggingface.co/superb/wav2vec2-base-superb-er)이고 화자 유사도는 [`microsoft/wavlm-base-plus-sv`](https://huggingface.co/microsoft/wavlm-base-plus-sv)로 측정했습니다. 외부 평가의 **원점수**는 저장소에 포함되어 있지만 원음이나 모델 가중치는 포함하지 않습니다. 다른 하드웨어·패키지 버전에서 음성 생성 결과가 조금 달라질 수 있습니다.
