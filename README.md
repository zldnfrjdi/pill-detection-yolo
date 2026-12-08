# 💊 경구약제 이미지 객체 검출 (Pill Detection with YOLO)

이미지 한 장에 있는 최대 4개의 알약에서 **약품명(클래스)과 위치(바운딩 박스)**를 검출하는 YOLO 기반 객체 탐지 프로젝트입니다.

`2026.06.26 ~ 2026.07.14` · 5인 팀 프로젝트 (팀 "약간천재들") · Kaggle 형식 리더보드 대회

> 이 레포는 팀 레포를 포크해, 제가 맡은 **Experimentation Lead** 작업(실험 설계, 데이터 정제, 성능 평가) 중심으로 재정리한 버전입니다.

> 원본 팀 레포: [https://github.com/hyeoksang1015/medication-detection.git]

### 결과 요약

| 단계 | Kaggle Public Score |
|---|---|
| 베이스라인 (캐글 데이터 220장, YOLOv8n + Flip) | 0.92691 |
| 캐글 데이터 최적화 (증강 · 튜닝 · WBF 앙상블) | 0.95943 |
| AI Hub 데이터 병합 및 정제 | 0.99764 |
| **최종 (Stratified 재분할 + 커스텀 증강, YOLOv11n)** | **0.99788** |

---

## 1. 프로젝트 개요

- **과제**: 경구약제 이미지에서 알약 최대 4개의 클래스와 bbox 검출
- **평가**: Kaggle 리더보드 (mAP 기반)
- **초기 데이터**: Kaggle 제공 56개 클래스, 220장 (train 176 / val 44)
- **확장 데이터**: AI Hub 경구약제 조합 이미지를 병합해 118개 클래스, 11,995장
- **환경**: Google Colab (T4 GPU), Google Drive

### 팀 구성

| 역할 | 담당 | 내용 |
|---|---|---|
| Project Manager | 권혁상 | 일정·협업 관리 |
| Data Engineer | 김하루, 최민식 | AI Hub 데이터 수집, 전처리, 서비스 UI |
| Model Architect | 권순균 | 모델 설계 및 선정 |
| **Experimentation Lead** | **김다혜** | **실험 설계·수행, 하이퍼파라미터 튜닝, 데이터 병합·정제, 성능 평가** |

---

## 2. 내 담당: Experimentation Lead

- 옵티마이저, 증강, 하이퍼파라미터 튜닝, 앙상블 실험을 설계하고 수행
- 팀원 2명이 확보한 AI Hub 데이터를 캐글 데이터와 병합하고 정제
- 데이터 누수 의혹을 4단계로 검증
- confusion matrix와 IoU 기반 재검증으로 오탐·미검출 원인 분석
- 모든 실험을 가설 → 설정 → 결과 → 에러 분석 → 결론 형식으로 기록 ([실험 로그](results/DH/DH.ipynb))

---

## 3. 실험 과정

### 공통 전처리
`976×1280 원본 → 1280×1280 패딩 → 640×640 리사이즈`

### Phase 1. 캐글 데이터(220장) 최적화

**① 옵티마이저 비교 (YOLOv8n, 증강 없음)**

| 지표 | SGD | Auto | **AdamW** |
|---|---|---|---|
| mAP@50 | 0.9240 | 0.9442 | **0.9839** |
| mAP@50-95 | 0.9003 | 0.9192 | **0.9608** |
| Recall | 0.8001 | 0.8945 | **0.9450** |

→ 모든 지표에서 가장 좋은 AdamW를 이후 실험의 베이스라인으로 채택했습니다.

**② 증강 비교 (AdamW 베이스라인)**

| 증강 | mAP@50-95 | Recall |
|---|---|---|
| 없음 (베이스라인) | 0.9608 | 0.9450 |
| HSV | 0.9672 | 0.9143 |
| Mosaic | 0.9732 | 0.9556 |
| Flip | 0.9739 | 0.9948 |
| Rotate | 0.9102 | 0.9986 |
| Flip + Mosaic | 0.9779 | 1.0000 |
| Flip + Mosaic + HSV | 0.9749 | 0.9978 |
| **HSV + Mosaic** | **0.9812** | 0.9949 |

→ Rotate는 mAP@50-95가 크게 떨어졌고, HSV + Mosaic 조합이 가장 높았습니다.

**③ 하이퍼파라미터 자동 탐색 (`model.tune()`, 30 iterations)**
HSV + Mosaic 조합을 기준으로 lr, momentum, loss 가중치(box/cls/dfl), 증강 비율을 자동 탐색했습니다.
→ mAP@50-95 **0.9608 → 0.9840**, Kaggle **0.94995**

**④ WBF 앙상블**
데이터 구성과 탐색 범위를 다르게 해서 학습한 모델 3개를 Weighted Boxes Fusion으로 결합했습니다.
- YOLOv8n (Tune 1차)
- YOLOv11n (Tune 1차)
- YOLOv11n (Tune 2차, 오버샘플링 데이터)

→ mAP@50-95 **0.9883**, Kaggle **0.95930 → 0.95943** (conf threshold 0.75)

### Phase 2. AI Hub 데이터 병합 및 정제

캐글 데이터 220장만으로는 소수 클래스 미검출이 반복되어, 팀원들이 확보한 AI Hub 데이터를 병합했습니다.

| 정제 항목 | 건수 |
|---|---|
| 팀원 간 중복 이미지 | 7,489장 |
| Kaggle–AI Hub 간 중복 | 176장 |
| bbox 범위 오류 (이미지 밖으로 벗어난 좌표) | 104건 |
| train–val 데이터 누출 (val 44장 전체가 train에 중복 포함, MD5로 발견) | 44건 |
| 라벨링 오류 (4단계 검증) | 376건 |

**라벨링 오류 376건 상세**

| 검증 기준 | 건수 |
|---|---|
| bbox 위치 겹침 (같은 이미지 내 IoU > 0.3) | 128 |
| 라벨 개수 불일치 (파일명의 약품 코드 수 ≠ 라벨 수) | 226 |
| 종횡비 이상치 (w/h가 0.2~5.0 범위 밖) | 13 |
| 알약 간 거리 이상치 (중심점 최소거리 < 0.05) | 9 |

→ 1차 병합 Kaggle **0.99382**, 출처가 확실한 팀원 원본 데이터로 재병합 후 **0.99764**

> 누출 제거 전 1차 병합 모델의 val 지표(Recall 1.000)는 val 전체가 train에 포함된 상태에서 측정된 값이라 신뢰하지 않았고, 이후 Stratified 재분할(Phase 3)로 검증 체계를 다시 만들었습니다.

### Phase 3. 검증 데이터 재구성 및 최종 모델

기존 val(캐글 44장)에는 118개 중 45개 클래스만 있어서, AI Hub 전용 클래스의 성능을 검증할 수 없었습니다.

- 조합 코드 단위로 그룹핑해 같은 알약 조합이 train과 val에 나뉘어 들어가지 않도록 처리
- `MultilabelStratifiedShuffleSplit`으로 118개 클래스 분포를 유지하며 8:2 분할
- 결과: train 9,267 / val 2,352, **118개 클래스 전부 val에 15장 이상 포함**

**최종 모델**: YOLOv11n + 커스텀 픽셀 증강 (CLAHE, RandomBrightnessContrast, ImageCompression)
→ val mAP@50-95 **0.9883**, Kaggle **0.99788 (최고점)**

---

## 4. 데이터 누수 검증

AI Hub 데이터 병합 후 점수가 0.99 이상으로 오르자 팀 내에서 데이터 누수(치팅) 의혹이 제기되었습니다. 이를 4단계로 검증했습니다.

| 검증 | 방법 | 결과 |
|---|---|---|
| train–val 분리 | 조합 코드 교집합 확인 | 0건 |
| train–test 완전 중복 | 픽셀 단위 MD5 해시 비교 | 0건 |
| train–test 구조적 유사도 | SSIM 비교 (샘플링: test 30장×train 500장, test 50장×train 1,000장) | 최고 0.826 (동일 이미지 아님) |
| 제출 파일 재현성 | test 842장 전체 재예측 후 submission.csv와 비교 | 100% 일치 |

→ 점수 상승은 누수가 아니라 **학습 데이터가 220장에서 약 1만 2천 장으로 늘어난 효과**로 판단했습니다.

> SSIM은 계산 비용 때문에 전수 비교가 아니라 샘플링으로 진행했습니다.

---

## 5. 에러 분석 및 개선

최종 모델의 confusion matrix를 그대로 믿지 않고 IoU 기준으로 다시 확인해, 실제 오류와 저확신 중복 검출을 구분했습니다.

| 문제 | 원인 분석 | 대응 및 결과 |
|---|---|---|
| 배경 오탐 9건 | 알약 그림자를 별도 객체로 검출 (동아가바펜틴정 등) | agnostic NMS·IoU 조정은 효과 없음 → copy_paste 증강으로 **0건** |
| 완전 미검출 2건 (트루패스정) | 해당 알약 조합이 train에 없음 | copy_paste 증강으로 **0건**, 트루패스정 Recall **0.84 → 0.90** |
| 트루패스정 → 리피로우정 혼동 3건 | 같은 조합을 3개 각도로 촬영한 이미지가 train에 없음 | 데이터 부재가 근본 원인으로 확인 |

> copy_paste 적용 모델은 val 기준으로는 개선됐지만 Kaggle 점수는 0.99776으로 최종 모델(0.99788)보다 소폭 낮았습니다. val과 test의 분포 차이로 판단해 최종 제출은 copy_paste 미적용 모델로 유지했습니다.

---

## 6. 회고

- **Keep**: 성능이 예상보다 높게 나와도 그대로 받아들이지 않고, 재현 가능한 방법(MD5, SSIM, 재예측)으로 원인을 검증했습니다.
- **Problem**: 팀원마다 다른 방식으로 데이터를 받아 병합하다 보니 중복과 누출이 뒤늦게 여러 번 발견됐습니다. 검증 기준을 먼저 세우지 않고 병합부터 한 것이 문제였습니다.
- **Try**: 여러 소스의 데이터를 합치기 전에 파일명 규칙, 중복 기준, train-val 분리 기준을 팀 차원에서 먼저 합의하겠습니다. 성능이 크게 오를 때는 결과를 공유하기 전에 누수 검증을 먼저 거치는 절차를 루틴으로 만들겠습니다.

---

## 7. 레포 구조

```
.
├── src/                               # 최종 파이프라인
│   ├── data_merge.ipynb               # 캐글 + AI Hub 병합, 중복 제거, bbox 정제, 패딩·리사이즈
│   ├── data_validation.ipynb          # 라벨링 오류 376건 검출
│   ├── stratified_split.ipynb         # 조합 코드 단위 Stratified 분할
│   ├── train.ipynb                    # 최종 모델 학습 (YOLOv11n + 커스텀 증강)
│   └── evaluate_val.ipynb             # val 평가, confusion matrix 분석
│
├── notebooks/                         # 실험 기록
│   ├── baseline_model2.ipynb          # 옵티마이저 비교
│   ├── augmentation_experiments.ipynb # 증강 비교, model.tune()
│   ├── oversampling_experiments.ipynb # 오버샘플링, WBF 앙상블
│   ├── hyperparameter_tuning.ipynb    # 병합 데이터 기준 하이퍼파라미터 탐색
│   ├── eda_process.ipynb              # AI Hub 병합·정제, Kaggle 중복 176장 및 train-val 누출 44건 제거, 최종 EDA
│   ├── aihub_combined.ipynb           # AI Hub 1차 병합, 제출 파일 재예측 검증
│   ├── aihub_combined_final.ipynb     # 최종 병합, MD5·SSIM 누수 검증
│   ├── data_pipeline.ipynb            # train–val 조합 코드 교집합 확인
│   ├── stratified_combined_1.ipynb    # 최종 모델 실험, IoU 기반 오탐 재검증
│   └── stratified_combined2.ipynb     # copy_paste 증강 실험
│
├── models/aihub_combined_training.ipynb
├── results/DH/DH.ipynb                # 전체 실험 로그
├── app/                               # Streamlit 알약 탐지 서비스 (팀원 최민식 작성)
└── requirements.txt
```

데이터 병합·정제(`eda_process`)는 로컬 환경에서, 나머지 학습·실험은 Google Colab과 Google Drive 환경에서 실행했습니다. 데이터셋은 용량 문제로 레포에 포함하지 않았습니다.

## 8. 기술 스택

`Python` `PyTorch` `Ultralytics YOLOv8 / YOLOv11` `Albumentations` `ensemble-boxes (WBF)` `iterative-stratification` `scikit-image (SSIM)` `OpenCV` `Pandas` `Google Colab`
