# LogGuard AI — DEDALE Windows 이상 탐지 모델 비교

## 2차 지도학습 실행

프로젝트 루트 PowerShell에서 실행한다. 2차 설정은 `config/experiment_2nd.json`에 있고, 검증된 1차 출력 `artifacts/run_3d48891afe9335a6`와 해당 매니페스트가 가리키는 `artifacts/shards`를 사용한다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-2nd.txt
.\.venv\Scripts\python.exe -u -m stage2._27_run --config config/experiment_2nd.json
.\.venv\Scripts\python.exe -m jupyterlab LogGuard_AI_All_Models_Comparison.ipynb
```

Notebook의 **Run All**은 2차 결과만 표시한다. `results_2nd/latest.json`이 선택한 실행에서 이미 존재하는 모델 결과와 아직 필요한 실행 명령을 보여준다. 특정 실행을 보려면 Notebook의 `EXPERIMENT_ID`에 폴더명을 지정한다.

Git에는 `results_2nd/latest.json`, 실행 설정·분할 매니페스트, 완료 모델의 평가 지표·학습 이력·PR 곡선·경보·사례 및 소형 XGBoost 모델·특성 인코더를 포함한다. 노트북의 저장 결과 조회에는 이 파일들을 사용한다. 학습·검증·테스트 원본 Parquet, 대용량 이벤트별 예측·점수 Parquet, SecureBERT 체크포인트와 로컬 진행 상태 파일은 로컬에 보관한다. 추가 학습과 평가 재계산에는 해당 로컬 데이터가 필요하다.

- `--prepare-only`로 그룹 분할, 라벨·그룹 건수 및 중복 점검만 실행할 수 있다.
- `--models A`, `--models B`, `--models C`로 개별 학습·평가를 실행한다. 같은 설정·환경에서 나중에 나머지 모델을 실행하면 동일한 분할을 재사용한다.
- 완료 모델을 다시 학습할 때는 `--models B --rerun`처럼 실행한다. 새 실행 ID에 저장한다. 현재 실행을 이어가려면 `--rerun` 없이 같은 명령을 다시 실행한다. 이미 저장된 학습과 완료 평가를 재사용한다.
- A/B는 라운드마다 validation logloss와 XGBoost의 aucpr를 출력한다. C는 매 epoch 종료 시 손실·validation AP·소요 시간을 출력하고, 학습 중에는 1,000배치마다 중간 상태를 출력한다. 전체 데이터 크기 때문에 C는 긴 GPU 작업이 될 수 있다.

준비된 현재 실행의 분할을 사용해 A만 별도 터미널에서 학습·평가하려면 다음 명령을 사용한다. 실행 전체 잠금과 별도로 `A/run.lock`을 사용하므로 현재 C와 함께 실행할 수 있다. 캐시는 별도 임시 폴더에 생성하고 학습 후 정리한다. 결과는 같은 실행의 `A` 폴더에 저장하며, 수정된 학습 코드 해시는 `A/execution.json`에 기록한다.

```powershell
.\.venv\Scripts\python.exe -u -m stage2._23_train_xgboost --run-dir results_2nd/supervised_5dba750de155a21d
```

B도 기존 분할을 사용해 별도 터미널에서 실행할 수 있다. `B/run.lock`으로 중복 실행을 막고 결과는 같은 실행의 `B` 폴더에 저장한다. 정형 특성과 word·char TF-IDF를 학습하며, A와 동일한 캐시 경로 수정을 사용한다.

```powershell
.\.venv\Scripts\python.exe -u -m stage2._24_train_tfidf_xgboost --run-dir results_2nd/supervised_5dba750de155a21d
```

C는 에폭별 검증을 마치면 `C/resume_epoch_0001` 같은 폴더에 모델·토크나이저·옵티마이저·혼합정밀도 scaler·난수 상태를 저장한다. `C/resume.json`이 마지막으로 저장을 완료한 체크포인트를 가리킨다. `C/pause_after_epoch.json`에 `{"epoch":1}`을 지정하면 1에폭 검증과 저장 후 종료하고 `C/paused.json`을 남긴다. 실행 중인 구버전 학습에는 별도로 설치한 저장 훅이 이 요청을 처리한다.

현재 C 실행이 저장 후 종료되면 프로젝트 루트 PowerShell에서 다음 명령으로 2에폭부터 이어간다. 원래 실행 폴더와 데이터 분할을 사용하며, 재개 명령이 일시정지 요청을 해제한다. 3에폭까지 마치면 최적 모델의 검증·테스트 예측과 평가를 수행한다. `--stop-after-epoch 2`를 추가하면 2에폭 검증과 저장 후 다시 종료한다.

```powershell
.\.venv\Scripts\python.exe -u -m stage2._25_train_securebert --resume-run results_2nd/supervised_5dba750de155a21d
```

| 순서 | 파일 | 역할 |
|---|---|---|
| 20 | `stage2/_20_audit_and_groups.py` | 1차 품질·원문 라벨 검증, 원본 필드 재조인, 공격 추정 그룹 |
| 21 | `stage2/_21_prepare_splits.py` | 그룹 단위 70/15/15 배정과 중복 검사 |
| 22 | `stage2/_22_build_features.py` | train 정형 인코더 및 word·char TF-IDF fit |
| 23 | `stage2/_23_train_xgboost.py` | A 정형 XGBoost 및 공통 학습기 |
| 24 | `stage2/_24_train_tfidf_xgboost.py` | B 정형+TF-IDF XGBoost |
| 25 | `stage2/_25_train_securebert.py` | C SecureBERT 2.0 인코더와 이진 분류 헤드 미세조정 |
| 26 | `stage2/_26_evaluate.py` | 동일 test UID 검증, validation 보정, 지표·예측·사례 저장 |
| 27 | `stage2/_27_run.py` | 위 단계를 묶는 실행 진입점 |

공식 자료는 시나리오 및 시스템 라벨링 방법을 설명한다. 로컬 이벤트 및 라벨에는 검증된 실행 ID가 없어 양 PC의 동일 UTC 날짜를 기본 그룹으로 묶고, class 1/2의 동일 호스트 프로세스·부모 ID 또는 두 날짜 사이 공격 관련 이벤트 간격이 6시간 이하일 때 그룹을 합친다. 각 분할에 class 1이 최소 10건 필요하다. 이 그룹은 한 시나리오 내부의 추정 구간이며 독립된 공격 실행을 보증하지 않는다. 모델 특성에서 UID·원시 레코드 번호·프로세스 GUID를 제외하고, 분할 사이 중복은 `split_manifest.json`에 키별 건수로 공개한다. [DEDALE](https://dedale.inria.fr/download.html)

B와 C는 기존 정규화 message를 공유한다. 해당 규칙은 message에 없는 command_line을 덧붙이고 식별자를 치환하며 명령 옵션·실행 파일명·경로 구분자를 유지한다. B는 최대 4,096문자와 train의 고정 seed 표본 50,000건을 사용해 어휘와 IDF를 학습한다. 이후 같은 변환으로 전체 train·val·test를 처리한다. word 1–2그램, character 3–5그램을 각 8,192개로 제한하며 XGBoost 외부 메모리 캐시를 사용한다. A/B는 train의 음성/양성 비율로 class 1을 가중하고 validation aucpr로 라운드를 선택한다.

C는 Apache-2.0인 Cisco 공식 체크포인트 및 같은 버전 토크나이저를 받는다. 기본값은 최대 128토큰, 학습 배치 16, 누적 4, 3 epoch, 양성 가중 cross entropy이며 validation AP가 가장 높은 checkpoint를 사용한다. 각 split의 토큰 잘림 비율은 `C/fit.json`에 기록한다. C는 인터넷 접근과 CUDA가 필요하다. [SecureBERT 2.0 Base](https://huggingface.co/cisco-ai/SecureBERT2.0-base)

세 모델 모두 validation에서 PC당 하루 오탐 경보 목표를 충족하는 후보 중 공격 탐지를 최대화한 임계값을 고정한다. 같은 PC·UTC 날짜에서 기본 300초 이내 경보들을 병합하고, class 1 이벤트를 포함하지 않는 경보를 오탐으로 센다. 분모는 평가 가능한 이벤트가 있는 PC·UTC 날짜 수다. 각 모델 폴더에 예측·지표·경보·사례·학습 이력을 저장한다. 1차는 정상 중심 이상 탐지이고 2차는 정상·공격 지도학습이다. 두 실험은 동일 테스트 비교가 아니다.

## 실행 순서

src 파일명은 처리 흐름에 따라 번호를 붙였다. Python 모듈 이름 규칙에 맞춰 번호 앞에 밑줄을 사용한다.

1. `_01_ingest.py` — 데이터 읽기·정규화·라벨 준비
2. `_02_preprocess.py` — 품질 검사·라벨 매칭·분할·템플릿·입력 생성
3. `_03_workflow.py` — 전처리 단계 연결·캐시 재사용
4. `_04_validation.py` — 생성한 입력 검증
5. `_05_semantic.py` — 의미 벡터 생성
6. `_06_models.py` — 모델 3개 학습·점수 생성
7. `_07_evaluate.py` — 임계값 보정·평가·그래프
8. `_08_result_files.py` — 비교용 결과 파일 확인

`_00_source_layout.py`는 파일명 변경 시 기존 캐시·실험 ID를 이어 주는 보조 모듈이다. 변경 전후 소스 해시가 기록과 일치하는 경우에만 이전 식별자를 재사용한다. 실제 실행은 아래 run_pipeline.py 한 번으로 진행한다.

현재 프로젝트에는 CLIENT1·CLIENT2 전처리 캐시가 준비되어 있다. 프로젝트 루트 PowerShell에서 다음 순서로 실행한다.

**1. Python 파이프라인을 실행한다.**

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --config config/experiment.json
```

설정 파일은 데이터 경로·캐시·결과 디렉터리와 확정 실험 설정을 담는다. 같은 입력과 설정이면 기존 전처리를 재사용하고 A의 의미 벡터, A/B/C 모델, validation 임계값, test 예측·지표·그래프 순으로 처리한다. 완료한 모델은 같은 실험에서 체크포인트를 재사용한다. 전체 실행이 끝나면 콘솔에 결과 경로가 표시된다.

**2. 결과 비교 Notebook을 연다.**

```powershell
.\.venv\Scripts\python.exe -m jupyterlab LogGuard_AI_Results_Comparison.ipynb
```

프로젝트 가상환경 커널을 선택하고 **Run All**을 누른다. Notebook은 `results/latest.json`이 가리키는 단일 실험 폴더의 표·그림·사례만 읽는다. 첫 셀의 `EXPERIMENT_ID`에 폴더 이름을 지정하면 이전 실행도 열 수 있다. 현재 전처리만 완료된 상태에서는 확정 설정·분할 요약 및 필요한 결과 파일과 실행 명령이 표시된다.

### 환경과 전처리만 실행하는 방법

기준 환경은 Windows와 Python 3.11이다. 현재 가상환경의 WordNet 3.0과 CUDA 인식을 확인했다. 새 환경에서는 먼저 `python -m pip install -r requirements.txt`를 실행한다. A는 WordNet 사전을 사용하며 `artifacts/nltk_data` 또는 NLTK 기본 경로에서 읽는다. 새 PC에서는 `python -m nltk.downloader wordnet`으로 준비한다.

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --config config/experiment.json --preprocess-only
```

위 명령은 이 프로젝트에서 이미 실행했다. 데이터가 바뀌었을 때 전처리와 입력 검증까지만 실행하는 용도다. 원본과 라벨 경로는 각각 ZIP 또는 해제 디렉터리를 지정할 수 있다.

### 파일 역할

| 파일 | 담당 단계 |
|---|---|
| `config/experiment.json` | 경로·모델 학습 예산·경보 목표 설정 |
| `run_pipeline.py` | 실행 ID, 전처리 재사용, 3개 모델 학습·보정·평가, 사례·그림 저장 |
| `src/_01_ingest.py` | 스트리밍 BZ2·ZIP 읽기, 복합키·라벨 차집합, 텍스트 정규화 |
| `src/_02_preprocess.py`, `src/_03_workflow.py` | 전체 품질·원문 매칭, 시간 분할, FT-Tree, 시간순 입력 파일 및 캐시 |
| `src/_04_validation.py` | 6개 입력 파일의 시각·인덱스·라벨·OOV 검사 |
| `src/_05_semantic.py`, `src/_06_models.py` | dLCE·template2Vec, 공통 윈도우, 세 탐지기의 학습과 점수 |
| `src/_07_evaluate.py` | 정상 validation 보정, 고정 test 지표, 경보·그래프 |
| `src/_08_result_files.py` | 결과 파일 목록, 실험 ID·완료 manifest 검사 |
| `LogGuard_AI_Results_Comparison.ipynb` | 저장된 한 실험의 결과 비교 |

실행 ID는 전처리 출처·설정·환경·코드에서 계산한다. 전처리 캐시는 `artifacts/`, 비교 자료는 `results/<experiment_id>/`에 저장한다. 완료된 실행은 `results_complete.json`으로 확인한다. 이전 구조의 소스는 `artifacts/pre_results_refactor.zip`, 출력 셀까지 있는 기존 Notebook은 `artifacts/LogGuard_AI_3Models_Comparison.ipynb.bak`에 보존했다.


## 입력과 추적

이번 로컬 전체 입력은 188,115,925행이다. CLIENT1·CLIENT2의 14,729,870행에서 중복 89,246행을 제거해 14,640,624개 이벤트를 얻었다. 두 수집 메타데이터를 제외하고 서로 다른 본문이 남은 복합키는 0개였다. 공격 라벨 10,593건은 복합키 및 전체 원문 JSON으로 확인했다. 최초 2주의 공격 라벨은 0건이다.

| 분할 | 중복 제거 이벤트 | PC별 39행의 초기 이력을 제외한 공통 대상 |
|---|---:|---:|
| train | 6,168,818 | 6,168,740 |
| validation | 1,276,428 | 1,276,350 |
| test | 7,195,378 | 7,195,300 |

주요 필드 중 message 결측은 0%이고 process.command_line 결측은 99.37%다. 명령줄 필드를 필수로 두면 대부분의 이벤트가 사라지므로 message와 원본 위치를 함께 보존한다.

로컬 배포본은 시간별 JSONL.BZ2 672개(27,207,358,846바이트)다. Windows 라벨 두 파일을 실제로 집계해 9,566건이 합집합 10,593건에 모두 포함되는지 검사한다. 예상치와 차이가 나면 `label_inventory.json`의 차이 열에 표시한다. Linux 라벨은 읽지 않는다. 원본 압축 파일이 오류를 내면 해당 시간 파일의 완료 마커가 생기지 않는다. `artifacts/shards`의 Parquet와 동명의 JSON이 모두 완성된 파일 단위 캐시다.

호스트는 소문자 짧은 이름, 시각은 UTC, 코드는 문자열로 통일하여 채널·레코드 ID·시각·호스트·제공자·이벤트 코드의 SHA-256을 event_uid로 사용한다. 원본 sha256, 파일·줄 번호와 주요 필드를 함께 저장한다. 같은 복합키의 원문 바이트가 다르면 원본 줄을 다시 읽고 JSON 키 순서와 수집 메타데이터 agent.ephemeral_id·event.created만 제외하여 대조한다. 남은 본문 충돌, 미매칭 라벨, 초기 정상 기간의 공격, 불완전한 키나 파싱 오류가 있으면 학습 준비를 중단한다. 본문이 같은 재수집 행은 한 번만 사용한다. 품질 보고서 분포는 중복 제거 전이다.

원본의 D1_H0 파일 날짜를 사용하여 2024-12-23 00:00 UTC에 시작하는 것으로 해석했다. 양 PC 모두 train 종료는 2025-01-03 04:48 UTC, validation 종료는 01-06 00:00 UTC, test 종료는 01-20 00:00 UTC다. 실제 이벤트의 @timestamp로 배정한다. 28일 밖의 행 수는 분할 보고서에 남긴다. 제공자는 최초 2주를 정상 학습·보정, 이후 2주를 평가에 사용하도록 안내한다. [DEDALE 배포 지침](https://dedale.inria.fr/download.html) · [Lanvin & Majorczyk, 데이터셋 V2](https://doi.org/10.57745/Y5JLDG)

## 원형 구현과 Windows 적용

| 구성 | 확인한 구현과 이번 적용 |
|---|---|
| FT-Tree | 공개 LogAnomaly 구현의 실제 Tree·Node와 가지치기를 사용한다. MIT 라이선스와 소스를 `src/vendor/loganomaly`에 보존했다. 독립 FT-Tree 저장소에는 GitHub API에서 표준 라이선스 식별자를 확인하지 못했다. |
| Windows 토큰과 트리 | 원본 파서의 숫자 삭제 토크나이저를 건너뛰고 정규화한 공백 토큰으로 트리를 만든다. 제공자·채널·코드별로 UID 해시가 작은 train 이벤트 최대 256개를 선택한다. 이벤트별 빈도 상위 고유 토큰 96개, 가지치기 10개가 고정 구현 선택이다. 동결 트리의 가장 긴 포함 경로를 매칭한다. `template_review.parquet`에 원문, 템플릿, 사라진 옵션 표본이 있다. 표본에 드문 행동이나 긴 명령줄의 세부 내용이 누락될 수 있다. |
| dLCE | Nguyen 등의 저자 저장소는 Java JAR와 설정 및 문맥 피처용 spaCy를 사용한다. 표준 라이선스 식별자를 확인하지 못해 JAR를 배포하지 않는다. `src/_05_semantic.py`는 논문 식 (3)의 코사인 SGNS와 양의 LMI 문맥에 한정한 동의어·반의어 평균 차를 PyTorch로 구현한다. 문맥 폭 5, 음성 표본 5, unigram의 0.75승, Adam 0.01, 3 epoch는 이번 구현값이다. 문맥은 train 템플릿의 순서화된 토큰으로 정의한다. 단어사전에 들어 있는 WordNet 관계와 사전 정의한 운영 용어 쌍만 사용하고 관계 출처·적용 건수를 저장한다. |
| template2Vec | LogAnomaly 논문은 가중평균을 기술한다. 공개 참조 코드의 `template2Vec.py`는 균등 평균이고 README는 32차원 및 make로 빌드하는 lrcwe를 예시한다. 여기서는 32차원, train 템플릿 문서빈도 기반 IDF 가중평균을 사용한다. 미지 단어는 평균에서 제외하고 남은 어휘가 없으면 0번 미등록 ID로 둔다. 새 텍스트의 알려진 단어로 임시 벡터를 만들고 양의 코사인 유사도가 가장 큰 train 템플릿을 선택한다. 온라인 사전·가중치 갱신은 하지 않는다. |
| 두 LSTM | 논문의 최근 20개·stride 1·2층·128 유닛과 수량 이력 정의를 따른다. 각 분기에 2층 128을 적용하는 세부 배치와 최종 두 상태에 대한 attention, 수량 투영은 이번 구현 선택이다. 횟수 벡터와 선형 행렬의 곱을 20개 행 벡터의 합으로 계산한다. 두 모델 모두 동일한 cross-entropy, Adam 0.001, 배치 256, 최대 10 epoch, 정상 val patience 2, seed 42를 사용한다. |
| 이상 점수 | 논문의 top-k 다음 템플릿 판정을 경보 예산에 맞게 연속 음의 로그 확률로 변경했다. 미등록 대상도 다음 ID 분포에서 0번 클래스의 음의 로그 확률로 채점한다. C의 미등록 입력은 공용 ID 0이다. 임베딩과 미등록 처리 차이의 영향은 전체 및 OOV 없는 대상 집합에서 비교한다. |
| 정형 기준선 | B는 두 PC에 공통인 train 구조 사전으로 과거 20개 횟수, 현재 구조 one-hot, 과거 간격 평균·표준편차, 마지막 간격을 계산한다. 고정 seed의 균일 표본 최대 65,536개로 100개 트리를 적합한다. 시간 및 메모리를 제한하는 구현 선택이다. |

[LogAnomaly 원문](https://ijcai.org/proceedings/2019/0658.pdf) · [참조 구현과 라이선스, 고정 커밋](https://github.com/PerfectZyx/LogAnomaly/tree/634b2ff60f6d8306619af23d00f14e4369eb924c) · [FT-Tree](https://github.com/WeibinMeng/FT-Tree) · [dLCE 원문](https://aclanthology.org/P16-2074/) · [dLCE 저자 구현](https://github.com/nguyenkh/AntSynDistinction)

Sysmon의 ProcessGuid는 PID 재사용 상황에서의 추적 식별자다. 명령줄·해시·부모 객체를 원문 추적용으로 보존한다. 부모·자식 그래프는 학습하지 않는다. 해시·GUID·명시적 PID 등 식별 값은 텍스트에서 치환한다. 날짜나 숫자를 일괄 삭제하지 않는다. IPv4 모양 토큰은 주소로 파싱되는 경우에만 범주로 치환하므로, 버전처럼 주소와 형태가 같은 값은 오인할 수 있다. [Microsoft Sysmon](https://learn.microsoft.com/en-us/sysinternals/downloads/sysmon)

## 결과 파일 읽기

`results/<experiment_id>/` 아래에 실험별 파일을 생성한다. 입력 목록·코드·환경 버전·설정이 실험을 구분한다. 정상 완료한 모델은 동일 실험에서 재사용한다. 중단된 모델은 해당 모델 학습을 처음부터 다시 수행한다.

- 전처리 캐시는 템플릿과 입력 Parquet를 보관하고, 결과 폴더는 설정·검증 요약을 보관한다. 전체 생성물에는 `experiment_config.json`, `data_quality_report.json`, `label_matching_report.json`, `templates.json`, `categories.json`, 검수 표본 및 PC·분할별 Parquet 6개를 만든다. 배열의 0부터 시작하는 인덱스와 과거 구간의 시작점을 저장한다. 시각 동률은 원본 위치로 정렬한다.
- 학습 후에는 A/C 체크포인트·epoch 이력, B 모델, dLCE 어휘·가중치·벡터, 모델당 크기·시간·처리량이 저장된다. 처리량은 test 배치 읽기부터 예측 파일 기록까지의 경과시간 기준이며 원본 압축 해제 시간은 제외한다. 크기는 탐지기 체크포인트 바이트 기준이며 별도 의미 벡터와 공통 전처리 캐시는 제외한다.
- 평가 후에는 `thresholds.json`, `model_comparison.csv`, `event_predictions.parquet`, `alerts.parquet`, `test_population.json`, `supplementary.csv` 및 사례 표 cases.parquet, 비교 PNG 6개가 생긴다. AP와 사다리꼴 PR-AUC를 구분한다. 보조 윈도우 평가는 주 마스크에서 최근 20개 입력 및 대상 중 class 1 존재 여부로 다시 평가한다.
- 관측 host-day는 평가 가능한 대상이 하나라도 있는 UTC 날짜·PC 조합이다. 짧게 켜진 날도 하루로 세고 하루 전체가 비면 제외한다. 병합된 경보 안에 class 1 경보 이벤트가 있으면 class 1, 그다음 class 2가 있으면 class 2 관련, 나머지가 오탐이다. 라벨 기반 구간 탐지율과 지연은 실제 공격 단계 경계와 다를 수 있다.
- 임계값 후보는 validation 점수 상위 꼬리에서 전체 범위까지 128개 분위수와 최대값 초과 경계다. 높은 경계부터 처음 경보 예산을 초과하기 전까지 낮춘다. 동일 예산은 test 오탐 수를 보장하지 않는다. 경보 예산을 위한 보정과 모델 최적화는 별개다.

실제 원본 전체를 pandas에 올리지 않는다. 시간 파일별 캐시와 DuckDB 디스크 정렬을 사용하며 평가 셀은 정렬된 test **예측 열**을 메모리에 올린다. 실행에 충분한 디스크와 RAM을 확보한다. 결과는 기록된 Windows PC·라벨 범위 내에서 해석한다.

## 검증 재실행

```powershell
.\.venv\Scripts\python.exe -m tests.smoke
```

완료된 실제 원본 시간 파일 캐시에서 양 PC와 세 구간을 뽑아 별도 임시 디렉터리에서 검증한다. 대상 인덱스·분할·라벨 매칭 실패 시 중단·모델 입력 차원을 확인한다. 지표·경보 병합·평가 파일·그래프 경로 검증용 수제 점수는 임시 디렉터리에서만 사용한다.

