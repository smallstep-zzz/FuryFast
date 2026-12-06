# FHA가 FuryFast로 방향을 잡고 포팅하는 흐름

현재: FHA → FuryNo5로 포팅 → fxbX로 묶고 실행.
제안: FHA → **FuryFast로 방향 결정** → FuryNo5로 포팅(결정 반영) → fxbX로 묶고 실행(이후 동일).
fxbX 패키징은 바꾸지 않고, 포팅 앞에 "무엇을 어떻게 줄일지"를 정하는 단계만 넣습니다.

| 단계 | FHA가 하는 일 | FuryFast 도구 | 상태 |
|---|---|---|---|
| 1 | 웹과 API를 띄움 | `furyfast serve --port 0` (출력 첫 줄 JSON에 url) | 구현됨 |
| 2 | 모델 구조 파악 | `load_model_table(repo)` / `furyfast quant-table repo` (safetensors 헤더만, 가중치 없음) | 구현됨 |
| 3 | 목표 설정 | `quant_plan(target_gib=…)` / `furyfast quant-plan --target-gib …` / 화면 슬라이더. 셋은 같은 설정을 공유 | 구현됨 |
| 4 | 실행 방식 결정 | 계획의 `exec.mode`: 모델이 가용 메모리의 절반 이하면 `in_memory`(디스크 저장 없이 메모리에서 양자화해 NPU로 전송), 아니면 `stream_shards`(샤드 하나씩) | 판정 구현됨, 실행기는 미연결 |
| 5 | 최적화 후보 탐색 | `discover`, `plan_experiment`, `claim_experiment`, `submit_result` (연산 수준 예측과 실험) | 구현됨 |
| 6 | 포팅 | FuryNo5가 계획의 `units`(역할·층·방식)를 정밀도 지도로 받아 변환 | **미연결**: FuryNo5 쪽 입력 형식 합의 필요 |
| 7 | 검증 | 수치 비교와 지연을 `submit_result`로 제출 → 계획의 손실 추정이 실제와 맞았는지 기록 | 구현됨(수치 측정은 FuryNo5/에이전트 몫) |
| 8 | 패키징 | fxbX (변경 없음) | 기존 |

## 계획이 정하는 것과 정하지 않는 것

- 정하는 것: 역할×층 단위로 `bf16 / int8w / mxfp4 / host(룩업 표를 호스트 메모리에) / drop(MTP·비전 제외)`.
- 정하지 않는 것: 실제 오차. 손실 지표는 `quant_rules.json`의 우선값에서 나온 **추정**입니다. 보정 데이터(층별 출력 오차)가
  쌓이면 같은 파일의 `sens`를 바꿉니다.
- `int8w`: 가중치만 int8로 저장하고 그래프 안에서 bf16으로 되돌리는 방식(메모리 절감, 속도 이득 없음). SDK 커널이 쓰는 방식은 아니고
  torch 경로에서 컴파일되는지 시험하는 중입니다.
- `mxfp4`: SDK가 실제로 지원하는 4비트입니다(MXFP4 가중치를 메모리에 두고 커널 안에서 bf16으로 조회). 자세한 근거는
  [RNGD_QUANT_SUPPORT.md](RNGD_QUANT_SUPPORT.md).
- 룩업 표를 `host`로 두면 포팅 쪽이 토큰마다 필요한 행만 CPU에서 모아 NPU에 넣어야 합니다. 포팅 변경이 필요한 선택입니다
  (설정에서 끌 수 있음).

## 공유 서버 규칙과의 관계

- 가용 메모리는 FuryFriends가 허락한 양입니다. 200GB 한도여도 실제로는 100GB 정도만 쓰는 경우가 많아서 기본값을 100GiB로
  두었고, 슬라이더 옆 입력(또는 `--avail-gib`)으로 바꿉니다. 다른 사용자에게 양해를 구한 뒤 200으로 올리면 판정이 바뀝니다.
- 장치는 npu1만, 컴파일은 한 번에 하나, 프로세스 메모리 80GiB 이하 규칙은 그대로입니다. `in_memory` 판정이 나와도 이 규칙을
  넘지 않는지는 실행하는 쪽이 확인합니다.
