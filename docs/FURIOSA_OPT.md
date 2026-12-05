# furiosa-opt를 FuryFast에서 쓰는 방법

근거: [furiosa-ai/furiosa-opt](https://github.com/furiosa-ai/furiosa-opt)의 `docs/src/tools/kernel-optimizer.md`와
`docs/src/quick-start/kernel-validation.md`, FuryNo5 README의 "furiosa-opt 연결"절. 아래 "확인함"은 이 문서를 읽은 범위입니다.

## 1. furiosa-opt가 주는 것 (확인함)

| 도구 | 하는 일 | 필요한 것 |
|---|---|---|
| `cargo furiosa-opt compile [FILTER] -p PKG` | `#[device]` 커널을 **실행 없이** 번역·검증. 매핑·shape 오류를 잡음 | Rust 툴체인, NPU 불필요 |
| `--message-format json` | 컴파일 진단을 기계가 읽는 형식으로 출력 | 위와 동일 |
| `--dump-schedule FILE` | 정적 스케줄 JSON(Schedule Viewer용). 커널 하나만 | 위와 동일 |
| `--dump-visa FILE` | 중간 vISA. 커널 하나만 | 위와 동일 |
| 일반 `cargo run/test` | CPU에서 실행해 host oracle과 값 비교 | NPU 불필요 |
| `cargo furiosa-opt run/test` | 실제 NPU 실행 | 물리 NPU + SDK |

문서가 직접 밝힌 한계: 컴파일은 수치 정확성의 증명이 아니고, **스케줄은 처리량 측정이 아니며**
릴리스·shape·dtype·매핑이 같을 때만 makespan을 비교할 수 있습니다.

## 2. 비용이 낮은 순서의 사다리 (FuryFast가 따르는 순서)

1. **규칙 검사**(이미 구현): 로컬 메모리·타일 배수 같은 산술 규칙, 문서화된 실패 사례.
2. **컴파일만**(`compile`): 번역·검증 실패를 NPU 없이 확인. 실패 로그는 규칙 레지스트리와 자동 대조.
3. **CPU 실행 + oracle**: 값과 `rel_error`를 NPU 없이 확인.
4. **스케줄 dump**: 컴파일러가 만든 DMA·연산 겹침과 makespan으로 "예측" 시간을 교체(측정은 아님).
5. **NPU 실행**: 실제 시간. 공유 서버 규칙(한 번에 하나, `fury run`)을 지킵니다.

앞 단계에서 걸러질수록 뒤의 비싼 단계를 아낍니다. 실험 요청서의 `guardrails`가 이 규칙을 담습니다.

## 3. FuryFast 기능과의 연결

| FuryFast | furiosa-opt 사용 | 상태 |
|---|---|---|
| 컴파일 위험의 "관측된 실패" | `compile --message-format json` 로그 → `risks.match_log`로 알려진 실패 대조 → 회피법 | 어댑터 구현([furiosa_opt.py](../furyfast_core/furiosa_opt.py)), 이 환경에서는 미실행 |
| 실험(대체·트레이드오프) 1단계 게이트 | 변형 커널을 `compile`만 해서 번역 가능 여부 확인 | 요청서에 단계 정의, 실행은 미연결 |
| 정확도 | CPU 실행 + oracle로 `rel_error` | 결과 입력란 있음, 자동 수집 미연결 |
| 시간 띠/Gantt의 겹침 | `--dump-schedule`의 실제 스케줄로 "의존성만 고려한 이상적 겹침"을 교체 | **미구현**: 아래 이유 |
| 대체 실험의 vISA | `--dump-visa`로 변형 전후 비교 | 미구현 |

`capture`는 새로 만들지 않고 FuryNo5의 `python -m tplmachine capture`(내부에서 `cargo furiosa-opt compile` 호출,
원본 산출물·해시·로그 보존)를 호출합니다. 신뢰한 프로젝트에만 `allow_build_scripts=True`를 줍니다.
cargo의 build.rs와 proc macro가 호스트 코드를 실행하기 때문입니다.

**스케줄 JSON 파싱을 미룬 이유:** FuryNo5 README가 밝히듯 실제 vendor schedule/vISA fixture를 아직 확보하지 못했고,
형식을 추측해 파싱하지 않는 것이 이 프로젝트의 원칙입니다. 한 번 `capture`한 실제 산출물을 fixture로 보존한 뒤,
필드 매핑(`inspect-schedule --mapping`)을 선언하고 그 위에 Gantt 교체를 얹는 순서가 안전합니다.

## 4. TCL 경로와 furiosa-opt 경로의 구분

FuryBoost 보고서가 인용한 공식 설명대로, TCL은 계산 의미를 적고 컴파일러가 배치·융합을 정하는 경로이고,
Rust/vISA는 메모리 배치와 실행 스케줄을 직접 제어하는 경로입니다. 실험 종류도 이에 맞춥니다.

- `strategy`, `compile_options`, `tcl_partial`, `tcl_whole`: FuryNo5의 TCL·컴파일 경로.
- vISA/Rust 커널 변형: furiosa-opt 경로. 병목이 단일 커널로 좁혀진 뒤에만 검토합니다.

## 5. 이 환경의 상태와 위험

- 내 Mac에는 `cargo-furiosa-opt`가 없습니다. 서버 `furiosa-npu1`에서도 `find`(깊이 5)로 설치 흔적을 찾지 못했습니다
  (다른 사용자의 `furiosa-opt-models` 소스 폴더만 보임). FuryBoost 보고서도 3번 서버에서 미발견이라고 적었습니다. 설치는 하지 않았습니다.
- 설치하려면 Rust 툴체인과 호환 Linux x86-64 환경이 필요하고, build.rs 신뢰 문제가 있어 승인 후에 진행해야 합니다.
- NPU 실행은 사용자가 확정한 규칙(1번 NPU만, 독점 `-x` 금지, 컴파일은 한 번에 하나)을 따릅니다.
