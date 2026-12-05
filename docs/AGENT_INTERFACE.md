# 에이전트 연결: 사람이 복사하지 않는 방식

웹은 사람이 보는 화면이고, Claude Code·Codex 같은 CLI 에이전트는 **MCP 도구**(표준 방식)나 **`furyfast` CLI**로 같은 서버를 읽고 씁니다.
FHA 같은 호스트는 서버만 띄우면 됩니다.

```bash
furyfast serve --port 0 --program model.json   # 첫 줄에 {"url": "..."} 출력: 호스트가 읽어서 브라우저로 연다
```

## 연결 (한 번)

```bash
pip install -e ".[mcp]"
claude mcp add furyfast -- furyfast-mcp
codex mcp add furyfast -- furyfast-mcp
```
서버 주소가 기본(`http://127.0.0.1:18931`)이 아니면 `FURYFAST_URL` 환경변수를 줍니다. 설정 파일을 바꾸는 명령이라 직접 실행하세요.

## 에이전트가 쓰는 도구 (토큰을 아끼려고 작게)

| MCP 도구 / CLI | 용도 |
|---|---|
| `get_context(since)` / `furyfast context` | 변경분만. 선택, 상위 발견, 실험 큐, 연결된 에이전트 |
| `discover` / `furyfast discover` | 발견(회피법 포함)과 측정 계획. `node`를 주면 그 연산 시간도 |
| `llm_queue` / `furyfast llm-queue` | 규칙으로 못 푸는 질문만, 알려진 회피법 포함 |
| `plan_experiment(finding)` | 발견을 실험 요청서로 |
| `claim_experiment(agent)` / `furyfast claim` | 대기 중인 실험 하나를 가져감(한 번에 한 소유자) |
| `submit_result(...)` / `furyfast result` | 결과 반환. 컴파일 실패 로그가 알려진 실패면 회피 실험이 자동 생성됨 |
| `submit_measurements(latency_us)` / `furyfast measure mm_1=80` | 연산별 측정값(μs). 반복 묶음은 한 개만 재도 나머지에 적용 |
| `record_decision(key, decision)` / `furyfast decide` | `llm_queue` 항목에 대한 판단을 기록. 웹에 표시되고 열린 질문에서 빠짐 |
| `submit_device_profile(target, path)` / `furyfast profile` | FuryNo5 `furyfast.device-profile.v1`(공식 trace 요약)을 패키지 sha256에 등록 |
| `agent_contract` | 작업 순서, 지켜야 할 규칙, 실험 종류별로 쓸 기존 도구(playbook) |

흐름: `get_context` → `claim_experiment` → 요청서의 variant·measure·guardrails대로 NPU 서버에서 실행(FuryNo5 경로) → `submit_result`.
브라우저의 실험 탭은 "에이전트 대기 중 → 진행 중 → 판정"을 자동으로 보여 주고, 직접 입력란은 에이전트 없이 쓰는 예비 수단입니다.

## 안전과 상태

- 서버는 `127.0.0.1`에만 열리고, `Host`가 loopback이 아니거나 `Origin`이 외부이면 403, POST는 `X-FuryFast: 1` 헤더가 필요합니다.
  다른 웹사이트가 로컬 서버에 몰래 요청하는 것(CSRF, DNS rebinding)을 막기 위해서입니다. CLI·MCP·웹 화면은 이 헤더를 자동으로 보냅니다.
- 프로그램·측정·실험·결정·프로파일은 `~/.cache/furyfast/state.json`에 저장되어 서버를 다시 켜도 이어집니다(`FURYFAST_STATE`로 위치 변경).
  `--program`으로 다른 이름의 프로그램을 주면 새로 시작합니다.
- 에이전트가 가져간 실험(claimed)은 30분 안에 결과가 없으면 대기열로 돌아갑니다.
