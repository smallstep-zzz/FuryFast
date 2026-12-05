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
| `agent_contract` | 작업 순서와 지켜야 할 규칙 |

흐름: `get_context` → `claim_experiment` → 요청서의 variant·measure·guardrails대로 NPU 서버에서 실행(FuryNo5 경로) → `submit_result`.
브라우저의 실험 탭은 "에이전트 대기 중 → 진행 중 → 판정"을 자동으로 보여 주고, 직접 입력란은 에이전트 없이 쓰는 예비 수단입니다.
