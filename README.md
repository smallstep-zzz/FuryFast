# FuryFast

NPU 최적화를 **발견** 중심으로 다루는 작업 공간입니다. 연산을 JSON(의미 IR)으로 적으면, 병목·반복·더 빠른 대체·정확도/속도 트레이드오프·컴파일 위험(이유와 회피법 포함)을 찾아내고,
실험 요청을 만들어 Claude Code·Codex 같은 CLI 에이전트가 MCP 또는 CLI로 가져가 실행하게 합니다. 웹 화면은 사람이 보는 용도입니다.

**상태:** 초기 버전. 하드웨어 값(`hardware.json`)과 오차 모델은 **임시 값**이라 RNGD 실측이 아닙니다. 실제 NPU 실행·TCL/vISA 변환은 연결되어 있지 않고, 실험은 에이전트가 실행해 결과를 돌려주는 방식입니다.

```bash
pip install "furyfast-core[mcp] @ git+https://github.com/smallstep-zzz/furyfast.git"
furyfast serve --port 0        # 첫 줄에 {"url": ...} 출력. 브라우저로 열기
claude mcp add furyfast -- furyfast-mcp
codex mcp add furyfast -- furyfast-mcp
```

- 기획: [docs/UI_DISCOVERY.md](docs/UI_DISCOVERY.md)
- 에이전트 연결: [docs/AGENT_INTERFACE.md](docs/AGENT_INTERFACE.md)
- furiosa-opt 활용: [docs/FURIOSA_OPT.md](docs/FURIOSA_OPT.md)
- 테스트: `pip install -e ".[mcp]" pytest && pytest`

Apache-2.0. Furiosa 공식 제품이 아니며 SDK·모델 가중치를 재배포하지 않습니다.
