# 레니게이드의 양자화 지원: SDK에서 확인한 것

확인 대상: 서버 `furiosa-npu1`의 `furiosa-kernels` / `furiosa-tcc` / `furiosa-torch` 2026.4.0 설치본(소스 읽기만 했고 실행하지 않음).
하드웨어 사양(사용자 제공): BF16 256 TFLOPS, FP8 512 TFLOPS, INT8 512 TOPS, INT4 1024 TOPS, 1.0 GHz.

| 형식 | SDK에서 확인한 것 | 근거 | 계획기 |
|---|---|---|---|
| FP8 (`f8_e4`) W8A8 | SDK에 `qwen3_6_35b_a3b`(FP8) 커널이 있어 35B-A3B급 MoE가 공식 지원됨. 가중치와 동적으로 양자화한 활성값을 `contract`. 그룹/텐서 스케일. **8비트 연산이 실제로 쓰임** | `kernels/mistral/common/*_w8fa8f.py`, `kernels/qwen3_5/mlp.py`, `common/dynamic_quantization.py` | `fp8` ("SDK 지원 형식만" 옵션에서 8비트로 사용. 기본 사다리는 오차가 작은 int8w). 속도 이득은 모델링하지 않음 |
| MXFP4 (`f4_e2` + 8비트 공유 지수, 32개 단위) | 4비트로 메모리에 두고 커널 안에서 룩업 테이블로 bf16으로 풀어 `contract`. 연산은 bf16 | `kernels/gpt_oss/common/blockwise_moe_w4fa16kv16.py`, `kernels/common/mxfp4.py`, `kernels/quantize.py`, solar_open 커널 | `mxfp4` (4비트 허용 시) |
| INT8 가중치(weight-only) | SDK 커널이 int8로 곱하는 예는 찾지 못함. 그러나 **torch 경로에서 컴파일·실행됨(실측)**: NPU에 int8 가중치가 올라가고(bf16의 절반 바이트) 그래프 안에서 bf16으로 되돌려 곱함. 3개 크기에서 지연 0.85~0.92배(bf16 대비) | 2026-12-06 실측 `bench/pilot_int8w.jsonl`, 인자 dtype 확인 | `int8w` |
| INT4 (`i4`) | TCL `ElementType`에 정의(−8~7)되어 있으나, 이를 곱하는 커널은 찾지 못함. 표의 INT4 1024 TOPS 경로는 **확인하지 못함** | `tcl/_primitive/_element_type.py` | 없음 |
| FP16 | `torch.nn.Linear` fp16은 컴파일 실패(`Primitive Mul` 미지원) | 2026-12-06 시험 | 없음 |

## 해석

- 4비트는 "INT4 연산"이 아니라 **MXFP4 저장 + bf16 연산**이 공식 경로입니다. 줄어드는 것은 메모리와 읽기 대역폭입니다.
- MoE에는 이미 `w4fa16kv16` 커널(gpt-oss-120b, Solar-Open)이 있어서, Qwen4 같은 MoE의 전문가 가중치를 같은 방식으로 다룰 수 있는
  가능성이 큽니다. 다만 Qwen4(하이퍼 커넥션, n-gram PLE, 인덱서)용 커널은 SDK에 없습니다.
- 이 경로들은 모두 TCL 커널 수준입니다. 표준 torch 경로(`prepare_model`)로 4비트를 표현하는 방법은 확인하지 못했습니다.

## 아직 모르는 것

- MXFP4 가중치를 만드는 공식 변환 도구(가중치 → f4_e2 + 스케일)의 위치와 입력 형식. SDK에는 dequantize 쪽만 있습니다.
- 정확도: MXFP4 오차는 형식에서 유도한 추정(0.144)일 뿐 측정이 아닙니다.
- `i4` 연산 경로 존재 여부(별도 SDK나 컴파일러 옵션일 수 있음).


## 측정한 오차 (Qwen4 20번 층 전문가 256개)

int8w 가중치 0.84%/전문가 출력 1.46%, FP8 2.57%/4.34%, MXFP4(단순 최근접) 11.7%/20.1%. 상세와 한계는 [QWEN4_PLAN.md](QWEN4_PLAN.md).
