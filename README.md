# aperture-style-lab

`aperture-world-portrait-hd`용 **로컬 AI 색감·톤 스타일 학습 스튜디오**입니다.  
원본(`촬영사진모음`)과 보정본/레퍼런스(`보정후`) 폴더를 지정하면 자동으로 쌍을 매칭·검수하고, 미분 가능 톤 렌더러로 최적 슬라이더를 역추정한 뒤, 경량 ONNX 모델(`style_model.onnx` + `style_manifest.json`)로 내보내고 A/B 선호도 학습(DPO)으로 계속 다듬을 수 있습니다.

> **Read-Only 보장**: 기존 웹 앱 저장소(`aperture-world-portrait-hd`)는 계약(Contract) 참고용으로만 사용되며 절대 수정하지 않습니다.

## 진행 현황

- [x] **Foundation & Contract**: `contracts/aperture_contract_v1.json` (`core13` 기본 + `full40` 확장), `contracts/reference_feature_extractor.js`, 68D 피처 추출기(JS↔Python 오차 `< 1e-4` 검증)
- [x] **Step 1. 자동 데이터셋 구축 & 로컬 검수 UI**: 다중 포맷 안전 로더(JPG/PNG/WebP + HEIC/RAW 폴백), 3단계 색감-불변 1:1 매칭 엔진, `reference_only` 자동 분류, FastAPI 다크룸 검수 UI
- [x] **Step 2. 미분 가능 톤 렌더러 & 슬라이더 역추정(Inverse Fitting)**: `contracts/reference_tone_renderer.js`, `aperture_torch.py` (`core13`/`full40`, 이중 `softProtectHighlights`, HSL/Curve, clarity/sharp/vig), 통합 `golden_verify.py` (68D 피처 + 골든 3장 렌더러 오차 검증), GPU/CPU 역추정 및 `reference_only` Style Prior 정규화, UI Step 2 탭
- [x] **Step 3. 스타일 예측 모델 학습, `<100KB` ONNX 내보내기 & 선호도 튜닝(DPO/RLHF)**: Residual MLP (`68→64→64→D`, 표준화·바운드 내장), 2단계 학습(Stage A 회귀 + Stage B 미분가능 렌더러 E2E), Opset 17 FP32 단일 파일 ONNX + `style_manifest.json`, `feedback_logs.jsonl` 스키마 & A/B 비교 UI 훅 + 연속형 DPO 미세조정
- [x] **모바일 전용 원핸드 강화학습 투표 (`/mobile`) & 자동 DPO 업그레이드**: `390×844` 원핸드 A/B 분할·전체화면 전환·1:1 확대·원본 길게 비교·백그라운드 프리로드, N건(기본 25건) 누적 시 자동 DPO 검증·승격/롤백, LAN QR 런처(`scripts/run_mobile_studio.bat`) & 4~6자리 PIN 잠금(`HttpOnly` 세션 쿠키)

## 최종 산출물 플러그인 패키지

```text
exports/<style_name>/
├── style_model.onnx      # FP32 · Opset 17 · 단일 파일 (외부 .data 없음, ~55-65 KB < 100 KB)
└── style_manifest.json   # schema_version, 68D 입력 규격, 출력 슬라이더 키/범위, SHA-256, 학습 통계
```

## Windows (RTX 5070 Ti) 빠른 시작

RTX 5070 Ti는 Blackwell(`sm_120`) 아키텍처이므로 **PyTorch CUDA 12.8(`cu128`)** 이상이 필요합니다.

```powershell
# 1. 환경 자동 설정 및 CUDA sm_120 검증
powershell -ExecutionPolicy Bypass -File scripts\setup_win_rtx50.ps1

# 2. 로컬 다크룸 스튜디오 실행 (http://127.0.0.1:8765)
scripts\run_studio.bat

# 3. 스마트폰 원핸드 A/B 강화학습 서버 실행 (LAN QR코드 출력, 선택적 PIN 지정 가능)
scripts\run_mobile_studio.bat 2468
```

## 스마트폰 접속 가이드 (`/mobile` 원핸드 A/B + 자동 DPO)

스마트폰으로 틈틈이 A/B 비교 투표만 하면, 설정한 건수(기본 `25`건, 모바일 상단 게이지 `⚙`에서 변경 가능)가 쌓일 때마다 집 PC(RTX 5070 Ti)가 백그라운드에서 **DPO 미세조정 → 검증 비교 → 개선 시 자동 승격(`v1 → v2` + ONNX 자동 갱신) / 악화 시 자동 롤백**을 수행합니다.

### 1) 집 Wi-Fi (LAN) 접속 + PIN 보호
1. 프로젝트 루트에 `.env` 파일로 PIN 설정(또는 실행 시 `--pin` 인자 전달):
   ```env
   APERTURE_MOBILE_PIN=2468
   ```
   *(기본값: 집 PC 로컬 `127.0.0.1`은 PIN 생략, 폰/외부 접속은 4~6자리 PIN + `HttpOnly` 세션 쿠키 필수)*
2. `scripts\run_mobile_studio.bat` 실행 (Windows 방화벽 최초 팝업 시 **개인 네트워크 허용** 클릭)
3. 콘솔에 출력된 **터미널 QR코드**를 스마트폰 카메라로 찍어 `http://<집PC_LAN_IP>:8765/mobile` 바로 열기

### 2) 외부(5G) 접속 — Tailscale (3줄 가이드 · 가장 안전, 포트포워딩 불필요)
1. 집 PC와 스마트폰에 각각 [Tailscale](https://tailscale.com) 설치 후 같은 계정으로 로그인합니다.
2. 집 PC에서 `scripts\run_mobile_studio.bat 2468` (또는 `.env` PIN 설정)으로 서버를 실행합니다.
3. 스마트폰 브라우저에서 `http://<집PC의_Tailscale_IP>:8765/mobile` 접속 후 PIN으로 잠금 해제합니다.

### 3) 외부(5G) 접속 — Cloudflare Tunnel (3줄 가이드 · 앱 설치 없이 HTTPS URL)
1. 집 PC에 `winget install Cloudflare.cloudflared` 설치 후 `.env`에 `APERTURE_MOBILE_PIN=2468`을 반드시 설정합니다.
2. 집 PC에서 `scripts\run_mobile_studio.bat`을 띄운 뒤, 새 터미널에서 `cloudflared tunnel --url http://127.0.0.1:8765`를 실행합니다.
3. 출력된 `https://<random>.trycloudflare.com/mobile` 주소를 폰에서 열고 PIN을 입력합니다. *(터널 프록시 요청은 `CF-Connecting-IP`로 감지되어 PIN이 강제 적용됩니다.)*

## CLI 사용법

```bash
# 시스템·포맷·계약 진단
aperture-style-lab info

# Step 1: 폴더 자동 매칭 스캔 및 dataset.json 저장
aperture-style-lab scan --name my_portrait --raw "D:\photos\raw" --edited "D:\photos\edited"

# Step 2: 68D 피처 + 골든 3장 JS↔PyTorch 오차 검증
aperture-style-lab golden-verify

# Step 2: 확정 쌍 슬라이더 역추정 (RTX 5070 Ti GPU 자동 활용)
aperture-style-lab fit --dataset my_portrait --profile core13 --steps 220 --resolution 384 --prior-weight 0.08

# Step 3: 2단계 학습 & <100KB ONNX + style_manifest.json 내보내기
aperture-style-lab train --dataset my_portrait --style warm_portrait --profile core13 --epochs 180 --e2e-epochs 30

# Step 3: 체크포인트 단독 재내보내기
aperture-style-lab export --checkpoint workspace\datasets\my_portrait\models\warm_portrait\model.pt --style warm_portrait

# Step 3: feedback_logs.jsonl 기반 DPO 선호도 미세조정 및 ONNX 재내보내기
aperture-style-lab tune-dpo --dataset my_portrait --style warm_portrait --profile core13 --steps 60 --beta 2.0

# 로컬 검수·역추정·학습·A/B 평가 UI 실행
aperture-style-lab serve --host 127.0.0.1 --port 8765
```

## 지원 이미지 포맷

| 계열 | 확장자 | 기본 지원 | 고품질 옵션 (`pip install -e ".[formats]"`) |
|---|---|---|---|
| 일반 | `.jpg`, `.jpeg`, `.png`, `.webp`, `.tif`, `.tiff`, `.bmp` | Pillow 기본 지원 | — |
| HEIF | `.heic`, `.heif` | 시스템 코덱 폴백 (미설치 시 안내 경고) | `pillow-heif` |
| 카메라 RAW | `.arw`, `.cr2`, `.cr3`, `.nef`, `.dng`, `.raf`, `.orf`, `.rw2`, `.pef`, `.srw` | TIFF/내장 JPEG 프리뷰 추출 폴백 | `rawpy` (embedded thumb / demosaic) |

## 개발 / 테스트

```bash
pip install -e ".[dev]"
pytest -v
```
