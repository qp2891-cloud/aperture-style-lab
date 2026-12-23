# aperture-style-lab

`aperture-world-portrait-hd`용 **로컬 AI 색감·톤 스타일 학습 스튜디오**입니다.  
원본(`촬영사진모음`)과 보정본/레퍼런스(`보정후`) 폴더를 지정하면 자동으로 쌍을 매칭·검수하고, 향후 Step 2~3에서 미분 가능 톤 렌더러 역추정 및 경량 ONNX 모델(`style_model.onnx` + `style_manifest.json`)을 내보냅니다.

> **Read-Only 보장**: 기존 웹 앱 저장소(`aperture-world-portrait-hd`)는 계약(Contract) 참고용으로만 사용되며 절대 수정하지 않습니다.

## 진행 현황

- [x] **Foundation & Contract**: `contracts/aperture_contract_v1.json` (`core13` 기본 + `full40` 확장), `contracts/reference_feature_extractor.js`, 68D 피처 추출기(JS↔Python 오차 `< 1e-4` 검증)
- [x] **Step 1. 자동 데이터셋 구축 & 로컬 검수 UI**: 다중 포맷 안전 로더(JPG/PNG/WebP + HEIC/RAW 폴백), 3단계 색감-불변 1:1 매칭 엔진, `reference_only` 자동 분류, FastAPI 다크룸 검수 UI
- [ ] **Step 2. 미분 가능 톤 렌더러 & 슬라이더 역추정(Inverse Fitting)**: `golden_verify.py` (피처 + 렌더러 JS↔PyTorch 검증), GPU 역추정, Style Prior 정규화
- [ ] **Step 3. 스타일 예측 모델 학습, ONNX 내보내기 & 선호도 튜닝(DPO/RLHF)**: Residual MLP(`<100KB`), `feedback_logs.jsonl` 스키마 & A/B 비교 UI 훅

## Windows (RTX 5070 Ti) 빠른 시작

RTX 5070 Ti는 Blackwell(`sm_120`) 아키텍처이므로 **PyTorch CUDA 12.8(`cu128`)** 이상이 필요합니다.

```powershell
# 1. 환경 자동 설정 및 CUDA sm_120 검증
powershell -ExecutionPolicy Bypass -File scripts\setup_win_rtx50.ps1

# 2. 로컬 다크룸 스튜디오 실행 (http://127.0.0.1:8765)
scripts\run_studio.bat
```

## CLI 사용법

```bash
# 시스템·포맷·계약 진단
aperture-style-lab info

# 폴더 자동 매칭 스캔 및 dataset.json 저장
aperture-style-lab scan --name my_portrait --raw "D:\photos\raw" --edited "D:\photos\edited"

# 로컬 검수 UI 실행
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
