# CRANE Anti-Drone Defense System — 개발 일지

> 이 문서는 날짜별로 개발 과정을 기록합니다. 팀원 모두가 진행 상황을 한눈에 파악할 수 있도록 관리합니다.

---

## 📅 2026-05-04 (D-24) — 추적 오버슈트 완화 및 가장자리 탐지 개선

상세 기록: [`docs/2026-05-04-tracking-tuning.md`](2026-05-04-tracking-tuning.md)

- Dynamixel Pan/Tilt 제어 속도, 가속도, 프레임당 이동량을 낮춰 드론 중심 조준 시 카메라가 지나치는 문제를 완화했다.
- 중앙 근처에서 현재 모터 위치를 다시 goal position으로 잡는 브레이크 로직을 추가했다.
- 화면 가장자리에서 드론 bbox가 잘릴 때 놓치지 않도록 거리 상한, aspect ratio 필터, 높은 confidence 기준을 완화했다.
- 변경 사항을 GitHub `master` 브랜치에 push했다.

---

## 📅 2026-05-03 (D-25) — 주제 전환 및 프로젝트 신규 구축

### 1. 주제 전환 결정

**기존 주제**: CCTV 범죄자 추적 + 드론 연계 시스템  
**신규 주제**: 안티드론 방공 시스템 (Counter-UAS)

**전환 사유** (상세: `docs/topic_change_briefing.md` 참고):

| 문제 | 요약 | 시현장 성공률 |
|------|------|:---:|
| STT "살려주세요" | Babble Noise 환경(시현장)에서 인식 불가능 | 30~50% |
| Re-ID 겹침 | A·B 몸싸움 후 분리 시 ID Swap 발생 | 30~40% |
| CCTV→드론 핸드오프 | 카메라 시점 차이로 cross-view Re-ID 실패 | 40~60% |

→ **안티드론 방공은 단일 객체 추적이므로 위 3개 문제가 구조적으로 발생하지 않음**  
→ 시현장 데모 성공률 **85~95%** 예상

---

### 2. `antidrone_yubin` 프로젝트 생성

#### 프로젝트 구조

```
antidrone_yubin/
├── main.py                      ← 메인 루프 (6단계 교전 프로토콜)
├── run.sh                       ← 실행 스크립트
├── drone_yolov8s.pt → symlink   ← 드론 전용 YOLO 모델
├── yolo26n.engine → symlink     ← 폴백 모델
├── docs/
│   ├── topic_change_briefing.md ← 주제 전환 검토 문서
│   └── devlog.md                ← 이 파일 (개발 일지)
├── src/
│   ├── config.py                ← 설정값 (모터/레이저/교전)
│   ├── control/
│   │   ├── camera.py            ← CCTV 카메라 (yubinyolo26에서 재활용)
│   │   ├── motor.py             ← Dynamixel Pan/Tilt (재활용+게인 튜닝)
│   │   └── laser.py             ← ★ 신규: GPIO 레이저 포인터 제어
│   ├── core/
│   │   ├── state.py             ← ★ 신규: 6단계 교전 상태 머신
│   │   ├── decision.py          ← ★ 신규: Sticky Tracking + 교전 로직
│   │   └── threat_analyzer.py   ← ★ 신규: 칼만필터 + 위협 분석 엔진
│   ├── vision/
│   │   └── vision_tracker.py    ← 드론 전용 YOLO (drone_target에서 가져옴)
│   ├── ui/
│   │   └── display.py           ← ★ 신규: 군사급 방공 HUD 인터페이스
│   └── utils/
│       └── resource_monitor.py  ← 메모리 모니터 (재활용)
```

#### 재활용/제거 내역

**✅ 재활용한 코드** (yubinyolo26 / drone_target 출처):
- `camera.py` — 카메라 스트림 (변경 없음)
- `motor.py` — Dynamixel PD 제어 (게인 KP=0.28, KD=0.07로 조정)
- `resource_monitor.py` — 메모리 감시 (변경 없음)
- `vision_tracker.py` — drone_yolov8s 모델 탐지 (drone_target에서 그대로)

**❌ 제거한 코드** (범죄자 추적 전용):
- `src/audio/` 전체 (STT, VAD, DOA)
- `src/vision/reid.py` (Re-ID)
- `src/drone/drone_controller.py` (Tello 드론 제어)
- `osnet_x0_25.engine` (Re-ID 모델)
- `silero_vad.onnx` (음성 활동 감지 모델)

---

### 3. 핵심 신규 기능 (차별화 포인트)

#### 3-1. 6단계 교전 프로토콜 (state.py, decision.py)

```
SCANNING → DETECTED → TRACKING → LOCKED → ENGAGED → NEUTRALIZED
                                                         ↓
                                                     SCANNING
```

| 단계 | 조건 | 설명 |
|------|------|------|
| SCANNING → DETECTED | 연속 3프레임 드론 감지 | 오탐 방지 |
| DETECTED → TRACKING | 즉시 전환 | 모터 추적 시작 |
| TRACKING → LOCKED | 조준 정확도 80%+ 2초 유지 | 교전 가능 상태 |
| LOCKED → ENGAGED | FIRE 버튼 or 자동교전 | 레이저 발사 |
| ENGAGED → NEUTRALIZED | 3초 경과 | 무력화 완료 표시 |
| NEUTRALIZED → SCANNING | 4초 경과 | 자동 리셋 |

#### 3-2. 칼만 필터 예측 추적 (threat_analyzer.py)

- **상태 벡터**: `[x, y, vx, vy]` — 위치 + 속도
- **기능**: 드론의 미래 위치를 예측하여 화면에 예측선(PRED) 표시
- **효과**: 순간적으로 드론이 가려져도 예측 위치로 모터 추적 유지

#### 3-3. 실시간 위협도 평가 (threat_analyzer.py)

위협 등급 산출 기준:
- **면적**: 클수록 가까움 = 위험
- **속도**: 빠를수록 기동 중 = 위험  
- **접근률**: 면적이 커지는 중 = 다가오는 중 = 위험

| 등급 | 점수 | 색상 |
|------|:---:|------|
| GREEN | 0~0.2 | 🟢 안전 |
| YELLOW | 0.2~0.45 | 🟡 주의 |
| ORANGE | 0.45~0.7 | 🟠 경고 |
| RED | 0.7+ | 🔴 위험 |

#### 3-4. 교전 확률 알고리즘 (threat_analyzer.py)

```
교전 확률 = (조준 정확도 × 0.6) + (조준 안정도 × 0.4)
```
- **조준 정확도**: 드론 중심 ↔ 화면 중심 거리의 역수
- **조준 안정도**: 최근 1초간 오차의 표준편차 역수
- 교전 확률 75% 이상 + 자동교전 모드 시 → 자동 발사

#### 3-5. 군사급 HUD 인터페이스 (display.py)

Iron Dome / C-RAM 시스템 UI에서 영감:
- 다크 네이비 배경 + 시안/그린 HUD
- 회전하는 타겟팅 레티클 (다이아몬드 패턴)
- 궤적 트레일 (최근 3초간 드론 이동경로)
- 미래 위치 예측선 (앰버색)
- 미니 레이더 (좌하단, 스윕 애니메이션)
- 위협 등급 / 조준 정확도 / 교전 확률 게이지 바
- 교전 통계 (TRACKS / ENGAGEMENTS / NEUTRALIZED)
- 레이저 발사 빔 애니메이션 (교전 시)
- 이벤트 로그 (최근 6건)
- FIRE / RESET / AUTO ENGAGE 버튼

#### 3-6. 레이저 포인터 제어 (laser.py)

- Jetson GPIO BCM 핀 18 → 릴레이 → 5mW 레이저
- GPIO 미사용 환경에서 자동으로 소프트웨어 시뮬레이션 모드 전환
- `FIRE_DURATION_SEC = 3.0` 후 자동 OFF

---

### 4. 실행 방법

```bash
cd /home/jetson/antidrone_yubin

# 기본 실행 (카메라 + 모터 + 레이저)
python3 main.py

# 모터 없이 (카메라만 디버그)
python3 main.py --no-motor

# 자동 교전 모드
python3 main.py --auto-engage

# 레이저 없이
python3 main.py --no-laser
```

#### 키보드 조작

| 키 | 동작 |
|----|------|
| `ESC` | 종료 |
| `F` | 수동 발사 (LOCKED 상태에서만) |
| `R` | 시스템 리셋 |
| `A` | 자동 교전 토글 |
| `W/S` | 모터 상/하 수동 이동 |
| `Q/E` | 모터 좌/우 수동 이동 |

---

### 5. 다음 할 일 (TODO)

- [ ] 실행 테스트 (카메라 연결 확인)
- [ ] drone_yolov8s.pt → TensorRT .engine 변환 (FPS 향상)
- [ ] DJI Tello 실비행 추적 테스트
- [ ] 레이저 모듈 하드웨어 연결 (릴레이 + GPIO)
- [ ] PD 게인 실환경 튜닝 (KP, KD, 데드존)
- [ ] UI 세부 조정 (해상도, 색상, 폰트 크기)
- [ ] 시현 영상 촬영 (백업용)
- [ ] FPGA 확장 방향 자료 정리 (발표용)

---

*이 문서는 개발 진행에 따라 날짜별로 업데이트됩니다.*
