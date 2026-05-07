# 2026-05-04 개발 기록 — 드론 추적 안정화 및 GitHub 업데이트

> 작성일: 2026-05-04  
> 목적: 드론을 탐지한 뒤 화면 중심에 맞추는 과정에서 발생하던 카메라 오버슈트 문제와, 화면 가장자리에서 드론을 놓치는 문제를 수정한 내용을 기록한다.

---

## 1. 현재 사용 모델 확인

현재 `antidrone_yubin`에서 실제 로드되는 모델 경로를 확인했다.

```text
/home/jetson/antidrone_yubin/drone_yolov8s.pt
```

확인 결과:

- `/home/jetson/junmoyolo26/best.pt`
- `/home/jetson/antidrone_yubin/drone_yolov8s.pt`
- `/home/jetson/antidrone_yubin/models/weight/best.pt`

위 파일들은 같은 해시를 가진 동일 모델이다.

즉, 현재 실행 코드는 `junmoyolo26` 폴더를 직접 참조하지 않고, `antidrone_yubin` 안에 복사된 드론 전용 YOLO 모델을 사용한다.

---

## 2. 카메라 오버슈트 문제 분석

문제 상황:

- 드론 탐지는 정상적으로 됨.
- 하지만 화면 중심으로 드론을 맞추려고 카메라가 너무 빠르게 회전함.
- 드론이 중심에 들어오는 순간 멈춰야 하는데, 이전 모터 명령과 회전 관성 때문에 중심을 지나침.

비유:

```text
칸 A -> 칸 B로 드론이 이동하면 카메라는 칸 B에서 멈춰야 함.
하지만 기존 제어는 칸 B를 지나 칸 C까지 돌아가는 문제가 있었음.
```

원인:

- 기존 PD 제어가 오차값에 비례해 모터 goal position을 크게 변경했다.
- 중앙 근처 감속 구간이 부족했다.
- 프레임당 최대 이동량 제한이 없었다.
- 중앙에 들어왔을 때 현재 위치에서 멈추는 브레이크 로직이 부족했다.

---

## 3. 모터 제어 튜닝

수정 파일:

- `src/config.py`
- `src/control/motor.py`

주요 변경값:

```text
MOTOR_KP = 0.16
MOTOR_KD = 0.12
MOTOR_DEADZONE_PX = 35
MOTOR_SLOW_ZONE_PX = 280
MOTOR_MAX_STEP = 24
MOTOR_CMD_SMOOTHING = 0.25
MOTOR_PROFILE_ACCEL = 10
MOTOR_PROFILE_VELOCITY = 50
```

변경 의도:

- `MOTOR_KP`를 낮춰 전체 회전 속도를 줄임.
- `MOTOR_DEADZONE_PX`를 키워 중심 근처에서 불필요한 미세 추적을 줄임.
- `MOTOR_SLOW_ZONE_PX`를 추가해 중심에 가까워질수록 자동 감속하도록 함.
- `MOTOR_MAX_STEP`으로 한 프레임에 움직일 수 있는 최대 goal position 변경량을 제한함.
- `MOTOR_PROFILE_ACCEL`, `MOTOR_PROFILE_VELOCITY`를 낮춰 Dynamixel 내부 속도와 가속도도 제한함.

추가 로직:

- 중앙 deadzone 안에 들어왔을 때 Dynamixel의 현재 위치를 읽는다.
- 읽은 현재 위치를 새 goal position으로 다시 써서, 이전 goal까지 계속 밀고 가는 현상을 줄인다.

---

## 4. 화면 가장자리 인식 제한 제거

수정 파일:

- `src/core/decision.py`
- `src/vision/vision_tracker.py`

기존 문제:

- 드론이 화면 가장자리로 이동하면 일부 bbox가 잘리거나 confidence가 낮아진다.
- 이전 타겟 위치와 너무 멀어지면 sticky tracking에서 다시 잡지 못할 수 있다.
- aspect ratio 필터가 가장자리에서 잘린 bbox를 버릴 수 있었다.

수정 내용:

- 최초 타겟 선택 시 구석 margin 제한을 제거한 상태를 확인했다.
- 이전 타겟에서 일정 거리 이상 떨어진 박스를 무시하던 거리 상한을 제거했다.
- `aspect_ratio < 0.5` 박스를 버리던 필터를 제거했다.
- 가장자리/부분 박스 인식을 위해 YOLO confidence threshold를 완화했다.

변경값:

```text
YOLO_CONF_THRESHOLD = 0.35
FORCE_CONF_THR = 0.35
```

---

## 5. 검증

문법 검사는 통과했다.

```bash
python3 -m py_compile src/config.py src/control/motor.py src/core/decision.py src/vision/vision_tracker.py
```

확인한 모델 경로:

```bash
python3 -c "import src.config as c; print(c.YOLO_MODEL_PATH)"
```

출력:

```text
/home/jetson/antidrone_yubin/drone_yolov8s.pt
```

---

## 6. GitHub 반영

코드 변경 사항을 GitHub에 push했다.

커밋:

```text
1729e5a fix(tracking): reduce overshoot and allow edge detections
```

원격 저장소:

```text
git@github.com:binibini1112/antidrone_yubin.git
```

브랜치:

```text
master
```

---

## 7. 남은 튜닝 포인트

실제 하드웨어 테스트 후에도 카메라가 여전히 지나치면 아래 값을 추가로 낮춘다.

```text
MOTOR_MAX_STEP: 24 -> 18
MOTOR_PROFILE_VELOCITY: 50 -> 35
MOTOR_PROFILE_ACCEL: 10 -> 6
```

반대로 너무 느려서 드론을 따라가지 못하면 아래 순서로 조금씩 올린다.

```text
MOTOR_MAX_STEP: 24 -> 30
MOTOR_PROFILE_VELOCITY: 50 -> 65
MOTOR_KP: 0.16 -> 0.20
```

튜닝은 한 번에 여러 값을 크게 바꾸지 말고, 한 번 실행할 때 1~2개 값만 조정하는 방식이 안전하다.
