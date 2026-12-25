# AutoSim 손동작 실험

[AutoSim의 predict 형식](https://github.com/SakanaAI/AutoSim/blob/main/docs/applications.md)을 사용합니다. 한 행의 입력은 손바닥의 직전과 현재 좌표, 두 관측 간격과 예측하려는 시간 간격(ms)입니다. 다음 관측의 XYZ가 목표입니다. X와 Y는 -1~1, Z는 손 폭으로 근사한 0~1의 상대 깊이입니다. 실제 거리 단위는 없습니다.

## Windows에서 내보낸 자료 확인

기본 앱에는 Python이 필요 없습니다. 이 실험을 따로 할 때는 Python 3.10 이상과 NumPy가 필요합니다. 프로젝트 루트에서 아래 명령으로 공식 패키지를 별도로 설치하고, 실험실에서 저장한 CSV 파일 경로를 넘깁니다.

```powershell
npm.cmd install --prefix ./work/autosim-check --ignore-scripts --no-audit --no-fund @sakana-ai/autosim@0.2.1
npm.cmd run autosim:check -- "$HOME\Downloads\hand-motion.csv"
```

첫 출력은 공식 Python 모듈의 `problem-new --check` 결과입니다. 세 구간의 표본 수와 중복 여부를 확인합니다. 같은 좌표가 여러 구간에 반복되어 중복으로 거절되면 마우스를 멈추지 않고 다시 기록하세요. 같은 세션의 시간 구간만 나누므로 사람이나 촬영 날짜가 달라졌을 때의 성능은 알 수 없습니다.

다음 `local` 출력은 두 가지 기준 모델의 RMSE입니다. `hold`는 마지막 위치를 유지하고, [velocity.py](velocity.py)는 직전 이동량에 학습 구간에서 구한 감쇠 계수를 곱해 다음 위치를 예측합니다. 브라우저에서는 여러 프레임의 평활화 상태를 추가로 사용하므로 이 두 값과 다를 수 있습니다. 이 절차는 로컬에 있는 정해진 후보만 검사하며 외부 에이전트를 부르지 않습니다.

## 공식 평가 환경에서 후보 프로그램 비교

[공식 설치 안내](https://github.com/SakanaAI/AutoSim#install)에 따라 macOS 또는 Linux에서 AutoSim을 준비합니다. Linux는 bubblewrap이 필요합니다. Windows 네이티브에서는 전체 평가 단계가 POSIX 신호에 의존합니다. 아래 경로는 프로젝트 루트에 CSV가 있을 때의 예시입니다. `work/hand-app`은 새 경로여야 합니다.

```sh
autosim problem new --data hand-motion.csv --draft experiments/autosim/draft.json --out work/hand-app --check
autosim problem new --data hand-motion.csv --draft experiments/autosim/draft.json --out work/hand-app
autosim evaluate --app work/hand-app --datasets hand_motion --program experiments/autosim/velocity.py
```

검증 오차로 후보를 비교하고 마지막 시험 구간은 최종 비교용으로 남깁니다. 결과를 기기로 옮길 때는 예측 오차와 함께 빠른 지휘에서 박자 누락, 정지 시 떨림, 제어 지연을 따로 확인하세요.
