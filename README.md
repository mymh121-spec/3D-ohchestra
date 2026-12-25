# 맨손 추적 기반 3차원 가상 지휘 인터페이스 및 실시간 오디오 믹싱 시스템

노트북 카메라로 맨손의 21개 관절을 추적하고, 상대적인 위치와 방향(Pitch/Yaw/Roll)을 Three.js 지휘봉과 Web Audio API 믹서에 전달하는 로컬 웹앱입니다. 영상과 오디오는 브라우저 안에서만 처리하며 서버로 전송하지 않습니다.

## 실행

요구 사항은 Node.js 22.13 이상과 카메라가 연결된 최신 Chrome 또는 Edge입니다. 표준 Vite + React + TypeScript 스택으로 구성되어 별도 서버나 클라우드 바인딩 없이 로컬에서 바로 실행됩니다.

```bash
npm install
npm run dev
```

터미널에 표시되는 `http://localhost:3000`을 여세요. 카메라 API는 보안 컨텍스트가 필요하므로 파일을 직접 열지 말고 반드시 `localhost` 개발 서버에서 실행합니다.

검증 명령:

```bash
npm run typecheck
npm run lint
npm test
npm run build
```

## 빠른 사용 순서

1. 처음에는 `SIM` 모드입니다. 3D 무대를 클릭한 뒤 마우스를 드래그하면 X/Y, 휠을 돌리면 Z 깊이가 변합니다.
2. `재생` 버튼을 누르면 세 개의 내장 합성음이 시작됩니다. 브라우저 자동 재생 정책 때문에 첫 재생은 사용자 클릭이 필요합니다.
3. 카메라 입력 탭에서 `카메라 켜기`를 누르고 권한을 허용합니다. 전면 웹캠 기준으로 **거울 모드**가 기본 활성화되어 화면과 좌우 패닝·지휘 방향이 직관적으로 일치합니다.
4. 손바닥 전체를 카메라에 보입니다. 처음 한 번은 로컬 손 모델 준비에 몇 초가 걸릴 수 있습니다.
5. 손바닥 중심을 움직이면 검선과 3D 지휘봉이 함께 움직입니다. 영상 종횡비(예: 16:9)를 보정한 손바닥 폭이 Z 깊이와 전체 음량에 반영됩니다.
6. `손 명령`을 켜면 주먹·손바닥·엄지·핀치 동작이 오디오 명령으로 실행됩니다. 안전을 위해 기본값은 OFF입니다.
7. `박자 동기화`를 켜면 수직 하강 반전 및 3·4박 수평 스트로크 궤적의 BPM이 오디오 템포에 반영됩니다.
8. 개인화된 명령 분류가 필요하면 `학습` 탭에서 샘플을 모아 로컬 TCN 모델을 학습합니다.
9. [실험실](#실험실-사용법)에서 LiteRT 실행, 동작 필터 보정, 과제별 오작동과 지연 측정을 진행합니다.

매핑 설정, 거울 모드, 박자 패턴, 피치 보존 및 원곡 기준 BPM은 브라우저 `localStorage`에 자동 저장되며 `매핑 → 기본값 복원`으로 언제든 초기화할 수 있습니다.

## 맨손 추적과 상대 깊이

공식 MediaPipe Hand Landmarker로 손의 21개 관절을 검출합니다. 손바닥 중심을 X/Y, 영상 종횡비를 보정한 검지·새끼손가락 밑 관절 사이 폭을 상대 Z 깊이, 손목-중지 방향과 손바닥 깊이 차이를 Pitch/Yaw/Roll로 사용합니다.

- **전면 카메라 거울 모드**: 기본 ON이며, 미리보기·3D 지휘봉 X축·스테레오 패닝·좌우 명령·왼손/오른손 표시를 모두 사용자 시점에 맞게 일관되게 보정합니다. 후면/외부 카메라에서는 토글로 끌 수 있습니다.
- **종횡비 보정**: 16:9 등 비정방형 영상에서도 손을 90° 회전했을 때 손바닥 폭(Z 깊이)과 손가락 비율이 왜곡되지 않도록 등방성 좌표로 계산합니다.
- **손 명령 충돌 방지**: 주먹을 쥘 때 엄지와 검지가 가까워져도 `pinch`로 오인식되지 않도록 손가락 말림 상태를 함께 판정합니다.
- **박자 추적기**: 프레임레이트 독립(`dt` 기반) 필터를 사용해 60Hz/120Hz/144Hz 환경에서 동일하게 동작하며, 2박 수직 하강뿐 아니라 3·4박의 수평 지휘 스트로크도 함께 감지합니다.

WASM과 `hand_landmarker.task` 모델은 `public/mediapipe`에 포함되어 실행 중 CDN을 사용하지 않습니다.

## 개인 제스처 모델 학습

`학습` 탭은 TensorFlow.js 경량 시간순서 보존 TCN(16,241 파라미터)을 브라우저에서 직접 학습합니다.

- **시간 순서 보존 구조**: 2층 `Conv1D(k=5)` 뒤에 `GlobalAveragePooling1D` 대신 4구간 `AveragePooling1D(pool=6, stride=6) + Flatten`을 사용해 `crescendo`/`decrescendo`, `balance-left`/`balance-right` 같은 방향성 궤적 순서를 보존합니다.
- **데이터 증강 및 계층화/세션 분리 검증**: 학습셋에만 시간 이동·미세 스케일/노이즈 증강을 적용하고, 검증셋은 클래스별 계층화(복수 세션 시 세션 단위 우선 분리)로 구성해 학습·검증 정확도를 함께 표시합니다.
- **샘플 관리 및 백업**: 라벨별 최근 샘플 되돌리기(삭제)와 데이터셋 JSON 내보내기/불러오기를 지원합니다.

## 오디오

`오디오 불러오기`에서 최대 3개의 로컬 오디오 파일을 고를 수 있습니다. 잘못된/손상된 파일은 기존 재생 상태를 망가뜨리지 않고 오류 배너로 안내합니다.

- **피치 보존 템포 조절**: 브라우저 네이티브 `preservesPitch`를 기본 활성화해 템포(BPM)를 바꿔도 음정이 변조되지 않으며, `원곡 BPM` 기준으로 재생 배속을 계산합니다.
- **독립 게인 그래프**: 매 프레임 제스처 음량(`gestureGain`)과 크레센도·디크레센도/음소거(`dynamicsGain`) 노드를 분리해, 0.8초 부드러운 강약 변화가 60fps 제스처 갱신에 덮어씌워지지 않습니다.
- **부드러운 LFO 및 급정지**: 테스트 합성음 박자 펄스에 사인파 LFO를 사용해 클릭 잡음을 제거했고, 급정지(`suddenStop`)는 최근 220ms 내 고속 이동 대비 급감속을 기준으로 모든 프레임레이트와 평활화 주파수에서 일관되게 동작합니다.

## 코드 구조

- `src/App.tsx`: 컴포지션 루트 (탭·패널 배치)
- `modules/conductorEngine.ts`: 메인 `requestAnimationFrame` 루프 및 슬라이스별 상태 스토어(리렌더링 격리)
- `modules/settingsStorage.ts`: 사용자 설정 `localStorage` 영속화·검증
- `modules/cameraInput.ts`: 카메라 권한, 스트림 경합 방지, `srcObject` 정리
- `modules/handDetection.ts`: MediaPipe 손 관절 검출, 미러링·종횡비 보정, Pitch/Yaw/Roll 계산
- `modules/batonController.ts`: `dt` 독립 저역통과 평활화, 시간창 기반 급정지, 유실 hold/idle
- `modules/beatTracker.ts`: `dt` 독립 수직/수평 박자 카운트와 BPM 계산
- `modules/gestureFeatures.ts` / `modules/gestureCommands.ts`: 종횡비 보정 손가락 특징 및 명령 안전 게이트
- `modules/gestureModelFeatures.ts` / `modules/gestureModel.ts`: 66차원 인코딩, 시간순서 보존 TCN, 증강, 세션 분리 검증, IndexedDB 저장/백업
- `modules/tcnExport.ts`: 모델 레이어를 동적으로 해석하는 TFLite(TFL3) FlatBuffers 내보내기
- `modules/liteGesture.ts`: LiteRT.js WASM/WebGPU 추론 래퍼
- `modules/motionCalibration.ts`: 추종 오차와 고주파 떨림을 결합한 저역통과 필터 보정 및 AutoSim CSV 내보내기
- `modules/audioEngine.ts`: 독립 `gestureGain`/`dynamicsGain` 3트랙 Web Audio 그래프, 피치 보존 파일 재생, 사인파 LFO
- `modules/visualizer.ts`: `dt` 독립 Three.js 지휘봉 및 잔상 렌더러
- `components/`: `top-bar.tsx`, `stage-panel.tsx`, `baton-stage.tsx`, `camera-input-panel.tsx`, `mapping-panel.tsx`, `gesture-training-panel.tsx`, `gesture-lab.tsx`, `audio-mixer.tsx`

## 실험실 사용법

1. **추론 엔진 비교 (TF.js / LiteRT CPU / LiteRT WebGPU)**: 동적 `tcnExport`로 변환한 `.tflite` 모델을 예열 후 8회 동일 입력으로 비교(최대 확률 차이 `0.001` 미만 확인)합니다.
2. **손 떨림 보정 (12초 기록)**: 4초 × 3구간으로 실제 `BatonController` 저역통과 필터의 추종 오차와 고주파 지터를 평가해 최적 평활화 주파수를 추천하고 AutoSim CSV를 내보냅니다.
3. **실시간 명령 평가 (9개 과제)**: 대기 및 8개 명령의 성공률, 누락, 분당 오작동, 반응 시간 중앙값/P95를 측정해 JSON으로 저장합니다.

### 개발자 QA 명령

QA 스크립트는 `scripts/find-chrome.mjs`를 통해 Windows/macOS/Linux의 Chrome/Edge/Chromium을 자동 탐색합니다(`CHROME_PATH` 환경변수로 재지정 가능).

- `npm run qa:litert`: 신규/레거시 TCN의 LiteRT WASM 및 WebGPU 출력 일치 검사
- `npm run qa`: 데스크톱/모바일 WebGL, 시뮬레이션, 박자, 오디오, 카메라 E2E 스모크 테스트 (개발 서버 실행 필요)
- `npm run qa:lab`: 학습 → LiteRT CPU → `.tflite` 저장 → 보정 → 9개 과제 평가 통합 테스트 (개발 서버 실행 필요)
