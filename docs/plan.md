# Sorimal 구현 계획 (v0.1)

## 목표
유튜브 영상과 음성 파일을 로컬 웹 화면에서 텍스트로 받아쓰고, 사용자가 고른 LLM으로 요약한다. GitHub에 MIT 라이선스로 공개한다.

## 확정한 결정 (2026-12-03)
| 항목 | 결정 |
|---|---|
| 유튜브 | 항상 로컬 Whisper(faster-whisper)로 받아쓴 뒤 요약한다. Gemini 직접 분석은 넣지 않는다. 실행 전에 "본인 영상 또는 이용약관상 허용 범위" 확인을 받는다. |
| 음성 파일 | 처리 방식을 고른다. `Whisper 후 요약`(기본) / `AI 직접 분석`(오디오를 받는 공급자 Gemini·OpenAI 일 때만) |
| 요약 LLM | 설정에서 Ollama · OpenAI · Gemini · Claude · OpenAI 호환 서버 중 선택. 공급자별 공식 SDK 사용 |
| 화자 구분 | 옵션. pyannote(선택 설치, Hugging Face 토큰 필요). AI 직접 분석에서는 프롬프트로 요청 |
| 타임스탬프 | 결과에 넣지 않는다 |
| 장치 | 자동(GPU 있으면 GPU) / CPU / GPU 선택, 모델 프리셋 빠름·균형·정확 |
| 웹 | FastAPI + 정적 화면(빌드 단계 없음), 기본 바인딩 127.0.0.1 |
| 비밀 | API 키·HF 토큰은 `~/.sorimal/settings.json`(저장소 밖)에 저장하고 화면에는 끝 4자리만 보인다 |

## 계층
| 계층 | 위치 | 내용 |
|---|---|---|
| 표현 | `presentation/` | FastAPI 라우트, 요청 검증, DTO 변환, 정적 화면 |
| 응용 | `application/` | 작업 실행(`JobService`), 요약(`Summarizer`), 설정(`SettingsService`), 포트(인터페이스), 프롬프트 |
| 도메인 | `domain/` | 작업 상태·전이, 처리 방식 규칙, 텍스트 분할, 화자 배정, 설정 모델 |
| 인프라 | `infrastructure/` | yt-dlp, faster-whisper, pyannote, LLM 어댑터 5종, 설정·결과 파일 저장 |

## 작업 흐름
1. 작업 생성: 규칙 검사(처리 방식·공급자·약관 확인·토큰) → 대기열(작업자 1개)
2. 준비: 유튜브는 yt-dlp로 오디오만 받기, 파일은 업로드 저장
3. 받아쓰기: faster-whisper + VAD. 0건이면 실패
4. 화자 구분(옵션): pyannote 구간을 받아쓰기 구간에 겹침 기준으로 배정
5. 요약: 길면 나눠 요약한 뒤 합친다(map-reduce). 빈 응답은 실패
6. 결과: `transcript.txt`, `summary.md`, `meta.json` 저장, 화면에서 보기·내려받기

## 검증
- 단위·통합 테스트: pytest (외부 서비스는 가짜 구현으로 대체)
- 실측(smoke): 실제 Whisper 받아쓰기(CPU·GPU), 실제 Ollama 요약
- 미확인으로 남는 것: 유료·키가 필요한 API(OpenAI·Gemini·Claude) 실제 호출, pyannote 실제 실행(HF 토큰 필요), 유튜브 실제 다운로드(대표님 영상으로 확인 예정)
