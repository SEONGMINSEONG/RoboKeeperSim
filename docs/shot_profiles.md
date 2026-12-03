# 슛 프로파일 (수준별 속도 · 회전 유형) — 근거

구현: `rk_sim/shots.py`(분포), `rk_sim/ball.py`(회전 벡터 마그누스 + 너클 측력), 슛 탭 "슛 유형". 값은 모두 UI/YAML 에서 조정 가능.

## 속도 (출발 속도 x 성분, m/s)
| 수준 | 평균 ± sd (절단) | 근거 |
|---|---|---|
| 초등 (U12) | 15 ± 2.5 (10~20) | 11~12세 클럽 선수 레이더 평균 62 km/h(17 m/s), 54~71 km/h; U11 48.5 km/h |
| 고등 (U15~U19) | 23 ± 3 (16~30) | 15~19세 최대 80~103 km/h; 크로아티아 1부 U15 91~100, U17 101~107, U19 107~111 km/h (페널티 지점) |
| 성인 아마추어 | 24 ± 3 (17~31) | 아마추어 인스텝 96 km/h(26.7 m/s), 경험자 94.7 km/h |
| 프로 | 28 ± 3 (20~35) | 프로 인스텝 106 km/h(29.6 m/s); 프로 − 아마추어 = +5.1 m/s (2026 횡단 연구); 월드컵 공 공력 자료는 35 m/s 까지 |

문헌값은 대부분 "최대 인스텝 킥"(레이더·고속 영상) 이라 경기 중 슛은 느릴 수 있어 평균을 약간 낮추고 폭을 넓혔다. 8.5 m 에서 비행 시간: 15 m/s 0.57 s, 23 m/s 0.40 s, 28 m/s 0.31 s.

## 회전 (rad/s, 프로 배율 1.0 · 수준 배율 초등 0.6 / 고등 0.85 / 아마추어 0.9 / 프로 1.2)
| 유형 | 축 | 크기 | 근거 |
|---|---|---|---|
| 무회전 (너클) | 임의 | 0~8 + 너클 측력 | 무회전 킥은 ≤ 1 rev/s, 초임계 유동에서 비정상 측력(Asai·Hong). 모델: 진행 방향에 수직한 두 축에 Cl 진폭 0.18, 1.5~4 Hz 진동, 12 m/s 부터 램프 → 8.5 m 에서 3~16 cm 편차 |
| 직선 인스텝 | 백스핀 | 10~28 | 직선 킥 평균 22.6 rad/s (세미프로, ~20 m/s) |
| 감아차기 | 사이드스핀(z) | 30~80 | 커브 킥 36.4 rad/s (세미프로); 프로 프리킥 63 (베컴 추정) ~106 rad/s |
| 톱스핀 | 수평축(아래로) | 25~60 | 직접 문헌 없음 → 커브 범위 전용 |
| 백스핀 | 수평축(위로) | 25~60 | 직접 문헌 없음 → 커브 범위 전용 |

회전(마그누스)은 차는 사람이 노리고 차는 것이라 표적 풀이(solve_shot)에 포함하고, 너클 흔들림은 예측 불가라 풀이에서 뺀 뒤 실제 궤적만 다시 적분한다(통과점이 표적에서 벗어남, 정답 구역은 실제 통과점 기준).

## 출처
- 프로 vs 아마추어 인스텝 (2026): https://www.sciencedirect.com/science/article/pii/S2590123026029178
- 청소년 인스텝 운동학: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4234773/
- 킥 유형과 속도 리뷰 (Cerrah 2018, 96.2/94.7/106.4 km/h): https://www.mjssm.me/clanci/MJSSM_March_2018_Cerrah.pdf
- 11~12세 인스텝 속도 (PeerJ 2025): https://peerj.com/articles/19923/
- 청소년 킥 속도 지표 (PLOS ONE 2019, 15~19세 80~103 km/h): https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0217101
- U9~U20 속도·정확도: https://www.researchgate.net/publication/322988366_Kicking_Performance_in_Young_U9_to_U20_Soccer_Players_Assessment_of_Velocity_and_Accuracy_Simultaneously
- 연령별 킥 속도 요약 (Rađa 2019 인용): https://www.strikr.football/kick-speed-by-age
- 커브 킥 회전 (Bend it like Beckham): https://ojs.ub.uni-konstanz.de/cpa/article/view/4446/4135
- 공 표면과 궤적 (프로 커브 프리킥 24 m/s, 106 rad/s): https://link.springer.com/article/10.1007/s12283-010-0048-x
- 궤적 해석 (베컴 63 rad/s): https://www.researchgate.net/publication/241282351_Trajectory_analysis_of_a_soccer_ball
- 월드컵 공 공력 (Cd, 스핀 파라미터): https://arxiv.org/pdf/1710.02784
- 항력·양력 곡선 (Goff·Carré, Kelley): https://shura.shu.ac.uk/15728/1/Kelley%20-%20Creating%20drag%20and%20lift%20curves%20%28AM%29.pdf

## 지연별 차단 한계 (8.5 m 직선 슛, 실기 모터 모델)
키퍼가 구석(구역 1/12 경계, 몸통 반폭 고려)까지 가는 데 모터 모델로 약 0.25 s 가 걸리므로, 첫 명령 시각 t_cmd 에 따라 "막을 수 없는" 속도가 정해진다.

| 첫 명령 시각 | 구석 슛 한계 속도 | 비고 |
|---|---|---|
| 0.19 s (실기 추적기 2프레임 + MLP) | ≈ 83 km/h (23 m/s) | 고등·아마추어 평균 이상은 못 막음 |
| 0.15 s | ≈ 92 km/h | |
| 0.10 s (출발 직후 1프레임) | ≈ 108 km/h | 프로 평균 |
| 0.05 s | ≈ 130 km/h | 스윕 단위 발행으로는 불가(아래 주) |
| 킥 전 예측 (키커 자세) | 제한 없음 | 실기 단서 존재 미검증, 틀리면 복귀 0.25 s 손실 — docs/e2e_model_proposal.md §0 |

주: Airy 는 헤더 + 117 ms 에 발행하고 전방 블록은 헤더 + 50 ms 에 찍히므로 공 관측 → 수신이 67 ms 고정, 교대 포함 킥 뒤 첫 데이터는 67~117 ms. 어떤 모델이든 첫 명령 ≥ 약 0.07~0.12 s. 0.05 s 는 드라이버가 스윕 조각을 발행해야 가능하다.
