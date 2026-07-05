# VLA Adaptation 연구 대화 종합 정리

작성일: 2026-07-05  
목적: ChatGPT·Claude 공유 대화와 이후 Codex 대화에서 논의된 VLA adaptation 연구 맥락, 개념, 분류, 관련 논문 및 연구 방향을 하나로 통합한다.

## 1. 원본 대화 링크

- ChatGPT 공유 대화: https://chatgpt.com/share/6a4607dc-aa80-83ee-b6a2-4d35c76e55fe
- Claude 공유 대화: https://claude.ai/share/d7a0595e-b8c7-4899-897d-b08d53832525
- 회의 자료로 언급된 Notion: https://app.notion.com/p/TTT-VLA-391150d7700b806987f5fa427c0379f8?source=copy_link

공유 대화에는 회의 녹음과 첨부 파일이 언급되지만, 공유 화면에서 첨부 원본 전체가 직접 노출되지는 않았다. 아래 내용은 공유 대화에 표시된 분석과 현재 대화에서 확정한 구분을 모두 반영한 것이다.

## 2. 초기 개념 정리

### 2.1 Hierarchical VLA

Hierarchical VLA는 긴 로봇 작업을 한 번에 action sequence로 출력하지 않고, 긴 시간 범위의 계획과 짧은 시간 범위의 제어를 계층적으로 분리한다.

- 상위 계층: task planning, subgoal 생성, skill 선택, waypoint 생성
- 하위 계층: subgoal이나 skill을 연속적인 로봇 action으로 실행
- 예시: “냉장고에서 우유를 꺼내 식탁 위에 놓아라”를 이동, 문 열기, 우유 탐색, grasp, 이동, 내려놓기로 분해
- 장점: 긴 작업의 오류 누적 감소, 단계 추적, 실패 복구, temporal abstraction

VLM과 action expert가 따로 있다고 해서 자동으로 hierarchical VLA가 되는 것은 아니다. 핵심 기준은 상위 모듈이 긴 시간 범위의 목표를 결정하고 하위 모듈이 그 목표를 여러 timestep 동안 실행하는지다.

### 2.2 Meta-learning

Meta-learning은 새로운 task를 빠르게 배우는 능력 자체를 학습하는 것이다.

- 일반 학습: 특정 task에서 좋은 최종 파라미터를 학습
- Multi-task learning: 여러 task를 동시에 잘 수행하는 하나의 모델을 학습
- Transfer learning: 한 task에서 학습한 표현을 다른 task에 재사용
- Meta-learning: 적은 데이터와 적은 update로 새로운 task에 빠르게 적응하도록 학습 과정 자체를 최적화

대표적인 bi-level optimization 구조:

1. Inner loop: task별 support data로 소수 gradient step을 수행해 task-specific 파라미터를 얻는다.
2. Outer loop: 적응된 파라미터가 query data에서 잘 작동하도록 초기 파라미터 또는 adaptation mechanism을 학습한다.

대표 계열:

- Optimization-based: MAML, Meta-SGD 등
- Metric-based: Prototypical Network, Matching Network 등
- Context-based: demonstration이나 trajectory로 task embedding을 추론
- Weight generation: task evidence에서 adapter나 weight delta를 생성

여러 task로 학습했다고 자동으로 meta-learning인 것은 아니다. 새 task에 대한 적응 과정이 학습 objective에 명시적으로 포함되어야 한다.

### 2.3 Memory retrieval

“Memory retrieval”은 문맥에 따라 의미가 다르다.

- RAG 문맥: 외부 문서나 과거 대화 중 현재 query와 관련된 정보를 검색해 prompt에 추가
- Continual learning 문맥: 이전 task의 sample, feature 또는 gradient를 memory buffer에서 꺼내 현재 학습에 replay하여 catastrophic forgetting을 완화

VLA에서 retrieval은 대체로 과거 demonstration, trajectory 또는 skill을 검색해 context로 제공하는 방식이다. 이는 policy 자체의 학습이라기보다 inference conditioning일 수 있으므로, weight adaptation과 구분해야 한다.

## 3. RynnVLA-002와 TTT-VLA 아이디어

### 3.1 RynnVLA-002

대화에서 다룬 논문:

- RynnVLA-002: A Unified Vision-Language-Action and World Model
- 논문: https://arxiv.org/abs/2511.17502
- 코드: https://github.com/alibaba-damo-academy/RynnVLA-002

핵심 문제의식:

- 일반적인 VLA는 관측에서 action을 출력하지만, 그 action이 미래 환경을 어떻게 변화시키는지 명시적으로 예측하지 않는다.
- World model은 action-conditioned future를 예측하지만 직접적인 robot action policy가 아닐 수 있다.
- VLA와 world model을 통합해 action generation과 future prediction이 서로를 강화하도록 하려는 접근이다.

주요 contribution으로 논의된 내용:

- 하나의 backbone에서 VLA 데이터와 world-model 데이터를 혼합 학습
- action attention masking을 통해 autoregressive action 오류 누적 완화
- continuous Action Transformer head로 action chunk를 병렬 생성
- discrete action objective를 보조적으로 유지해 continuous action 학습을 돕는 hybrid 설계
- world-model objective가 조작 대상과 dynamics를 더 잘 표현하게 해 action policy를 돕고, VLA 데이터가 world prediction의 일관성을 돕는 mutual enhancement

비판적으로 본 지점:

- world-model auxiliary objective가 action에 도움을 준다는 아이디어 자체는 완전히 새로운 계보가 아님
- 실로봇 실험 task와 trial 수가 작아 큰 성능 향상을 일반화하기 어려움
- world-model 학습이 실제로 어떤 representation 또는 attention 변화를 통해 action을 개선하는지 정량적 메커니즘 분석이 약함

### 3.2 TTT-VLA의 기본 구조

대화에서 검토한 구상은 unified VLA–world model의 future image/state prediction loss를 test-time self-supervised signal로 사용하는 것이다.

Training/meta-training:

1. Support trajectory에서 future visual/state prediction loss로 일부 파라미터를 inner update한다.
2. 업데이트된 모델의 query trajectory action loss를 계산한다.
3. 이 action loss가 좋아지도록 초기 파라미터 또는 adaptation module을 outer update한다.

Deployment/test time:

1. 정답 action label 없이 현재 관측 stream의 prediction loss를 계산한다.
2. 일부 파라미터, fast-weight MLP 또는 adapter를 update한다.
3. 업데이트된 policy로 다음 action을 생성한다.

가장 중요한 연구 질문:

> Future image/state prediction을 잘하도록 업데이트하는 방향이 실제 action success를 높이는 방향과 정렬되는가?

LLM의 next-token TTT와 달리 VLA에서는 inner objective와 outer objective가 다를 수 있다.

- Inner objective: future image/state prediction
- Outer objective: correct action prediction 또는 task success

따라서 배경 변화 예측에는 좋아졌지만 grasp action은 나빠지는 objective misalignment가 발생할 수 있다.

## 4. 회의 결론에서 adaptation의 의미

회의의 큰 결론은 memory 자체를 연구 목표로 고정하지 말고, 새로운 배포 조건에서 VLA가 적은 데이터나 관측으로 빠르게 성능을 회복·향상하는 adaptation 문제를 조사하자는 것이었다.

일반적인 정의:

> 사전학습된 VLA가 새로운 task, 환경, dynamics 또는 robot embodiment에 배치됐을 때 대규모 데이터를 다시 수집해 처음부터 학습하지 않고, 소량의 demonstration·관측·interaction으로 빠르게 성능을 개선하는 것.

중요한 구분:

- Generalization: weight나 context를 바꾸지 않고 새 조건에서 잘 수행
- Adaptation: 새 조건의 정보를 받은 뒤 weight, adapter, latent context 또는 prompt를 바꿔 성능 개선
- Memory: 과거 관측이나 진행 상태를 유지해 현재 의사결정에 활용
- Continual learning: 여러 task나 domain에 순차 적응하면서 이전 능력을 유지

TTT는 기술적으로 adaptation, fast-weight memory, continual update와 모두 연결될 수 있다. 그러나 연구 논문에서는 “TTT가 무엇인가”보다 “TTT로 어떤 문제를 풀고 어떤 평가로 증명할 것인가”를 명확히 선언해야 한다.

## 5. 소은님의 TT adaptation과 누리님의 adaptation 구분

### 5.1 핵심 결론

- 소은님: 특정 메커니즘에서 출발하는 method-first 연구
- 누리님: 실제 배포 문제에서 출발하는 problem-first 연구

### 5.2 소은님의 연구

- 중심 메커니즘: Test-Time Training/Test-Time Adaptation
- 적응 시점: inference 또는 episode 실행 도중
- 데이터: 현재 관측 stream
- 신호: 주로 self-supervised future prediction 등
- 업데이트: fast-weight MLP, adapter 또는 일부 parameter
- 시간 범위: timestep 또는 episode 내부
- 현재 구상에서는 episode 종료 후 adaptation weight를 reset
- 핵심 위험: self-supervised objective와 action objective의 불일치, online update 발산, latency, 잘못된 OOD gradient
- 주요 평가: episode 진행에 따른 회복 곡선, adaptation step 수, online latency, reset/persistent update 비교

### 5.3 누리님의 연구

- 중심 문제: 새로운 현장, task, environment, dynamics, embodiment에 소량 데이터로 적응
- 적응 시점: 배포 전 짧은 specialization, episode 사이, 현장 투입 후 제한된 학습 세션
- 데이터: 소수 demonstration, labeled action, rollout, reward, context 등
- 가능한 방법: full fine-tuning, LoRA/adapter, context learning, retrieval, RL post-training, generated weights
- 시간 범위: task·현장·robot 단위
- 적응 결과: 현장 전용 능력으로 저장하고 이후 episode에도 유지하는 방향
- 핵심 위험: few-shot overfitting, catastrophic forgetting, negative transfer, pretrained prior 손상
- 주요 평가: k-shot 성능 곡선, 적응 전후 성공률, 기존 skill 유지, source-domain 성능, adaptation data/compute efficiency

### 5.4 경계를 가르는 실용적 질문

> 적응 결과가 episode 종료 뒤에도 남아 다음 배포에서 사용되는가?

- 현재 소은님 설계: 대체로 아니오. 휘발성 fast weight
- 누리님의 조사 대상: 대체로 예. persistent field/task specialization

다만 일반적인 test-time adaptation 전체가 반드시 reset되는 것은 아니다. 위 구분은 현재 논의된 소은님의 설계와 누리님의 문제 설정을 구분하기 위한 것이다.

### 5.5 합류 가능성

두 연구는 배타적이지 않다.

- 누리님이 어떤 deployment shift를 해결할지 정의
- 소은님의 self-supervised TTT를 하나의 adaptation method로 적용
- TTT 결과를 episode마다 reset할지, 현장별 adapter로 누적·저장할지 연구
- Meta-learned initialization을 “adaptation을 잘 받는 base model”로 재해석 가능

즉 장기적으로는 `누리님의 problem/base-model 관점 × 소은님의 method 관점`으로 결합할 수 있다.

## 6. Adaptation taxonomy

초기에 제안된 분류:

- Full fine-tuning
- LoRA fine-tuning
- Prompt/context 기반 adaptation
- Test-time training
- Retrieval/context memory
- RL post-training

이 분류는 문헌 검색 키워드로는 유용하지만 서로 다른 축을 섞는다.

- Full FT/LoRA: 어떤 파라미터를 업데이트하는가
- TTT: 언제 업데이트하는가
- RL: 어떤 supervision을 사용하는가
- Prompt/retrieval: weight update 없이 어떤 정보를 조건으로 사용하는가

따라서 최종 대분류는 다음처럼 정리했다.

### 6.1 Supervised parameter adaptation

새 조건의 demonstration/action label로 policy parameter를 학습한다.

- Full fine-tuning
- LoRA, adapter, PEFT
- Action head 또는 일부 layer만 학습

### 6.2 Context-conditioned adaptation

Weight를 바꾸지 않거나 최소 변경하고 demonstration, language, image/video 또는 task context로 행동을 조건화한다.

- Few-shot demonstration prompting
- Goal image/video conditioning
- In-context imitation learning
- Task/embodiment token
- Latent context inference

### 6.3 Retrieval/memory-augmented adaptation

현재 task와 관련된 과거 demonstration, trajectory 또는 skill을 검색해 context로 제공한다.

- Demonstration retrieval
- Skill/policy retrieval
- Episodic memory
- Nearest-neighbor trajectory retrieval

Retrieval은 context adaptation의 하위 방식으로 볼 수 있지만 연구 축으로 별도 분리할 수도 있다.

### 6.4 Test-time/online parameter adaptation

Deployment 중 관측 stream을 이용해 모델을 직접 업데이트한다.

- Self-supervised TTT
- Entropy, consistency, prediction loss
- Fast weights
- Test-time LoRA
- Reset 또는 persistent online update

### 6.5 Interaction/RL-based adaptation

환경 interaction에서 reward, success/failure 또는 progress feedback을 받아 정책을 개선한다.

- Offline/online RL fine-tuning
- Test-time RL
- Learned reward/progress estimator
- Human/environment feedback

### 6.6 Modular/generated adaptation

새 task에 맞는 adapter, weight delta, skill coefficient 또는 latent guidance를 생성·선택한다.

- Hypernetwork-generated LoRA
- Skill basis composition
- Mixture-of-experts routing
- Action-space alignment
- Latent policy composition

### 6.7 논문 정리에 함께 기록할 독립 축

각 논문을 단일 카테고리에 억지로 넣기보다 다음 열을 함께 기록한다.

- 적응 대상: task / visual environment / dynamics / embodiment
- 적응 시점: 배포 전 / episode 사이 / episode 도중
- 감독 신호: demonstration / action label / self-supervised / reward / context
- 변화 대상: full weights / LoRA / head / latent / 변화 없음
- adaptation mechanism: gradient / context / retrieval / generated weights
- 지속성: reset / 현장별 유지 / 계속 누적
- interaction 필요 여부: offline data / passive observation / active rollout

## 7. 카테고리별 핵심 논문

### 7.1 Supervised parameter adaptation

1. OpenVLA: An Open-Source Vision-Language-Action Model — CoRL 2024  
   https://proceedings.mlr.press/v270/kim25c.html  
   VLA downstream full/LoRA fine-tuning의 대표 출발점. 소비자 GPU에서 LoRA fine-tuning과 양자화도 다룬다.

2. Octo: An Open-Source Generalist Robot Policy — RSS 2024  
   https://roboticsconference.org/2024/program/papers/90/  
   다양한 embodiment로 사전학습한 policy를 새로운 observation/action space에 fine-tuning한다.

3. Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success, OpenVLA-OFT — RSS 2025  
   https://www.roboticsproceedings.org/rss21/p017.html  
   Parallel decoding, action chunking, continuous action, L1 objective를 조합한 대표 fine-tuning recipe.

4. Motion Dynamics Learning for Few-Shot Embodied Adaptation, DynVLA — ICML 2026  
   https://openreview.net/forum?id=EW7FmahpLs  
   Action imitation을 trajectory-level motion dynamics learning으로 재구성한 few-shot adaptation.

5. PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models — 2026 preprint  
   https://arxiv.org/abs/2605.10925  
   Downstream adaptation 중 pretrained prior 손상을 줄이는 최신 방향.

### 7.2 Context-conditioned adaptation

1. RICL: Adding In-Context Adaptability to Pre-Trained Vision-Language-Action Models — CoRL 2025  
   https://openreview.net/forum?id=6AASPlloSt  
   기존 VLA에 in-context adaptation 능력을 사후 주입하고, 관련 demonstration을 context로 사용한다.

2. PALO: Policy Adaptation via Language Optimization — CoRL 2024  
   https://proceedings.mlr.press/v270/myers25a.html  
   소수 demonstration과 VLM-generated language decomposition을 결합한 비모수적 few-shot adaptation.

3. MetaVLA: Unified Meta Co-Training for Efficient Embodied Adaptation — ICLR 2026  
   https://openreview.net/forum?id=E1K2Ph3LtS  
   Context-aware meta co-training으로 context를 활용한 빠른 adaptation 능력을 학습한다.

4. X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment VLA — ICLR 2026  
   https://openreview.net/forum?id=kt51kZH4aG  
   Embodiment-specific soft prompt로 heterogeneous robot data와 cross-embodiment adaptation을 다룬다.

대표작 하나만 고르면 RICL, 상호 보완적인 세 편을 고르면 RICL + PALO + MetaVLA다. Cross-embodiment prompt까지 보면 X-VLA를 추가한다.

### 7.3 Retrieval/memory-augmented adaptation

1. RICL — CoRL 2025  
   https://openreview.net/forum?id=6AASPlloSt  
   `retrieval-augmented in-context adaptation`의 대표작. 관련 demonstration을 검색하고 frozen VLA의 입력 context로 제공한다.

2. MAP-VLA: Memory-Augmented Prompting for VLA — 2025 preprint  
   https://arxiv.org/abs/2511.09516  
   Frozen VLA에 memory retrieval과 prompt tuning을 결합한다.

3. RT-cache: Efficient Robot Trajectory Retrieval System — 2025 preprint  
   https://arxiv.org/abs/2505.09040  
   과거 trajectory 검색과 재사용으로 경험 활용 및 inference efficiency를 다룬다.

4. SOMA: Strategic Orchestration and Memory-Augmented System — 2026 preprint  
   https://arxiv.org/abs/2603.24060  
   Dual-memory retrieval와 orchestration을 이용해 frozen VLA를 in-context adaptation한다.

RICL은 2번과 3번 카테고리에 모두 들어간다.

- Retrieval 단계: 현재 task와 유사한 demonstration 검색
- Context 단계: 검색된 demonstration을 VLA 입력에 넣어 새 task 수행

주 카테고리를 하나만 정하면 Context-conditioned adaptation, 속성은 retrieval-augmented가 가장 정확하다.

### 7.4 Test-time/online parameter adaptation

1. Test-Time Training with Self-Supervision for Generalization under Distribution Shifts — ICML 2020  
   https://proceedings.mlr.press/v119/sun20b.html

2. TENT: Fully Test-Time Adaptation by Entropy Minimization — ICLR 2021 Spotlight  
   https://openreview.net/forum?id=uXl3bZLkr3c

3. Self-Supervised Policy Adaptation during Deployment, PAD — 2020  
   https://arxiv.org/abs/2007.04309  
   Reward 없이 self-supervision으로 deployment 중 robot policy를 업데이트한 중요한 연결 연구.

4. VITA: Zero-Shot Value Functions via Test-Time Adaptation of Vision–Language Models — ICLR 2026  
   https://openreview.net/forum?id=V35oo1SVGH  
   Meta-learned self-supervised loss로 lightweight module을 trajectory 중 업데이트한다. Action policy가 아니라 robot value function adaptation이라는 점에 주의한다.

이 범주는 소은님의 TTT-VLA와 더 직접적으로 연결된다.

### 7.5 Interaction/RL-based adaptation

1. Policy-Agnostic RL, PA-RL — 2024  
   https://arxiv.org/abs/2412.06685  
   다양한 policy class의 offline/online RL fine-tuning. 실제 OpenVLA online refinement를 포함한다.

2. Interactive Post-Training for Vision-Language-Action Models, RIPT-VLA — ICLR 2026  
   https://openreview.net/forum?id=oXYZHg7HiZ  
   Sparse binary success reward만으로 interactive VLA post-training을 수행하며 few-shot 조건을 직접 평가한다.

3. DiWA: Diffusion Policy Adaptation with World Models — CoRL 2025  
   https://proceedings.mlr.press/v305/chandra25a.html  
   World model을 활용해 real interaction 비용을 줄이며 diffusion policy를 RL adaptation한다.

4. EVOLVE-VLA: Test-Time Training from Environment Feedback — 2025 preprint  
   https://arxiv.org/abs/2512.14666  
   Learned progress estimator를 reward로 사용해 deployment 중 VLA를 지속적으로 개선한다.

5. VLA-RFT: VLA Reinforcement Fine-Tuning with Verified Rewards in World Simulators — 2025 preprint  
   https://arxiv.org/abs/2510.00406

### 7.6 Modular/generated adaptation

1. Align-Then-stEer — ICLR 2026  
   https://openreview.net/forum?id=T3i7Ifeatk  
   Target task/embodiment action distribution을 unified latent space에 정렬하고 guidance로 pretrained VLA 출력을 조정한다.

2. WIZARD: Robotic Policy Adaptation via Weight-Space Meta-Learning — 2026 preprint  
   https://arxiv.org/abs/2606.07217  
   언어와 짧은 demonstration video에서 task-specific LoRA weight를 한 번에 생성한다. Target task action label과 test-time gradient optimization이 필요 없다.

3. MoS-VLA: A VLA with One-Shot Skill Adaptation — 2025 preprint  
   https://arxiv.org/abs/2510.16617  
   Pretrained skill basis의 조합 계수를 one demonstration으로 추정하는 gradient-free adaptation.

4. ControlVLA: Few-shot Object-centric Adaptation — 2025 preprint  
   https://arxiv.org/abs/2506.16211  
   Pretrained policy를 덮어쓰지 않도록 object-centric condition module을 추가한다.

WIZARD는 context evidence를 입력으로 받아 generated LoRA를 만들기 때문에 context, parameter, generated adaptation이 교차하는 사례다.

## 8. 누리님 연구용 우선 논문 목록

### 8.1 직접 관련 핵심 6편

1. OpenVLA-OFT — supervised adaptation의 표준 비교점
2. DynVLA — recent few-shot embodied adaptation
3. Align-Then-stEer — cross-task/cross-embodiment adaptation
4. WIZARD — generated LoRA/weight-space meta-learning
5. RIPT-VLA — interaction/RL 기반 persistent adaptation
6. PriorVLA — pretrained prior와 기존 skill 보존

### 8.2 경계와 비교를 위한 논문

- RICL — weight update 없는 context/retrieval adaptation
- PAD — robot policy의 self-supervised deployment adaptation
- VITA — meta-learned test-time adaptation과 implicit temporal memory

앞서 “8개”라고 표현한 것은 8개 읽기 항목이었고, 마지막 항목에 PAD와 VITA 두 편이 포함되어 실제 논문 수는 9편이었다.

## 9. 누리님 연구에서 유력한 질문

가장 자연스러운 상위 질문:

> 소수의 현장 데이터로 새로운 task·환경·embodiment에 빠르게 적응하면서 pretrained prior와 기존 skill을 보존하고, 적응 결과를 이후 배포에서도 지속할 수 있는가?

세부 질문 후보:

- Full fine-tuning보다 LoRA/action head/selected layer adaptation이 few-shot에서 안정적인가?
- 어떤 pretrained base model이 적은 데이터에서 가장 잘 적응하는가?
- Task adaptation, visual environment adaptation, dynamics adaptation, embodiment adaptation은 같은 방법으로 해결 가능한가?
- 새 현장 specialization과 source-domain skill retention 사이의 trade-off는 무엇인가?
- Context-only, retrieval, supervised PEFT, generated adapter, RL post-training 중 데이터 효율이 가장 좋은 방식은 무엇인가?
- 현장별 adapter를 저장·재사용·조합할 수 있는가?
- 소은님의 TTT fast weight를 현장별 persistent adapter의 초기화 또는 online refinement로 사용할 수 있는가?

## 10. 평가 프로토콜

성공률 하나만 보고하면 adaptation 연구로서 부족하다.

필수 지표:

- Adaptation 전 성공률
- Adaptation 후 성공률
- Adaptation gain
- Demonstration 수 k에 따른 성공률 곡선
- Adaptation step/episode에 따른 회복 곡선
- 필요한 target-domain data 양
- Trainable parameter 수
- Fine-tuning 시간과 GPU 비용
- Test-time latency
- Source-domain 및 기존 task 성능 저하
- Catastrophic forgetting/negative transfer
- Parameter drift
- 실패, collision 및 safety 지표
- Episode reset과 persistent update 비교

필수 baseline 후보:

- Frozen pretrained policy
- Full fine-tuning
- Standard LoRA/adapter
- Action head only
- Context-only/in-context demonstration
- Retrieval-augmented context
- Generated adapter
- RL post-training
- Supervised oracle adaptation
- 동일 history를 제공하지만 weight는 업데이트하지 않는 control

Shift 후보:

- 새 task
- 카메라 pose
- 조명·배경·texture
- 물체 shape/color
- 물체 mass/friction
- Control latency
- Sensor/action-space 차이
- 새 robot embodiment

Benchmark 후보:

- LIBERO: task suite 간 few-shot transfer, 환경 perturbation 추가 가능
- LIBERO-Plus/유사 robustness protocol
- CALVIN ABC→D: environment generalization
- THE COLOSSEUM/RLBench perturbation: visual/environment shift
- SimplerEnv 계열
- 실제 LeRobot/SO100 또는 실험실 robot에서 소수 demonstration adaptation

## 11. 최소 실험 구상

누리님 방향의 최소 실험은 다음처럼 구성할 수 있다.

1. OpenVLA-OFT 또는 작은 open VLA를 source setting에서 준비한다.
2. 새 task, visual shift 또는 새 embodiment 중 하나만 명확히 선택한다.
3. Target data를 1/5/10/20 demonstrations로 제한한다.
4. Frozen, full FT, LoRA, action-head FT, context-only를 비교한다.
5. Adaptation 전후 success, k-shot curve, source retention을 측정한다.
6. 다음 단계에서 WIZARD류 generated adapter나 RIPT류 RL refinement를 추가한다.

소은님 TTT의 최소 실험은 별도로 다음과 같다.

1. 동일 task에서 카메라·조명·배경 또는 dynamics shift를 주입한다.
2. Frozen, naive self-supervised TTT, meta-learned TTT를 비교한다.
3. Episode 중 회복 속도와 action success를 측정한다.
4. Inner prediction loss가 action 성능과 실제로 정렬되는지 검증한다.

## 12. 현재까지 합의된 요약

- Adaptation은 하나의 단일 방법이 아니라 새 조건에서 policy 성능을 개선하는 문제 공간이다.
- Full FT와 LoRA는 adaptation category라기보다 parameter update 범위의 하위 유형이다.
- 누리님의 주 관심사는 persistent, few-shot, deployment-level adaptation이다.
- 소은님의 주 관심사는 self-supervised test-time fast adaptation이다.
- RICL은 retrieval과 context-conditioned adaptation 양쪽에 속하며, 주 카테고리는 context-conditioned adaptation이다.
- 누리님 방향의 직접 핵심 논문은 OpenVLA-OFT, DynVLA, Align-Then-stEer, WIZARD, RIPT-VLA, PriorVLA다.
- RICL, PAD, VITA는 인접 패러다임과 경계를 설명하는 비교 논문이다.
- 장기적으로 소은님의 TTT method를 누리님이 정의한 persistent deployment adaptation 문제에 결합할 수 있다.

## 13. Codex 대화 이전 관련 메모

- Codex local thread는 단순한 계정 기반 cloud sync로 다른 Windows PC에 그대로 나타나는 방식이 아니다.
- Remote Connections를 사용하면 지원 기기에서 원래 host의 thread를 이어갈 수 있지만, 원래 host가 켜져 있고 연결되어 있어야 한다.
- 현재 공식 안내상 Windows Codex App에서 다른 Windows host를 제어하는 방식은 지원되지 않는다. Mac 또는 ChatGPT 모바일에서 Windows host를 제어하는 방식은 지원된다.
- 원격 연결이 어려울 때는 이 Markdown처럼 연구 맥락을 독립적인 문서로 보존해 새 thread에 전달하는 것이 가장 안정적인 handoff 방식이다.

