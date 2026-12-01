# REPORT - NumPy 신경망으로 손글씨 숫자 인식


## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 3 | 이민호/이정욱/유재성 | 각자 코드 구현 후 test코드를 통한 검증. PR 후 코드 리뷰를 통한 conflict 해결 및 Merge |

## 1. 전체 학습 흐름


```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2: (128, 10) / db2: (10,) / dx: (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1: (784, 128) / db1: (128,) / dx: (128, 784)
-> optimizer update
```
<img width="1448" height="1086" alt="image" src="https://github.com/user-attachments/assets/ab2e361d-d5ef-4c70-b8c4-f59100267eba" />


학습 순서 ： `Forward -> Loss -> Backward -> Update` 

각 단계가 앞 단계의 계산 결과에 의존하므로 이 순서를 따라야한다. Backward는 Forward에서 저장한 입력, ReLU mask, 예측 확률 등을 재사용하며, Forward 당시의 파라미터를 기준으로 gradient를 계산해야 한다. 따라서 파라미터 갱신은 Backward가 끝난 뒤에 수행한다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape:  
x : (배치 크기, 입력 특성 수), W: (입력 특성 수, 출력 뉴런 수), b: (출력 뉴런 수,)
- `dW = x.T @ dout`이 되는 이유:  
y = x @ W + b에서 각 가중치에 대한 출력의 미분은 해당 입력값임.  
연쇄법칙에 따라 입력값 x와 출력에서 전달된 기울기 dout을 곱하고, 같은 가중치를 사용하는 배치 전체에서 합산. 이 계산을 행렬곱으로 표현하면 dW = x.T @ dout
- `db`를 batch 방향으로 합산하는 이유:  
순전파의 편향 덧셈은 x@W에 대한 편향이 각 데이터에 더해지기 때문에, 역전파 때는 각 데이터의 역전파 값이 편향의 원소에 모여야 한다.
- forward 입력을 저장해야 하는 이유:  
backward에서 dW를 구할 때 x.T@dout에 순전파 입력 x가 필요하기 때문. 

### 2.2 ReLU

- forward에서 저장한 mask:  
x<=0 인 위치를 저장하는 배열. backward에서 이 배열을 참고하여 True인 경우 0으로 둠.
- backward에서 gradient가 0이 되는 위치와 이유:
x<=0. x<0인 지점에서 y=0인 상수함수이므로 gradient도 0이고, x=0인 위치도 현재 구현에서는 기울기를 0으로 처리한다.(원래는 미분 불가능한 점)

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:  
logits는 마지막 affine의 출력이다. 이 logits가 Softmax에를 거쳐서 확률이 출력된다.
- max-shift를 적용한 이유:  
오버플로를 방지하기 위해서 사용한다. 컴퓨터에서 표현 가능한 수는 유한하고, 소프트맥스 함수에서 사용하는 exp()는 지수함수 이기 때문에 쉽게 커질 수 있으므로 max-shift를 적용한다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:    
클래스가 10개이고 모든 logits가 같으므로 각 클래스의 확률은 1/10이다. 따라서 교차 엔트로피를 적용하면 -ln(1/10)이고, loss =ln(10)이 성립한다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:
정답 클래스가 음수이므로 해당 logit(점수)를 높이는 방향으로, 나머지는 logit을 낮추는 방향으로 가중치와 편향을 조정하라는 학습 신호를 준다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:  
gradient는 가장 빠르게 증가하는 방향을 가리키기 때문에 반대 방향으로 이동해야 loss가 가장 빠르게 줄어든다.
- 파라미터를 제자리에서 갱신해야 하는 이유:  
forward/backward에서 같은 배열 참조하기 때문에 같은 배열에서 값을 수정해야 다음 배치에서 올바른 계산이 가능하다.
- 한 미니배치에서 실행한 네 단계:  
forward(입력 모델을 넣어 logits를 계산), loss(손실함수로 logits와 정답을 비교하여 손실을 계산), backward(손실에 대한 gradient를 계산), update(optimizer를 사용하여 파라미터를 갱신)

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | day1, 2, 3 테스트 통과 | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 초기 loss 2.4359로, ln(10)≈2.3026과 비슷한 수준임을 확인. | 출력층 forward |
| gradient check | 최대 상대 오차 | 통과=True, 보고된 최대 상대 오차=0.0 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  1.650 -> 0.007, all parameters changed: True  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed     | 전체 불변조건 |

## 4. MNIST 실행 관찰

| 항목 | lr=0.03 | lr=0.1 | lr=0.3 |
| --- | ---: | ---: | ---: |
| hidden size | 128 | 128 | 128 |
| optimizer | SGD | SGD | SGD |
| epochs / batch size | 10 / 128 | 10 / 128 | 10 / 128 |
| 파라미터 수 | 101,770 | 101,770 | 101,770 |
| 첫 epoch Training loss | 0.4123 | 0.2849 | 0.1879 |
| 마지막 epoch Training loss | 0.1834 | 0.0884 | 0.0337 |
| 마지막 epoch Validation loss | 0.2062 | 0.1174 | 0.0843 |
| 관찰한 검증 정확도 | 93.90% | 96.70% | **97.38%** |
| 실행 시간 — 학습·평가 포함 | 2.83초 | 2.83초 | 3.04초 |
<img width="2100" height="674" alt="learning_rate_epochs_0_20" src="https://github.com/user-attachments/assets/fffc8d39-a8e0-478e-874a-aa4b3a57ac5f" />


학습률이 기본값 0.1을 기준으로 약 3배 작거나 큰 0.03, 0.3을 비교했다. 각 설정을 50 epoch 동안 학습하면서 초기 loss가 줄어드는 속도와 최종 시험 정확도를 확인했다.
학습 전에는 정답과 다른 예측이 많았지만, 학습 후에는 같은 이미지에서 정답과 일치하는 예측이 늘어났다. 이를 통해 파라미터 갱신이 실제 예측 결과에 반영되었음을 확인했다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| Affine forward에서 오류 발생  | 곱셈 연산이나 가중치 참조가 잘못됐을 것으로 생각 | 테스트의 작은 x, W, b배열 | x*W+b에서 W,b를 객체 속성으로 참조하지 않았고, 행렬곱 대신 원소별 곱셈을 사용 | np.dot(x, self.W) + self.b로 수정한 뒤 Affine forward 테스트 결과 기록 |
| 학습 smoke 테스트와 Day 3 selfcheck 실패 | 학습 루프에서 잘못된 변수를 전달했을 것이라 생각 | 작은 인공 데이터로 train() 호출 | model.forward(x_batch, train=True) 대신 아직 계산되지 않은 logits를 입력으로 전달 | 입력을 x_batch로 수정한 뒤 학습 테스트와 loss 감소 확인 결과 기록 |
| 10 epochs, batch size 128이면 업데이트가 1,280번이라고 판단 | epochs와 batch size를 곱하면 업데이트 횟수라고 생각 | 학습 데이터 60,000개, batch size 128 | 배치 크기를 배치 개수로 혼동함 | 60,000 = 128×468+96이므로 epoch당 469회, 총 4,690회로 계산 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 | Affine 계층 구현 | 가중치를 지역변수로 접근(self.w가 아닌 w로 접근) | 수정 전 후 Affine forward 테스트 실행 |
| 교재 | Softmax 계산에서 axis=1과 keepdims=True를 사용하는 이유 | np.max와 np.sum에서 axis를 지정하지 않고 계산 | 서로 다른 logits를 가진 2개 이상의 샘플을 입력하고, 수정 후 각 행의 확률 합이 1인지 확인 |
| ChatGPT | SoftmaxWithLoss_forward에서 np.mean을 이용한 배치 평균 loss 계산 | 이미지별 loss를 합산한 뒤 batch_size로 나누는 방식으로 계산 | 두 방식의 결과를 비교하고, 균일 logits에서 loss가 ln(10)인지 확인 |

## 7. 회고

코드와 shape을 통해 이해한 개념:
- 여러 입력 데이터를 하나의 행렬로 묶어 연산하더라도 각 데이터의 연산은 독립적으로 이루어지며, 동일한 가중치와 편향을 공유한다는 것을 설명할 수 있다.
- 브로드캐스팅을 통해 편향을 각 데이터에 적용하는 과정을 설명할 수 있다.

다시 구현한다면 먼저 확인할 것:
 - 계산식이 맞아도 가중치 배열의 참조 관계가 끊어지면 갱신된 값이 다음 순전파에 반영되지 않을 수 있으므로 모델과 각 계층이 가중치 배열을 어떻게 공유하는지 먼저 확인한다. 
 - Optimizer가 새 배열을 대입하지 않고 기존 배열을 직접 수정하는지 살펴보겠다.
