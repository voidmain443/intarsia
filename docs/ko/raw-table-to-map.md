# 원시 표에서 프로세스 맵까지

*5분이면 됩니다. 프로세스 마이닝을 몰라도 괜찮습니다.*

구매 시스템에서 내려받은 표와 함께 "시간이 어디서 새는가?"라는 질문을 받았다고 합시다. 이 페이지를 마치면 그
질문에 답하는 그림이 나옵니다.

## 표

intarsia에 들어 있는 구매 로그를 실제로 내려받은 표처럼 꾸몄습니다. 컬럼 이름은 원래 시스템의 것이고, 이벤트마다 한
행이며, 실제 시스템에서 흔히 그렇듯 행의 2%에는 단계가 잘못 적혀 있습니다.

```python
import intarsia as ia

clean = ia.datasets.purchase_to_pay()
noisy = ia.simulate.relabel_events(clean, rate=0.02, seed=1)
export = noisy.to_pandas(case_attributes=True).rename(
    columns={"case_id": "DOC_NO", "activity": "STEP", "timestamp": "FINISHED_AT"}
)
export = export[["DOC_NO", "STEP", "FINISHED_AT", "category", "amount"]]
export.head(4)
```

```output
   DOC_NO                   STEP  ...  category      amount
0       0     create requisition  ...  services  784.394829
1       0    approve requisition  ...  services  784.394829
2       0  create purchase order  ...  services  784.394829
3       0          receive goods  ...  services  784.394829

[4 rows x 5 columns]
```

## 로그

이름을 바꿀 필요는 없습니다. 어느 컬럼이 **케이스**(구매 한 건)이고 **활동**(단계)이고 시각인지만 알려 주면
됩니다. 분류와 금액은 한 구매의 모든 행에서 같으므로 케이스의 속성으로 넣습니다.

```python
log = ia.as_log(
    export,
    case="DOC_NO",
    activity="STEP",
    timestamp="FINISHED_AT",
    case_attributes=["category", "amount"],
)
log.describe()
```

```output
metric                value
cases                 1,000
events                6,812
activities            9
variants              99
events per case       min 2 · median 7 · mean 6.81 · max 13
first event           2025-01-06 02:44:48
last event            2025-04-03 10:52:51
median case duration  32d 2h
mean case duration    29d 2h
[9 rows × 2 columns]
```

다음으로 넘어가기 전에 첫 몇 행을 확인하세요. 케이스 수가 알고 있는 업무량과 맞는지, 기간이 맞는지 봅니다. 프로세스
분석의 실수는 대부분 여기서 컬럼이나 시각 형식을 잘못 골라 생깁니다.

## 첫 번째 맵

```python
ia.plot.process_map(log, legend=False, edge_labels=False)
```

![원시 로그의 모든 경로](../assets/tutorials/map-raw.svg)

프로세스 마이닝에서 스파게티라고 부르는 그림입니다. 화살표는 모두 표에 실제로 있는 흐름이지만, 잘못 적힌 몇 행이
드문 경로를 잔뜩 만들어 정작 프로세스가 보이지 않습니다.

## 읽을 수 있는 맵

케이스가 거쳐 간 활동의 순서를 **변형**이라고 합니다. 이 로그에서는 구매 대부분이 변형 몇 개를 따르고, 잘못 적힌
행 때문에 한 번만 나오는 변형이 수십 개 생겼습니다. 합쳐서 구매의 85%를 차지하는 흔한 변형만 남깁니다.

```python
main = log | ia.filters.variant_coverage(fraction=0.85)
print(f"{main.n_cases} purchases follow {main.variants().n_rows} variants")
ia.plot.process_map(main)
```

```output
853 purchases follow 5 variants
```

![주요 경로](../assets/tutorials/map-simple.svg)

이제 프로세스가 보입니다. 발주 뒤에 물건과 송장이 순서와 관계없이 도착합니다. 그다음 송장을 대조하고, 맞지 않으면
먼저 해결한 뒤에 대금을 지급합니다. 점선 화살표는 앞 단계로 되돌아가는 흐름입니다.

단순하게 만든 맵에는 빠진 것이 있습니다. 여기서는 구매의 15%입니다. 다른 사람에게 보여 줄 때는 이 점을 함께 알려
주세요. 케이스는 모두 남기고 드문 화살표만 숨기는 방법도 있습니다:
`ia.plot.process_map(log, activities=0.9, paths=0.2)`.

## 시간이 걸리는 곳

같은 맵을 한 단계에서 다음 단계까지 걸린 시간의 중앙값으로 칠합니다.

```python
ia.plot.process_map(main, metric="median_duration", title="Median time between steps")
```

![시간으로 색칠한 같은 맵](../assets/tutorials/map-time.svg)

숫자로도 봅니다. 드문 경로까지 포함해 모든 구매가 기다린 시간을 합쳐 큰 순서로 늘어놓았습니다.

```python
ia.plot.bottleneck_chart(log, k=6)
```

![단계별 총 대기 시간](../assets/tutorials/map-bottlenecks.png)

질문의 답은 이렇습니다. 구매는 송장 대조가 끝난 뒤에도 대금 지급일까지 오래 기다리고, 그 전에는 공급자의 물건과
송장을 기다립니다. 모두가 불평하는 승인 단계는 거의 영향을 주지 않습니다.

## 한 걸음 더

받을 물건이 없는 서비스 구매도 마찬가지일까요? 분류마다 로그를 하나씩 만들어 비교합니다.

```python
for category, part in log.split_by("category").items():
    days = ia.stats.duration_quantiles(part, q=[0.5])["duration"][0] / 86400
    print(f"{category:<10} {part.n_cases:>4} purchases, median {days:.0f} days")
```

```output
equipment   193 purchases, median 33 days
materials   500 purchases, median 33 days
services    307 purchases, median 30 days
```

## 정리

- `ia.as_log`는 표를 있는 그대로 받습니다. 컬럼의 뜻은 역할로 알려 줍니다.
- 맵을 그리기 전에 필터 하나만 걸어도 스파게티가 프로세스로 바뀝니다.
- `metric="median_duration"`을 주면 시간이 걸리는 곳이 보입니다.

다음에는 [가상 A/B 테스트](ab-test.md)에서 두 집단의 차이가 진짜인지 검정하는 방법을 볼 수 있습니다. 더 지저분한
데이터를 정리하는 방법은 [Preparing data](../guide/preparation.md)(영어)에 있습니다.
