# 시작하기

**이벤트 로그**는 "무슨 일이 있었다"를 한 행씩 적은 표입니다. 행마다 어느 *케이스*(주문, 티켓, 방문)의
일인지, 어떤 *활동*이었는지, 그리고 대개는 언제였는지가 적혀 있습니다. 프로세스 마이닝은 이런 표를 업무
흐름으로 읽습니다. 이 페이지에서는 파이썬 리스트에서 출발해 프로세스 맵과 차트를 그리고, 첫 실험까지 해 봅니다.

## 설치

```sh
pip install intarsia            # needs only NumPy
pip install "intarsia[plot]"    # adds matplotlib: charts, and PNG or PDF files
pip install "intarsia[all]"     # adds pandas, polars, pyarrow and duckdb as well
```

파이썬 3.11 이상이 필요합니다. 기본 설치만으로 프로세스 맵을 비롯한 다이어그램을 그릴 수 있고,
[통계 차트](../guide/charts.md)에는 matplotlib이 필요합니다. 지원하는 가장 낮은 버전은 NumPy 1.26,
matplotlib 3.8, pandas 2.0, polars 1.30, pyarrow 16, duckdb 1.5입니다.

## 리스트로 만드는 로그

가장 짧은 로그는 활동 순서를 적은 리스트입니다. 아이디어를 시험하기에는 이것으로 충분합니다.

```python
import intarsia as ia

log = ia.EventLog.from_traces(
    [
        ["order", "pay", "ship"],
        ["order", "pay", "ship"],
        ["order", "cancel"],
    ]
)
log
```

```output
EventLog(3 cases · 8 events · 4 activities)
```

글자 하나를 활동 하나로 볼 때는 더 짧게 `ia.EventLog.from_text("abcd*3, acbd*2")`처럼 쓸 수 있습니다.
`*3`은 같은 케이스가 3개라는 표시입니다.

## 내 데이터로 만드는 로그

실제 데이터는 보통 이벤트마다 한 행입니다. `ia.as_log`에 넘기면서 어느 컬럼이 어떤 역할인지 알려 주면 됩니다.
컬럼 이름은 바뀌지 않습니다. pandas와 polars 데이터프레임, Arrow 테이블, 데이터베이스 커서, 딕셔너리 리스트
모두 같은 방법으로 읽습니다.

```python
import pandas as pd

events = pd.DataFrame(
    {
        "order_no": [1, 1, 1, 2, 2, 3, 3, 3],
        "step": ["order", "pay", "ship", "order", "cancel", "order", "pay", "ship"],
        "at": pd.to_datetime(
            [
                "2026-03-02 09:00",
                "2026-03-02 09:20",
                "2026-03-04 15:00",
                "2026-03-02 11:00",
                "2026-03-03 08:30",
                "2026-03-03 10:00",
                "2026-03-03 10:02",
                "2026-03-04 15:00",
            ]
        ),
        "country": ["KR", "KR", "KR", "DE", "DE", "KR", "KR", "KR"],
    }
)
orders = ia.as_log(
    events, case="order_no", activity="step", timestamp="at", case_attributes=["country"]
)
orders
```

```output
EventLog(3 cases · 8 events · 4 activities · 2026-03-02 → 2026-03-04)
```

`case_id`, `activity`, `timestamp`처럼 흔한 이름은 알아서 찾으므로 `ia.as_log(events)`만 써도 됩니다.
맞는 컬럼을 찾지 못하면 오류 메시지가 컬럼 목록과 함께 어떻게 불러야 하는지 알려 줍니다.

## 프로세스 맵

프로세스 맵은 어떤 활동 다음에 어떤 활동이 몇 번 이어졌는지를 그린 그림입니다. 여기서부터는 intarsia에 들어 있는
주문 1,000건의 로그를 사용합니다.

```python
log = ia.datasets.order_to_cash()
ia.plot.process_map(log)
```

![주문 1,000건의 프로세스 맵](../assets/start/map.svg)

초록 점에서 빨간 원 쪽으로 읽습니다. 상자 안의 숫자는 활동이 일어난 횟수, 화살표의 숫자는 그 단계를 지나간
횟수입니다. 노트북에서는 맵이 바로 나타나고, 그 밖의 환경에서는 파일로 저장합니다.
`ia.plot.save`는 맵과 차트를 가리지 않고 모든 그림을 저장하며, 형식은 파일 이름의 확장자로 정합니다.

```python
ia.plot.save(ia.plot.process_map(log), "orders.svg")
```

횟수 대신 시간을 볼 수도 있습니다. 화살표에는 두 활동 사이의 시간, 상자에는 활동 자체에 걸린 시간이
나옵니다. `paths=0.3`은 가장 자주 지나간 화살표 30%만 남깁니다. 느린 구간은 어느 회사에서나 짐작할 만한 곳, 고객의 입금을 기다리는 단계입니다.

```python
ia.plot.process_map(log, metric="median_duration", paths=0.3)
```

![중앙값 소요 시간으로 색칠한 같은 프로세스](../assets/start/map-time.svg)

## 차트

활동 순서가 같은 케이스끼리 모은 것을 **변형**(variant)이라고 합니다. 변형 차트를 보면 프로세스가 얼마나
정해진 대로 흘러가는지 금방 알 수 있습니다.

```python
ia.plot.variants_chart(log)
```

![주문 프로세스의 변형](../assets/start/variants.png)

## 숫자

함수는 `Table`을 돌려줍니다. 그대로 출력해도 되고 pandas, polars, Arrow로도 한 번에 바꿀 수 있습니다.

```python
slow = ia.stats.bottlenecks(log, k=3)
print(slow.select("source", "target", "frequency", "median_duration"))
slow["median_duration"].tolist()
```

```output
source         target           frequency  median_duration
ship order     receive payment        717           4d 16h
ship order     send reminder          209              14d
send reminder  receive payment        209           4d 11h
[3 rows × 4 columns]
[401737.138610562, 1209600.0, 384449.790263871]
```

표를 출력하면 시간과 비율이 읽기 좋은 단위로 나오지만, 값 자체는 숫자 그대로입니다. 시간은 항상 초입니다.
`slow.to_pandas()`는 데이터프레임을 만듭니다.

## 조각

로그를 빼고 함수를 부르면 나중에 실행할 단계가 됩니다. 이런 단계를 `|`로 이으면 왼쪽에서 오른쪽으로 실행됩니다.

```python
slowest = ia.filters.variant_coverage(fraction=0.8) | ia.stats.bottlenecks(k=1)

for name in ("order_to_cash", "purchase_to_pay", "support_tickets"):
    worst = getattr(ia.datasets, name)() | slowest
    typical = ia.humanize_duration(worst["median_duration"][0])
    print(f"{name}: {worst['source'][0]} → {worst['target'][0]}, {typical}")
```

```output
order_to_cash: ship order → receive payment, 4d 15h
purchase_to_pay: match invoice → pay invoice, 20d 11h
support_tickets: resolve ticket → close ticket, 2d
```

## 첫 실험

눈에 보이는 차이가 진짜인지 우연인지는 `compare_logs`로 검정합니다. 비교 단위는 이벤트가 아닌 케이스입니다.
신규 고객과 기존 고객을 비교해 보겠습니다.

```python
from intarsia.experiment import compare_logs, duration, reach

groups = log.split_by("customer")
result = compare_logs(
    groups["returning"],
    groups["new"],
    names=("returning", "new"),
    metrics=[reach("reject order"), duration()],
    seed=1,
)
print(result.summary())
```

```output
new (317 cases) compared with control returning (683 cases): 2 comparisons, alpha = 0.05, Holm correction.
Significant differences:
  - reach(reject order): 3.4% → 16.1% (+12.7 pp, 95% CI +8.7 pp to +17.3 pp; +377.8% relative), p < 0.0001
No significant difference (which does not prove there is none; look at the intervals):
  - duration: 9d 5h → 10d 5h (+1d, 95% CI -2h 39m to +2d 3h; +11.0% relative), p = 0.077
```

주문이 거절되는 비율은 기존 고객이 3.4%, 신규 고객이 16.1%로 차이가 뚜렷합니다. 소요 시간은 신규 고객이
하루쯤 길지만, 신뢰구간이 0을 포함하므로 우연일 가능성을 배제할 수 없습니다.

## 다음에 볼 것

- [원시 표에서 프로세스 맵까지](raw-table-to-map.md): 정리되지 않은 표를 읽고 맵을 그립니다.
- [가상 A/B 테스트](ab-test.md): 데이터 없이 실험을 처음부터 끝까지 해 봅니다.
- [용어집](../glossary.md): 영어 용어와 한국어 용어.
