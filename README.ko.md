# intarsia

[![CI](https://github.com/voidmain443/intarsia/actions/workflows/ci.yml/badge.svg)](https://github.com/voidmain443/intarsia/actions/workflows/ci.yml)
[![문서](https://img.shields.io/badge/docs-online-blue)](https://voidmain443.github.io/intarsia/ko/index.html)
[![PyPI](https://img.shields.io/pypi/v/intarsia)](https://pypi.org/project/intarsia/)
[![Python](https://img.shields.io/pypi/pyversions/intarsia)](https://pypi.org/project/intarsia/)
[![라이선스: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**어떤 이벤트 데이터든 받아서, 보기 좋은 프로세스 그림과 실험으로 이어 주는 파이썬 프로세스 마이닝 라이브러리.**

![요청 6건이 채널별 색으로 프로세스 맵 위를 지나가는 애니메이션](docs/assets/gallery/animation.svg)

프로세스 마이닝은 주문, 상담, 클릭 같은 이벤트 기록에서 업무가 실제로 어떻게 흘러가는지를 그려 내는 분석입니다.
intarsia는 그 분석을 작은 조각으로 나누었습니다. 조각은 하나만 써도 되고, 이어 붙여 파이프라인으로 만들어도 됩니다.
이름은 작은 나뭇조각을 맞춰 그림을 만드는 공예 기법 인타르시아(intarsia)에서 따왔습니다.

**문서:** [한국어 시작하기](https://voidmain443.github.io/intarsia/ko/getting-started.html) · [전체 문서(영어)](https://voidmain443.github.io/intarsia/) ·
[갤러리](https://voidmain443.github.io/intarsia/gallery.html) · [English README](README.md)

## 설치

```sh
pip install intarsia            # needs only NumPy
pip install "intarsia[plot]"    # adds matplotlib for charts, PNG and PDF
pip install "intarsia[all]"     # adds pandas, polars, pyarrow and duckdb as well
```

파이썬 3.11 이상이 필요합니다. 프로세스 맵은 Graphviz나 matplotlib 없이도 그려집니다. 지원하는 가장 낮은
버전은 [Optional dependencies](https://voidmain443.github.io/intarsia/concepts/optional-dependencies.html)에 있습니다.

## 첫 예제

```python
import intarsia as ia

log = ia.datasets.order_to_cash()
ia.plot.process_map(log, metric="median_duration", paths=0.3)
```

![중앙값 소요 시간으로 색칠한 주문 프로세스](docs/assets/readme/map.svg)

상자는 활동, 화살표는 다음 활동으로 넘어간 흐름이고, 색이 진할수록 오래 걸린 구간입니다. `paths=0.3`은
가장 자주 지나간 화살표 30%만 남깁니다.
이 회사는 대금이 늦게 들어옵니다. 독촉을 받은 고객은 그 전에 이미 2주를 넘겼습니다.

## 네 가지 생각

### 1. 어떤 데이터든

컬럼 이름을 바꿀 필요가 없습니다. 어느 컬럼이 케이스이고 활동이고 시각인지만 알려 주면 됩니다.
pandas, polars, Arrow, DuckDB, CSV, Parquet, XES, 파이썬 리스트까지 모두 같은 함수로 읽습니다.

```python
rows = [
    {"order_no": 1, "step": "order", "at": "2026-03-02 09:00"},
    {"order_no": 1, "step": "pay", "at": "2026-03-02 09:20"},
    {"order_no": 2, "step": "order", "at": "2026-03-02 11:00"},
    {"order_no": 2, "step": "cancel", "at": "2026-03-03 08:30"},
]
ia.as_log(rows, case="order_no", activity="step", timestamp="at")
```

```output
EventLog(2 cases · 4 events · 3 activities · 2026-03-02 → 2026-03-03)
```

아이디어만 시험해 볼 때는 데이터도 필요 없습니다. 글자 한 줄이 곧 로그이고, 여기서 모델까지는 한 단계입니다.

```python
log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
print(log)
print(ia.DFG.from_log(log))
ia.plot.petri_net(ia.discover.alpha(log))
```

```output
EventLog(6 cases · 23 events · 5 activities)
DFG(5 activities · 8 edges · 6 cases)
```

![손으로 적은 로그에서 얻은 페트리 넷](docs/assets/readme/net.svg)

### 2. 조각으로

모든 기능은 로그를 받는 함수입니다. 로그를 빼고 부르면 나중에 실행할 단계가 되고, `|`로 이어 붙이거나
옵션을 바꿔 가며 돌릴 수 있습니다.

```python
from intarsia.experiment import Experiment

tickets = ia.datasets.support_tickets()
simplify = ia.filters.top_variants(k=5) | ia.discover.inductive(noise=0.1)

sweep = Experiment(
    simplify,
    logs=tickets,
    params={"top_variants.k": [1, 2, 5, 10, 20, 40], "inductive.noise": [0.0, 0.3]},
    metrics=[ia.conform.fitness],
)
ia.plot.metric_chart(sweep.run(cache="results"))
```

![변형 수와 노이즈 기준에 따른 모델 적합도](docs/assets/readme/sweep.png)

파이프라인 12개를 돌린 결과가 차트 하나에 담깁니다. `cache=`에 폴더를 지정하면 결과가 저장되어,
다음에는 달라진 조합만 계산합니다. 파이프라인의 끝에는 그림(`log | ia.discover.inductive() |
ia.plot.process_tree()`)이나 파일 저장(`log | ia.write_csv("out.csv")`)도 올 수 있습니다.

### 3. 가상 데이터로 하는 실험

프로세스를 몇 줄로 적고, 실험군에서 무엇이 달라지는지 정한 다음 양쪽을 시뮬레이션합니다. 정답을 알고 있으니
내 분석이 그 효과를 찾아내는지 미리 확인할 수 있습니다. 한 달짜리 실제 테스트를 시작하기 전에 말입니다.
이름이 `ab_test`인 함수는 둘입니다. `sim.ab_test`는 테스트를 시뮬레이션해 로그를 돌려주고,
`ia.experiment.ab_test`는 로그를 분석합니다.

```python
from intarsia import simulate as sim
from intarsia.experiment import reach, time_between

shop = sim.Process(
    ia.seq("visit", ia.xor(ia.seq("add to cart", ia.xor("pay", ia.tau())), ia.tau())),
    probabilities={"add to cart": 0.35, "pay": 0.40},
    waits={"add to cart": "2min", "pay": sim.lognormal("3min", 0.7)},
    arrivals="1000/day",
)
better_checkout = {"probabilities": {"pay": 0.46}, "scale_waits": {"pay": 0.75}}
visits = sim.ab_test(shop, effects=better_checkout, n_cases=20_000, seed=7)

metrics = [reach("pay"), time_between("add to cart", "pay")]
result = ia.experiment.ab_test(visits, by="arm", control="control", metrics=metrics, seed=1)
print(result.summary())
```

```output
treatment (9,993 cases) compared with control (10,007 cases): 2 comparisons, alpha = 0.05, Holm correction.
Arm sizes fit the planned split (p = 0.92).
Significant differences:
  - reach(pay): 13.7% → 16.3% (+2.6 pp, 95% CI +1.6 pp to +3.6 pp; +18.8% relative), p < 0.0001
  - time add to cart → pay: 3m 54s → 2m 58s (-56s, 95% CI -1m 8s to -44s; -23.8% relative), p < 0.0001
```

```python
ia.plot.difference_map(visits, by="arm")
```

![두 집단의 차이가 나타난 구간](docs/assets/readme/difference.svg)

단계마다 그곳을 지나간 케이스의 비율이 얼마나 달라졌는지 보여 주는 맵입니다. 유의하지 않은 변화는 흐리게
그립니다.

실제 데이터가 생기면 `visits` 자리에 넣으면 됩니다. 나머지 코드는 그대로입니다.

### 4. 그림

프로세스 맵, BPMN, 페트리 넷, 프로세스 트리, 그리고 15종의 차트가 같은 디자인을 씁니다. 밝은 테마,
어두운 테마, 인쇄용 테마가 있습니다. 그대로 보고서에 넣을 수 있도록 만들었고, 어느 그림에나
`theme=`, `title=`, `ax=`를 줄 수 있습니다. 맵은 브라우저에서 살펴보거나 애니메이션으로
만들 수 있고, 저장은 모두 `ia.plot.save(picture, "file.svg")`로 합니다. 한글 라벨은 따로 설정하지 않아도 됩니다.

```python
orders = ia.datasets.order_to_cash()
warehouse = ia.filters.activities(keep=["send invoice", "pick items", "pack items", "ship order"])
orders | warehouse | ia.discover.inductive() | ia.convert.to_bpmn() | ia.plot.bpmn()
```

![발견한 모델을 그린 BPMN 다이어그램](docs/assets/readme/bpmn.svg)

```python
shop_log = ia.datasets.ab_test_example()
ia.plot.variants_chart(shop_log, k=6, figsize=(9, 3))
```

![쇼핑몰 방문 20,000건에서 가장 흔한 경로](docs/assets/readme/variants.png)

전체 그림과 코드는 [갤러리](https://voidmain443.github.io/intarsia/gallery.html)에 있습니다.

## 구성

| 모듈 | 하는 일 |
|---|---|
| `intarsia.interop`, `intarsia.io` | 데이터프레임, 데이터베이스, 파일(XES, Parquet, BPMN, PNML) 읽고 쓰기 |
| `intarsia.prep`, `intarsia.filters` | 세션 나누기, 라벨 정리, 피처 추가, 필요한 케이스만 남기기 |
| `intarsia.stats`, `intarsia.org` | 퍼널, 병목, 재작업, 변형, 담당자와 업무 인계 |
| `intarsia.plot` | 프로세스 맵, 차이 맵, BPMN, 넷, 트리, 네트워크, 애니메이션, 차트 |
| `intarsia.discover`, `intarsia.convert` | DFG, 알파·휴리스틱·인덕티브 마이너, 모델 변환 |
| `intarsia.conform` | 정렬(alignment), 토큰 재생, 정밀도, 건전성, 시간 프로파일, 규칙 검사 |
| `intarsia.simulate`, `intarsia.datasets` | 가상 로그, what-if 시나리오, 로그에서 배운 시뮬레이터, 내장 데이터 |
| `intarsia.experiment` | A/B 테스트, 파라미터 격자, 부트스트랩, 표본 크기, 캐시 |
| `intarsia.predict` | 다음 활동, 남은 시간, 결과 예측과 비교 기준 모델 |
| `intarsia.ocel` | 객체 중심 이벤트 로그(OCEL 2.0) |
| `intarsia.core`, `intarsia.models` | 이벤트 로그, 표, 조각, 모델 자료형 |
| `intarsia.viz`, `intarsia.layout` | 직접 그림을 만들 때 쓰는 그리기 도구와 배치 알고리즘 |
| `intarsia.testing` | 테스트용 비교 함수와 Hypothesis 전략 |

## 문서

[한국어 시작하기](https://voidmain443.github.io/intarsia/ko/getting-started.html)부터 보시기를 권합니다. 튜토리얼 가운데
[원시 표에서 프로세스 맵까지](https://voidmain443.github.io/intarsia/ko/raw-table-to-map.html)와 [가상 A/B 테스트](https://voidmain443.github.io/intarsia/ko/ab-test.html)도 한국어로
볼 수 있습니다. 가이드, 예제 모음, API 문서는 [문서 사이트](https://voidmain443.github.io/intarsia/)에 영어로 있고, 한국어 용어는
[용어집](https://voidmain443.github.io/intarsia/glossary.html)에 정리했습니다.

## pm4py와의 관계

pm4py는 이 분야에서 가장 폭넓은 오픈소스 라이브러리이고, intarsia에 없는 알고리즘도 많습니다. intarsia는 다른
필요에서 출발했습니다. 어떤 모양의 데이터로든 빨리 시험해 보고, 나온 그림을 바로 보여 줄 수 있어야 한다는
것입니다. 코드는 공개된 논문을 바탕으로 처음부터 새로 작성했고, pm4py의 코드는 쓰지 않았습니다.
라이선스는 MIT입니다. pm4py를 쓰던 분은 [Coming from pm4py](https://voidmain443.github.io/intarsia/pm4py.html)에서 함수 대응표와 차이점을 볼 수
있습니다.

## 현재 상태

0.1 알파 버전입니다. 이름과 옵션이 바뀔 수 있습니다. 아직 없는 기능은 다음과 같습니다.

- ILP 마이너와 스플릿 마이너, POWL, Declare 모델 발견, 로그 스켈레톤
- 객체 중심 페트리 넷과 객체 중심 로그의 적합도 검사
- BPMN 포괄 게이트웨이는 읽고 그릴 수만 있고 실행은 못 함
- 스트리밍 처리, 메모리보다 큰 로그
- 딥러닝 예측 모델
- 정렬은 근사 없이 파이썬으로 계산합니다. 생략할 수 있는 병렬 구간이 많은 모델에서는 탐색 한도(변형당
  상태 50,000개)를 넘을 수 있고, 이때는 근삿값 대신 해결 방법을 적은 오류를 냅니다.

## 기여

개발 환경, 검사 명령, 조각을 추가하는 방법은 [CONTRIBUTING.md](CONTRIBUTING.md)에 있습니다. 가장 중요한 규칙은
논문을 보고 작성하고 GPL·AGPL 코드는 참고하지 않는 것입니다.

## 라이선스와 참고 문헌

MIT 라이선스입니다([LICENSE](LICENSE)). 알고리즘마다 따른 논문과 논문과 다르게 구현한 점은
[Algorithms and references](https://voidmain443.github.io/intarsia/algorithms.html)에 정리했습니다.
