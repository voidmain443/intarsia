# 가상 A/B 테스트

*프로세스를 적고, 대조군과 실험군을 시뮬레이션하고, 차이를 검정해서 그립니다.*

온라인 쇼핑몰이 여러 단계로 나뉜 결제 화면을 한 페이지로 합치려 합니다. 개발이나 측정을 시작하기 전에
실험 전체를 가상 데이터로 미리 해 볼 수 있습니다. 방문자가 몇 명 필요한지, 효과가 어느 지표에 나타날지,
내 분석이 분명히 존재하는 효과를 찾아내는지를 확인하는 것입니다. 실제 데이터가 들어오면 같은 코드를 그대로
돌리면 됩니다.

## 1. 프로세스 적기

방문자는 상품을 보고, 장바구니에 담고, 결제하고, 나중에 고객센터에 문의하기도 합니다. `intarsia.simulate`는
일어날 수 있는 순서를 프로세스 트리로 받습니다. `seq`는 순서, `xor`는 선택, `loop`는 반복, `tau`는 "아무 일
없음"입니다. 확률과 대기 시간은 활동별 딕셔너리로 적습니다.

```python
import intarsia as ia
from intarsia import simulate as sim

today = sim.Process(
    ia.seq(
        "visit",
        ia.loop("view product", ia.tau()),
        ia.xor(
            ia.seq(
                "add to cart",
                ia.xor(ia.seq("pay", ia.xor("contact support", ia.tau())), ia.tau()),
            ),
            ia.tau(),
        ),
    ),
    probabilities={
        sim.repeat("view product"): 0.5,
        "add to cart": sim.by("device", mobile=0.30, desktop=0.40),
        "pay": 0.40,
        "contact support": 0.08,
    },
    waits={
        "view product": sim.lognormal(mean="40s", sigma=0.8),
        "add to cart": sim.lognormal(mean="30s", sigma=0.6),
        "pay": sim.lognormal(mean="4min", sigma=0.7),
        "contact support": sim.exponential("1d"),
    },
    arrivals="900/day",
    attributes={"device": sim.categorical({"mobile": 0.6, "desktop": 0.4})},
)
ia.plot.process_map(today.generate(5000, start="2026-03-02", seed=1), title="The shop today")
```

![시뮬레이션한 쇼핑몰](../assets/tutorials/ab-process.svg)

## 2. 실험군에서 달라지는 것

팀의 가설을 숫자로 적으면 이렇습니다. 결제 화면이 한 페이지로 줄면 장바구니의 40% 대신 46%가 결제로
이어지고, 결제에 걸리는 시간은 25% 짧아집니다. 대신 고객센터 문의가 조금 늘어날 수 있습니다.

```python
one_page = {
    "probabilities": {"pay": 0.46, "contact support": 0.11},
    "scale_waits": {"pay": 0.75},
}
```

## 3. 필요한 방문자 수

방문자의 약 34%가 장바구니에 상품을 담으므로 전환율은 13.6%에서 15.6%로 오를 것으로 예상됩니다. 지표 4개를
볼 예정이라 지표마다 유의수준 5%보다 엄격한 기준을 적용하고, 실제 효과를 놓치는 일은 20번 중 1번으로
제한합니다.

```python
from intarsia.experiment import stats

stats.sample_size_proportions(0.34 * 0.40, 0.34 * 0.46, alpha=0.05 / 4, power=0.95)
```

```output
<plan for two-proportion z: n=10292/10292, effect=0.0204, power=0.950, alpha=0.0125>
```

집단마다 약 1만 명입니다. 하루 방문자가 900명이니 3주 남짓 걸립니다. 이런 계산은 실험이 끝난 뒤가 아니라
지금 해 두어야 합니다.

## 4. 실행

이름이 `ab_test`인 함수는 둘입니다. `sim.ab_test`는 테스트를 *시뮬레이션*해 로그를 돌려주고,
`ia.experiment.ab_test`는 로그를 *분석*합니다. 여기서 쓰는 앞의 함수는 방문자를 두 집단에 무작위로
배정합니다. 결과는 케이스 속성 `arm`이 붙은 보통의 로그입니다.

```python
log = sim.ab_test(today, effects=one_page, n_cases=21_000, start="2026-03-02", seed=42)
print(log)
{name: part.n_cases for name, part in log.split_by("arm").items()}
```

```output
EventLog(21,000 cases · 73,738 events · 5 activities · 2026-03-02 → 2026-03-30)
{'control': 10398, 'treatment': 10602}
```

## 5. 차이 검정

지표는 데이터를 보기 전에 정합니다. 여기서는 결제 여부와 결제에 걸린 시간을 보고, 부작용을 확인하기 위해
고객센터 문의도 함께 봅니다.

```python
from intarsia.experiment import conversion, reach, time_between

result = ia.experiment.ab_test(
    log,
    by="arm",
    control="control",
    metrics=[
        reach("pay"),
        time_between("add to cart", "pay"),
        conversion("pay", "contact support"),
        reach("add to cart"),
    ],
    seed=1,
)
print(result.summary())
```

```output
treatment (10,602 cases) compared with control (10,398 cases): 4 comparisons, alpha = 0.05, Holm correction.
Arm sizes fit the planned split (p = 0.16).
Significant differences:
  - reach(pay): 13.8% → 15.5% (+1.6 pp, 95% CI +0.7 pp to +2.6 pp; +11.8% relative), p = 0.0024
  - time add to cart → pay: 4m 2s → 2m 57s (-1m 5s, 95% CI -1m 17s to -53s; -26.8% relative), p < 0.0001
  - conversion(pay → contact support): 7.9% → 11.1% (+3.2 pp, 95% CI +1.1 pp to +5.2 pp; +40.0% relative), p = 0.0058
No significant difference (which does not prove there is none; look at the intervals):
  - reach(add to cart): 33.9% → 34.3% (+0.4 pp, 95% CI -0.8 pp to +1.7 pp; +1.3% relative), p = 0.5
```

`control=`에는 비교 기준이 되는 집단을 적습니다. `control`이나 `baseline`처럼 이름이 분명할 때만 생략할 수
있습니다. "새 화면"과 "기존 화면" 같은 이름이면 intarsia가 짐작하지 않고 되묻습니다. 기준을 잘못 짚으면 모든
차이의 부호가 뒤집히기 때문입니다.

미리 심어 둔 효과가 그대로 나왔습니다. 결제가 늘고 빨라졌으며, 문의도 늘었습니다. 장바구니에 담은 비율은
변하지 않았는데, 바꾼 것이 없으니 당연한 결과입니다. 여기서 차이가 났다면 실험 어딘가가 잘못되었다고 의심해야
합니다.

프로세스 데이터를 검정할 때 특히 중요한 점이 있습니다. 분석 단위는 **케이스**입니다. 이벤트를 많이 남긴
방문자도 한 명으로 셉니다. 그리고 지표가 여러 개이면 우연히 유의하게 나오는 지표가 생기기 쉬우므로 p값을
지표 수에 맞춰 보정합니다. 자세한 설명은 [Experiments](../guide/experiments.md)에 있습니다.

## 6. 그림

포레스트 차트는 모든 효과를 한 장에 모읍니다. 지표마다 단위가 달라서 대조군 대비 변화율로 표시합니다.

```python
ia.plot.forest_chart(result)
```

![신뢰구간과 함께 본 효과](../assets/tutorials/ab-forest.png)

차이는 프로세스의 어느 구간에서 생겼을까요? 차이 맵은 두 집단을 그림 하나로 합치고 단계마다
검정합니다. 실험군에서 지나간 방문자의 비율이 높아진 단계는 빨간색, 낮아진 단계는 파란색이고, 유의하지 않은
단계는 흐리게 그려집니다.

```python
ia.plot.difference_map(log, by="arm")
```

![차이 맵](../assets/tutorials/ab-difference.svg)

숫자는 전체 방문자 가운데 그 단계를 지나간 비율이 몇 퍼센트포인트 달라졌는지입니다. 달라진 곳은 두 군데로,
팀이 바란 대로 결제가 늘었고 걱정한 대로 문의도 늘었습니다. 장바구니까지는 유의한 변화가 없어 흐리게
나타납니다. 문의는 전체 방문자로 보면 드문 일이라 변화도 작습니다. 결제한 방문자만 놓고 보면 포레스트 차트에
나온 대로 3.2퍼센트포인트 늘었습니다. `metric="probability"`를 주면 각 활동까지 온 방문자를 기준으로 그립니다.

## 7. 매번 맞힐 수 있을까

시뮬레이션 한 번은 주사위를 한 번 던진 것과 같습니다. 200번 되풀이하면 *분석 방법*이 어떻게 작동하는지
보입니다. 효과가 전혀 없을 때와 있을 때, 유의하다는 결론이 얼마나 자주 나오는지 세어 봅니다.

```python
def share_significant(effects, n_cases, runs=200):
    hits = 0
    for seed in range(runs):
        trial = sim.ab_test(today, effects=effects, n_cases=n_cases, seed=seed)
        hits += ia.experiment.ab_test(trial, metrics=reach("pay"), seed=1)["reach(pay)"].significant
    return hits / runs


print(f"no effect:              {share_significant({}, n_cases=5_000):.1%} significant")
print(f"effect, 5,000 visitors: {share_significant(one_page, n_cases=5_000):.1%} significant")
print(f"effect, 21,000 visitors: {share_significant(one_page, n_cases=21_000):.1%} significant")
```

```output
no effect:              6.0% significant
effect, 5,000 visitors: 57.0% significant
effect, 21,000 visitors: 98.5% significant
```

효과가 없을 때는 약속한 5% 근처에 머뭅니다. 효과가 있어도 방문자가 5,000명뿐이면 동전 던지기와 별로 다르지
않아서, 좋은 아이디어를 버리는 팀이 많았을 것입니다. 계획한 인원을 채우면 거의 매번 찾아냅니다.

직접 만든 지표나 한쪽으로 치우친 소요 시간처럼 공식이 없는 경우에도 이 방법은 통합니다.

## 8. 실제 데이터에 같은 코드

4단계 이후의 코드는 로그가 가상인지 모릅니다. 실제 실험에서는 로그를 만드는 부분만 바꾸면 됩니다.

```python
real = log.to_pandas()  # stands for your own table
arms = ia.as_log(
    real, case="case_id", activity="activity", timestamp="timestamp", case_attributes=["arm"]
)
again = ia.experiment.ab_test(arms, control="control", metrics=[reach("pay")], seed=1)
again["reach(pay)"].describe()
```

```output
'reach(pay): 13.8% → 15.5% (+1.6 pp, 95% CI +0.7 pp to +2.6 pp; +11.8% relative), p = 0.00079'
```

## 9. 움직이는 그림

발표할 때는 방문자가 맵 위를 지나가게 할 수도 있습니다. 색은 집단을 나타냅니다. 저장한 파일은 재생 버튼이 있는
웹 페이지이고, 브라우저만 있으면 열립니다.

```python
movie = ia.plot.animate(log, mode="aligned", color_by="arm", max_cases=200)
ia.plot.save(movie, "experiment.html")
```

완성된 예는 [ab_test.html](../assets/interactive/ab_test.html)에서 볼 수 있습니다.

## 다음에 볼 것

- [Experiments](../guide/experiments.md): 지표, 세그먼트, 퍼널, 표본 크기(영어).
- [What if?](../tutorials/what-if.md): 실제 로그에서 시뮬레이터를 배우는 방법(영어).
- `ia.datasets.ab_test_example()`은 바로 쓸 수 있는 A/B 테스트 로그이고, 실제 효과는
  `ia.datasets.AB_TEST_EFFECTS`에 있습니다.
