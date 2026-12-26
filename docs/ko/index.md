# 한국어

intarsia는 파이썬 프로세스 마이닝 라이브러리입니다. 주문, 티켓, 클릭 같은 이벤트 표를 읽어 업무가 실제로
흐르는 모습을 그림으로 그립니다. 처음 읽을 세 페이지는 한국어로 볼 수 있고, 나머지 가이드와 API 문서는
영어입니다.

```sh
pip install "intarsia[plot]"
```

::::{grid} 1 2 3 3
:gutter: 3
:class-container: ia-pictures

:::{grid-item-card} 시작하기
:link: getting-started
:link-type: doc
:img-top: ../assets/start/map-time.svg
:img-alt: 중앙값 소요 시간으로 색칠한 주문 프로세스 맵

설치부터 프로세스 맵, 차트, 첫 실험까지 한 페이지로 따라 합니다.
:::

:::{grid-item-card} 원시 표에서 프로세스 맵까지
:link: raw-table-to-map
:link-type: doc
:img-top: ../assets/tutorials/map-simple.svg
:img-alt: 구매 프로세스의 주요 경로를 그린 프로세스 맵

내려받은 표를 읽고, 주요 경로만 남기고, 시간이 걸리는 곳을 찾습니다.
:::

:::{grid-item-card} 가상 A/B 테스트
:link: ab-test
:link-type: doc
:img-top: ../assets/tutorials/ab-difference.svg
:img-alt: A/B 테스트 두 집단의 차이 맵

데이터 없이 실험을 시뮬레이션하고, 표본 크기를 정하고, 차이 맵을 그립니다.
:::
::::

## 더 읽을 페이지

| 찾는 내용 | 페이지 |
|---|---|
| 영어 용어와 한국어 용어 | [용어집](../glossary.md) |
| 그림에 한글 라벨 넣기 | [한글 라벨과 글꼴](../howto/themes-and-fonts.md#korean-labels) (영어) |
| 다이어그램과 차트 전체 | [갤러리](../gallery.md) (영어) |
| 한 가지 질문에 대한 짧은 답 | [How-to recipes](../howto/index.md) (영어) |
| 소스 코드와 이슈 | [GitHub 저장소](https://github.com/voidmain443/intarsia) |

## 한글이 빈 네모로 나올 때

리눅스 서버, Docker 이미지, Google Colab에는 한글 글꼴이 없는 경우가 많습니다. 이때 차트와 PNG·PDF 그림의
한글 라벨이 빈 네모로 그려지고, 글꼴을 찾지 못했다는 경고가 한 번 나옵니다. Debian과 Ubuntu에서는 아래 둘
중 하나를 설치하고 파이썬을 다시 시작하면 됩니다.

```sh
apt install fonts-nanum
apt install fonts-noto-cjk
```

새로 설치한 글꼴은 intarsia가 직접 찾으므로 matplotlib 캐시는 지우지 않아도 됩니다. 글꼴을 고르는 규칙과 직접
지정하는 방법은 [한글 라벨과 글꼴](../howto/themes-and-fonts.md#korean-labels)(영어)에 있습니다.

버전 0.1은 알파 단계입니다. 함수 이름과 옵션이 바뀔 수 있습니다.

```{toctree}
:hidden:

getting-started
raw-table-to-map
ab-test
```
