## 안전한 민족 대이동을 준비하라!
### - 명절 기간 고속도로 휴게소 밀집도 예측 및 드라이브스루 휴게소 위치 제안

***
**목차**
* 서론
* 본론1. 데이터 준비

1-1. 휴게소 데이터 전처리

1-2. DSRC 데이터 전처리

* 본론2. 모델링

2-1. 타겟변수 생성 및 문제 정의

2-2. EDA 시각화

2-3. 휴게소 밀집도 예측 모델링

* 본론3. 드라이브스루 휴게소 위치 제안

3-1. 졸음쉼터를 활용한 드라이브스루 휴게소 위치 제안

3-2. 휴게소 밀집도 예측 시스템을 활용한 드라이브스루 휴게소 활성화 방안

결론 및 한계점


### 서론
* 고속도로 휴게소는 밀폐·밀접·밀집의 "3밀" 조건이 만족되어 코로나19 바이러스 확산에 있어 매우 위험한 시설이다. 특히, 설날이나 추석과 같은 명절 연휴에는 짧은 기간 내 수많은 사람들이 지역간 이동을 하는데 3밀 조건과 더불어 전국 각지의 사람들이 모였다 흩어지는 특성 때문에 휴게소는 확진자가 1명이라도 다녀가면 전국적인 역학조사가 불가피하다고 한다.

![](https://drive.google.com/uc?export=view&id=1MVccGuU92ng8tEHIknd2dcfz7zgDuQty)

* 2020년 8월 어느정도 안정세를 보이던 신규 확진자수가 수도권 지역을 중심으로 다시 폭증하면서 다가오는 추석 연휴 명절 대이동에 따른 코로나 확산 위험을 걱정하지 않을 수 없다.
따라서 본 분석에서는 코로나와 함께할 수 밖에 없는 위드(With) 코로나의 세상에서, 명절기간 고속도로 휴게소의 코로나 확산 위험을 사전에 예측함으로써 인구를 분산시키기 위해 휴게소 밀집도를 예측하고 드라이브스루 휴게소의 위치 를 제안 하고자 한다.

***

* 본 분석은 2019년, 2020년 설 연휴 기간의 귀성차량을 대상으로 하였다.

-귀성 차량을 대상으로 하므로 3일간의 설 연휴 중 첫째날과 둘째날의 데이터를 사용 (2019.2.4 ~ 2019.2.5, 2020.1.24 ~ 2020.1.25)

-전국 약 200여개의 휴게소 중, 경부선에 위치한 부산방향 일반 휴게소 10개를 대상으로 분석


***

**사용 데이터셋**

<제공 데이터>

* (한국도로공사) DSRC 데이터

<외부 데이터>

* (교통정보공개서비스) 공사/사고정보 http://openapi.its.go.kr/data/centerAccident.do
* (공공데이터포털) 한국도로공사_휴게소 주차장 현황
* (한국도로공사) 전국 휴게소 정보 표준 데이터

**참고문헌**
* DSRC 활용방법 참고자료-한국도로교통공사_차량 통행경로 분석체계 및 활용 고도화 방안(2018)

  * 차량 경로 데이터, 휴게소 체류시간, 밀도 교통량 데이터 구축 과정에서 참고

* 방대환, 이영인, 장현호, 한동희 (2018) 차량궤적자료를 활용한 통행행태 기반 고속도로 휴게소 이용 확률 모형개발, 한국ITS학회논문지, 17:4, 63-75

  * 휴게소 이용차량 판별 과정에서 참고

* 김해, 이환필, 권철우, 박성호, 박상민, 윤일수 (2018) 유동인구 빅데이터 기반 고속도로 휴게소 혼잡지표 개발 연구, 한국ITS학회논문지, 17:4, 99-111

  * 휴게소 밀집도 산정 과정에서 참고

### 본론1. 데이터 준비
<pre>
<code>
# 디렉토리 지정
import os 

# 기본 라이브러리
import pandas as pd 
import numpy as np
from datetime import * 
import math

# 시각화 라이브러리
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline

# 지도 시각화를 위한 라이브러리
import folium
from folium import Choropleth, Circle, Marker
from folium import plugins
from folium.plugins import HeatMap, MarkerCluster
</code>
</pre>

**1-1. 휴게소 데이터 전처리**
* 전국 고속도로 휴게소에 대한 정보를 담고있는 데이터셋을 불러와 앞으로의 분석의 바탕이 될 데이터셋 형태(final)를 구축한다.

* final 데이터셋의 날짜와 시간은 2019년, 2020년 각각의 설연휴 첫째날, 둘째날에 대해 0시 0분부터 15분 단위로 증가하여 23시 45분까지 나타난다.

  * 2019년 2월 4일 0시 0분 ~ 2020년 2월 5일 23시 45분
  * 2020년 1월 24일 0시 0분 ~ 2020년 1월 25일 23시 45분
* 명절 연휴 특성상 승용차 또는 버스 이용객이 많다는 특성을 고려하여 화물차 휴게소는 분석 대상에서 제외하였다.

* 분석 과정에서 DSRC 데이터 상의 휴게소 이전 구간 RSE 기지국에서 인식된 차량 정보가 필요한데 서울만남의광장 휴게소는 이전 구간의 RSE 기지국이 없어 분석 대상에서 제외하였다.

<pre>
<code>
## 휴게소 데이터 전처리

hugeso_info = pd.read_excel('./졸음쉼터 및 휴게소 관련 데이터/한국도로공사_휴게소정보_20200630_1594881946915_27828.xlsx', encoding='utf-8') # 휴게소 정보 데이터 
hugeso_info = hugeso_info[hugeso_info['도로노선명']=='경부선'] # 경부선만 추출
hugeso_info_down = hugeso_info[hugeso_info['휴게소명'].apply(lambda x: '(부산)' in x)] # 하행 휴게소(부산 방향) 추출 => 17개
hugeso_info_down = hugeso_info_down[(hugeso_info_down['휴게소명'] != '칠곡(부산)') & (hugeso_info_down['휴게소명'] != '통도사(부산)')] # 데이터 오류 삭제 - 칠곡, 통도사
hugeso_info_down.drop(['도로종류',	'도로노선번호',	'도로노선명',	'도로노선방향', '휴게소운영시작시각',	'휴게소운영종료시각', '기타편의시설',	'휴게소대표음식명',	'휴게소전화번호',	'데이터기준일자'], axis=1, inplace=True) # 필요없는 컬럼 삭제
hugeso_info_down.iloc[:,6:17] = hugeso_info_down.iloc[:,6:17].applymap(lambda x: 1 if x=='Y' else 0) # binary 변수 인코딩
hugeso_info_down.reset_index(inplace=True, drop=True)

# 화물차휴게소 제외
hugeso_info_down = hugeso_info_down[hugeso_info_down['휴게소종류'] != '화물차휴게소']

# 서울만남(부산) 제외
hugeso_info_down = hugeso_info_down[hugeso_info_down['휴게소명'] != '서울만남(부산)']

# 휴게소 근처 RSE 기지국의 도로이정 추가
hugeso_doroid = pd.read_excel('hugeso_doroid.xlsx')
hugeso_info_down = hugeso_info_down.merge(hugeso_doroid, on='휴게소명')

휴게소명 = list(hugeso_info_down['휴게소명'].values)

# 직전 휴게소로부터의 거리 구하기
import numbers
import math

class GeoUtil:
    """
    Geographical Utils
    """
    @staticmethod
    def degree2radius(degree):
        return degree * (math.pi/180)
    
    @staticmethod
    def get_harversion_distance(x1, y1, x2, y2, round_decimal_digits=5):
        """
        경위도 (x1,y1)과 (x2,y2) 점의 거리를 반환
        Harversion Formula 이용하여 2개의 경위도간 거래를 구함(단위:Km)
        """
        if x1 is None or y1 is None or x2 is None or y2 is None:
            return None
        assert isinstance(x1, numbers.Number) and -180 <= x1 and x1 <= 180
        assert isinstance(y1, numbers.Number) and  -90 <= y1 and y1 <=  90
        assert isinstance(x2, numbers.Number) and -180 <= x2 and x2 <= 180
        assert isinstance(y2, numbers.Number) and  -90 <= y2 and y2 <=  90

        R = 6371 # 지구의 반경(단위: km)
        dLon = GeoUtil.degree2radius(x2-x1)    
        dLat = GeoUtil.degree2radius(y2-y1)

        a = math.sin(dLat/2) * math.sin(dLat/2) \
            + (math.cos(GeoUtil.degree2radius(y1)) \
              *math.cos(GeoUtil.degree2radius(y2)) \
              *math.sin(dLon/2) * math.sin(dLon/2))
        b = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        return round(R * b, round_decimal_digits)

    @staticmethod
    def get_euclidean_distance(x1, y1, x2, y2, round_decimal_digits=5):        
        """
        유클리안 Formula 이용하여 (x1,y1)과 (x2,y2) 점의 거리를 반환
        """
        if x1 is None or y1 is None or x2 is None or y2 is None:
            return None
        assert isinstance(x1, numbers.Number) and -180 <= x1 and x1 <= 180
        assert isinstance(y1, numbers.Number) and  -90 <= y1 and y1 <=  90
        assert isinstance(x2, numbers.Number) and -180 <= x2 and x2 <= 180
        assert isinstance(y2, numbers.Number) and  -90 <= y2 and y2 <=  90

        dLon = abs(x2-x1) # 경도 차이
        if dLon >= 180:   # 반대편으로 갈 수 있는 경우
            dLon -= 360   # 반대편 각을 구한다
        dLat = y2-y1      # 위도 차이
        return round(math.sqrt(pow(dLon,2)+pow(dLat,2)),round_decimal_digits)

df2 = hugeso_info_down.sort_values(by='j-1', ascending=False).loc[:, ['휴게소명', '위도', '경도']].reset_index(drop=True)
for i, hugeso in enumerate(df2['휴게소명']):
  try:
    df2.loc[i, '직전휴게소와의 거리'] = GeoUtil.get_harversion_distance(df2.loc[i, '경도'],	df2.loc[i, '위도'], df2.loc[i-1, '경도'],	df2.loc[i-1, '위도'])
  except KeyError:
    df2.loc[i, '직전휴게소와의 거리'] = 0 

df2.drop(['위도', '경도'], axis=1, inplace=True)
hugeso_info_down = hugeso_info_down.merge(df2, on='휴게소명')

# 15분 단위 datetime 컬럼 만들기
name_list = []
for name in 휴게소명:
    for i in range(4*24*4):
        name_list.append(name)

date_time = []
for i in range(len(휴게소명)):
    for j in range(2*24*4):
        date_time.append(datetime(2019,2,4,0,0) + timedelta(minutes=j*15))
    for j in range(2*24*4):
        date_time.append(datetime(2020,1,24,0,0) + timedelta(minutes=j*15))

hugeso_datetime_key = pd.concat([pd.DataFrame(pd.to_datetime(date_time), columns=['datetime_15']),pd.DataFrame(name_list, columns=['휴게소명'])], axis=1)

# 최종 분석 데이터: final
final = pd.merge(hugeso_info_down, hugeso_datetime_key, on='휴게소명', how='left')
final.head()
</code>
</pre>

휴게소명	위도	경도	휴게소종류	도로점용면적	주차면수	경정비가능여부	주유소유무	LPG충전소유무	전기차충전소유무	...	j-6	j-5	j-4	j-3	j-2	j-1	j+1	j+2	직전휴게소와의 거리	datetime_15
0	건천(부산)	35.830336	129.109325	간이휴게소	13041	146	0	1	0	1	...	115.0	108.2	96.6	90.5	84.8	80.2	75.1	69.7	22.67868	2019-02-04 00:00:00
1	건천(부산)	35.830336	129.109325	간이휴게소	13041	146	0	1	0	1	...	115.0	108.2	96.6	90.5	84.8	80.2	75.1	69.7	22.67868	2019-02-04 00:15:00
2	건천(부산)	35.830336	129.109325	간이휴게소	13041	146	0	1	0	1	...	115.0	108.2	96.6	90.5	84.8	80.2	75.1	69.7	22.67868	2019-02-04 00:30:00
3	건천(부산)	35.830336	129.109325	간이휴게소	13041	146	0	1	0	1	...	115.0	108.2	96.6	90.5	84.8	80.2	75.1	69.7	22.67868	2019-02-04 00:45:00
4	건천(부산)	35.830336	129.109325	간이휴게소	13041	146	0	1	0	1	...	115.0	108.2	96.6	90.5	84.8	80.2	75.1	69.7	22.67868	2019-02-04 01:00:00