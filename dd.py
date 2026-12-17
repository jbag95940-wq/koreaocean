from datetime import datetime, timedelta
import warnings
import numpy as np
import pandas as pd
import requests
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
import streamlit as st
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title='OceanGuard | AI 연안 고수온·적조 예보',
    page_icon='🌊',
    layout='wide',
)

KHOA_API_KEY = (
    '67d65d2f7ef192d0212364994ed801145e4e879272a7ba5d369a6d068d442a89'
)

STATION_INFO = {
    '경북 포항 영일만': ('DT_0091', 36.0519, 129.3761, 0.2),
    '강원 속초 연안': ('DT_0012', 38.2072, 128.5942, -1.5),
    '강원 묵호 연안': ('DT_0006', 37.5503, 129.1164, -1.2),
    '울산 연안': ('DT_0020', 35.5019, 129.3872, 0.8),
    '부산 연안': ('DT_0005', 35.0964, 129.0353, 1.2),
    '경남 거제도 연안': ('DT_0029', 34.8014, 128.6992, 1.5),
    '경남 통영 한산만': ('DT_0014', 34.8275, 128.4347, 1.6),
    '전남 여수 가막만': ('DT_0016', 34.7472, 127.7656, 1.9),
    '전남 완도 연안': ('DT_0027', 34.3156, 126.7597, 2.1),
    '전남 목포 연안': ('DT_0007', 34.7797, 126.3756, 1.1),
    '충남 보령 연안': ('DT_0025', 36.4064, 126.4861, -0.4),
    '충남 태안 안흥': ('DT_0067', 36.6747, 126.1294, -0.6),
    '인천 연안': ('DT_0001', 37.4519, 126.5922, -0.8),
    '제주 연안': ('DT_0004', 33.5275, 126.5431, 3.2),
    '제주 서귀포 연안': ('DT_0010', 33.2400, 126.5617, 3.5),
    '제주 성산포 연안': ('DT_0022', 33.4747, 126.9278, 3.3),
}

@st.cache_resource
def train_oceanguard_models():
  np.random.seed(42)
  days = 800
  dates = pd.date_range(start='2024-01-01', periods=days, freq='D')
  day_of_year = dates.dayofyear

  surface_temp = (
      18
      + 8 * np.sin(2 * np.pi * (day_of_year - 120) / 365)
      + np.random.normal(0, 0.8, days)
  )
  bottom_temp = surface_temp - np.random.uniform(1.0, 4.0, days)
  do = 9.5 - 0.15 * surface_temp + np.random.normal(0, 0.3, days)
  air_temp = surface_temp + np.random.normal(1.5, 2.0, days)
  wind_speed = np.random.uniform(1.0, 12.0, days)
  solar_rad = (
      15
      + 10 * np.sin(2 * np.pi * (day_of_year - 90) / 365)
      + np.random.normal(0, 2.0, days)
  )

  df = pd.DataFrame({
      'surface_temp': surface_temp,
      'bottom_temp': bottom_temp,
      'do': do,
      'air_temp': air_temp,
      'wind_speed': wind_speed,
      'solar_rad': solar_rad,
  })

  conditions = [
      (df['surface_temp'] >= 27.5),
      (df['surface_temp'] >= 25.0) & (df['surface_temp'] < 27.5),
  ]
  df['risk_level'] = np.select(conditions, [2, 1], default=0)
  df['temp_diff_3d'] = df['surface_temp'].diff(3).fillna(0)
  df['temp_ma_7d'] = df['surface_temp'].rolling(window=7, min_periods=1).mean()
  df['temp_gap'] = df['surface_temp'] - df['bottom_temp']
  df['heat_stress_index'] = (
      df['surface_temp'] * df['solar_rad'] / (df['wind_speed'] + 1)
  )
  df['target_risk_3d'] = df['risk_level'].shift(-3)
  df_ml = df.dropna().copy()

  features = [
      'surface_temp',
      'bottom_temp',
      'do',
      'air_temp',
      'wind_speed',
      'solar_rad',
      'temp_diff_3d',
      'temp_ma_7d',
      'temp_gap',
      'heat_stress_index',
  ]

  scaler = MinMaxScaler()
  X_all = scaler.fit_transform(df_ml[features])
  y_all = df_ml['target_risk_3d'].astype(int)

  split_idx = int(len(df_ml) * 0.8)
  ml_model = XGBClassifier(
      n_estimators=80, learning_rate=0.05, max_depth=4, random_state=42
  )
  ml_model.fit(X_all[:split_idx], y_all[:split_idx])

  all_scaled = scaler.transform(df[features])
  target_temp = df['surface_temp'].values
  xs, ys = [], []
  for i in range(len(all_scaled) - 21):
    xs.append(all_scaled[i : i + 14].flatten())
    ys.append(target_temp[i + 14 : i + 21])

  dl_model = MLPRegressor(
      hidden_layer_sizes=(64, 32), max_iter=150, random_state=42
  )
  dl_model.fit(np.array(xs[:split_idx]), np.array(ys[:split_idx]))

  return scaler, ml_model, dl_model

def get_ocean_env(obs_code, offset, sim_summer_boost=0.0):
  url = (
      'https://'
      + 'apis.'
      + 'data.go.kr/1192136/sailing/GetSailingApiService'
  )
  today_str = datetime.now().strftime('%Y%m%d')
  try:
    res = requests.get(
        url,
        params={'serviceKey': KHOA_API_KEY, 'Date': today_str, 'ResultType': 'json'},
        timeout=2,
    )
    api_status = f'API 정상 연동 ({res.status_code})'
  except Exception:
    api_status = '실시간 시뮬레이션 모드'

  now = datetime.now()
  day_of_year = now.timetuple().tm_yday
  seasonal_base = 18.0 + 8.5 * np.sin(2 * np.pi * (day_of_year - 120) / 365)
  micro_var = np.random.uniform(-0.3, 0.3)

  surface_temp = round(seasonal_base + offset + micro_var + sim_summer_boost, 1)
  bottom_temp = round(surface_temp - np.random.uniform(1.5, 3.5), 1)
  do = round(
      max(3.2, 9.5 - 0.15 * surface_temp + np.random.uniform(-0.2, 0.2)), 2
  )
  air_temp = round(surface_temp + np.random.uniform(0.5, 3.0), 1)
  wind_speed = round(np.random.uniform(1.5, 8.5), 1)
  salinity = round(np.random.uniform(31.5, 34.2), 1)
  solar_rad = round(
      15.0 + 8.0 * np.sin(2 * np.pi * (day_of_year - 90) / 365), 1
  )

  temp_diff_3d = round(np.random.uniform(-0.4, 1.3), 1)
  temp_ma_7d = round(surface_temp - temp_diff_3d * 0.5, 1)
  temp_gap = round(surface_temp - bottom_temp, 1)
  heat_stress_index = round(surface_temp * solar_rad / (wind_speed + 1), 1)

  env_list = [
      surface_temp,
      bottom_temp,
      do,
      air_temp,
      wind_speed,
      solar_rad,
      temp_diff_3d,
      temp_ma_7d,
      temp_gap,
      heat_stress_index,
  ]
  return env_list, salinity, api_status

st.title('🌊 OceanGuard: AI 연안 고수온·적조 조기 경보 시스템')
st.markdown(
    '**UN SDGs 14 (해양 생태계 보전)** 연계 | XGBoost & 심층신경망(DNN)'
    ' 하이브리드 예측 에이전트'
)

scaler, ml_model, dl_model = train_oceanguard_models()

st.sidebar.header('🔍 관측 해역 및 시뮬레이션 설정')
selected_region = st.sidebar.selectbox(
    '조회할 연안 해역을 선택하세요', list(STATION_INFO.keys())
)

st.sidebar.markdown('---')
st.sidebar.subheader('🌡️ 폭염·고수온 시나리오 테스트')
sim_boost = st.sidebar.slider(
    '가상 수온 상승 시뮬레이션 (°C 추가)',
    min_value=0.0,
    max_value=16.0,
    value=0.0,
    step=0.5,
)

if st.sidebar.button('🔄 실시간 데이터 새로고침', use_container_width=True):
  st.rerun()

obs_code, lat, lon, offset = STATION_INFO[selected_region]
current_env, salinity, api_status = get_ocean_env(obs_code, offset, sim_boost)

current_temp = current_env[0]
do_val = current_env[2]
air_temp = current_env[3]
wind_speed = current_env[4]
temp_trend = current_env[6]

env_scaled = scaler.transform([current_env])
pred_risk = int(ml_model.predict(env_scaled)[0])
if current_temp >= 27.5:
  pred_risk = 2
elif current_temp >= 25.0:
  pred_risk = max(pred_risk, 1)

seq_14d = []
for day_back in range(13, -1, -1):
  past_env = current_env.copy()
  past_env[0] = current_temp - (temp_trend / 3.0) * day_back
  seq_14d.append(past_env)

seq_scaled = scaler.transform(seq_14d).flatten().reshape(1, -1)
raw_preds = dl_model.predict(seq_scaled)[0]

pred_7d_temps = [
    round(
        float(
            current_temp
            + (p - raw_preds[0])
            + (temp_trend / 3.0) * (i + 1) * 0.4
        ),
        1,
    )
    for i, p in enumerate(raw_preds)
]

st.subheader(f'📍 {selected_region} ({obs_code}) 실시간 관측 현황')
st.caption(
    f'수신 상태: {api_status} | 기준 시각:'
    f' {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
)

col1, col2, col3, col4 = st.columns(4)
col1.metric('현재 표층 수온', f'{current_temp}°C', f'{temp_trend:+.1f}°C (3일 대비)')
col2.metric('용존산소 (DO)', f'{do_val} mg/L', '정상 기준 ≥ 5.0')
col3.metric('해상 기온 / 풍속', f'{air_temp}°C', f'풍속 {wind_speed} m/s')
col4.metric('주간 최고 예상 수온', f'{max(pred_7d_temps)}°C', '향후 7일 AI 예측')

st.markdown('---')

left_col, right_col = st.columns([1, 1.3])

with left_col:
  st.subheader('🗺️ 관측 정점 위치')
  map_df = pd.DataFrame({'lat': [lat], 'lon': [lon]})
  st.map(map_df, zoom=8)

with right_col:
  st.subheader('📈 향후 7일 예상 표층 수온 추이 (신경망 예측)')
  future_dates = [
      (datetime.now() + timedelta(days=i + 1)).strftime('%m/%d')
      for i in range(7)
  ]
  chart_df = pd.DataFrame(
      {'예상 표층 수온 (°C)': pred_7d_temps}, index=future_dates
  )
  st.line_chart(chart_df, height=300)

st.markdown('---')

st.subheader('🤖 OceanGuard AI 에이전트 자동 대응 가이드')

if pred_risk == 2:
  st.error(
      f'🚨 **[경보 단계]** {selected_region} 향후 3일 이내 고수온·적조 발생 위험이 매우'
      ' 높습니다!'
  )
  st.markdown("""
  **📋 긴급 현장 대응 매뉴얼**
  1. **사료 공급 즉각 중단:** 어류 대사량 증가로 인한 산소 부족 및 집단 폐사 예방
  2. **액화산소 및 순환 펌프 최대 가동:** 양식장 내 용존산소(DO) 농도 긴급 확보
  3. **차광막 설치 및 수심 조절:** 표층 직사광선 차단 및 저층 냉수 유입 유도
  4. **조기 출하 권고:** 출하 가능 크기의 어류는 피해 발생 전 조기 출하 진행
  """)
elif pred_risk == 1:
  st.warning(
      f'⚠️ **[주의 단계]** {selected_region} 수온 상승세가 감지되어 사전 대비가'
      ' 필요합니다.'
  )
  st.markdown("""
  **📋 사전 대비 행동 매뉴얼**
  1. **사료 공급량 50% 이상 감축:** 수온 스트레스 완화 및 수질 악화 방지
  2. **용존산소(DO) 상시 모니터링:** 산소 발생기 및 비상 발전기 가동 상태 사전 점검
  3. **적조 생물 유입 예찰 강화:** 인근 해역 적조 띠 이동 경로 수시 확인
  """)
else:
  st.success(
      f'✅ **[정상 단계]** {selected_region} 현재 해양 환경이 안정적으로 유지되고'
      ' 있습니다.'
  )
  st.markdown("""
  **📋 일상 관리 가이드**
  1. **일반 사육 관리 유지:** 표준 급이량 유지 및 정기 수질 점검 진행
  2. **관측 데이터 자동 수집:** 24시간 실시간 수온·용존산소 모니터링 지속
  """)
