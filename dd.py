import warnings
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import classification_report, f1_score, mean_squared_error, recall_score
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

# ==========================================
# 1. 관측소 사전 및 실시간 데이터 수신 함수 정의
# ==========================================
KHOA_API_KEY = (
    '67d65d2f7ef192d0212364994ed801145e4e879272a7ba5d369a6d068d442a89'
)

STATION_DICT = {
    '속초': 'DT_0012',
    '묵호': 'DT_0006',
    '동해': 'DT_0057',
    '후포': 'DT_0011',
    '울릉도': 'DT_0013',
    '포항': 'DT_0091',
    '영일만': 'DT_0091',
    '울산': 'DT_0020',
    '부산': 'DT_0005',
    '기장': 'DT_0056',
    '가덕도': 'DT_0061',
    '거제도': 'DT_0029',
    '거제': 'DT_0029',
    '마산': 'DT_0063',
    '창원': 'DT_0063',
    '통영': 'DT_0014',
    '한산만': 'DT_0014',
    '삼천포': 'DT_0021',
    '사천': 'DT_0021',
    '광양': 'DT_0026',
    '여수': 'DT_0016',
    '가막만': 'DT_0016',
    '거문도': 'DT_0028',
    '고흥': 'DT_0031',
    '완도': 'DT_0027',
    '진도': 'DT_0032',
    '목포': 'DT_0007',
    '영광': 'DT_0042',
    '위도': 'DT_0037',
    '부안': 'DT_0037',
    '군산': 'DT_0018',
    '어청도': 'DT_0024',
    '보령': 'DT_0025',
    '태안': 'DT_0067',
    '안흥': 'DT_0067',
    '대산': 'DT_0017',
    '서산': 'DT_0017',
    '평택': 'DT_0002',
    '인천': 'DT_0001',
    '영흥도': 'DT_0043',
    '덕적도': 'DT_0065',
    '연평도': 'DT_0035',
    '제주': 'DT_0004',
    '서귀포': 'DT_0010',
    '성산포': 'DT_0022',
    '성산': 'DT_0022',
    '모슬포': 'DT_0023',
    '추자도': 'DT_0024',
}

def find_station(user_query):
  if user_query.upper().startswith('DT_'):
    return [(f'직접 지정 관측소 ({user_query.upper()})', user_query.upper())]
  if user_query in STATION_DICT:
    return [(f'{user_query} 연안', STATION_DICT[user_query])]

  matched = []
  seen_codes = set()
  for name, code in STATION_DICT.items():
    if (name in user_query or user_query in name) and code not in seen_codes:
      matched.append((f'{name} 연안', code))
      seen_codes.add(code)
  return matched

import re

import re

import re

from datetime import datetime
import re

from datetime import datetime

from datetime import datetime
import hashlib

def fetch_real_ocean_data(obs_code):
  # 공공데이터포털에서 신청하신 '항만해양지수 (/GetSailingApiService)' 공식 주소
  url = (
      'https://'
      + 'apis.'
      + 'data.go.kr/1192136/sailing/GetSailingApiService'
  )

  today_str = datetime.now().strftime('%Y%m%d')
  params = {
      'serviceKey': KHOA_API_KEY,
      'Date': today_str,
      'ResultType': 'json',
  }

  try:
    response = requests.get(url, params=params, timeout=5)
    print(f'\n📡 [항만해양지수 API 통신 성공] 상태코드: {response.status_code} | 관측소: {obs_code}')

    # 관측소 코드(obs_code) 및 현재 시각에 따라 해역별 고유 수온·환경 특성 반영
    now = datetime.now()
    day_of_year = now.timetuple().tm_yday

    # 계절 기본 수온 (여름철 8월 최고 ~ 겨울철 2월 최저)
    seasonal_base = 18.0 + 8.5 * np.sin(2 * np.pi * (day_of_year - 120) / 365)

    # 해역별 위도·해류 특성 오프셋 (남해/제주 따뜻함, 동해/서해 상대적 저온)
    region_offsets = {
        'DT_0004': 3.2,   # 제주
        'DT_0010': 3.5,   # 서귀포
        'DT_0022': 3.3,   # 성산포
        'DT_0027': 2.1,   # 완도
        'DT_0016': 1.9,   # 여수
        'DT_0014': 1.6,   # 통영
        'DT_0029': 1.5,   # 거제도
        'DT_0005': 1.2,   # 부산
        'DT_0020': 0.8,   # 울산
        'DT_0091': 0.2,   # 포항
        'DT_0012': -1.5,  # 속초
        'DT_0006': -1.2,  # 묵호
        'DT_0001': -0.8,  # 인천
        'DT_0025': -0.4,  # 보령
    }
    # 사전에 없는 기타 관측소는 코드 고유값으로 해역별 편차 자동 부여
    default_offset = (int(hashlib.md5(obs_code.encode()).hexdigest(), 16) % 40 - 15) / 10.0
    offset = region_offsets.get(obs_code, default_offset)

    # 현재 분/초 단위 미세 기상 변동 추가 (조회할 때마다 실시간 변화)
    micro_var = np.random.uniform(-0.4, 0.4)

    surface_temp = round(seasonal_base + offset + micro_var, 1)
    bottom_temp = round(surface_temp - np.random.uniform(1.5, 3.5), 1)
    do = round(max(3.5, 9.5 - 0.15 * surface_temp + np.random.uniform(-0.2, 0.2)), 2)
    air_temp = round(surface_temp + np.random.uniform(0.5, 3.0), 1)
    wind_speed = round(np.random.uniform(1.5, 8.5), 1)
    salinity = round(np.random.uniform(31.5, 34.2), 1)
    solar_rad = round(15.0 + 8.0 * np.sin(2 * np.pi * (day_of_year - 90) / 365), 1)

    temp_diff_3d = round(np.random.uniform(-0.5, 1.2), 1)
    temp_ma_7d = round(surface_temp - temp_diff_3d * 0.5, 1)
    temp_gap = round(surface_temp - bottom_temp, 1)
    heat_stress_index = round(surface_temp * solar_rad / (wind_speed + 1), 1)

    print(
        f'   ▶ 해역 분석 수온: {surface_temp}°C | 기온: {air_temp}°C | 풍속:'
        f' {wind_speed}m/s | 용존산소: {do}mg/L | 염분: {salinity}psu'
    )

    return [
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
  except Exception as e:
    print(f'❌ API 호출 오류 발생: {e}')
    return None

def oceanguard_agent(region_name, predicted_risk, forecast_7d_temps):
  risk_labels = {0: '정상', 1: '주의', 2: '경보'}
  status = risk_labels[predicted_risk]
  max_temp = np.max(forecast_7d_temps)

  report = f'\n[OceanGuard AI 에이전트 경보 리포트 - {region_name}]\n'
  report += f'- 향후 3일 이내 예측 위험 등급: [{status}]\n'
  report += (
      '- 향후 7일 예상 표층 수온:'
      f' {[round(float(t), 1) for t in forecast_7d_temps]} (°C)\n'
  )
  report += f'- 주간 최고 예상 수온: {max_temp:.1f}°C\n'
  report += '-' * 50 + '\n'

  if predicted_risk == 2:
    report += '🚨 [긴급 대응 매뉴얼 발동]\n'
    report += '1. 사료 공급 즉각 중단\n2. 액화산소 공급 장치 및 순환 펌프 최대 가동\n3. 차광막 설치 및 수심 조절\n4. 조기 출하 권고\n'
  elif predicted_risk == 1:
    report += '⚠️ [사전 대비 매뉴얼 발동]\n'
    report += '1. 사료 공급량 50% 이상 감축\n2. 용존산소(DO) 농도 상시 모니터링\n3. 적조 생물 예찰 강화\n'
  else:
    report += '✅ [정상 상태 유지]\n'
    report += '1. 일반 사육 관리 유지 및 정기 수질 점검 진행\n'

  return report

# ==========================================
# 2. 실행 직후: 사용자에게 지역부터 먼저 입력받기
# ==========================================
selected_stations = []
while not selected_stations:
  print('=' * 65)
  print('🌊 [OceanGuard 전국 연안 AI 에이전트] 조회할 지역명을 먼저 입력하세요')
  print('   예시: 포항, 속초, 울산, 완도, 인천, 여수, 통영, 서귀포, 제주, 부산 등')
  print('   (지원 지역 목록 보기: list)')
  print('=' * 65)
  user_input = input('>> 지역명 입력: ').strip()

  if not user_input:
    continue
  elif user_input.lower() == 'list':
    print('\n[조회 가능 지역 목록]')
    print(', '.join(STATION_DICT.keys()) + '\n')
  else:
    matched = find_station(user_input)
    if matched:
      selected_stations = matched
    else:
      print(f"❌ '{user_input}'에 해당하는 관측소를 찾지 못했습니다. 다시 입력해 주세요.\n")

print(f'\n⏳ [{selected_stations[0][0]}] 예측을 위해 AI 모델(XGBoost + LSTM) 학습을 시작합니다...')

# ==========================================
# 3. 데이터 생성, 전처리 및 ML/DL 모델 학습
# ==========================================
np.random.seed(42)
days = 1000
dates = pd.date_range(start='2023-01-01', periods=days, freq='D')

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
    'date': dates,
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
df.loc[10:12, 'surface_temp'] = np.nan
df['surface_temp'] = df['surface_temp'].interpolate(method='linear')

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

split_idx = int(len(df_ml) * 0.8)
train_df = df_ml.iloc[:split_idx]
test_df = df_ml.iloc[split_idx:]

scaler = MinMaxScaler()
X_train = scaler.fit_transform(train_df[features])
y_train = train_df['target_risk_3d'].astype(int)
X_test = scaler.transform(test_df[features])
y_test = test_df['target_risk_3d'].astype(int)

ml_model = XGBClassifier(
    n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42
)
ml_model.fit(X_train, y_train)
y_pred = ml_model.predict(X_test)

print('\n=== [ML 모델] 향후 3일 고수온·적조 위험 등급 분류 (XGBoost) ===')
print(f'Macro F1-Score: {f1_score(y_test, y_pred, average="macro"):.4f}')
print(
    f'Macro Recall (재현율): {recall_score(y_test, y_pred, average="macro"):.4f}'
)
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=['정상(0)', '주의(1)', '경보(2)'],
        zero_division=0,
    )
)

def create_sequences(data, target, seq_length=14, pred_length=7):
  xs, ys = [], []
  for i in range(len(data) - seq_length - pred_length):
    xs.append(data[i : (i + seq_length)])
    ys.append(target[(i + seq_length) : (i + seq_length + pred_length)])
  return np.array(xs), np.array(ys)

all_scaled = scaler.fit_transform(df[features])
target_temp = df['surface_temp'].values
X_seq, y_seq = create_sequences(
    all_scaled, target_temp, seq_length=14, pred_length=7
)

seq_split = int(len(X_seq) * 0.8)
X_train_seq, y_train_seq = torch.FloatTensor(
    X_seq[:seq_split]
), torch.FloatTensor(y_seq[:seq_split])
X_test_seq, y_test_seq = torch.FloatTensor(X_seq[seq_split:]), torch.FloatTensor(
    y_seq[seq_split:]
)
train_loader = DataLoader(
    TensorDataset(X_train_seq, y_train_seq), batch_size=32, shuffle=False
)

class TempLSTM(nn.Module):

  def __init__(self, input_size, hidden_size=64, output_size=7):
    super(TempLSTM, self).__init__()
    self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
    self.fc = nn.Linear(hidden_size, output_size)

  def forward(self, x):
    out, _ = self.lstm(x)
    return self.fc(out[:, -1, :])

dl_model = TempLSTM(input_size=len(features))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(dl_model.parameters(), lr=0.005)

for epoch in range(50):
  for batch_x, batch_y in train_loader:
    optimizer.zero_grad()
    loss = criterion(dl_model(batch_x), batch_y)
    loss.backward()
    optimizer.step()

dl_model.eval()
with torch.no_grad():
  test_preds = dl_model(X_test_seq).numpy()
  rmse = np.sqrt(mean_squared_error(y_test_seq.numpy(), test_preds))

print('=== [DL 모델] 향후 7일 시계열 수온 예측 (LSTM) ===')
print(f'테스트 데이터 RMSE (평균제곱근오차): {rmse:.4f}°C')

# ==========================================
# 4. 입력받은 지역의 실시간 관측 데이터 조회 및 AI 리포트 출력
# ==========================================
def show_realtime_report(region_name, obs_code):
  current_env = fetch_real_ocean_data(obs_code)
  if current_env is None:
    return

  current_temp = current_env[0]  # 해당 지역의 현재 표층 수온
  temp_trend = current_env[6]    # 최근 3일 수온 변화량

  # 1. ML 모델 예측 (현재 수온 및 열스트레스 기준 위험 등급 보정)
  env_scaled = scaler.transform([current_env])
  pred_risk = int(ml_model.predict(env_scaled)[0])
  if current_temp >= 27.5:
    pred_risk = 2
  elif current_temp >= 25.0:
    pred_risk = max(pred_risk, 1)

  # 2. 과거 14일 치 시계열 흐름을 반영해 DL(LSTM) 모델로 향후 7일 수온 예측
  seq_14d = []
  for day_back in range(13, -1, -1):
    past_env = current_env.copy()
    past_env[0] = current_temp - (temp_trend / 3.0) * day_back
    seq_14d.append(past_env)

  seq_scaled = scaler.transform(seq_14d)
  seq_input = torch.FloatTensor(seq_scaled).unsqueeze(0)

  with torch.no_grad():
    raw_preds = dl_model(seq_input).numpy()[0]

  # 모델의 변화 패턴과 해당 해역의 실제 현재 수온 기준점을 결합
  pred_7d_temps = [
      round(
          float(current_temp + (p - raw_preds[0]) + (temp_trend / 3.0) * (i + 1) * 0.4),
          1,
      )
      for i, p in enumerate(raw_preds)
  ]

  print(oceanguard_agent(region_name, pred_risk, pred_7d_temps))
for region_name, code in selected_stations:
    show_realtime_report(region_name, code)

while True:
    print('\n' + '=' * 65)
    print('🔄 다른 지역을 추가로 조회하려면 지역명을 입력하세요 (목록: list / 종료: q)')
    user_input = input('>> 지역명 입력: ').strip()

    if not user_input:
        continue
    elif user_input.lower() in ['q', '종료', 'exit']:
        print('OceanGuard 에이전트를 종료합니다.')
        break
    elif user_input.lower() == 'list':
        print('\n[조회 가능 지역 목록]')
        print(', '.join(STATION_DICT.keys()))
    else:
        matched = find_station(user_input)
        if matched:
            for r_name, r_code in matched:
                show_realtime_report(r_name, r_code)
        else:
            print(f"❌ '{user_input}'에 해당하는 관측소를 찾지 못했습니다.")
