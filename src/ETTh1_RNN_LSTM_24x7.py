# ============================================================
# ETTh1 전용 Custom LSTM
# 입력: 과거 168시간의 HULL, MULL, OT
# 출력: 미래 24시간의 OT (24개 값을 한 번에 출력)
# tf.keras.layers.LSTM 및 Baseline은 사용하지 않습니다.
# ============================================================
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

# ------------------------------------------------------------
# 모델 선택
# True  : 직접 구현한 LSTM
# False : 기본 RNN
# ------------------------------------------------------------
useLSTM = False



# ============================================================
# 1. 설정
# ============================================================
DATA_PATH = Path(__file__).resolve().parent / "ETTh1.csv"

FEATURE_COLUMNS = ["HULL", "MULL", "OT"]
'''
FEATURE_COLUMNS = [
    "HUFL",
    "HULL",
    "MUFL",
    "MULL",
    "LUFL",
    "LULL",
    "OT",
]
'''
TARGET_COLUMN = "OT"
MODEL_TAG = "custom_lstm" if useLSTM else "simple_rnn"
MODEL_LABEL = "Custom LSTM" if useLSTM else "Simple RNN"
# FEATURE_COLUMNS를 먼저 정의한 후 출력 경로를 구성합니다.
OUTPUT_DIR = DATA_PATH.parent / f"etth1_{MODEL_TAG}_{len(FEATURE_COLUMNS)}features_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 168
HORIZON = 24
DATA_INTERVAL = pd.Timedelta(hours=1)
NUM_FORECASTS = 7
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
UNITS = 64
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.0003
SEED = 42

if not (0 < TRAIN_RATIO < 1 and 0 < VAL_RATIO < 1 and TRAIN_RATIO + VAL_RATIO < 1):
    raise ValueError("학습/검증 비율과 합계를 확인하세요.")
if TARGET_COLUMN not in FEATURE_COLUMNS:
    raise ValueError("이 스크립트는 과거 OT를 포함하는 입력 변수를 사용합니다.")

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(SEED)
try:
    tf.config.experimental.enable_op_determinism()
except (AttributeError, RuntimeError):
    pass

print("\nGPU 목록:", tf.config.list_physical_devices("GPU"))
print("CPU 목록:", tf.config.list_physical_devices("CPU"))
print(f"\n모델: {MODEL_LABEL}\n데이터: {DATA_PATH}\n출력: {OUTPUT_DIR}")

# ============================================================
# 2. ETTh1 읽기 및 검사
# ============================================================
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
missing_columns = {"date", TARGET_COLUMN, *FEATURE_COLUMNS} - set(df.columns)
if missing_columns:
    raise ValueError(f"필수 열이 없습니다: {missing_columns}")
df = df[["date"] + FEATURE_COLUMNS].copy()
df["date"] = pd.to_datetime(df["date"], errors="raise")
for column in FEATURE_COLUMNS:
    df[column] = pd.to_numeric(df[column], errors="raise")
df = df.sort_values("date").reset_index(drop=True)
if df["date"].isna().any() or df["date"].duplicated().any():
    raise ValueError("날짜/시간에 결측 또는 중복이 있습니다.")
if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)).all():
    raise ValueError("입력 변수에 결측값 또는 무한대가 있습니다.")
time_diffs = df["date"].diff().iloc[1:]
if not time_diffs.eq(DATA_INTERVAL).all():
    raise ValueError("ETTh1 데이터가 연속된 1시간 간격이 아닙니다.")

dates = df["date"].to_numpy()
feature_values = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
target_values = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
n = len(df)
train_end = int(n * TRAIN_RATIO)
val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
if train_end < LOOKBACK + HORIZON:
    raise ValueError("학습 구간이 입력 및 예측 길이에 비해 짧습니다.")
if val_end - train_end < HORIZON:
    raise ValueError("검증 구간이 예측 길이보다 짧습니다.")
# 24시간 x 7개 구간 그래프가 정확히 168시간이 되도록 검사합니다.
if n - val_end < NUM_FORECASTS * HORIZON:
    raise ValueError("168시간 그래프를 생성하려면 테스트 구간에 최소 168개 관측값이 필요합니다.")

print(f"\n전체 관측값 수: {n:,}")
print(f"입력 변수: {FEATURE_COLUMNS}, 예측 대상: {TARGET_COLUMN}")
print(f"학습: {df['date'].iloc[0]} ~ {df['date'].iloc[train_end - 1]}")
print(f"검증: {df['date'].iloc[train_end]} ~ {df['date'].iloc[val_end - 1]}")
print(f"테스트: {df['date'].iloc[val_end]} ~ {df['date'].iloc[-1]}")

# ============================================================
# 3. 학습 구간만으로 정규화
# ============================================================
feature_mean = feature_values[:train_end].mean(axis=0)
feature_std = feature_values[:train_end].std(axis=0, ddof=0)
feature_std = np.where(feature_std == 0, 1.0, feature_std)
scaled_features = ((feature_values - feature_mean) / feature_std).astype(np.float32)
target_mean = float(target_values[:train_end].mean())
target_std = float(target_values[:train_end].std(ddof=0))
if target_std <= 0:
    raise ValueError("학습 구간 OT의 표준편차가 0입니다.")
scaled_target = ((target_values - target_mean) / target_std).astype(np.float32)


def inverse_target_scale(array):
    return np.asarray(array, dtype=np.float64) * target_std + target_mean


np.savez(
    OUTPUT_DIR / "normalization.npz",
    feature_columns=np.array(FEATURE_COLUMNS), feature_mean=feature_mean,
    feature_std=feature_std, target_column=TARGET_COLUMN,
    target_mean=target_mean, target_std=target_std,
    lookback=LOOKBACK, horizon=HORIZON,
)
config = {
    "dataset": "ETTh1", "model": MODEL_LABEL,
    "features": ",".join(FEATURE_COLUMNS), "target": TARGET_COLUMN,
    "lookback": LOOKBACK, "horizon": HORIZON,
    "train_ratio": TRAIN_RATIO, "val_ratio": VAL_RATIO,
    "units": UNITS, "batch_size": BATCH_SIZE, "max_epochs": EPOCHS,
    "learning_rate": LEARNING_RATE, "seed": SEED,
    "num_forecasts": NUM_FORECASTS,
}
pd.DataFrame(list(config.items()), columns=["parameter", "value"]).to_csv(
    OUTPUT_DIR / "experiment_config.csv", index=False, encoding="utf-8-sig"
)

# ============================================================
# 4. 슬라이딩 윈도
# ============================================================
def make_windows(features, target, target_start, target_end, lookback, horizon):
    if len(features) != len(target):
        raise ValueError("입력 변수와 정답의 길이가 다릅니다.")
    first_start = max(target_start, lookback)
    last_start = target_end - horizon
    if first_start > last_start:
        raise ValueError("윈도를 생성하기에 데이터가 부족합니다.")
    starts = np.arange(first_start, last_start + 1, dtype=np.int64)
    X = np.stack([features[t - lookback:t, :] for t in starts]).astype(np.float32)
    y = np.stack([target[t:t + horizon] for t in starts]).astype(np.float32)
    return X, y, starts


X_train, y_train, train_starts = make_windows(
    scaled_features, scaled_target, 0, train_end, LOOKBACK, HORIZON
)
X_val, y_val, val_starts = make_windows(
    scaled_features, scaled_target, train_end, val_end, LOOKBACK, HORIZON
)
X_test, y_test, test_starts = make_windows(
    scaled_features, scaled_target, val_end, n, LOOKBACK, HORIZON
)
assert np.all(train_starts + HORIZON <= train_end)
assert np.all(val_starts >= train_end)
assert np.all(val_starts + HORIZON <= val_end)
assert np.all(test_starts >= val_end)
assert np.all(test_starts + HORIZON <= n)
assert X_train.shape[1:] == (LOOKBACK, len(FEATURE_COLUMNS))
assert y_train.shape[1] == HORIZON
print("\n[윈도 배열 크기]")
for label, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
    print(f"{label}: X={X.shape}, y={y.shape}")

# ============================================================
# 5. 직접 구현한 LSTM 셀
# ============================================================
@tf.keras.utils.register_keras_serializable(package="Custom")
class CustomLSTMCell(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.state_size = [self.units, self.units]
        self.output_size = self.units

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel", shape=(input_dim, 4 * self.units),
            initializer="glorot_uniform", trainable=True,
        )
        self.recurrent_kernel = self.add_weight(
            name="recurrent_kernel", shape=(self.units, 4 * self.units),
            initializer="orthogonal", trainable=True,
        )
        initial_bias = np.concatenate([
            np.zeros(self.units), np.ones(self.units),
            np.zeros(self.units), np.zeros(self.units),
        ]).astype(np.float32)
        self.bias = self.add_weight(
            name="bias", shape=(4 * self.units,),
            initializer=tf.keras.initializers.Constant(initial_bias), trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs, states, training=None):
        h_prev, c_prev = states
        z = (tf.matmul(inputs, self.kernel)
             + tf.matmul(h_prev, self.recurrent_kernel) + self.bias)
        z_i, z_f, z_g, z_o = tf.split(z, num_or_size_splits=4, axis=-1)
        i = tf.sigmoid(z_i)
        f = tf.sigmoid(z_f)
        g = tf.tanh(z_g)
        o = tf.sigmoid(z_o)
        
        
        # all         
        c = f * c_prev + i * g    
        h = o * tf.tanh(c)   
        '''

        # w/o f     
        c = c_prev + i * g    
        h = o * tf.tanh(c)    

        
        # w/o i
        c = f * c_prev + g    
        h = o * tf.tanh(c)
        

        # w/o o 
        c = f * c_prev + i * g    
        h = tf.tanh(c)
                
        # w/o g
        c = f * c_prev + i   
        h = o * tf.tanh(c) 
        '''




        return h, [h, c]

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config

# ============================================================
# 6. 모델 구성 및 학습
# ============================================================
'''
inputs = tf.keras.Input(shape=(LOOKBACK, len(FEATURE_COLUMNS)), name="past_features")
x = tf.keras.layers.RNN(
    CustomLSTMCell(UNITS), return_sequences=False, name="custom_lstm_last"
)(inputs)
'''

inputs = tf.keras.Input(
    shape=(LOOKBACK, len(FEATURE_COLUMNS)),
    name="past_features",
)

if useLSTM:
    # 직접 구현한 LSTM 셀을 사용합니다.
    # 1st Lstm
    '''
    x = tf.keras.layers.RNN(
        CustomLSTMCell(UNITS),
        return_sequences=True,
        name="custom_lstm_1",
    )(inputs)
    '''

    #2nd Lstm or 
    x = tf.keras.layers.RNN(
        CustomLSTMCell(UNITS),
        return_sequences=False,
        name="custom_lstm_last",
    )(inputs)

else:
    # 기본 RNN을 사용합니다.
    # CustomLSTMCell을 생성하거나 사용하지 않습니다.
    x = tf.keras.layers.SimpleRNN(
        units=UNITS,
        activation="tanh",
        return_sequences=False,
        name="simple_rnn",
    )(inputs)



x = tf.keras.layers.Dense(32, activation="relu", name="hidden_dense")(x)
outputs = tf.keras.layers.Dense(HORIZON, activation="linear", name="future_ot")(x)
model = tf.keras.Model(inputs=inputs, outputs=outputs, name="etth1_custom_lstm")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0),
    loss="mse", metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
)
model.summary()
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
    ),
]
history = model.fit(
    X_train, y_train, validation_data=(X_val, y_val),
    epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=False,
    callbacks=callbacks, verbose=2,
)
pd.DataFrame(history.history).to_csv(
    OUTPUT_DIR / "training_history.csv", index=False, encoding="utf-8-sig"
)
model.save(OUTPUT_DIR / "custom_lstm.keras")

# ============================================================
# 7. 전체 테스트 윈도의 MAE / MSE (원래 OT 단위)
# ============================================================
pred_scaled = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
y_true = inverse_target_scale(y_test)
y_pred = inverse_target_scale(pred_scaled)
errors = y_pred - y_true
mae = float(np.mean(np.abs(errors)))
mse = float(np.mean(errors ** 2))
metrics_df = pd.DataFrame([{
    "model": f"{MODEL_LABEL} - {len(FEATURE_COLUMNS)} features",
    "MAE": mae, "MSE": mse,
}])
print("\n[테스트 평가: 원래 OT 단위]")
print(metrics_df.to_string(index=False))
metrics_df.to_csv(OUTPUT_DIR / "test_metrics.csv", index=False, encoding="utf-8-sig")

horizon_metrics_df = pd.DataFrame({
    "horizon_hour": np.arange(1, HORIZON + 1),
    "Model_MAE": np.mean(np.abs(errors), axis=0),
    "Model_MSE": np.mean(errors ** 2, axis=0),
})
horizon_metrics_df.to_csv(
    OUTPUT_DIR / "horizon_metrics.csv", index=False, encoding="utf-8-sig"
)
target_indices = test_starts[:, None] + np.arange(HORIZON)[None, :]
prediction_df = pd.DataFrame({
    "forecast_origin": np.repeat(dates[test_starts - 1], HORIZON),
    "target_time": dates[target_indices].reshape(-1),
    "horizon_hour": np.tile(np.arange(1, HORIZON + 1), len(test_starts)),
    "actual_OT": y_true.reshape(-1),
    "predicted_OT": y_pred.reshape(-1),
})
prediction_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig"
)

# ============================================================
# 8. 시각화
# ============================================================
fig, ax = plt.subplots(figsize=(10, 4))
epochs_axis = np.arange(1, len(history.history["loss"]) + 1)
ax.plot(epochs_axis, history.history["loss"], label="Train MSE")
ax.plot(epochs_axis, history.history["val_loss"], label="Validation MSE")
ax.set(title=f"Training and Validation Loss: {MODEL_LABEL}",
       xlabel="Epoch", ylabel="MSE (standardized OT scale)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "training_loss.png", dpi=160)

# 테스트 시작점을 기준으로 0, 24, 48, 72, 96, 120, 144번째 윈도를 선택합니다.
# 각 윈도의 24시간 예측을 이어 붙여 정확히 168개 시점을 만듭니다.
# 각 구간에서는 해당 예측 시점까지 관측된 실제 과거 입력을 사용합니다.
selected_indices = np.arange(NUM_FORECASTS, dtype=np.int64) * HORIZON
if selected_indices[-1] >= len(test_starts):
    raise ValueError("24시간 예측 7개 구간을 선택할 수 없습니다.")
selected_starts = test_starts[selected_indices]
plot_target_indices = (selected_starts[:, None] + np.arange(HORIZON)[None, :]).reshape(-1)
plot_times = pd.to_datetime(dates[plot_target_indices])
plot_actual = y_true[selected_indices].reshape(-1)
plot_pred = y_pred[selected_indices].reshape(-1)
assert len(plot_times) == 168
assert np.all(np.diff(plot_target_indices) == 1)

plot_df = pd.DataFrame({
    "date": plot_times,
    "forecast_segment": np.repeat(np.arange(1, NUM_FORECASTS + 1), HORIZON),
    "horizon_hour": np.tile(np.arange(1, HORIZON + 1), NUM_FORECASTS),
    "actual_OT": plot_actual, "predicted_OT": plot_pred,
})
plot_df.to_csv(OUTPUT_DIR / "forecast_7x24h_168h.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(plot_times, plot_actual, color="black", linestyle=":", marker=".",
        markersize=3, linewidth=1.2, label="Actual Ground Truth (OT)")
ax.plot(plot_times, plot_pred, color="red", linewidth=1.5, label=f"{MODEL_LABEL} Forecast")
# 회색 세로선은 각 24시간 예측 구간의 경계입니다.
for boundary in plot_times[HORIZON::HORIZON]:
    ax.axvline(boundary, color="gray", linestyle="--", linewidth=0.8, alpha=0.4)
ax.set(title=f"{MODEL_LABEL}:7x24-hour Forecast (168 hours shown)",
       xlabel="Time", ylabel="OT")
ax.legend()
ax.grid(alpha=0.3)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "forecast_7x24h.png", dpi=160)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(horizon_metrics_df["horizon_hour"], horizon_metrics_df["Model_MAE"],
        marker="o", label=MODEL_LABEL)
ax.set(title=f"MAE by Forecast Horizon: {MODEL_LABEL}",
       xlabel="Forecast Horizon (hours)", ylabel="MAE (original OT scale)")
ax.set_xticks(np.arange(1, HORIZON + 1))
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "horizon_mae.png", dpi=160)

# ============================================================
# 9. 데이터 마지막 시점 이후 미래 24시간 예측
# ============================================================
latest_input = scaled_features[-LOOKBACK:, :].reshape(1, LOOKBACK, len(FEATURE_COLUMNS))
future_pred_scaled = model.predict(latest_input, verbose=0)
future_pred = inverse_target_scale(future_pred_scaled)[0]
future_dates = pd.date_range(
    start=df["date"].iloc[-1] + DATA_INTERVAL, periods=HORIZON, freq=DATA_INTERVAL
)
future_df = pd.DataFrame({"date": future_dates, "predicted_OT": future_pred})
future_df.to_csv(
    OUTPUT_DIR / f"future_{HORIZON}h_predictions.csv", index=False, encoding="utf-8-sig"
)
print(f"\n[미래 OT {HORIZON}시간 예측]")
print(future_df.to_string(index=False))
print(f"\n[실행 완료]\n모델: {MODEL_LABEL}\n테스트 MAE: {mae:.6f}\n테스트 MSE: {mse:.6f}")
print(f"168시간 그래프: {OUTPUT_DIR / 'forecast_7x24h.png'}")
print(f"결과 저장 위치: {OUTPUT_DIR}")
plt.show()
