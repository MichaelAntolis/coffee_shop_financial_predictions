import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from tensorflow.keras.models import load_model
import joblib
from datetime import timedelta
from io import BytesIO
import base64

from preprocessing import DataPreprocessor, MODEL_PATHS


class RevenuePredictor:

    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.lstm_model = None
        self.svr_model = None
        self.lstm_window_size = 60
        self.svr_window_size = 30

    def load_models(self):
        try:
            if os.path.exists(MODEL_PATHS['lstm_model']):
                self.lstm_model = load_model(MODEL_PATHS['lstm_model'])
                print("Model LSTM berhasil diload")
            else:
                raise FileNotFoundError(f"Model LSTM tidak ditemukan: {MODEL_PATHS['lstm_model']}")

            if os.path.exists(MODEL_PATHS['svr_model']):
                self.svr_model = joblib.load(MODEL_PATHS['svr_model'])
                print("Model SVR berhasil diload")
            else:
                raise FileNotFoundError(f"Model SVR tidak ditemukan: {MODEL_PATHS['svr_model']}")

            return True

        except Exception as e:
            print(f"Error loading models: {e}")
            raise e

    def preprocess_data(self):
        try:
            self.preprocessor.preprocess_full_pipeline()
            return True
        except Exception as e:
            print(f"Error preprocessing data: {e}")
            raise e

    def predict_lstm(self, future_days=1):
        try:
            if self.lstm_model is None:
                raise ValueError("Model LSTM belum diload")

            current_lstm_window = self.preprocessor.get_lstm_window(self.lstm_window_size)
            last_date = self.preprocessor.get_last_date()

            lstm_future_preds_with_features = []

            for i in range(future_days):
                pred_scaled_lstm = self.lstm_model.predict(
                    current_lstm_window.reshape(1, self.lstm_window_size, len(self.preprocessor.lstm_features)),
                    verbose=0
                )
                predicted_smooth_revenue_scaled = pred_scaled_lstm[0, 0]

                next_date = last_date + timedelta(days=i+1)
                is_weekend_next = 1 if next_date.weekday() >= 5 else 0
                is_holiday_next = 0

                lstm_future_preds_with_features.append(
                    [predicted_smooth_revenue_scaled, is_weekend_next, is_holiday_next]
                )

                current_lstm_window = np.roll(current_lstm_window, -1, axis=0)
                current_lstm_window[-1, 0] = predicted_smooth_revenue_scaled
                current_lstm_window[-1, 1] = is_weekend_next
                current_lstm_window[-1, 2] = is_holiday_next

            lstm_future_actual = self.preprocessor.lstm_scaler.inverse_transform(
                np.array(lstm_future_preds_with_features)
            )[:, 0]

            return lstm_future_actual

        except Exception as e:
            print(f"Error in LSTM prediction: {e}")
            raise e

    def predict_svr(self, future_days=1):
        try:
            if self.svr_model is None:
                raise ValueError("Model SVR belum diload")

            current_svr_window = self.preprocessor.get_svr_window(self.svr_window_size)
            last_date = self.preprocessor.get_last_date()

            svr_future_preds_with_features = []

            for i in range(future_days):
                current_svr_input_flat = current_svr_window.flatten().reshape(1, -1)
                pred_scaled_svr = self.svr_model.predict(current_svr_input_flat)
                predicted_smooth_revenue_scaled = pred_scaled_svr[0]

                next_date = last_date + timedelta(days=i+1)
                is_weekend_next = 1 if next_date.weekday() >= 5 else 0
                is_holiday_next = 0

                svr_future_preds_with_features.append(
                    [predicted_smooth_revenue_scaled, is_weekend_next, is_holiday_next]
                )

                current_svr_window = np.roll(current_svr_window, -1, axis=0)
                current_svr_window[-1, 0] = predicted_smooth_revenue_scaled
                current_svr_window[-1, 1] = is_weekend_next
                current_svr_window[-1, 2] = is_holiday_next

            svr_future_actual = self.preprocessor.svr_scaler.inverse_transform(
                np.array(svr_future_preds_with_features)
            )[:, 0]

            return svr_future_actual

        except Exception as e:
            print(f"Error in SVR prediction: {e}")
            raise e

    def predict_single_model(self, model_type='LSTM', future_days=1):
        try:
            self.preprocess_data()

            self.load_models()

            if model_type == 'LSTM':
                predictions = self.predict_lstm(future_days)
            elif model_type == 'SVR':
                predictions = self.predict_svr(future_days)
            else:
                raise ValueError(f"Model type tidak valid: {model_type}")

            if future_days == 1:
                return predictions[0]
            return predictions

        except Exception as e:
            print(f"Error in prediction: {e}")
            raise e

    def predict_both_models(self, future_days=1):
        try:
            self.preprocess_data()

            self.load_models()

            lstm_predictions = self.predict_lstm(future_days)
            svr_predictions = self.predict_svr(future_days)

            avg_predictions = (lstm_predictions + svr_predictions) / 2

            return {
                'lstm': lstm_predictions,
                'svr': svr_predictions,
                'average': avg_predictions
            }

        except Exception as e:
            print(f"Error in prediction: {e}")
            raise e

    def create_prediction_plot(self, lstm_pred=None, svr_pred=None, steps=1):
        try:
            plt.figure(figsize=(14, 7))

            num_past_points = 30
            actual_data = self.preprocessor.pendapatan_harian['Pendapatan'].values
            start_idx = max(0, len(actual_data) - num_past_points)

            plt.plot(range(num_past_points),
                     actual_data[-num_past_points:],
                     label='Data Aktual (30 hari terakhir)',
                     color='black',
                     marker='o',
                     linestyle='-',
                     linewidth=2)

            if lstm_pred is not None:
                lstm_x_positions = range(num_past_points, num_past_points + steps)
                plt.plot(lstm_x_positions,
                         lstm_pred,
                         label='Prediksi LSTM',
                         color='red',
                         marker='s',
                         linestyle='--',
                         linewidth=2)

            if svr_pred is not None:
                svr_x_positions = range(num_past_points, num_past_points + steps)
                plt.plot(svr_x_positions,
                         svr_pred,
                         label='Prediksi SVR',
                         color='blue',
                         marker='x',
                         linestyle='--',
                         linewidth=2)

            plt.title("Perbandingan Prediksi LSTM dan SVR", fontsize=14, fontweight='bold')
            plt.xlabel("Hari (relatif terhadap data terakhir)", fontsize=12)
            plt.ylabel("Pendapatan (Rp)", fontsize=12)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)

            plt.axvline(x=num_past_points-1, color='gray', linestyle=':', label='Mulai Prediksi')

            if lstm_pred is not None and len(lstm_pred) > 0:
                plt.annotate(f'LSTM: Rp {lstm_pred[0]:,.0f}',
                             (num_past_points, lstm_pred[0]),
                             xytext=(10, 10),
                             textcoords='offset points',
                             fontsize=10,
                             color='red')

            if svr_pred is not None and len(svr_pred) > 0:
                plt.annotate(f'SVR: Rp {svr_pred[0]:,.0f}',
                             (num_past_points, svr_pred[0]),
                             xytext=(10, -20),
                             textcoords='offset points',
                             fontsize=10,
                             color='blue')

            plt.tight_layout()

            img_buffer = BytesIO()
            plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
            plt.close()

            return img_base64

        except Exception as e:
            print(f"Error creating plot: {e}")
            return None

    def get_data_info(self):
        try:
            return {
                'total_data_points': self.preprocessor.get_total_data_points(),
                'last_date': self.preprocessor.get_last_date().strftime('%Y-%m-%d'),
                'last_revenue': float(self.preprocessor.get_last_revenue()),
                'formatted_last_revenue': f"Rp {self.preprocessor.get_last_revenue():,.0f}"
            }
        except Exception as e:
            print(f"Error getting data info: {e}")
            return {}


if __name__ == "__main__":
    predictor = RevenuePredictor()

    print("Testing LSTM prediction (1 day)...")
    lstm_pred = predictor.predict_single_model('LSTM', 1)
    print(f"LSTM Prediction: Rp {lstm_pred:,.0f}")

    print("\nTesting SVR prediction (1 day)...")
    svr_pred = predictor.predict_single_model('SVR', 1)
    print(f"SVR Prediction: Rp {svr_pred:,.0f}")

    print("\nTesting both models (3 days)...")
    results = predictor.predict_both_models(3)
    print(f"LSTM: {[f'Rp {p:,.0f}' for p in results['lstm']]}")
    print(f"SVR: {[f'Rp {p:,.0f}' for p in results['svr']]}")
    print(f"Average: {[f'Rp {p:,.0f}' for p in results['average']]}")
