import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)

DATASET_PATH = os.path.join(PARENT_DIR, 'static/data_penjualan.xlsx')
MODEL_PATHS = {
    'lstm_model': os.path.join(PARENT_DIR, 'model/harian/lstm_model.keras'),
    'svr_model': os.path.join(PARENT_DIR, 'model/harian/svr_model.pkl'),
    'lstm_scaler': os.path.join(PARENT_DIR, 'model/harian/lstm_scaler.pkl'),
    'svr_scaler': os.path.join(PARENT_DIR, 'model/harian/svr_scaler.pkl')
}


class DataPreprocessor:

    def __init__(self):
        self.df = None
        self.pendapatan_harian = None
        self.df_full = None
        self.lstm_scaler = None
        self.svr_scaler = None
        self.lstm_data_scaled = None
        self.svr_data_scaled = None
        self.lstm_features = ['Pendapatan_Smooth', 'Is_Weekend', 'Is_Holiday']
        self.svr_features = ['Pendapatan_Smooth', 'Is_Weekend', 'Is_Holiday']

    def load_data(self):
        try:
            if not os.path.exists(DATASET_PATH):
                raise FileNotFoundError(f"File data tidak ditemukan: {DATASET_PATH}")

            self.df = pd.read_excel(DATASET_PATH)
            
            # Membersihkan nama kolom (strip, remove invisible chars, capitalize)
            self.df.columns = self.df.columns.str.strip()
            self.df.columns = self.df.columns.str.replace('\u200b', '')
            self.df.columns = self.df.columns.str.title()
            self.df.columns = self.df.columns.str.replace(' ', '')

            self.df['Tanggal'] = pd.to_datetime(self.df['Tanggal'])

            print(f"Data berhasil diload: {len(self.df)} transaksi")
            return True

        except Exception as e:
            print(f"Error loading data: {e}")
            raise e

    def create_daily_revenue(self):
        try:
            self.pendapatan_harian = (
                self.df.groupby('Tanggal')['Harga']
                .sum()
                .reset_index()
            )
            self.pendapatan_harian.columns = ['Tanggal', 'Pendapatan']

            self.pendapatan_harian = self.pendapatan_harian.sort_values('Tanggal')
            self.pendapatan_harian = self.pendapatan_harian.reset_index(drop=True)

            print(f"Pendapatan harian: {len(self.pendapatan_harian)} hari")
            return True

        except Exception as e:
            print(f"Error creating daily revenue: {e}")
            raise e

    def complete_dates(self):
        try:
            all_dates = pd.date_range(
                start=self.pendapatan_harian['Tanggal'].min(),
                end=self.pendapatan_harian['Tanggal'].max(),
                freq='D'
            )

            self.pendapatan_harian = (
                self.pendapatan_harian
                .set_index('Tanggal')
                .reindex(all_dates)
                .fillna(0)
                .rename_axis('Tanggal')
                .reset_index()
            )

            print(f"Setelah lengkapi tanggal: {len(self.pendapatan_harian)} hari")
            return True

        except Exception as e:
            print(f"Error completing dates: {e}")
            raise e

    def create_features(self):
        try:
            df_full = pd.DataFrame({'Tanggal': self.pendapatan_harian['Tanggal']})
            df_full = df_full.merge(
                self.pendapatan_harian[['Tanggal', 'Pendapatan']],
                on='Tanggal',
                how='left'
            )

            df_full['Is_Holiday'] = df_full['Pendapatan'].isna().astype(int)
            df_full['Pendapatan'] = df_full['Pendapatan'].fillna(0)
            df_full['Weekday'] = df_full['Tanggal'].dt.weekday
            df_full['Is_Weekend'] = (df_full['Weekday'] >= 5).astype(int)
            df_full['Pendapatan_Smooth'] = df_full['Pendapatan'].rolling(window=3, min_periods=1).mean()

            self.df_full = df_full

            print(f"Fitur yang dibuat: {list(df_full.columns)}")
            return True

        except Exception as e:
            print(f"Error creating features: {e}")
            raise e

    def load_scalers(self):
        try:
            self.lstm_scaler = joblib.load(MODEL_PATHS['lstm_scaler'])
            self.svr_scaler = joblib.load(MODEL_PATHS['svr_scaler'])
            print("Scaler berhasil diload")
            return True

        except Exception as e:
            print(f"Error loading scalers: {e}")
            raise e

    def scale_data(self):
        try:
            self.lstm_data_scaled = self.lstm_scaler.transform(
                self.df_full[self.lstm_features]
            )

            self.svr_data_scaled = self.svr_scaler.transform(
                self.df_full[self.svr_features]
            )

            print(f"LSTM data scaled shape: {self.lstm_data_scaled.shape}")
            print(f"SVR data scaled shape: {self.svr_data_scaled.shape}")
            return True

        except Exception as e:
            print(f"Error scaling data: {e}")
            raise e

    def get_lstm_window(self, window_size=60):
        if len(self.lstm_data_scaled) < window_size:
            raise ValueError(f"Data tidak cukup untuk window size {window_size}")

        return self.lstm_data_scaled[-window_size:].copy()

    def get_svr_window(self, window_size=30):
        if len(self.svr_data_scaled) < window_size:
            raise ValueError(f"Data tidak cukup untuk window size {window_size}")

        return self.svr_data_scaled[-window_size:].copy()

    def get_last_date(self):
        return self.pendapatan_harian['Tanggal'].max()

    def get_last_revenue(self):
        return self.pendapatan_harian['Pendapatan'].iloc[-1]

    def get_total_data_points(self):
        return len(self.pendapatan_harian)

    def preprocess_full_pipeline(self):
        print("Memulai preprocessing pipeline...")

        self.load_data()
        self.create_daily_revenue()
        self.complete_dates()
        self.create_features()
        self.load_scalers()
        self.scale_data()

        print("Preprocessing selesai!")
        return True

    def get_eda_data(self):
        try:
            trx_harian = self.df.groupby('Tanggal').size()

            pendapatan_values = self.pendapatan_harian['Pendapatan'].values

            pendapatan_bulanan = self.pendapatan_harian.copy()
            pendapatan_bulanan['Bulan'] = pendapatan_bulanan['Tanggal'].dt.to_period('M')
            rata_rata_bulanan = pendapatan_bulanan.groupby('Bulan')['Pendapatan'].mean()

            return {
                'trx_harian': trx_harian,
                'pendapatan_harian': self.pendapatan_harian,
                'pendapatan_values': pendapatan_values,
                'rata_rata_bulanan': rata_rata_bulanan
            }

        except Exception as e:
            print(f"Error getting EDA data: {e}")
            raise e


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.preprocess_full_pipeline()

    print("\n" + "="*60)
    print("PREPROCESSING TEST")
    print("="*60)
    print(f"Total Data Points: {preprocessor.get_total_data_points()}")
    print(f"Tanggal Terakhir: {preprocessor.get_last_date()}")
    print(f"Pendapatan Terakhir: Rp {preprocessor.get_last_revenue():,.0f}")
