import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from flask import Flask, render_template, request, jsonify
import base64
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

from predict import RevenuePredictor
from preprocessing import DataPreprocessor, MODEL_PATHS

PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__,
            template_folder=os.path.join(PARENT_DIR, 'templates'),
            static_folder=os.path.join(PARENT_DIR, 'static'))

app.config['UPLOAD_FOLDER'] = os.path.join(PARENT_DIR, 'static')
DATASET_PATH = os.path.join(PARENT_DIR, 'static/data_penjualan.xlsx')

predictor = RevenuePredictor()
preprocessor = DataPreprocessor()

try:
    if os.path.exists(DATASET_PATH):
        preprocessor.preprocess_full_pipeline()
        predictor.load_models()
        print("Application initialized successfully!")
    else:
        print("Warning: Dataset file not found. Some features may not work.")
except Exception as e:
    print(f"Warning: Error during initialization: {e}")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/penjualan')
def penjualan():
    return render_template('penjualan.html')


@app.route('/check_file')
def check_file():
    try:
        file_exists = os.path.exists(DATASET_PATH)
        return jsonify({
            'success': True,
            'exists': file_exists,
            'filename': 'data_penjualan.xlsx' if file_exists else None
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })


@app.route('/upload_file', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'Tidak ada file yang dipilih'
            })

        file = request.files['file']
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'Tidak ada file yang dipilih'
            })

        if file and file.filename.endswith('.xlsx'):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], 'data_penjualan.xlsx')
            file.save(file_path)

            try:
                df = pd.read_excel(file_path)
                required_columns = ['Id', 'Tanggal', 'Harga']

                df.columns = df.columns.str.strip()
                df.columns = df.columns.str.replace('\u200b', '')
                df.columns = df.columns.str.title()
                df.columns = df.columns.str.replace(' ', '')

                missing_columns = [col for col in required_columns if col not in df.columns]
                if missing_columns:
                    os.remove(file_path)
                    return jsonify({
                        'success': False,
                        'error': f'Kolom yang diperlukan tidak ditemukan: {", ".join(missing_columns)}'
                    })

                preprocessor.preprocess_full_pipeline()

                return jsonify({
                    'success': True,
                    'message': 'File berhasil diupload dan divalidasi'
                })

            except Exception as e:
                os.remove(file_path)
                return jsonify({
                    'success': False,
                    'error': f'Format file tidak valid: {str(e)}'
                })
        else:
            return jsonify({
                'success': False,
                'error': 'Format file tidak didukung. Gunakan file .xlsx'
            })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        })


@app.route('/delete_file', methods=['DELETE'])
def delete_file():
    try:
        if os.path.exists(DATASET_PATH):
            os.remove(DATASET_PATH)
            return jsonify({
                'success': True,
                'message': 'File berhasil dihapus'
            })
        else:
            return jsonify({
                'success': False,
                'error': 'File tidak ditemukan'
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        })


def create_eda_chart(chart_type):
    try:
        plt.clf()
        plt.close('all')

        eda_data = preprocessor.get_eda_data()

        if chart_type == 'daily':
            fig, ax = plt.subplots(figsize=(14, 7))
            df_harian = eda_data['pendapatan_harian']

            ax.plot(df_harian['Tanggal'], df_harian['Pendapatan'], linewidth=2)
            ax.set_title('Pendapatan Harian', fontsize=16, fontweight='bold')
            ax.set_xlabel('Tanggal')
            ax.set_ylabel('Pendapatan (Rp)')
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'Rp {x:,.0f}'))
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

        elif chart_type == 'transactions':
            fig, ax = plt.subplots(figsize=(14, 7))
            trx_harian = eda_data['trx_harian']

            ax.plot(trx_harian.index, trx_harian.values, linewidth=2)
            ax.set_title('Jumlah Transaksi Harian', fontsize=16, fontweight='bold')
            ax.set_xlabel('Tanggal')
            ax.set_ylabel('Jumlah Transaksi')
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

        elif chart_type == 'distribution':
            fig, ax = plt.subplots(figsize=(10, 6))
            pendapatan_values = eda_data['pendapatan_values']

            ax.hist(pendapatan_values, bins=30, edgecolor='black')
            ax.set_title('Distribusi Pendapatan Harian', fontsize=16, fontweight='bold')
            ax.set_xlabel('Pendapatan (Rp)')
            ax.set_ylabel('Frekuensi')
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'Rp {x:,.0f}'))
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

        elif chart_type == 'monthly':
            fig, ax = plt.subplots(figsize=(12, 6))
            rata_rata_bulanan = eda_data['rata_rata_bulanan']

            rata_rata_bulanan.plot(kind='bar', ax=ax)
            ax.set_title('Rata-rata Pendapatan Bulanan', fontsize=16, fontweight='bold')
            ax.set_xlabel('Bulan')
            ax.set_ylabel('Pendapatan (Rp)')
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'Rp {x:,.0f}'))
            ax.set_xticklabels([str(x) for x in rata_rata_bulanan.index], rotation=45)
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()

        img_buffer = BytesIO()
        plt.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight', facecolor='white')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        plt.close(fig)
        plt.close('all')

        return img_base64

    except Exception as e:
        print(f"Error creating {chart_type} chart: {e}")
        import traceback
        traceback.print_exc()
        return None


@app.route('/get_sales_chart', methods=['POST'])
def get_sales_chart():
    try:
        if not os.path.exists(DATASET_PATH):
            return jsonify({
                'success': False,
                'error': 'File data penjualan tidak ditemukan'
            })

        plot_base64 = create_eda_chart('daily')

        if plot_base64:
            return jsonify({
                'success': True,
                'chart': plot_base64,
                'chart_type': 'daily'
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Gagal membuat grafik'
            })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        })


@app.route('/get_transactions_chart', methods=['POST'])
def get_transactions_chart():
    try:
        if not os.path.exists(DATASET_PATH):
            return jsonify({
                'success': False,
                'error': 'File data penjualan tidak ditemukan'
            })

        plot_base64 = create_eda_chart('transactions')

        if plot_base64:
            return jsonify({
                'success': True,
                'chart': plot_base64,
                'chart_type': 'transactions'
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Gagal membuat grafik'
            })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        })


@app.route('/get_distribution_chart', methods=['POST'])
def get_distribution_chart():
    try:
        if not os.path.exists(DATASET_PATH):
            return jsonify({
                'success': False,
                'error': 'File data penjualan tidak ditemukan'
            })

        plot_base64 = create_eda_chart('distribution')

        if plot_base64:
            return jsonify({
                'success': True,
                'chart': plot_base64,
                'chart_type': 'distribution'
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Gagal membuat grafik'
            })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        })


@app.route('/get_monthly_chart', methods=['POST'])
def get_monthly_chart():
    try:
        if not os.path.exists(DATASET_PATH):
            return jsonify({
                'success': False,
                'error': 'File data penjualan tidak ditemukan'
            })

        plot_base64 = create_eda_chart('monthly')

        if plot_base64:
            return jsonify({
                'success': True,
                'chart': plot_base64,
                'chart_type': 'monthly'
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Gagal membuat grafik'
            })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        model_type = request.form.get('model_type')
        steps = int(request.form.get('steps', 1))

        if not model_type or model_type not in ['LSTM', 'SVR']:
            return jsonify({
                'success': False,
                'error': 'Model type tidak valid'
            })

        prediction = predictor.predict_single_model(model_type, steps)

        if prediction is None:
            return jsonify({
                'success': False,
                'error': 'Gagal melakukan prediksi'
            })

        if model_type == 'LSTM':
            plot_base64 = predictor.create_prediction_plot(lstm_pred=prediction if isinstance(prediction, list) else [prediction], steps=steps)
        else:
            plot_base64 = predictor.create_prediction_plot(svr_pred=prediction if isinstance(prediction, list) else [prediction], steps=steps)

        data_info = predictor.get_data_info()

        if isinstance(prediction, list):
            result = {
                'success': True,
                'prediction_type': 'harian',
                'model_type': model_type,
                'predictions': [float(p) for p in prediction],
                'formatted_predictions': [f"Rp {p:,.0f}" for p in prediction],
                'steps': steps,
                'plot': plot_base64,
                'data_info': data_info
            }
        else:
            result = {
                'success': True,
                'prediction_type': 'harian',
                'model_type': model_type,
                'prediction': float(prediction),
                'formatted_prediction': f"Rp {prediction:,.0f}",
                'plot': plot_base64,
                'data_info': data_info
            }

        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        })


@app.route('/predict_both', methods=['POST'])
def predict_both():
    try:
        steps = int(request.form.get('steps', 1))

        results = predictor.predict_both_models(steps)

        if results is None:
            return jsonify({
                'success': False,
                'error': 'Gagal melakukan prediksi'
            })

        plot_base64 = predictor.create_prediction_plot(
            lstm_pred=results['lstm'],
            svr_pred=results['svr'],
            steps=steps
        )

        data_info = predictor.get_data_info()

        if len(results['lstm']) > 1:
            result = {
                'success': True,
                'prediction_type': 'harian',
                'lstm_predictions': [float(p) for p in results['lstm']],
                'svr_predictions': [float(p) for p in results['svr']],
                'formatted_lstm': [f"Rp {p:,.0f}" for p in results['lstm']],
                'formatted_svr': [f"Rp {p:,.0f}" for p in results['svr']],
                'average_predictions': [float(p) for p in results['average']],
                'formatted_average': [f"Rp {p:,.0f}" for p in results['average']],
                'steps': steps,
                'plot': plot_base64,
                'data_info': data_info
            }
        else:
            result = {
                'success': True,
                'prediction_type': 'harian',
                'lstm_prediction': float(results['lstm'][0]),
                'svr_prediction': float(results['svr'][0]),
                'formatted_lstm': f"Rp {results['lstm'][0]:,.0f}",
                'formatted_svr': f"Rp {results['svr'][0]:,.0f}",
                'average_prediction': float(results['average'][0]),
                'formatted_average': f"Rp {results['average'][0]:,.0f}",
                'steps': steps,
                'plot': plot_base64,
                'data_info': data_info
            }

        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': f'Terjadi kesalahan: {str(e)}'
        })


if __name__ == '__main__':
    print("Checking model files...")
    for model_name, model_path in MODEL_PATHS.items():
        if os.path.exists(model_path):
            print(f"✓ {model_name}: {model_path}")
        else:
            print(f"✗ {model_name}: {model_path} NOT FOUND")

    # Cek dataset
    if os.path.exists(DATASET_PATH):
        print(f"✓ Dataset: {DATASET_PATH}")
    else:
        print(f"✗ Dataset: {DATASET_PATH} NOT FOUND")

    print("\nStarting Flask application...")
    print("Access the application at: http://localhost:5000")
    print("Press CTRL+C to stop the server\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
