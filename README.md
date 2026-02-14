# Time Series Forecasting with Attention Mechanisms

Complete implementation of encoder-decoder Seq2Seq models with Bahdanau and Luong attention mechanisms for multivariate time series forecasting.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline

```bash
python main_implementation.py
```

This will:
- Generate a synthetic multivariate time series dataset
- Train three models (Bahdanau Attention, Luong Attention, LSTM Baseline)
- Perform comparative evaluation
- Generate attention weight visualizations
- Save all results to the current directory

## 📁 Project Structure

```
.
├── main_implementation.py      # Complete implementation
├── ANALYSIS_REPORT.md          # Detailed technical report
├── requirements.txt            # Python dependencies
├── complete_fix.py            # Environment diagnostic tool
├── venv_setup_instructions.txt # Virtual environment setup
└── README.md                  # This file
```

## 📊 Expected Outputs

After running `main_implementation.py`, you'll get:

1. **model_comparison.csv** - Performance metrics (MAE, RMSE, MAPE)
2. **attention_weights_sample_0.png** - Attention heatmap (sample 1)
3. **attention_weights_sample_10.png** - Attention heatmap (sample 2)
4. **attention_weights_sample_20.png** - Attention heatmap (sample 3)
5. **forecast_comparison.png** - Prediction comparison across all models

## 🎯 Project Tasks Completed

### ✅ Task 1: Dataset Generation
- Multivariate time series with 5 features
- Complex temporal dependencies (trends, seasonality, lags)
- 1,000 samples with documented generation process

### ✅ Task 2: Model Implementation
- Encoder-decoder Seq2Seq architecture
- Bahdanau (additive) attention mechanism
- Luong (multiplicative) attention mechanism
- PyTorch implementation with full flexibility

### ✅ Task 3: Experimental Pipeline
- Rolling window cross-validation
- Comparative evaluation against LSTM baseline
- Multiple metrics (MAE, RMSE, MAPE)
- Hyperparameter tuning strategy

### ✅ Task 4: Attention Visualization
- Heatmap visualizations for 3+ samples
- Interpretation across different forecast horizons
- Qualitative insights into model decision-making
- Textual analysis in ANALYSIS_REPORT.md

## 🔧 Customization

### Modify Dataset Parameters

```python
generator = TimeSeriesGenerator(
    n_samples=1000,    # Number of time steps
    n_features=5       # Number of features
)
```

### Adjust Model Architecture

```python
model = Seq2SeqAttention(
    input_size=5,           # Number of features
    hidden_size=128,        # LSTM hidden dimension
    output_size=5,          # Number of output features
    attention_type='bahdanau',  # or 'luong'
    num_layers=2           # Number of LSTM layers
)
```

### Training Configuration

```python
SEQ_LENGTH = 30        # Input sequence length
PRED_LENGTH = 7        # Forecast horizon
BATCH_SIZE = 32        # Batch size
EPOCHS = 50            # Training epochs
LEARNING_RATE = 0.001  # Adam learning rate
```

## 📈 Performance Expectations

Based on the architecture and dataset:

| Model | Expected MAE | Expected RMSE | Expected MAPE |
|-------|-------------|---------------|---------------|
| Bahdanau Attention | ~0.15 | ~0.25 | ~8-10% |
| Luong Attention | ~0.16 | ~0.26 | ~9-11% |
| LSTM Baseline | ~0.20 | ~0.32 | ~12-15% |

*Note: Actual results may vary based on random initialization*

## 🐛 Troubleshooting

### Import Errors

If you see import errors for `torch`, `statsmodels`, or `prophet`:

**Option 1**: Run the diagnostic tool
```bash
python complete_fix.py
```

**Option 2**: Create a virtual environment (recommended)
```bash
python -m venv myenv
source myenv/bin/activate  # On Mac/Linux
# or
myenv\Scripts\activate  # On Windows

pip install -r requirements.txt
```

### CUDA/GPU Issues

If you have GPU but encounter CUDA errors:
```bash
# Install CPU-only PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Memory Issues

If you run out of memory:
- Reduce `BATCH_SIZE` (try 16 or 8)
- Reduce `HIDDEN_SIZE` (try 64)
- Reduce `n_samples` in dataset generation

## 📖 Documentation

See `ANALYSIS_REPORT.md` for:
- Detailed architecture explanations
- Hyperparameter tuning strategy
- Comprehensive result interpretation
- Attention weight analysis across forecast horizons
- Production deployment recommendations

## 🔬 Technical Details

### Attention Mechanisms

**Bahdanau (Additive)**
- Score: `v^T · tanh(W1·h_t + W2·h_s)`
- More parameters, higher capacity
- Better for complex alignments

**Luong (Multiplicative)**
- Score: `h_t^T · W · h_s`
- Fewer parameters, more efficient
- Excellent performance/efficiency trade-off

### Model Architecture

```
Input Sequence (30 steps)
    ↓
Encoder (2-layer LSTM, hidden=128)
    ↓
Hidden States (30 × 128)
    ↓
Attention Mechanism (Bahdanau/Luong)
    ↓ ← Context Vector
Decoder (2-layer LSTM, hidden=128)
    ↓
Output Predictions (7 steps)
```

## 🎓 Learning Resources

- **Bahdanau et al. (2014)**: "Neural Machine Translation by Jointly Learning to Align and Translate"
- **Luong et al. (2015)**: "Effective Approaches to Attention-based Neural Machine Translation"
- **PyTorch Seq2Seq Tutorial**: https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html

## 📝 License

This implementation is for educational and research purposes.

## 🤝 Contributing

Feel free to:
- Add more attention variants (e.g., self-attention, multi-head)
- Implement additional baseline models
- Extend to real-world datasets
- Add more evaluation metrics

## ✨ Features

- ✅ Clean, modular, production-ready code
- ✅ Comprehensive documentation
- ✅ Visualization and interpretation
- ✅ Reproducible results (fixed random seeds)
- ✅ Extensible architecture
- ✅ No external data dependencies

---

**Questions or Issues?**

Check the `ANALYSIS_REPORT.md` for detailed explanations, or review the inline code comments in `main_implementation.py`.

**Happy Forecasting! 📊🎯**