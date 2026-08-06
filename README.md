# 📊 Product Sales Analysis Dashboard (Python Edition)

A professional, resume-ready sales analytics dashboard built with **pure Python**.  
No JavaScript. No Chart.js. Just Python.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```
Then open http://localhost:8501 in your browser.

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Streamlit | Web dashboard framework |
| Plotly | Interactive charts |
| Pandas | Data manipulation |
| NumPy | Numerical computing |

## 📊 Features
- 6 full analysis sections (Overview, Trends, Products, Customers, Forecast, Cohort)
- CSV upload with auto column mapping
- Live filters (Year, Category, Region)
- Export filtered data to CSV
- RFM customer segmentation
- 6-month linear regression forecast with confidence bands
- Cohort retention heatmap
- All values in Indian Rupees (₹)

## 📂 Project Structure
```
datapulse_python/
├── app.py             # Main Streamlit app
├── generate_data.py   # Synthetic data engine
├── analytics.py       # RFM, forecast, cohort logic
├── sample_data.csv    # Sample CSV to test upload
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## 📁 CSV Upload Format
```
date,product_name,category,revenue,quantity,customer_id,region,profit
2024-01-15,Aurora Pack,Electronics,12999,2,C001,North,2859
```
Required: `date`, `revenue` — everything else is optional.
