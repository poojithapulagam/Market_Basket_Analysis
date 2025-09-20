# Market Basket Analysis Project

This project implements Market Basket Analysis on grocery store transaction data to discover product associations and generate business insights. It uses the Apriori algorithm to identify frequent itemsets and generate association rules, providing actionable recommendations for product placement, cross-selling, and promotional strategies.

## Project Overview

The analysis focuses on three key metrics with optimized thresholds:
- **Support**: Measures item popularity (threshold: 0.003 or 0.3% of transactions)
- **Confidence**: Measures rule reliability (threshold: 0.1 or 10% probability)
- **Lift**: Measures strength of association (threshold: 0.5 or higher)

### Key Findings

1. Strongest Product Associations:
   - Frankfurter → Other vegetables (lift: 1.116)
   - Fruit/vegetable juice → Rolls/buns (lift: 1.000)
   - Bottled beer → Whole milk (lift: 0.999)
   - Sausage → Whole milk (lift: 0.940)
   - Frozen vegetables → Other vegetables (lift: 0.919)

## Project Structure

```
Market_Basket_Analysis/
├── data/
│   └── Groceries_dataset.csv      # Transaction dataset
├── python/
│   ├── market_basket/             # Core package
│   │   ├── __init__.py
│   │   ├── analyzer.py           # Market basket analysis implementation
│   │   ├── data_processing.py    # Data preprocessing utilities
│   │   ├── visualizations.py     # Basic visualization functions
│   │   └── advanced_visualizations.py  # Advanced visualization features
│   └── main.py                   # Main execution script
├── outputs/
│   ├── reports/                  # Analysis reports
│   │   ├── data/                # Raw data exports
│   │   └── market_basket_analysis_report.md
│   └── visualizations/          # Generated visualizations
│       ├── correlation_matrix.png
│       ├── item_associations.png
│       ├── metric_distributions.png
│       ├── rule_distribution.png
│       ├── rule_metrics.png
│       ├── rule_network.png
│       ├── top_items.png
│       └── top_products.png
└── README.md
```

## Setup Instructions

1. Clone the repository
2. Create a Python virtual environment:
   ```bash
   python -m venv .venv
   ```
3. Activate the virtual environment:
   - Windows:
     ```bash
     .venv\Scripts\activate
     ```
   - Unix/MacOS:
     ```bash
     source .venv/bin/activate
     ```
4. Install required packages:
   ```bash
   pip install pandas numpy matplotlib seaborn mlxtend networkx
   ```

## Usage

1. Activate the virtual environment (see above)
2. Run the analysis:
   ```bash
   cd python
   python main.py
   ```
3. Check the outputs in the `outputs` directory:
   - `outputs/reports/market_basket_analysis_report.md` for detailed analysis
   - `outputs/visualizations/` for graphical insights
   - `outputs/reports/data/` for raw data exports

## Analysis Results and Business Recommendations

### 1. Product Placement Suggestions
- Position frankfurters near the vegetable section (1.116x stronger association)
- Place fruit/vegetable juices near bakery (rolls/buns) section
- Keep dairy products (whole milk) accessible from multiple aisles
- Consider proximity of frozen vegetables to fresh vegetable section

### 2. Cross-selling Opportunities
- When customers buy frankfurters, recommend other vegetables (13.6% conversion rate)
- Promote rolls/buns to fruit/vegetable juice buyers (11.0% success rate)
- Suggest whole milk to bottled beer purchasers (15.8% conversion probability)
- Cross-sell whole milk with sausage purchases (14.8% success rate)
- Recommend other vegetables with frozen vegetables (11.2% probability)

### 3. Bundle Deal Recommendations
- Create promotional bundles with calculated discounts based on association strength
- Implement dynamic pricing for complementary products
- Design seasonal bundle offers based on strongest associations
- Focus on high-lift product combinations for maximum impact

## Features

### Core Analysis Components
1. **Data Processing (`data_processing.py`)**
   - Efficient data loading and preprocessing
   - Boolean transaction matrix generation
   - Transaction statistics calculation

2. **Market Basket Analysis (`analyzer.py`)**
   - Apriori algorithm implementation
   - Association rule generation with configurable thresholds
   - Metrics calculation (support, confidence, lift)

3. **Visualization Suite**
   - Basic visualizations (`visualizations.py`)
     - Product frequency analysis
     - Rule metric distributions
     - Association strength heatmaps
   - Advanced visualizations (`advanced_visualizations.py`)
     - Network graphs of product associations
     - Correlation matrices
     - Metric distribution plots

4. **Reporting (`main.py`)**
   - Comprehensive markdown reports
   - Transaction statistics
   - Rule analysis
   - Business recommendations
   - Raw data exports

## Technologies Used

- Python 3.x
- pandas: Data manipulation and analysis
- mlxtend: Apriori algorithm implementation
- matplotlib/seaborn: Data visualization
- networkx: Network graph generation
- numpy: Numerical computations

## Future Enhancements

1. **Advanced Analytics**
   - Temporal pattern analysis
   - Customer segmentation integration
   - Price sensitivity analysis

2. **Enhanced Features**
   - Real-time rule updates
   - Seasonal trend analysis
   - Dynamic threshold optimization

3. **Business Integration**
   - Interactive dashboard
   - Automated recommendation engine
   - Dynamic pricing system

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.