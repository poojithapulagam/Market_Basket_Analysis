"""
Main script for running market basket analysis.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from market_basket import data_processing, analyzer, visualizations, advanced_visualizations

def save_analysis_report(stats, rule_stats, top_rules, output_dir):
    """Save detailed analysis report to a file."""
    report_path = os.path.join(output_dir, 'market_basket_analysis_report.md')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Market Basket Analysis Report\n\n")
        
        # Transaction Statistics
        f.write("## Transaction Statistics\n\n")
        f.write(f"- Total Transactions: {stats['total_transactions']}\n")
        f.write(f"- Total Unique Items: {stats['total_items']}\n")
        f.write(f"- Average Items per Transaction: {stats['avg_items_per_transaction']:.2f}\n")
        f.write(f"- Analysis Period: {stats['time_period']['start']} to {stats['time_period']['end']}\n\n")
        
        # Rule Statistics
        f.write("## Association Rule Statistics\n\n")
        f.write(f"- Total Rules Generated: {rule_stats['total_rules']}\n")
        f.write(f"- Average Support: {rule_stats['avg_support']:.4f}\n")
        f.write(f"- Average Confidence: {rule_stats['avg_confidence']:.4f}\n")
        f.write(f"- Average Lift: {rule_stats['avg_lift']:.4f}\n")
        f.write(f"- Maximum Lift: {rule_stats['max_lift']:.4f}\n")
        f.write(f"- Minimum Lift: {rule_stats['min_lift']:.4f}\n\n")
        
        # Top Rules
        f.write("## Top 5 Association Rules by Lift\n\n")
        for idx, rule in top_rules.iterrows():
            ant = ', '.join(rule['antecedents'])
            cons = ', '.join(rule['consequents'])
            f.write(f"### Rule {idx + 1}: {{{ant}}} -> {{{cons}}}\n")
            f.write(f"- Support: {rule['support']:.4f} ({rule['support']*100:.1f}% of transactions)\n")
            f.write(f"- Confidence: {rule['confidence']:.4f} ({rule['confidence']*100:.1f}% probability)\n")
            f.write(f"- Lift: {rule['lift']:.4f} ({rule['lift']:.1f}x more likely)\n\n")
            
        # Business Recommendations
        f.write("## Business Recommendations\n\n")
        
        # Product Placement
        f.write("### Product Placement Suggestions\n\n")
        for idx, rule in top_rules.iterrows():
            ant = ', '.join(rule['antecedents'])
            cons = ', '.join(rule['consequents'])
            if rule['lift'] > 1:
                f.write(f"- Place {ant} near {cons} to capitalize on their {rule['lift']:.2f}x stronger association\n")
        f.write("\n")
        
        # Cross-selling Opportunities
        f.write("### Cross-selling Opportunities\n\n")
        for idx, rule in top_rules.iterrows():
            ant = ', '.join(rule['antecedents'])
            cons = ', '.join(rule['consequents'])
            if rule['confidence'] > 0.1:  # 10% confidence threshold
                f.write(f"- When customers buy {ant}, recommend {cons} ({rule['confidence']*100:.1f}% conversion probability)\n")
        f.write("\n")
        
        # Bundle Deals
        f.write("### Potential Bundle Deals\n\n")
        for idx, rule in top_rules.head(3).iterrows():  # Top 3 rules for bundles
            ant = ', '.join(rule['antecedents'])
            cons = ', '.join(rule['consequents'])
            savings = min(10, int(rule['lift'] * 5))  # Example: convert lift to savings percentage
            f.write(f"- Create a bundle of {ant} with {cons} with {savings}% savings to encourage joint purchases\n")

def save_raw_data(transaction_matrix, rules, output_dir):
    """Save raw data and results to CSV files."""
    data_dir = os.path.join(output_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    # Save transaction matrix
    transaction_matrix.to_csv(os.path.join(data_dir, 'transaction_matrix.csv'))
    
    # Save rules
    rules.to_csv(os.path.join(data_dir, 'association_rules.csv'))
    
    # Save summary statistics
    summary = pd.DataFrame({
        'item': transaction_matrix.columns,
        'frequency': transaction_matrix.sum()
    }).sort_values('frequency', ascending=False)
    summary.to_csv(os.path.join(data_dir, 'item_frequency.csv'))

def main():
    # Set paths
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(current_dir, 'data', 'Groceries_dataset.csv')
    output_dir = os.path.join(current_dir, 'outputs')
    
    # Load and process data
    print("Loading and processing data...")
    df = data_processing.load_data(data_path)
    transaction_matrix, items = data_processing.prepare_transactions(df)
    
    # Get and print transaction statistics
    stats = data_processing.get_transaction_stats(df)
    print("\nTransaction Statistics:")
    print(f"Total Transactions: {stats['total_transactions']}")
    print(f"Total Unique Items: {stats['total_items']}")
    print(f"Average Items per Transaction: {stats['avg_items_per_transaction']:.2f}")
    print(f"Time Period: {stats['time_period']['start']} to {stats['time_period']['end']}")
    
    # Initialize and run analysis
    print("\nRunning market basket analysis...")
    mba = analyzer.MarketBasketAnalyzer(
        min_support=0.003,
        min_confidence=0.1,
        min_lift=0.5
    )
    
    # Generate frequent itemsets and rules
    frequent_itemsets = mba.generate_frequent_itemsets(transaction_matrix)
    rules = mba.generate_association_rules()
    
    # Get and print rule statistics
    rule_stats = mba.get_rule_statistics()
    print("\nRule Statistics:")
    print(f"Total Rules Generated: {rule_stats['total_rules']}")
    print(f"Average Support: {rule_stats['avg_support']:.4f}")
    print(f"Average Confidence: {rule_stats['avg_confidence']:.4f}")
    print(f"Average Lift: {rule_stats['avg_lift']:.4f}")
    
    # Print top rules
    print("\nTop 5 Rules by Lift:")
    top_rules = mba.get_top_rules(n=5)
    for idx, rule in top_rules.iterrows():
        antecedents = ', '.join(rule['antecedents'])
        consequents = ', '.join(rule['consequents'])
        print(f"\nRule: {{{antecedents}}} -> {{{consequents}}}")
        print(f"Support: {rule['support']:.4f}")
        print(f"Confidence: {rule['confidence']:.4f}")
        print(f"Lift: {rule['lift']:.4f}")
    
    # Create visualizations
    # Create output directories
    vis_dir = os.path.join(output_dir, 'visualizations')
    reports_dir = os.path.join(output_dir, 'reports')
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    print("\nGenerating and saving reports...")
    # Save analysis report
    save_analysis_report(stats, rule_stats, top_rules, reports_dir)
    
    # Save raw data
    save_raw_data(transaction_matrix, rules, reports_dir)
    
    print("\nGenerating basic visualizations...")
    plt.ioff()  # Turn off interactive mode for saving
    
    # Basic visualizations
    visualizations.plot_rule_metrics(rules)
    plt.savefig(os.path.join(vis_dir, 'rule_metrics.png'))
    plt.close()
    
    visualizations.plot_top_items(transaction_matrix)
    plt.savefig(os.path.join(vis_dir, 'top_items.png'))
    plt.close()
    
    visualizations.plot_rule_distribution(rules)
    plt.savefig(os.path.join(vis_dir, 'rule_distribution.png'))
    plt.close()
    
    visualizations.plot_item_associations(rules)
    plt.savefig(os.path.join(vis_dir, 'item_associations.png'))
    plt.close()
    
    print("\nGenerating advanced visualizations...")
    # Generate advanced visualizations
    advanced_visualizations.plot_advanced_insights(
        transaction_matrix=transaction_matrix,
        rules=rules,
        min_support=0.003,
        output_dir=vis_dir
    )
    
    print(f"\nAnalysis complete!")
    print(f"- Visualizations saved to: {vis_dir}")
    print(f"- Reports saved to: {reports_dir}")
    print("\nOutput files:")
    print("1. Visualizations:")
    for file in os.listdir(vis_dir):
        print(f"   - {file}")
    print("\n2. Reports:")
    for file in os.listdir(reports_dir):
        print(f"   - {file}")

if __name__ == "__main__":
    main()