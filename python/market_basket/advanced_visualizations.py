"""
Advanced visualizations for Market Basket Analysis results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from market_basket import data_processing, analyzer

def plot_advanced_insights(transaction_matrix, rules, min_support=0.003, output_dir=None):
    """
    Generate comprehensive visualizations for market basket analysis.
    
    Args:
        transaction_matrix: One-hot encoded transaction matrix
        rules: DataFrame containing association rules
        min_support: Minimum support threshold
        output_dir: Directory to save plots (if None, plots will be displayed)
    """
    # Set style
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    
    # 1. Correlation Matrix Heatmap
    plt.figure(figsize=(15, 12))
    correlation_matrix = transaction_matrix.corr()
    mask = np.zeros_like(correlation_matrix)
    mask[np.triu_indices_from(mask)] = True
    sns.heatmap(correlation_matrix, mask=mask, annot=False, cmap='coolwarm', 
                center=0, square=True)
    plt.title('Product Correlation Matrix')
    if output_dir:
        plt.savefig(f'{output_dir}/correlation_matrix.png')
    plt.show()
    
    # 2. Top Products Bar Chart with Transaction Counts
    plt.figure(figsize=(12, 6))
    item_counts = transaction_matrix.sum().sort_values(ascending=False)
    top_20_items = item_counts.head(20)
    sns.barplot(x=top_20_items.values, y=top_20_items.index)
    plt.title('Top 20 Products by Transaction Count')
    plt.xlabel('Number of Transactions')
    if output_dir:
        plt.savefig(f'{output_dir}/top_products.png')
    plt.show()

    # 3. Rule Metrics Bubble Plot
    plt.figure(figsize=(12, 8))
    plt.scatter(rules['support'], rules['confidence'], 
               s=rules['lift']*1000, alpha=0.5)
    plt.xlabel('Support')
    plt.ylabel('Confidence')
    plt.title('Rule Metrics: Support vs Confidence (Size = Lift)')
    if output_dir:
        plt.savefig(f'{output_dir}/rule_metrics.png')
    plt.show()

    # 4. Distribution of Rule Metrics
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(data=rules, x='support', bins=30, ax=axes[0])
    sns.histplot(data=rules, x='confidence', bins=30, ax=axes[1])
    sns.histplot(data=rules, x='lift', bins=30, ax=axes[2])
    axes[0].set_title('Distribution of Support')
    axes[1].set_title('Distribution of Confidence')
    axes[2].set_title('Distribution of Lift')
    plt.tight_layout()
    if output_dir:
        plt.savefig(f'{output_dir}/metric_distributions.png')
    plt.show()

    # 5. Network Graph of Strong Rules
    plt.figure(figsize=(15, 10))
    strong_rules = rules[rules['lift'] >= 1.0].head(15)
    
    # Create positions for nodes
    nodes = set()
    for idx, row in strong_rules.iterrows():
        nodes.update(row['antecedents'])
        nodes.update(row['consequents'])
    nodes = list(nodes)
    
    # Create node positions using circular layout
    node_pos = {}
    n_nodes = len(nodes)
    for i, node in enumerate(nodes):
        angle = 2 * np.pi * i / n_nodes
        node_pos[node] = np.array([np.cos(angle), np.sin(angle)])
    
    # Plot edges (rules)
    for idx, row in strong_rules.iterrows():
        for ant in row['antecedents']:
            for cons in row['consequents']:
                pos1 = node_pos[ant]
                pos2 = node_pos[cons]
                plt.plot([pos1[0], pos2[0]], [pos1[1], pos2[1]], 
                        alpha=0.3, linewidth=row['lift'], color='blue')
    
    # Plot nodes
    for node, pos in node_pos.items():
        plt.scatter(pos[0], pos[1], s=300, alpha=0.5)
        plt.annotate(node, (pos[0], pos[1]), xytext=(5, 5), 
                    textcoords='offset points')
    
    plt.title('Network of Strong Association Rules')
    plt.axis('equal')
    plt.axis('off')
    if output_dir:
        plt.savefig(f'{output_dir}/rule_network.png')
    plt.show()

    # 6. Time Series Analysis (if date information is available)
    if 'Date' in rules.columns:
        plt.figure(figsize=(12, 6))
        rules['Date'] = pd.to_datetime(rules['Date'])
        daily_rules = rules.groupby('Date').size()
        sns.lineplot(data=daily_rules)
        plt.title('Number of Rules Over Time')
        plt.xlabel('Date')
        plt.ylabel('Number of Rules')
        if output_dir:
            plt.savefig(f'{output_dir}/rules_over_time.png')
        plt.show()

def main():
    # Load and process data
    data_path = "../data/Groceries_dataset.csv"
    df = data_processing.load_data(data_path)
    transaction_matrix, items = data_processing.prepare_transactions(df)
    
    # Run analysis
    mba = analyzer.MarketBasketAnalyzer(
        min_support=0.003,
        min_confidence=0.1,
        min_lift=0.5
    )
    frequent_itemsets = mba.generate_frequent_itemsets(transaction_matrix)
    rules = mba.generate_association_rules()
    
    # Create visualizations
    plot_advanced_insights(transaction_matrix, rules)

if __name__ == "__main__":
    main()