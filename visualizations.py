import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import math

# Ensure plots are readable
plt.style.use('seaborn-v0_8-talk')

def plot_target_distribution(df, target_col, output_file):
    """
    Generates a bar plot for the target variable distribution.
    """
    print(f"Generating target distribution plot... saving to {output_file}")
    plt.figure(figsize=(10, 6))
    
    # Count the values of the target column
    counts = df[target_col].value_counts()
    
    # Create the bar plot
    ax = counts.plot(kind='bar', color=['#4C72B0', '#C44E52'])
    
    # Set titles and labels
    ax.set_title('Heart Disease Target Distribution', fontsize=18, weight='bold')
    ax.set_xlabel('Target', fontsize=14)
    ax.set_ylabel('Count', fontsize=14)
    
    # Set custom labels for 0 (No Disease) and 1 (Disease)
    ax.set_xticklabels(['0: No Disease', '1: Disease'], rotation=0, ha='center')
    
    # Add count labels on top of bars
    for p in ax.patches:
        ax.annotate(str(p.get_height()), (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 10), textcoords='offset points')
    
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close() # Close the plot to free memory

def plot_feature_histograms(df, columns, output_file):
    """
    Generates a grid of histograms for the specified numerical features.
    """
    print(f"Generating feature histograms... saving to {output_file}")
    
    num_plots = len(columns)
    num_cols = 3 # Let's do 3 plots per row
    num_rows = math.ceil(num_plots / num_cols)
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, num_rows * 5))
    
    # Flatten the axes array for easy iteration
    axes = axes.flatten()
    
    for i, col in enumerate(columns):
        sns.histplot(df[col], kde=True, ax=axes[i], bins=20)
        axes[i].set_title(f'Distribution of {col}', fontsize=16)
        axes[i].set_xlabel('')
        axes[i].set_ylabel('Frequency')
        
    # Hide any unused subplots
    for i in range(num_plots, len(axes)):
        axes[i].set_visible(False)
        
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

def plot_correlation_heatmap(df, output_file):
    """
    Generates a correlation heatmap for all features in the DataFrame.
    """
    print(f"Generating correlation heatmap... saving to {output_file}")
    
    plt.figure(figsize=(20, 16))
    
    # Calculate the correlation matrix
    corr_matrix = df.corr()
    
    # Create the heatmap
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, annot_kws={"size": 10})
    
    plt.title('Feature Correlation Heatmap', fontsize=20, weight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

def plot_scatter_plots(df, x_col, y_col_list, target_col, output_file):
    """
    Generates scatter plots of x_col vs. each col in y_col_list,
    colored by the target variable.
    """
    print(f"Generating scatter plots... saving to {output_file}")
    
    num_plots = len(y_col_list)
    fig, axes = plt.subplots(num_plots, 1, figsize=(12, num_plots * 6))
    
    if num_plots == 1:
        axes = [axes] # Make it iterable if there's only one plot
    
    for i, y_col in enumerate(y_col_list):
        # Use seaborn's scatterplot for easy hue mapping
        sns.scatterplot(data=df, x=x_col, y=y_col, hue=target_col, 
                        palette=['#4C72B0', '#C44E52'], ax=axes[i], alpha=0.7)
        
        axes[i].set_title(f'{x_col} vs. {y_col} (Colored by Target)', fontsize=16)
        axes[i].legend(title='Target', labels=['0: No Disease', '1: Disease'])

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()