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
    
    counts = df[target_col].value_counts().sort_index()
    
    ax = counts.plot(kind='bar', color=sns.color_palette('viridis', len(counts)))
    
    ax.set_title('Target Class Distribution', fontsize=18, weight='bold')
    ax.set_xlabel('Target Class', fontsize=14)
    ax.set_ylabel('Count', fontsize=14)
    
    plt.xticks(rotation=0)
    
    for p in ax.patches:
        ax.annotate(str(p.get_height()), (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 10), textcoords='offset points')
    
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

def plot_feature_histograms(df, columns, output_file):
    """
    Generates a grid of histograms for the specified numerical features.
    """
    print(f"Generating feature histograms... saving to {output_file}")
    
    num_plots = len(columns)
    num_cols = 3 
    num_rows = math.ceil(num_plots / num_cols)
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, num_rows * 5))
    
    # Handle generic case if only 1 plot
    if num_plots > 1:
        axes = axes.flatten()
    else:
        axes = [axes]
    
    for i, col in enumerate(columns):
        sns.histplot(df[col], kde=True, ax=axes[i], bins=20)
        axes[i].set_title(f'Distribution of {col}', fontsize=16)
        axes[i].set_xlabel('')
        axes[i].set_ylabel('Frequency')
        
    if num_plots > 1:
        for i in range(num_plots, len(axes)):
            axes[i].set_visible(False)
        
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

def plot_correlation_heatmap(df, output_file):
    """
    Generates a correlation heatmap for all features.
    """
    print(f"Generating correlation heatmap... saving to {output_file}")
    
    plt.figure(figsize=(20, 16))
    corr_matrix = df.corr()
    
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, annot_kws={"size": 8}) # Reduced font size for many features
    
    plt.title('Feature Correlation Heatmap', fontsize=20, weight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

def plot_scatter_plots(df, x_col, y_col_list, target_col, output_file):
    """
    Generates scatter plots of x_col vs. each col in y_col_list.
    """
    print(f"Generating scatter plots... saving to {output_file}")
    
    num_plots = len(y_col_list)
    fig, axes = plt.subplots(num_plots, 1, figsize=(12, num_plots * 6))
    
    if num_plots == 1:
        axes = [axes] 
    
    for i, y_col in enumerate(y_col_list):
        sns.scatterplot(data=df, x=x_col, y=y_col, hue=target_col, 
                        palette='viridis', ax=axes[i], alpha=0.7)
        
        axes[i].set_title(f'{x_col} vs. {y_col} (Colored by {target_col})', fontsize=16)
        axes[i].legend(title=target_col)

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

def plot_training_history(history, output_file):
    """
    Generates training history plots.
    """
    print(f"Generating training history plots... saving to {output_file}")
    
    history_df = pd.DataFrame(history)
    epochs = range(1, len(history_df) + 1)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 16), sharex=True)
    
    ax1.plot(epochs, history_df['train_loss'], 'o-', label='Training Loss', color='#4C72B0')
    ax1.plot(epochs, history_df['val_loss'], 'o-', label='Validation Loss', color='#C44E52')
    ax1.set_title('Training and Validation Loss', fontsize=18, weight='bold')
    ax1.set_ylabel('Loss', fontsize=14)
    ax1.legend(fontsize=12)
    ax1.grid(True)
    
    ax2.plot(epochs, history_df['train_acc'], 'o-', label='Training Accuracy', color='#4C72B0')
    ax2.plot(epochs, history_df['val_acc'], 'o-', label='Validation Accuracy', color='#C44E52')
    ax2.set_title('Training and Validation Accuracy', fontsize=18, weight='bold')
    ax2.set_xlabel('Epoch', fontsize=14)
    ax2.set_ylabel('Accuracy (%)', fontsize=14)
    ax2.legend(fontsize=12)
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()