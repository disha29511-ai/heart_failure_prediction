import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import seaborn as sns
import umap

VERSION = 1

df = pd.read_csv("../data/raw/heart.csv")
numeric_cols = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak', 'HeartDisease']

def gender_distribution(df):
    """Analyze gender distribution and cholesterol levels.
    
    Analyzes the distribution of cholesterol levels by gender and categorizes
    patients by heart disease status.
    
    Args:
        df (pd.DataFrame): Input dataframe containing 'Sex', 'Cholesterol',
            and 'HeartDisease' columns.
    """
    df.groupby(["Sex"]).count()

    df_f = df[df["Sex"]=='F']
    df_m = df[df["Sex"]=='M']

    df_f['Cholesterol'].hist(bins=20)

    true = df[df['HeartDisease'] == 1]
    false = df[df['HeartDisease'] == 0]


def basic_analysis(df):
    """Perform basic exploratory analysis of heart disease distribution.
    
    Generates visualizations and statistics for heart disease prevalence,
    including pie chart, counts, percentages, and mean values of numeric features
    grouped by heart disease status.
    
    Args:
        df (pd.DataFrame): Input dataframe containing 'HeartDisease' and
            numeric feature columns.
    """
    df['HeartDisease'].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title('Heart Disease Distribution')
    plt.ylabel('')
    plt.show()

    print(df['HeartDisease'].value_counts())

    print(df['HeartDisease'].value_counts(normalize = True) * 100)

    print(df[numeric_cols].groupby('HeartDisease').mean())


def parameter_based_analysis(df):
    """Analyze heart disease prevalence by various demographic and clinical parameters.
    
    Creates age groups and analyzes heart disease rates across different patient
    segments (age, sex, chest pain type) and vital signs. Generates visualizations
    and statistical summaries.
    
    Args:
        df (pd.DataFrame): Input dataframe containing demographic and clinical
            information columns.
    """
    age_bins = [0, 35, 55, 100]
    age_labels = ['Young' , 'Middle-age', 'Senior']


    df['AgeGroup'] = pd.cut(df['Age'], bins = age_bins, labels = age_labels)
    print(df[['Age', 'AgeGroup']].head())

    age_group_analysis = pd.crosstab(df['AgeGroup'], df['HeartDisease'], normalize = 'index') * 100
    print(age_group_analysis)

    overall_percentage = df['HeartDisease'].mean() * 100
    print(f"Overall heart disease percentage : {overall_percentage:.1f}%")

    age_results = pd.crosstab(df['AgeGroup'], df['HeartDisease'], normalize='index')[1] * 100
    print(age_results.round(1))

    sex_results = pd.crosstab(df['Sex'], df['HeartDisease'], normalize = 'index')[1] * 100
    print(sex_results.round(1))

    pain_results = pd.crosstab(df['ChestPainType'], df['HeartDisease'], normalize = 'index')[1] * 100
    print(pain_results.round(1))

    vitals = df[['RestingBP', 'Cholesterol', 'MaxHR', 'HeartDisease']].groupby('HeartDisease').mean()
    print(vitals.round(1))
    vitals.plot(kind='bar', figsize=(8,5))

    plt.title('Average Vital Signs by Heart Disease Status')
    plt.ylabel('Mean Value')
    plt.xlabel('Feature')
    plt.xticks(rotation=0)
    plt.legend(title='HeartDisease')
    plt.savefig(f"../results/bar_vitals_v{VERSION}.png")
    plt.show()


def create_violinplot(df):
    """Create a violin plot of age distribution by sex and heart disease status.
    
    Generates a split violin plot showing age distribution across gender with
    heart disease status as a hue variable.
    
    Args:
        df (pd.DataFrame): Input dataframe containing 'Sex', 'Age', and
            'HeartDisease' columns.
    """
    plt.figure(figsize=(8, 6))
    sns.violinplot(
        data=df,
        x='Sex',
        y='Age',
        hue='HeartDisease',
        split=True,
        inner='quartile',
        palette='Set2'
    )
    plt.title('Age Distribution by Sex and Heart Disease Status')
    plt.xlabel('Sex')
    plt.ylabel('Age')
    plt.legend(title='HeartDisease')
    plt.savefig(f"../results/violin_plot_v{VERSION}.png")
    plt.show()


def plot_umap(df):
    """Create a UMAP dimensionality reduction visualization of the data.
    
    Applies UMAP to numeric features and creates a scatter plot colored by
    heart disease status.
    
    Args:
        df (pd.DataFrame): Input dataframe containing numeric feature columns
            and 'HeartDisease' target variable.
    """
    # Prepare numeric features for UMAP
    X = df[numeric_cols].dropna()

    # Create UMAP reducer
    reducer = umap.UMAP(n_components=2, random_state=42)
    embedding = reducer.fit_transform(X)

    # Plot UMAP distribution
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=X['HeartDisease'], cmap='viridis', alpha=0.6, s=30)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.title('UMAP Distribution of Heart Disease Data')
    plt.colorbar(scatter, label='HeartDisease')
    plt.savefig(f"../results/umap_distribution_v{VERSION}.png")
    plt.show()

gender_distribution(df)
basic_analysis(df)
parameter_based_analysis(df)
create_violinplot(df)
plot_umap(df)