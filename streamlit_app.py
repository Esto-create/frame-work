import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
import string
import re

# Download NLTK stop words if not already present
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
    
# Define the set of English stopwords for cleaning text
STOP_WORDS = set(stopwords.words('english'))

# --- Data Loading and Preprocessing (Part 1 & 2) ---

# Use Streamlit's cache decorator to only run this function once
@st.cache_data
def load_and_preprocess_data(file_path):
    """Loads, cleans, and preprocesses the CORD-19 metadata."""
    try:
        # Load the dataset (low_memory=False is recommended for large CSVs)
        df = pd.read_csv(file_path, low_memory=False)
        
        # --- Data Cleaning & Feature Engineering ---
        
        # 1. Handle 'publish_time': Convert to datetime and drop invalid rows
        df['publish_time'] = pd.to_datetime(
            df['publish_time'], 
            errors='coerce' 
        )
        df.dropna(subset=['publish_time'], inplace=True)
        
        # Filter for recent years (2019 onwards for modern coronavirus research)
        df = df[df['publish_time'].dt.year >= 2019].copy()
        
        # Create new time features
        df['pub_year'] = df['publish_time'].dt.year
        df['pub_month'] = df['publish_time'].dt.to_period('M')

        # 2. Handle missing 'journal' values
        df['journal'].fillna('Unknown Journal', inplace=True)
        
        # 3. Handle missing 'title' and 'abstract'
        df['abstract'].fillna('', inplace=True) 
        df.dropna(subset=['title'], inplace=True)
        
        # 4. Text analysis feature: Abstract Length
        df['abstract_length'] = df['abstract'].apply(lambda x: len(str(x).split()))
        
        # 5. Simple Author Count (assuming authors are semicolon-separated)
        df['author_count'] = df['authors'].apply(
            lambda x: len(str(x).split(';')) if pd.notna(x) else 0
        )
        
        return df
    
    except FileNotFoundError:
        st.error(f"Error: The file '{file_path}' was not found. Please ensure 'metadata.csv' is in the current directory.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"An error occurred during data processing: {e}")
        return pd.DataFrame()

# --- Analysis Functions (Part 3) ---

def clean_text_for_wordcloud(text):
    """Removes punctuation, numbers, and stopwords from text."""
    # Convert to lowercase
    text = str(text).lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Remove stopwords and single characters
    words = [word for word in text.split() if word not in STOP_WORDS and len(word) > 1]
    return " ".join(words)


# --- Main Streamlit App Layout (Part 4) ---

st.set_page_config(layout="wide", page_title="CORD-19 Research Explorer")

# --- Load Data ---
DATA_PATH = 'metadata.csv'
data_df = load_and_preprocess_data(DATA_PATH)

st.title("🔬 CORD-19 Research Data Explorer")
st.markdown("A basic analysis of the **CORD-19** scholarly article metadata, focusing on publication trends and sources.")

if data_df.empty:
    st.stop() # Stop the app if data failed to load

# --- Sidebar Widgets ---
st.sidebar.header("Data Filters & Parameters")

# 1. Year Range Slider
min_year = int(data_df['pub_year'].min())
max_year = int(data_df['pub_year'].max())
year_range = st.sidebar.slider(
    'Select Publication Year Range',
    min_value=min_year,
    max_value=max_year,
    value=(2020, max_year) # Default to 2020 onward for main pandemic era
)

# 2. Journal Count Parameter
top_n_journals = st.sidebar.slider('Top N Journals to Display', 5, 20, 10)

# Apply filter
filtered_df = data_df[
    (data_df['pub_year'] >= year_range[0]) & 
    (data_df['pub_year'] <= year_range[1])
].copy()

st.sidebar.markdown(f"**Total Papers in Filter:** {len(filtered_df):,}")

# --- Display Key Metrics ---
st.header("1. Summary Metrics & Data Sample")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Papers Analyzed", f"{len(filtered_df):,}")
col2.metric("Unique Journals", f"{filtered_df['journal'].nunique():,}")
col3.metric("Avg. Abstract Length (words)", f"{filtered_df['abstract_length'].mean():.0f}")
col4.metric("Avg. Authors per Paper", f"{filtered_df['author_count'].mean():.1f}")

st.subheader("Data Sample")
st.dataframe(
    filtered_df[['title', 'journal', 'publish_time', 'authors']].head(5),
    use_container_width=True
)

st.markdown("---")

# --- Publication Trend Over Time (Part 3 Visualization 1) ---
st.header("2. Research Output Over Time 📈")

# Group by month and count papers
monthly_trend = filtered_df.groupby('pub_month')['cord_uid'].count().reset_index()
monthly_trend['Date'] = monthly_trend['pub_month'].dt.to_timestamp()
monthly_trend.rename(columns={'cord_uid': 'Paper Count'}, inplace=True)

fig_time, ax_time = plt.subplots(figsize=(12, 4))
sns.lineplot(
    data=monthly_trend, 
    x='Date', 
    y='Paper Count', 
    ax=ax_time, 
    marker='o', 
    color='#1E90FF'
)
ax_time.set_title(f'Monthly Publication Count ({year_range[0]} - {year_range[1]})', fontsize=14)
ax_time.set_xlabel("Publication Date")
ax_time.set_ylabel("Number of Papers")
ax_time.grid(axis='y', linestyle='--')
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig_time)

st.markdown("---")

# --- Top Journals & Title Word Cloud (Part 3 Visualization 2 & 3) ---

col_viz1, col_viz2 = st.columns(2)

with col_viz1:
    st.header(f"3. Top {top_n_journals} Publishing Journals 📰")
    
    # Filter out the generic 'Unknown Journal' for better visualization
    journal_counts = filtered_df[filtered_df['journal'] != 'Unknown Journal']['journal'].value_counts().head(top_n_journals)
    
    fig_journal, ax_journal = plt.subplots(figsize=(8, 6))
    sns.barplot(
        x=journal_counts.values, 
        y=journal_counts.index, 
        ax=ax_journal, 
        palette="crest"
    )
    ax_journal.set_title(f'Top {top_n_journals} Journals by Paper Count', fontsize=14)
    ax_journal.set_xlabel("Paper Count")
    ax_journal.set_ylabel("Journal Name")
    plt.tight_layout()
    st.pyplot(fig_journal)

with col_viz2:
    st.header("4. Frequent Title Keywords (Word Cloud) 💬")
    
    # Combine all titles and clean the text
    all_titles = " ".join(filtered_df['title'].astype(str).tolist())
    cleaned_titles = clean_text_for_wordcloud(all_titles)
    
    # Generate the Word Cloud
    wordcloud = WordCloud(
        width=800, 
        height=500, 
        background_color='white',
        min_font_size=10
    ).generate(cleaned_titles)

    fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
    ax_wc.imshow(wordcloud, interpolation="bilinear")
    ax_wc.axis("off")
    ax_wc.set_title("Most Frequent Words in Paper Titles", fontsize=14)
    st.pyplot(fig_wc)

st.markdown("---")

# --- Source Distribution (Part 3 Visualization 4) ---

st.header("5. Distribution of Paper Sources 📂")

# The 'source_x' column may contain multiple, semicolon-separated values. We'll count the main sources.
source_counts = filtered_df['source_x'].str.split(';', expand=True).stack().str.strip().value_counts()
top_sources = source_counts.head(10)

fig_source, ax_source = plt.subplots(figsize=(10, 5))
sns.barplot(
    x=top_sources.values, 
    y=top_sources.index, 
    ax=ax_source, 
    palette="magma"
)
ax_source.set_title('Top 10 Sources of CORD-19 Papers', fontsize=14)
ax_source.set_xlabel("Paper Count")
ax_source.set_ylabel("Source")
plt.tight_layout()
st.pyplot(fig_source)

st.caption("Note: Since some papers are listed under multiple sources (e.g., 'PMC; WHO'), the total count here may exceed the number of unique papers.")